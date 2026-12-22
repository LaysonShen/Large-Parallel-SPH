#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/sph.hpp"
#include "sph/physics/grid_fluid_solver.hpp"
#include "sph/validation/vortex_panel.hpp"
#include "sph/preprocess/adaptive_lattice.hpp"
#include "sph/preprocess/polyline.hpp"

namespace {

using B = sph::backend::SerialBackend;
using sph::Real;
using sph::Vec3;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

bool finite(const sph::Vec3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

void test_boundary_faces() {
    using namespace sph::boundary;
    using sph::Real;
    using sph::Vec3;

    {
        Real x = -1;
        Vec3 v(-2, 1, 0);
        apply_face_boundary(x, v, 0, 0, Real(-1), FaceBoundary::wall(Real(0.5)));
        check(x == Real(0), "wall clamps the lower face");
        check(v.x == Real(1), "wall reflects the normal velocity");
        check(v.y == Real(1), "wall keeps the tangential velocity");
    }
    {
        Real x = -1;
        Vec3 v(-2, 1, 0);
        apply_face_boundary(x, v, 0, 0, Real(-1),
                            FaceBoundary::inlet(Vec3(3, 4, 0)));
        check(v.x == Real(3) && v.y == Real(4), "inlet imposes its velocity");
    }
    {
        Real x = 2;
        Vec3 v(5, 2, 0);
        apply_face_boundary(x, v, 0, 1, Real(1),
                            FaceBoundary::outlet(Vec3(0, 0, 0)));
        check(x == Real(1), "outlet clamps the upper face");
        check(v.x == Real(5), "outlet keeps the outgoing velocity");
    }
    {
        Real y = 2;
        Vec3 v(1, 2, 0);
        apply_face_boundary(y, v, 1, 1, Real(1),
                            FaceBoundary::far_field(Vec3(7, 8, 0)));
        check(v.x == Real(7) && v.y == Real(8),
              "far field imposes its velocity");
    }
    {
        Real y = -1;
        Vec3 v(2, -3, 0);
        apply_face_boundary(y, v, 1, 0, Real(-1), FaceBoundary::open());
        check(v.x == Real(2), "open keeps tangential velocity");
        check(v.y == Real(0), "open removes outward normal velocity");
    }
    {
        Real x = -1;
        Vec3 v(-2, 1, 0);
        apply_face_boundary(x, v, 0, 0, Real(-1),
                            FaceBoundary::slip_wall());
        check(v.x == Real(2), "slip wall reflects the normal velocity");
        check(v.y == Real(1), "slip wall keeps tangential velocity");
    }
    {
        Real x = -1;
        Vec3 v(-2, 1, 0);
        apply_face_boundary(x, v, 0, 0, Real(-1),
                            FaceBoundary::no_slip_wall(Vec3(0, 0, 0)));
        check(v.x == Real(0) && v.y == Real(0),
              "no-slip wall imposes the wall velocity");
    }

    BoundaryConditions conditions;
    conditions.face(0, true) = FaceBoundary::inlet(Vec3(1, 0, 0));
    check(conditions.x_max.kind == BoundaryKind::Inlet,
          "face accessor selects the upper x face");
}

void test_discretization_parsing() {
    using namespace sph::math;
    check(parse_density_scheme("summation") == DensityScheme::Summation,
          "summation density parses");
    check(parse_density_scheme("continuity") == DensityScheme::Continuity,
          "continuity density parses");
    check(parse_density_scheme("mixed") == DensityScheme::Mixed,
          "mixed density parses");
    check(parse_pressure_gradient_scheme("monaghan") ==
              PressureGradientScheme::Monaghan,
          "monaghan pressure parses");
    check(parse_pressure_gradient_scheme("riemann") ==
              PressureGradientScheme::Riemann,
          "riemann pressure parses");

    bool threw = false;
    try {
        parse_density_scheme("bogus");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "unknown density scheme is rejected");
}

void test_smagorinsky() {
    sph::turbulence::SmagorinskyModel model(Real(0.1), Real(2));
    sph::Real shear[3][3] = {{0, 2, 0}, {0, 0, 0}, {0, 0, 0}};
    const sph::Real nu_shear = model.turbulent_viscosity(shear);
    check(std::fabs(nu_shear - Real(0.08)) < Real(1e-12),
          "Smagorinsky shear viscosity matches |S| = a");

    sph::Real rotation[3][3] = {{0, -2, 0}, {2, 0, 0}, {0, 0, 0}};
    check(model.turbulent_viscosity(rotation) == Real(0),
          "solid-body rotation has zero turbulent viscosity");
}

void test_dynamic_smagorinsky() {
    using namespace sph::turbulence;
    DynamicSmagorinskyModel model;
    model.filter_width = Real(0.1);
    sph::Real gradient[3][3] = {{0, 1, 0}, {0, 0, 0}, {0, 0, 0}};
    sph::Real filtered[3][3] = {{0, 0.2, 0}, {0, 0, 0}, {0, 0, 0}};
    sph::Real leonard[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 0}};
    const Real coefficient =
        model.coefficient(leonard, gradient, filtered);
    check(coefficient >= Real(0) && coefficient <= Real(0.2),
          "dynamic Smagorinsky coefficient is bounded");
    check(coefficient > Real(0),
          "dynamic Smagorinsky coefficient is positive when L aligns with M");
    check(model.turbulent_viscosity(gradient, coefficient) > Real(0),
          "dynamic Smagorinsky viscosity is positive for shear");
    sph::Real zero[3][3] = {};
    check(model.coefficient(zero, gradient, filtered) == Real(0),
          "dynamic Smagorinsky vanishes without Leonard stress");
}
void test_mat3() {
    sph::Mat3 diagonal;
    diagonal(0, 0) = Real(2);
    diagonal(1, 1) = Real(4);
    diagonal(2, 2) = Real(8);
    const sph::Mat3 inverse = diagonal.inverse();
    const sph::Mat3 identity = diagonal * inverse;
    check(std::fabs(identity(0, 0) - Real(1)) < Real(1e-12),
          "Mat3 inverse recovers the identity");
    check(std::fabs(identity(1, 1) - Real(1)) < Real(1e-12),
          "Mat3 inverse is correct on the diagonal");
    const sph::Mat3 outer =
        sph::Mat3::outer(sph::Vec3(1, 2, 3), sph::Vec3(4, 5, 6));
    check(std::fabs(outer(0, 1) - Real(5)) < Real(1e-12),
          "Mat3 outer product is correct");
}
void test_viscosity_schemes() {
    using namespace sph::math;
    const Vec3 r(Real(0.1), Real(0), Real(0));
    const Vec3 grad(Real(0.2), Real(0), Real(0));
    const Real standard = viscosity_pair_coefficient(
        ViscosityScheme::Standard, r, grad, Real(1), Real(1), Real(1),
        Real(1), Real(1), Real(0.1));
    const Real brookshaw = viscosity_pair_coefficient(
        ViscosityScheme::Brookshaw, r, grad, Real(1), Real(1), Real(1),
        Real(1), Real(1), Real(0.1));
    const Real morris = viscosity_pair_coefficient(
        ViscosityScheme::Morris, r, grad, Real(1), Real(1), Real(1),
        Real(1), Real(1), Real(0.1));
    check(brookshaw == Real(2) * standard,
          "Brookshaw viscosity is twice the standard pair weight");
    check(morris > Real(0), "Morris viscosity pair weight is positive");
    check(parse_viscosity_scheme("morris") == ViscosityScheme::Morris,
          "Morris viscosity scheme parses");
}
void test_running_statistics_and_spectrum() {
    sph::turbulence::RunningStatistics stats;
    stats.add(Real(1));
    stats.add(Real(2));
    stats.add(Real(3));
    stats.add(Real(4));
    check(std::fabs(stats.mean - Real(2.5)) < Real(1e-12),
          "running mean is exact");
    check(std::fabs(stats.variance() - Real(5) / Real(3)) < Real(1e-12),
          "running variance is exact");
    check(std::fabs(stats.rms() - std::sqrt(Real(5) / Real(3))) < Real(1e-12),
          "running RMS is the square root of variance");

    const int n = 64;
    std::vector<Real> velocity(static_cast<sph::Size>(n));
    const Real pi = Real(3.14159265358979323846);
    for (int i = 0; i < n; ++i) {
        velocity[static_cast<sph::Size>(i)] =
            std::sin(Real(2) * pi * static_cast<Real>(i) / static_cast<Real>(n));
    }
    const std::vector<Real> spectrum =
        sph::turbulence::turbulence_energy_spectrum_1d(velocity);
    check(spectrum.size() == static_cast<sph::Size>(n / 2 + 1),
          "energy spectrum has the one-sided size");
    sph::Size peak = 0;
    for (sph::Size k = 1; k < spectrum.size(); ++k) {
        if (spectrum[k] > spectrum[peak]) peak = k;
    }
    check(peak == 1, "a pure sine has its spectral peak at mode one");
    Real total = Real(0);
    for (sph::Size k = 0; k < spectrum.size(); ++k) total += spectrum[k];
    check(std::fabs(total - Real(0.25)) < Real(1e-12),
          "Parseval energy matches the sine variance");
}
void test_dg2d() {
    using namespace sph::math;
    const Real pi = Real(3.14159265358979323846);
    Dg2DAdvection constant(8, 8, Real(0.125), Real(0.125),
                           sph::Vec3(1, Real(0.5), 0), 1);
    constant.project([](Real, Real) { return Real(1); });
    for (int j = 0; j < constant.ny(); ++j) {
        for (int i = 0; i < constant.nx(); ++i) {
            check(std::fabs(constant.cell_average(i, j) - Real(1)) < Real(1e-12),
                  "DG2D projects a constant exactly");
        }
    }
    constant.step(Real(0.01));
    for (int j = 0; j < constant.ny(); ++j) {
        for (int i = 0; i < constant.nx(); ++i) {
            check(std::fabs(constant.cell_average(i, j) - Real(1)) < Real(1e-10),
                  "DG2D preserves a constant field");
        }
    }

    auto error = [&](int n) {
        const Real dx = Real(1) / static_cast<Real>(n);
        Dg2DAdvection dg(n, n, dx, dx, sph::Vec3(1, 0, 0), 1);
        dg.project([&](Real x, Real) { return std::sin(Real(2) * pi * x); });
        const Real final_time = Real(0.1);
        Real dt = Real(0.2) * dx;
        const int steps = static_cast<int>(final_time / dt) + 1;
        dt = final_time / static_cast<Real>(steps);
        for (int step = 0; step < steps; ++step) dg.step(dt);
        Real l1 = Real(0);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const Real x0 = static_cast<Real>(i) * dx;
                const Real x1 = x0 + dx;
                const Real exact =
                    (std::cos(Real(2) * pi * (x0 - final_time)) -
                     std::cos(Real(2) * pi * (x1 - final_time))) /
                    (Real(2) * pi * dx);
                l1 += std::fabs(dg.cell_average(i, j) - exact) * dx * dx;
            }
        }
        return l1;
    };
    const Real coarse = error(16);
    const Real fine = error(32);
    check(fine < coarse, "DG2D error decreases with resolution");
    check(std::log(coarse / fine) / std::log(Real(2)) > Real(1),
          "DG2D converges faster than first order");
}
void test_pressure_projection() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    sph::ParticleSet<B> particles;
    particles.resize(2);
    const Real positions[2] = {Real(0.45), Real(0.55)};
    const Real masses[2] = {Real(1), Real(8)};
    for (int i = 0; i < 2; ++i) {
        particles.position[static_cast<sph::Size>(i)] =
            Vec3(positions[i], Real(0.5), 0);
        particles.velocity[static_cast<sph::Size>(i)] = Vec3();
        particles.mass[static_cast<sph::Size>(i)] = masses[i];
        particles.density[static_cast<sph::Size>(i)] = Real(1);
        particles.pressure[static_cast<sph::Size>(i)] = Real(0);
        particles.material[static_cast<sph::Size>(i)] = sph::material_fluid;
    }
    sph::neighbor::CellList<B> cells;
    cells.build(particles.position, particles.size(), domain, Real(0.25));
    const sph::physics::PressureProjectionResult result =
        sph::physics::implicit_pressure_projection(
            particles, cells, domain, Real(0.25), 2, Real(1), Real(1e-3),
            sph::linalg::SolverKind::BiCGSTAB,
            sph::linalg::PreconditionerKind::IluZero);
    check(result.converged, "pressure projection solve converged");
    check(result.max_density_error > Real(0),
          "pressure projection sees a density error");
    check(particles.velocity[0].x < Real(0),
          "pressure projection pushes the light particle outward");
    check(particles.velocity[1].x > Real(0),
          "pressure projection pushes the heavy particle outward");
    check(finite(particles.velocity[0]) && finite(particles.velocity[1]),
          "pressure projection keeps velocities finite");
}
void test_turbulence_regimes() {
    using sph::turbulence::TurbulenceModel;
    check(sph::turbulence::is_rans_model(TurbulenceModel::KOmegaSst) &&
              sph::turbulence::is_rans_model(
                  TurbulenceModel::SpalartAllmaras) &&
              !sph::turbulence::is_rans_model(
                  TurbulenceModel::Smagorinsky),
          "RANS models are classified");
    check(sph::turbulence::is_les_model(TurbulenceModel::Smagorinsky) &&
              sph::turbulence::is_les_model(
                  TurbulenceModel::DynamicSmagorinsky) &&
              sph::turbulence::is_les_model(TurbulenceModel::Wale),
          "LES models are classified");
    check(sph::turbulence::is_hybrid_model(TurbulenceModel::Ddes) &&
              !sph::turbulence::is_hybrid_model(TurbulenceModel::KOmegaSst),
          "DDES is classified as a hybrid model");
    check(sph::turbulence::default_turbulence_model(false) ==
              TurbulenceModel::KOmegaSst,
          "steady runs default to RANS");
    check(sph::turbulence::default_turbulence_model(true) ==
              TurbulenceModel::Ddes,
          "unsteady runs default to DDES");
}
void test_unit_scales() {
    check(std::fabs(sph::to_si_length(Real(1), sph::UnitSystem::Imperial) -
                    Real(0.3048)) < Real(1e-12),
          "imperial length converts feet to metres");
    check(std::fabs(sph::to_si_density(Real(1), sph::UnitSystem::Imperial) -
                    Real(515.3788183931963)) < Real(1e-9),
          "imperial density converts slug/ft^3 to kg/m^3");
    check(std::fabs(sph::to_si_pressure(Real(1), sph::UnitSystem::Imperial) -
                    Real(47.88025898033584)) < Real(1e-9),
          "imperial pressure converts psf to pascals");

    check(std::fabs(sph::from_si_length(
                    sph::to_si_length(Real(2.5), sph::UnitSystem::Imperial),
                    sph::UnitSystem::Imperial) -
                    Real(2.5)) < Real(1e-12),
          "imperial length round-trips");
    check(std::fabs(sph::from_si_force(Real(4.4482216152605),
                    sph::UnitSystem::Imperial) -
                    Real(1)) < Real(1e-12),
          "newtons convert to pound-force");

    const sph::ReferenceScales scales(Real(2), Real(4), Real(3));
    check(std::fabs(scales.time() - Real(0.5)) < Real(1e-12),
          "reference time is L/U");
    check(std::fabs(scales.pressure() - Real(48)) < Real(1e-12),
          "reference pressure is rho U^2");
    check(std::fabs(scales.kinematic_viscosity() - Real(8)) < Real(1e-12),
          "reference kinematic viscosity is L U");
    check(std::fabs(scales.acceleration() - Real(8)) < Real(1e-12),
          "reference acceleration is U^2/L");
    check(std::fabs(scales.force(2) - Real(96)) < Real(1e-12),
          "2D force scale is rho U^2 L");
    check(std::fabs(scales.force(3) - Real(192)) < Real(1e-12),
          "3D force scale is rho U^2 L^2");
    const Real dimensional = Real(5);
    const Real round_trip = scales.dimensional_length(
        scales.nondimensional_length(dimensional));
    check(std::fabs(round_trip - dimensional) < Real(1e-12),
          "reference scaling round-trips");
}
void test_refinement_criterion() {
    sph::ParticleSet<B> particles;
    particles.resize(4);
    const Real density[] = {Real(1), Real(1), Real(2), Real(99)};
    const Real pressure[] = {Real(1), Real(1), Real(3), Real(99)};
    for (sph::Size i = 0; i < particles.size(); ++i) {
        particles.density[i] = density[i];
        particles.pressure[i] = pressure[i];
        particles.velocity[i] = Vec3(static_cast<Real>(i), 0, 0);
        particles.material[i] = i == 3 ? sph::material_boundary
                                      : sph::material_fluid;
    }

    sph::preprocess::RefinementCriterion criterion;
    criterion.enabled = true;
    criterion.threshold = Real(0.3);
    criterion.variable = sph::preprocess::RefinementVariable::Density;
    std::vector<bool> flags =
        sph::preprocess::refinement_flags(particles, criterion, Real(2));
    check(!flags[0] && !flags[1] && flags[2] && !flags[3],
          "density refinement flags the outlier fluid particle");

    criterion.variable = sph::preprocess::RefinementVariable::Mach;
    criterion.threshold = Real(0.75);
    flags = sph::preprocess::refinement_flags(particles, criterion, Real(2));
    check(!flags[0] && !flags[1] && flags[2] && !flags[3],
          "Mach refinement uses |u|/c");

    criterion.variable = sph::preprocess::RefinementVariable::Pressure;
    criterion.threshold = Real(0.5);
    flags = sph::preprocess::refinement_flags(particles, criterion, Real(2));
    check(!flags[0] && !flags[1] && flags[2] && !flags[3],
          "pressure refinement flags the pressure outlier");
}
void test_termination_criteria() {
    sph::time::TerminationCriteria criteria;
    check(!criteria.enabled(), "termination is disabled by default");
    check(!criteria.reached(10, Real(0)),
          "disabled termination never stops the run");
    criteria.max_iterations = 5;
    check(criteria.reached(5, Real(1)),
          "termination stops at the iteration limit");
    criteria.relative_tolerance = Real(1e-3);
    check(criteria.reached(1, Real(1e-4)),
          "termination stops at the relative-error limit");
    check(!criteria.reached(1, Real(1e-2)),
          "termination continues above the relative-error limit");
    criteria.unsteady = true;
    criteria.sub_tolerance = Real(1e-4);
    check(criteria.sub_reached(Real(1e-5)),
          "sub-iteration termination uses its own tolerance");
    check(!criteria.sub_reached(Real(1e-3)),
          "sub-iteration termination continues above tolerance");
}
void test_particle_relaxation() {
    const Real h = Real(0.1);
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    sph::ParticleSet<B> particles;
    particles.resize(6);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        particles.position[i] =
            Vec3(Real(0.4) + Real(0.02) * static_cast<Real>(i),
                 Real(0.5) + (i % 2 == 0 ? Real(0.005) : Real(-0.005)),
                 0);
        particles.velocity[i] = Vec3();
        particles.mass[i] = Real(0.0025);
        particles.density[i] = Real(1);
        particles.material[i] = sph::material_fluid;
    }
    auto minimum_distance = [&]() {
        Real best = Real(1e30);
        for (sph::Size i = 0; i < particles.size(); ++i) {
            for (sph::Size j = i + 1; j < particles.size(); ++j) {
                const Real distance =
                    norm(particles.position[i] - particles.position[j]);
                if (distance < best) best = distance;
            }
        }
        return best;
    };
    const Real before = minimum_distance();
    const sph::preprocess::RelaxationResult result =
        sph::preprocess::relax_particle_distribution(
            particles, domain, h, 2, 100, Real(1e-6), Real(0.2),
            Real(0.1), Real(0));
    const Real after = minimum_distance();
    check(after > Real(1.2) * before,
          "pre-processing relaxation spreads clustered particles");
    check(result.iterations > 0 && result.iterations <= 100,
          "pre-processing relaxation reports its iteration count");
}
void test_continuity_mls_correction() {
    const Real spacing = Real(0.05);
    const Real h = Real(0.1);
    const int side = 8;
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    const Real divergence = Real(0.1);
    const Real dt = Real(1e-3);

    auto run = [&](bool mls) {
        sph::ParticleSet<B> particles;
        particles.resize(static_cast<sph::Size>(side * side));
        for (int j = 0; j < side; ++j) {
            for (int i = 0; i < side; ++i) {
                const sph::Size index = static_cast<sph::Size>(j * side + i);
                const Real x = (static_cast<Real>(i) + Real(0.5)) * spacing +
                    Real(0.4) * spacing *
                        std::sin(Real(12.9898) * i + Real(78.233) * j);
                const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing +
                    Real(0.4) * spacing *
                        std::cos(Real(39.346) * i + Real(11.135) * j);
                particles.position[index] = Vec3(x, y, 0);
                particles.velocity[index] =
                    Vec3(Real(0.3) * x + Real(0.1) * y,
                         -Real(0.2) * y + Real(0.05) * x, 0);
                particles.mass[index] = spacing * spacing;
                particles.density[index] = Real(1);
                particles.material[index] = sph::material_fluid;
            }
        }

        sph::physics::SphSolver<B>::Params params;
        params.dimension = 2;
        params.h = h;
        params.rho0 = Real(1);
        params.c0 = Real(10);
        params.alpha = Real(0);
        params.gravity = Vec3();
        params.mls_correction = mls;
        params.ghost_fluid_boundary = true;
        params.density_diffusion = Real(0);
        sph::physics::SphSolver<B> solver(domain, params);
        solver.particles() = particles;
        solver.update_density_continuity(dt);

        Real error = Real(0);
        const Real expected = Real(1) - dt * divergence;
        for (sph::Size i = 0; i < particles.size(); ++i) {
            error += std::fabs(particles.density[i] - expected);
        }
        return error / static_cast<Real>(particles.size());
    };

    const Real plain_error = run(false);
    const Real mls_error = run(true);
    check(mls_error < plain_error,
          "MLS correction improves the continuity gradient");
}
void test_particle_refinement() {
    sph::ParticleSet<B> particles;
    particles.resize(2);
    particles.position[0] = Vec3(0.5, 0.5, 0);
    particles.position[1] = Vec3(0.1, 0.1, 0);
    particles.velocity[0] = Vec3(1, 2, 0);
    particles.velocity[1] = Vec3(-1, 0, 0);
    particles.mass[0] = Real(4);
    particles.mass[1] = Real(1);
    particles.density[0] = Real(1);
    particles.density[1] = Real(1);
    particles.material[0] = sph::material_fluid;
    particles.material[1] = sph::material_fluid;

    const std::vector<Real> smoothing =
        sph::preprocess::refine_particles(
            particles,
            [](const Vec3& p, sph::Index, sph::Size) {
                return p.x > Real(0.25);
            },
            2, Real(0.1), Real(0.2), Real(0.1));
    check(particles.size() == 5, "refinement splits one particle into four");
    check(smoothing.size() == 5, "refinement returns one h per particle");

    Real child_mass = Real(0);
    Vec3 child_centroid;
    int children = 0;
    Real parent_mass = Real(0);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        if (smoothing[i] == Real(0.1)) {
            child_mass += particles.mass[i];
            child_centroid += particles.position[i];
            ++children;
        } else {
            parent_mass += particles.mass[i];
        }
    }
    child_centroid = child_centroid * (Real(1) / static_cast<Real>(children));
    check(children == 4, "refined parent produces four children");
    check(std::fabs(child_mass - Real(4)) < Real(1e-12),
          "refinement conserves mass");
    check(norm(child_centroid - Vec3(0.5, 0.5, 0)) < Real(1e-12),
          "refined children are centred on the parent");
    check(std::fabs(parent_mass - Real(1)) < Real(1e-12),
          "unrefined particle keeps its mass");

    for (sph::Size i = 0; i < particles.size(); ++i) {
        if (smoothing[i] == Real(0.1)) {
            check(norm(particles.velocity[i] - Vec3(1, 2, 0)) <
                      Real(1e-12),
                  "refined children inherit velocity");
            check(particles.material[i] == sph::material_fluid,
                  "refined children inherit material");
        }
    }

    const std::vector<Real> smoothing2 =
        sph::preprocess::refine_particles(
            particles,
            [](const Vec3& p, sph::Index, sph::Size) {
                return p.x < Real(0.2);
            },
            2, Real(0.05), Real(0.2), Real(0.1), &smoothing);
    int fine = 0;
    int coarse = 0;
    for (sph::Size i = 0; i < smoothing2.size(); ++i) {
        if (smoothing2[i] == Real(0.1)) ++fine;
        if (smoothing2[i] == Real(0.2)) ++coarse;
    }
    check(fine == 8 && coarse == 0,
          "second refinement preserves the first level's h");
}
void test_adaptive_lattice_and_polyline() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(2, 2, 0), sph::Vec3i(0, 0, 0));
    const std::vector<sph::preprocess::AdaptiveCell2D> cells =
        sph::preprocess::generate_adaptive_lattice_2d(
            domain, Real(1), Real(0.25),
            [](const Vec3& p) { return p.x < Real(1) ? Real(0.25) : Real(1); },
            [](const Vec3& p) { return p.x > Real(1.25) && p.y > Real(1.25); },
            [](const Vec3& p) { return p.x > Real(1.0) && p.y > Real(1.0); });
    Real area = Real(0);
    Real min_dx = Real(1e9);
    Real max_dx = Real(0);
    bool excluded_ok = true;
    for (sph::Size i = 0; i < cells.size(); ++i) {
        const sph::preprocess::AdaptiveCell2D& c = cells[i];
        area += c.dx * c.dy;
        if (c.dx < min_dx) min_dx = c.dx;
        if (c.dx > max_dx) max_dx = c.dx;
        if (c.center.x > Real(1.25) && c.center.y > Real(1.25)) {
            excluded_ok = false;
        }
    }
    check(cells.size() > 20, "adaptive lattice creates graded cells");
    check(min_dx <= Real(0.25) + Real(1e-12),
          "adaptive lattice reaches the requested fine spacing");
    check(max_dx >= Real(0.999),
          "adaptive lattice retains coarse far-field cells");
    check(area > Real(3) && area < Real(4),
          "adaptive lattice cell area remains bounded");
    check(excluded_ok, "adaptive lattice excludes the solid interior");
    check(std::fabs(sph::preprocess::graded_spacing(
              Real(0), Real(1e-3), Real(0.01), Real(1.2), Real(0.4)) -
              Real(1e-3)) < Real(1e-12),
          "grading keeps the first-layer spacing in the boundary layer");
    check(std::fabs(sph::preprocess::graded_spacing(
              Real(0.012), Real(1e-3), Real(0.01), Real(1.2), Real(0.4)) -
              Real(1.2e-3)) < Real(1e-12),
          "grading grows by the requested 1.2 factor");
    const std::vector<Vec3> square = {
        Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)};
    const std::vector<sph::preprocess::BoundaryLayerParticle2D> bl =
        sph::preprocess::generate_boundary_layer_2d(
            square, Real(1e-3), Real(1.2), Real(0.02), Real(0.01),
            Real(0.1), 2000);
    check(!bl.empty(), "boundary-layer generator creates particles");
    check(std::fabs(bl.front().normal_spacing - Real(1e-3)) <
              Real(1e-12),
          "boundary layer starts at the requested first-layer spacing");
    bool outside = true;
    Real previous = Real(0);
    bool monotone = true;
    for (sph::Size i = 0; i < bl.size(); ++i) {
        const Vec3 p = bl[i].center;
        if (p.x > Real(1e-12) && p.x < Real(1) - Real(1e-12) &&
            p.y > Real(1e-12) && p.y < Real(1) - Real(1e-12)) {
            outside = false;
        }
        if (bl[i].normal_spacing + Real(1e-12) < previous) monotone = false;
        previous = bl[i].normal_spacing;
    }
    check(outside, "boundary-layer particles stay outside the solid");
    check(monotone, "boundary-layer normal spacing grows monotonically");
    const std::vector<sph::preprocess::BoundaryLayerParticle2D> bl_capped =
        sph::preprocess::generate_boundary_layer_2d(
            square, Real(1e-3), Real(1.2), Real(0.02), Real(0.01),
            Real(0.1), 10);
    check(bl_capped.size() <= 10,
          "boundary-layer generator respects the particle cap");
    const std::vector<sph::preprocess::AdaptiveCell2D> capped =
        sph::preprocess::generate_adaptive_lattice_2d(
            domain, Real(1), Real(0.01),
            [](const Vec3&) { return Real(0.01); },
            [](const Vec3&) { return false; },
            [](const Vec3&) { return false; }, 50);
    check(capped.size() <= 50,
          "adaptive lattice respects the particle-count cap");

    const std::vector<Vec3> polyline = {
        Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0)};
    const std::vector<Vec3> sampled =
        sph::preprocess::resample_polyline_by_arclength(polyline, Real(0.25));
    check(sampled.size() == 9,
          "arc-length resampling produces uniform segment count");
    check(norm(sampled.front()) < Real(1e-12) &&
              norm(sampled.back() - Vec3(1, 1, 0)) < Real(1e-12),
          "arc-length resampling keeps both endpoints");
    Real max_gap = Real(0);
    for (sph::Size i = 1; i < sampled.size(); ++i) {
        const Real gap = norm(sampled[i] - sampled[i - 1]);
        if (gap > max_gap) max_gap = gap;
    }
    check(std::fabs(max_gap - Real(0.25)) < Real(1e-12),
          "arc-length resampling keeps uniform spacing");
}
void test_hierarchical_cell_list() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0), sph::Vec3i(0, 0, 0));
    sph::ParticleSet<B> particles;
    particles.resize(2);
    particles.position[0] = Vec3(0.2, 0.2, 0);
    particles.position[1] = Vec3(0.3, 0.2, 0);

    auto hview = B::template make_view<Real>(2);
    sph::backend::HostVector<B, Real> host_h(2);
    host_h[0] = Real(0.05);
    host_h[1] = Real(0.1);
    sph::backend::upload(hview, host_h);

    sph::neighbor::CellList<B> cells;
    cells.build(particles.position, hview, 2, domain, Real(0.2));

    int count = 0;
    cells.for_neighbors(0, particles.position[0], [&](sph::Index j) {
        if (j == sph::Index(1)) ++count;
    });
    check(count == 1, "hierarchical cell list finds a variable-h neighbour");
    const sph::neighbor::HostCellList host_cells(cells);
    int host_count = 0;
    host_cells.for_neighbors(0, particles.position[0], [&](sph::Index j) {
        if (j == sph::Index(1)) ++host_count;
    });
    check(host_count == 1,
          "host hierarchical cell list finds a variable-h neighbour");
}
void test_variable_smoothing_density() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0), sph::Vec3i(0, 0, 0));
    sph::ParticleSet<B> particles;
    particles.resize(2);
    particles.position[0] = Vec3(0.2, 0.2, 0);
    particles.position[1] = Vec3(0.3, 0.2, 0);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        particles.velocity[i] = Vec3();
        particles.mass[i] = Real(1);
        particles.density[i] = Real(1);
        particles.pressure[i] = Real(0);
        particles.material[i] = sph::material_fluid;
    }

    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.h = Real(0.1);
    params.rho0 = Real(1);
    params.c0 = Real(10);
    params.alpha = Real(0);
    params.gravity = Vec3();
    sph::physics::SphSolver<B> solver(domain, params);
    solver.particles() = particles;
    solver.set_smoothing_length({Real(0.05), Real(0.1)});
    solver.update_density();

    const Real h1 = Real(0.05);
    const Real h2 = Real(0.1);
    const Real hij = Real(0.5) * (h1 + h2);
    const Real r = Real(0.1);
    const sph::math::CubicSpline k1(h1, 2);
    const sph::math::CubicSpline k2(h2, 2);
    const sph::math::CubicSpline k12(hij, 2);
    const Real expected0 = k1.value(Real(0)) + k12.value(r);
    const Real expected1 = k2.value(Real(0)) + k12.value(r);
    check(std::fabs(particles.density[0] - expected0) <
              Real(1e-10) * std::fabs(expected0),
          "variable-h density uses h_i for self term");
    check(std::fabs(particles.density[1] - expected1) <
              Real(1e-10) * std::fabs(expected1),
          "variable-h density uses pair mean h_ij");

    particles.density[0] = Real(1);
    particles.density[1] = Real(1);
    particles.pressure[0] = Real(1);
    particles.pressure[1] = Real(1);
    solver.update_acceleration(true);
    const Vec3 expected_acceleration =
        -k12.gradient(Vec3(-r, 0, 0)) * Real(2);
    check(norm(solver.particles().acceleration[0] -
              expected_acceleration) <
              Real(1e-10) * norm(expected_acceleration),
          "variable-h acceleration uses pair kernel gradient");
}
void test_incompressible_projection() {
    const Real length = Real(0.8);
    const Real spacing = Real(0.05);
    const Real h = Real(0.1);
    const int side = 16;
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(length, length, 0),
                             sph::Vec3i(1, 1, 0));
    sph::ParticleSet<B> particles;
    particles.resize(static_cast<sph::Size>(side * side));
    const Real pi = Real(3.14159265358979323846);
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * side + i);
            const Real x = (static_cast<Real>(i) + Real(0.5)) * spacing;
            const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing;
            particles.position[index] = Vec3(x, y, 0);
            particles.velocity[index] =
                Vec3(std::sin(Real(2) * pi * x / length), Real(0), Real(0));
            particles.mass[index] = spacing * spacing;
            particles.density[index] = Real(1);
            particles.pressure[index] = Real(0);
            particles.material[index] = sph::material_fluid;
        }
    }
    sph::neighbor::CellList<B> cells;
    cells.build(particles.position, particles.size(), domain, Real(2) * h);
    const sph::physics::PressureProjectionResult result =
        sph::physics::incompressible_pressure_projection(
            particles, cells, domain, h, 2, Real(1), Real(1e-3),
            sph::boundary::BoundaryConditions(), false,
            sph::linalg::SolverKind::ConjugateGradient,
            sph::linalg::PreconditionerKind::Jacobi);
    check(result.converged, "incompressible projection solve converged");
    check(result.max_divergence_before > Real(1e-8),
          "incompressible projection sees a divergent field");
    check(result.max_divergence_after <
              Real(0.5) * result.max_divergence_before,
          "incompressible projection reduces the maximum divergence");

    Real mean_x = Real(0);
    Real energy = Real(0);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        mean_x += particles.velocity[i].x;
        energy += dot(particles.velocity[i], particles.velocity[i]);
    }
    mean_x /= static_cast<Real>(particles.size());
    check(std::fabs(mean_x) < Real(1e-10),
          "incompressible projection preserves the zero mean velocity");
    check(energy < Real(0.5) * static_cast<Real>(particles.size()),
          "incompressible projection removes divergent kinetic energy");

    std::vector<sph::Vec3> mode(particles.size());
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * side + i);
            const Real rx = particles.position[index].x - Real(0.4);
            const Real ry = particles.position[index].y - Real(0.4);
            const Real r2 = rx * rx + ry * ry + Real(1e-8);
            mode[index] = Vec3(-ry / (Real(2) * pi * r2),
                               rx / (Real(2) * pi * r2), Real(0));
        }
    }
    const sph::Index upper = static_cast<sph::Index>(10 * side + 8);
    const sph::Index lower = static_cast<sph::Index>(6 * side + 8);
    const sph::physics::PressureProjectionResult kutta =
        sph::physics::incompressible_pressure_projection(
            particles, cells, domain, h, 2, Real(1), Real(1e-3),
            sph::boundary::BoundaryConditions(), false,
            sph::linalg::SolverKind::ConjugateGradient,
            sph::linalg::PreconditionerKind::Jacobi,
            sph::linalg::SolverOptions(), Real(1), upper, lower, &mode);
    check(kutta.converged, "Kutta pressure projection solve converged");
    check(std::isfinite(kutta.circulation),
          "Kutta circulation unknown is finite");
}
void test_grid_incompressible_projection() {
    const Real length = Real(0.8);
    const Real spacing = Real(0.05);
    const Real h = Real(0.1);
    const int side = 16;
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(length, length, 0),
                             sph::Vec3i(1, 1, 0));
    sph::ParticleSet<B> particles;
    particles.resize(static_cast<sph::Size>(side * side));
    const Real pi = Real(3.14159265358979323846);
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * side + i);
            const Real x = (static_cast<Real>(i) + Real(0.5)) * spacing;
            const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing;
            particles.position[index] = Vec3(x, y, 0);
            particles.velocity[index] =
                Vec3(std::sin(Real(2) * pi * x / length), Real(0), Real(0));
            particles.mass[index] = spacing * spacing;
            particles.density[index] = Real(1);
            particles.pressure[index] = Real(0);
            particles.material[index] = sph::material_fluid;
        }
    }
    const sph::physics::PressureProjectionResult result =
        sph::physics::grid_incompressible_pressure_projection(
            particles, domain, h, 2, Real(1), Real(1e-3),
            sph::boundary::BoundaryConditions(), spacing, false,
            sph::linalg::SolverKind::BiCGSTAB,
            sph::linalg::PreconditionerKind::Jacobi);
    check(result.converged, "grid projection solve converged");
    check(result.max_divergence_before > Real(1e-8),
          "grid projection sees a divergent field");
    check(result.max_divergence_after <
              Real(0.1) * result.max_divergence_before,
          "grid projection reduces divergence by an order of magnitude");
    Real mean_x = Real(0);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        check(finite(particles.velocity[i]),
              "grid projection keeps velocity finite");
        check(std::isfinite(particles.pressure[i]),
              "grid projection writes finite pressure");
        mean_x += particles.velocity[i].x;
    }
    mean_x /= static_cast<Real>(particles.size());
    check(std::fabs(mean_x) < Real(1e-8),
          "grid projection preserves the zero mean velocity");
}
void test_scheme_matrix() {
    using sph::linalg::PreconditionerKind;
    using sph::linalg::SolverKind;
    sph::linalg::SparseMatrixBuilder builder(4, 4);
    for (int i = 0; i < 4; ++i) {
        builder.add(i, i, Real(4));
        if (i > 0) builder.add(i, i - 1, Real(-1));
        if (i < 3) builder.add(i, i + 1, Real(-1));
    }
    const Eigen::SparseMatrix<Real> matrix = builder.compressed();
    const std::vector<Real> rhs = {1, 0, 0, 1};
    sph::linalg::SolverOptions options;
    options.relative_tolerance = Real(1e-12);
    options.absolute_tolerance = Real(1e-14);
    options.max_iterations = 500;
    const SolverKind solvers[] = {SolverKind::ConjugateGradient,
                                 SolverKind::BiCGSTAB, SolverKind::Gmres};
    const PreconditionerKind preconditioners[] = {
        PreconditionerKind::Jacobi, PreconditionerKind::Ssor,
        PreconditionerKind::IluZero, PreconditionerKind::Amg,
        PreconditionerKind::Ilu};
    int supported_pairs = 0;
    for (SolverKind solver : solvers) {
        for (PreconditionerKind preconditioner : preconditioners) {
            try {
                std::vector<Real> solution;
                const sph::linalg::SolverResult result =
                    sph::linalg::solve_sparse(matrix, rhs, solution, solver,
                                              preconditioner, options);
                check(result.converged,
                      "every supported solver/preconditioner pair converges");
                for (Real value : solution) {
                    check(std::isfinite(value),
                          "every supported solver/preconditioner pair is finite");
                }
                ++supported_pairs;
            } catch (const std::exception&) {
                // The solver wrapper rejects unsupported combinations.
            }
        }
    }
    check(supported_pairs >= 3,
          "the solver matrix has supported combinations");

    const sph::math::ViscosityScheme schemes[] = {
        sph::math::ViscosityScheme::Standard,
        sph::math::ViscosityScheme::Brookshaw,
        sph::math::ViscosityScheme::Morris};
    for (sph::math::ViscosityScheme scheme : schemes) {
        const Real coefficient = sph::math::viscosity_pair_coefficient(
            scheme, Vec3(0.05, 0, 0), Vec3(1, 0, 0), Real(1), Real(1), Real(1),
            Real(0.1), Real(0.1), Real(0.1));
        check(std::isfinite(coefficient), "every viscosity scheme is finite");
        check(sph::math::parse_viscosity_scheme(
                  sph::math::viscosity_scheme_name(scheme)) == scheme,
              "every viscosity scheme round-trips");
    }

    const sph::time::TimeIntegrator integrators[] = {
        sph::time::TimeIntegrator::SymplecticEuler,
        sph::time::TimeIntegrator::VelocityVerlet};
    for (sph::time::TimeIntegrator integrator : integrators) {
        check(sph::time::parse_time_integrator(
                  sph::time::time_integrator_name(integrator)) == integrator,
              "every time integrator round-trips");
    }

    const sph::turbulence::TurbulenceModel models[] = {
        sph::turbulence::TurbulenceModel::Inviscid,
        sph::turbulence::TurbulenceModel::Smagorinsky,
        sph::turbulence::TurbulenceModel::DynamicSmagorinsky,
        sph::turbulence::TurbulenceModel::Wale,
        sph::turbulence::TurbulenceModel::SpalartAllmaras,
        sph::turbulence::TurbulenceModel::Ddes,
        sph::turbulence::TurbulenceModel::KEpsilon,
        sph::turbulence::TurbulenceModel::KOmegaSst};
    for (sph::turbulence::TurbulenceModel model : models) {
        check(sph::turbulence::parse_turbulence_model(
                  sph::turbulence::turbulence_model_name(model)) == model,
              "every turbulence model round-trips");
    }
    const sph::math::EulerFlux euler_fluxes[] = {
        sph::math::EulerFlux::Hllc, sph::math::EulerFlux::Hll,
        sph::math::EulerFlux::Rusanov, sph::math::EulerFlux::Roe};
    const sph::math::EulerReconstruction reconstructions[] = {
        sph::math::EulerReconstruction::FirstOrder,
        sph::math::EulerReconstruction::Muscl,
        sph::math::EulerReconstruction::Weno5,
        sph::math::EulerReconstruction::WenoZ};
    const sph::math::FluxLimiter limiters[] = {
        sph::math::FluxLimiter::Minmod, sph::math::FluxLimiter::Superbee,
        sph::math::FluxLimiter::VanLeer, sph::math::FluxLimiter::Mc,
        sph::math::FluxLimiter::Osher, sph::math::FluxLimiter::Koren,
        sph::math::FluxLimiter::VanAlbada};
    for (sph::math::EulerFlux flux : euler_fluxes) {
        for (sph::math::EulerReconstruction reconstruction : reconstructions) {
            for (sph::math::FluxLimiter limiter : limiters) {
                sph::math::Euler1dSolver solver(
                    32, Real(1), Real(1.4), flux,
                    sph::math::EulerBoundary::Periodic, reconstruction, limiter);
                for (int i = 0; i < solver.size(); ++i) {
                    sph::math::PrimitiveState state;
                    state.density = Real(1) + Real(1e-3) *
                        std::sin(Real(6.283185307179586) * i /
                                 static_cast<Real>(solver.size()));
                    state.velocity = Real(0.01);
                    state.pressure = Real(1);
                    solver.set_primitive(i, state);
                }
                const Real dt = Real(0.2) * solver.dx() / Real(1.3);
                for (int step = 0; step < 5; ++step) solver.step(dt);
                for (int i = 0; i < solver.size(); ++i) {
                    const sph::math::EulerState& state = solver.state(i);
                    check(std::isfinite(state.density) &&
                              std::isfinite(state.momentum) &&
                              std::isfinite(state.energy),
                          "every Euler flux/reconstruction/limiter is finite");
                    check(state.density > Real(0),
                          "every Euler flux/reconstruction/limiter stays positive");
                }
            }
        }
    }
}
void test_vortex_panel() {
    const Real pi = Real(3.14159265358979323846);
    const std::vector<Vec3> surface =
        sph::preprocess::naca0012_surface(80, Real(0.5));
    const Real cl0 = sph::validation::vortex_panel_lift(
        surface, Real(0), Real(0.5));
    check(std::fabs(cl0) < Real(0.05),
          "vortex panel gives zero lift for a symmetric airfoil at zero angle");
    const Real cl5 = sph::validation::vortex_panel_lift(
        surface, Real(5) * pi / Real(180), Real(0.5));
    check(cl5 > Real(0.45) && cl5 < Real(0.7),
          "vortex panel gives a plausible NACA0012 lift at five degrees");
}
void test_grid_circulation() {
    sph::physics::GridFluid2D grid(24, 12, Real(0.05), Real(0.05),
                                   Real(0), Real(0));
    grid.set_boundary(sph::physics::GridFluid2D::periodic(),
                      sph::physics::GridFluid2D::periodic(),
                      sph::physics::GridFluid2D::wall(),
                      sph::physics::GridFluid2D::wall());
    for (int j = 0; j < grid.ny(); ++j) {
        const Real y = (static_cast<Real>(j) + Real(0.5)) * grid.dy();
        for (int i = 0; i <= grid.nx(); ++i) grid.u(i, j) = Real(0.1) * y;
    }
    for (int j = 0; j <= grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) grid.v(i, j) = Real(0);
    }
    const Real gamma = grid.circulation(Vec3(Real(0.6), Real(0.3), 0),
                                        Real(0.2));
    check(std::fabs(gamma + Real(0.016)) < Real(1e-4),
          "grid circulation matches the vorticity of a linear shear");
}
void test_grid_fluid_solver() {
    const Real pi = Real(3.14159265358979323846);
    {
        sph::physics::GridFluid2D grid(24, 12, Real(0.05), Real(0.05),
                                       Real(0), Real(0));
        grid.set_boundary(sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::wall(),
                          sph::physics::GridFluid2D::wall());
        grid.set_uniform_velocity(Real(1), Real(0));
        grid.set_cubic_sampling(true);
        check(std::fabs(grid.sample_u(Real(0.25), Real(0.25)) - Real(1)) <
                  Real(1e-12),
              "cubic sampling preserves a uniform velocity");
        for (int step = 0; step < 5; ++step) {
            grid.step(Real(0.01), Real(0), Vec3());
        }
        check(grid.max_divergence() < Real(1e-8),
              "grid fluid keeps a uniform flow divergence-free");
        for (int j = 1; j < grid.ny() - 1; ++j) {
            for (int i = 1; i < grid.nx(); ++i) {
                check(std::fabs(grid.u(i, j) - Real(1)) < Real(1e-6),
                      "grid fluid preserves uniform streamwise velocity");
            }
        }
    }
    {
        sph::physics::GridFluid2D grid(24, 12, Real(0.05), Real(0.05),
                                       Real(0), Real(0));
        grid.set_boundary(sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::wall(),
                          sph::physics::GridFluid2D::wall());
        for (int j = 1; j < grid.ny() - 1; ++j) {
            for (int i = 1; i < grid.nx(); ++i) {
                grid.u(i, j) = std::sin(
                    Real(2) * pi * static_cast<Real>(i) /
                    static_cast<Real>(grid.nx()));
            }
        }
        Real before = Real(0);
        for (int j = 1; j < grid.ny() - 1; ++j) {
            for (int i = 1; i < grid.nx(); ++i) {
                before = std::max(before, std::fabs(grid.divergence(i, j)));
            }
        }
        grid.step(Real(0.01), Real(0), Vec3());
        check(before > Real(1e-6), "grid fluid test starts divergent");
        check(grid.max_divergence() < Real(0.2) * before,
              "grid fluid projection reduces divergence");
    }
    {
        sph::physics::GridFluid2D grid(40, 20, Real(0.025), Real(0.025),
                                       Real(0), Real(0));
        grid.set_boundary(sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::far_field(),
                          sph::physics::GridFluid2D::far_field());
        const Real cx = Real(0.5);
        const Real cy = Real(0.25);
        const Real radius = Real(0.1);
        for (int j = 0; j < grid.ny(); ++j) {
            for (int i = 0; i < grid.nx(); ++i) {
                const Real x = (static_cast<Real>(i) + Real(0.5)) * grid.dx();
                const Real y = (static_cast<Real>(j) + Real(0.5)) * grid.dy();
                const Real dx = x - cx;
                const Real dy = y - cy;
                grid.set_solid(i, j, dx * dx + dy * dy < radius * radius);
            }
        }
        grid.set_uniform_velocity(Real(1), Real(0));
        for (int step = 0; step < 20; ++step) {
            grid.step(Real(0.01), Real(0.001),
                      Vec3(Real(0.01), Real(0), Real(0)), Vec3(cx, cy, 0));
        }
        check(std::isfinite(grid.force().x) && std::isfinite(grid.force().y),
              "grid fluid surface force is finite");
        check(grid.force().x > Real(0),
              "grid fluid pressure force points downstream");
    }
}
void test_incompressible_solver_step() {
    const Real length = Real(0.8);
    const Real spacing = Real(0.1);
    const Real h = Real(0.16);
    const int side = 8;
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(length, length, 0),
                             sph::Vec3i(1, 1, 0));
    sph::ParticleSet<B> particles;
    particles.resize(static_cast<sph::Size>(side * side));
    const Real pi = Real(3.14159265358979323846);
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * side + i);
            const Real x = (static_cast<Real>(i) + Real(0.5)) * spacing;
            const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing;
            particles.position[index] = Vec3(x, y, 0);
            particles.velocity[index] =
                Vec3(std::sin(Real(2) * pi * x / length), Real(0), Real(0));
            particles.mass[index] = spacing * spacing;
            particles.density[index] = Real(1);
            particles.pressure[index] = Real(0);
            particles.material[index] = sph::material_fluid;
        }
    }

    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.h = h;
    params.rho0 = Real(1);
    params.c0 = Real(10);
    params.alpha = Real(0);
    params.gravity = Vec3();
    params.incompressible_projection = true;
    params.projection_relaxation = Real(1);
    params.xsph_strength = Real(0.1);
    params.particle_shifting = Real(0.01);
    params.implicit_pressure_preconditioner =
        sph::linalg::PreconditionerKind::Jacobi;
    params.implicit_pressure_options.relative_tolerance = Real(1e-8);
    sph::physics::SphSolver<B> solver(domain, params);
    solver.particles() = particles;

    Real initial_energy = Real(0);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        initial_energy += dot(particles.velocity[i], particles.velocity[i]);
    }
    for (int step = 0; step < 5; ++step) solver.step(Real(1e-3));

    Real final_energy = Real(0);
    Real max_speed = Real(0);
    for (sph::Size i = 0; i < particles.size(); ++i) {
        const Vec3 velocity = solver.particles().velocity[i];
        check(finite(velocity), "incompressible solver keeps velocity finite");
        const Real speed = norm(velocity);
        if (speed > max_speed) max_speed = speed;
        final_energy += dot(velocity, velocity);
    }
    check(max_speed < Real(5),
          "incompressible solver remains bounded over five steps");
    check(final_energy < initial_energy,
          "incompressible solver dissipates divergent kinetic energy");
}
void test_aerodynamic_metrics() {
    const Real pi = Real(3.14159265358979323846);
    const int samples = 360;
    std::vector<sph::validation::SurfaceSample> surface(
        static_cast<sph::Size>(samples));
    for (int i = 0; i < samples; ++i) {
        const Real theta = Real(2) * pi * static_cast<Real>(i) /
                           static_cast<Real>(samples);
        surface[static_cast<sph::Size>(i)] = sph::validation::SurfaceSample(
            Vec3(std::cos(theta), std::sin(theta), 0), Real(0));
    }
    for (int i = 0; i < samples; ++i) {
        const Real theta = Real(2) * pi * static_cast<Real>(i) /
                           static_cast<Real>(samples);
        surface[static_cast<sph::Size>(i)].pressure =
            Real(0.5) * (Real(1) - Real(4) * std::sin(theta) * std::sin(theta));
    }
    const sph::validation::ForceCoefficients potential =
        sph::validation::pressure_force_coefficients(
            surface, Real(1), Real(1), Real(0), Real(2));
    check(std::fabs(potential.drag) < Real(1e-12),
          "potential cylinder has zero pressure drag");
    check(std::fabs(potential.lift) < Real(1e-12),
          "non-rotating cylinder has zero lift");

    for (int i = 0; i < samples; ++i) {
        const Real theta = Real(2) * pi * static_cast<Real>(i) /
                           static_cast<Real>(samples);
        surface[static_cast<sph::Size>(i)].pressure +=
            Real(0.1) * std::sin(theta);
    }
    const sph::validation::ForceCoefficients lifting =
        sph::validation::pressure_force_coefficients(
            surface, Real(1), Real(1), Real(0), Real(2));
    check(lifting.lift < Real(0),
          "higher pressure on the upper surface produces downward lift");
    const Real circulation = Real(0.1);
    for (int i = 0; i < samples; ++i) {
        const Real theta = Real(2) * pi * static_cast<Real>(i) /
                           static_cast<Real>(samples);
        const Real tangential =
            Real(2) * std::sin(theta) + circulation;
        surface[static_cast<sph::Size>(i)].pressure =
            Real(0.5) * (Real(1) - tangential * tangential);
    }
    const sph::validation::ForceCoefficients rotating =
        sph::validation::pressure_force_coefficients(
            surface, Real(1), Real(1), Real(0), Real(2));
    check(std::fabs(rotating.drag) < Real(1e-4),
          "rotating cylinder still has zero pressure drag");
    check(std::fabs(std::fabs(rotating.lift) -
                    Real(2) * pi * circulation) < Real(1e-4),
          "rotating cylinder lift matches Kutta-Joukowski");

    check(std::fabs(sph::validation::pressure_coefficient(
                        Real(1.5), Real(1), Real(1), Real(1)) - Real(1)) <
              Real(1e-15),
          "pressure coefficient normalization");
}
void test_force_history() {
    const Real pi = Real(3.14159265358979323846);
    const Real frequency = Real(2);
    sph::validation::ForceHistory history;
    const Real dt = Real(0.001);
    for (int i = 0; i < 5000; ++i) {
        const Real time = static_cast<Real>(i) * dt;
        history.add(time, Real(1) + Real(0.2) * std::sin(Real(6) * pi * time),
                    std::sin(Real(2) * pi * frequency * time));
    }
    check(std::fabs(history.mean_drag() - Real(1)) < Real(0.02),
          "force history averages drag");
    check(std::fabs(history.rms_lift() - Real(1) / std::sqrt(Real(2))) <
              Real(0.01),
          "force history computes RMS lift");
    check(std::fabs(history.dominant_period() - Real(1) / frequency) <
              Real(0.01),
          "force history estimates the lift period");
    check(std::fabs(history.strouhal(Real(1), Real(1)) - frequency) < Real(0.05),
          "force history converts period to Strouhal number");
}
void test_dg_sph_coupling() {
    using namespace sph::math;
    const Real pi = Real(3.14159265358979323846);
    Dg2DAdvection dg(8, 8, Real(0.125), Real(0.125), sph::Vec3(0, 0, 0), 1);
    std::vector<Vec3> positions;
    std::vector<Real> values;
    for (int j = 0; j < dg.ny(); ++j) {
        for (int i = 0; i < dg.nx(); ++i) {
            const Real x = (static_cast<Real>(i) + Real(0.5)) * dg.dx();
            const Real y = (static_cast<Real>(j) + Real(0.5)) * dg.dy();
            positions.push_back(Vec3(x, y, 0));
            values.push_back(std::sin(Real(2) * pi * x) *
                             std::cos(Real(2) * pi * y));
        }
    }
    deposit_particles(dg, positions, values);
    const std::vector<Real> round_trip = interpolate_particles(dg, positions);
    Real max_error = Real(0);
    for (sph::Size i = 0; i < values.size(); ++i) {
        const Real error = std::fabs(values[i] - round_trip[i]);
        if (error > max_error) max_error = error;
    }
    check(max_error < Real(1e-12),
          "particle/DG transfer is exact at cell centers");

    bool threw = false;
    try {
        deposit_particles(dg, positions, std::vector<Real>(1, Real(0)));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "particle/DG transfer checks matching sizes");

    DgSphCoupler coupler(4, 4, Real(0.25), Real(0.25), sph::Vec3(1, 0, 0), 1);
    std::vector<Vec3> centers;
    std::vector<Real> constant;
    for (int j = 0; j < coupler.field().ny(); ++j) {
        for (int i = 0; i < coupler.field().nx(); ++i) {
            centers.push_back(Vec3((static_cast<Real>(i) + Real(0.5)) *
                                       coupler.field().dx(),
                                   (static_cast<Real>(j) + Real(0.5)) *
                                       coupler.field().dy(),
                                   0));
            constant.push_back(Real(2));
        }
    }
    coupler.deposit(centers, constant);
    coupler.advance(Real(0.01));
    const std::vector<Real> advanced = coupler.interpolate(centers);
    Real constant_error = Real(0);
    for (sph::Size i = 0; i < advanced.size(); ++i) {
        constant_error = std::max(constant_error,
                                  std::fabs(advanced[i] - Real(2)));
    }
    check(constant_error < Real(1e-12),
          "DG/SPH coupling preserves a constant advected field");

    DgSphCoupler periodic(32, 32, Real(1) / Real(32), Real(1) / Real(32),
                          sph::Vec3(1, 0, 0), 1);
    std::vector<Vec3> samples;
    std::vector<Real> gaussian;
    for (int j = 0; j < periodic.field().ny(); ++j) {
        for (int i = 0; i < periodic.field().nx(); ++i) {
            const Real x = (static_cast<Real>(i) + Real(0.5)) *
                           periodic.field().dx();
            const Real y = (static_cast<Real>(j) + Real(0.5)) *
                           periodic.field().dy();
            samples.push_back(Vec3(x, y, 0));
            gaussian.push_back(std::exp(-((x - Real(0.5)) * (x - Real(0.5)) +
                                          (y - Real(0.5)) * (y - Real(0.5))) /
                                        Real(0.02)));
        }
    }
    const std::vector<Real> advected =
        periodic.advect(samples, gaussian, Real(1), 200);
    Real l2 = Real(0);
    Real reference = Real(0);
    for (sph::Size i = 0; i < gaussian.size(); ++i) {
        const Real difference = advected[i] - gaussian[i];
        l2 += difference * difference;
        reference += gaussian[i] * gaussian[i];
    }
    check(std::sqrt(l2 / reference) < Real(0.1),
          "DG/SPH coupling advects a smooth field around one period");
}
void test_dg2d_limiter() {
    using namespace sph::math;
    Dg2DAdvection step(10, 10, Real(0.1), Real(0.1), sph::Vec3(1, 0, 0), 1);
    step.project([](Real x, Real) { return x < Real(0.5) ? Real(1) : Real(0); });
    step.limit(FluxLimiter::Minmod);
    const Real points[3] = {Real(-1), Real(0), Real(1)};
    for (int j = 0; j < step.ny(); ++j) {
        for (int i = 0; i < step.nx(); ++i) {
            for (int b = 0; b < 3; ++b) {
                for (int a = 0; a < 3; ++a) {
                    const Real value = step.evaluate(i, j, points[a], points[b]);
                    check(value >= Real(-1e-12) && value <= Real(1) + Real(1e-12),
                          "DG2D limiter prevents a step overshoot");
                }
            }
        }
    }

    Dg2DAdvection linear(10, 10, Real(0.1), Real(0.1), sph::Vec3(1, 0, 0), 1);
    linear.project([](Real x, Real) { return x; });
    const Real slope = linear.coefficient(5, 5, 1);
    linear.limit(FluxLimiter::Minmod);
    check(std::fabs(linear.coefficient(5, 5, 1) - slope) < Real(1e-12),
          "DG2D limiter preserves a linear field");
}
void test_boundary_force() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    sph::ParticleSet<B> particles;
    particles.resize(2);
    particles.position[0] = Vec3(Real(0.45), Real(0.5), 0);
    particles.velocity[0] = Vec3();
    particles.mass[0] = Real(1);
    particles.density[0] = Real(1);
    particles.pressure[0] = Real(1);
    particles.material[0] = sph::material_fluid;
    particles.position[1] = Vec3(Real(0.55), Real(0.5), 0);
    particles.velocity[1] = Vec3();
    particles.mass[1] = Real(1);
    particles.density[1] = Real(1);
    particles.pressure[1] = Real(2);
    particles.material[1] = sph::material_boundary;

    sph::neighbor::CellList<B> cells;
    cells.build(particles.position, particles.size(), domain, Real(0.2));
    const sph::physics::HydrodynamicForce force =
        sph::physics::boundary_hydrodynamic_force(
            particles, cells, domain, Real(0.2), 2, Real(0),
            sph::math::ViscosityScheme::Standard, Vec3(Real(0.55), Real(0.5), 0));
    check(force.force.x > Real(0),
          "pressure pushes the boundary away from the fluid");
    check(std::fabs(force.force.y) < Real(1e-12),
          "symmetric pair has no transverse force");
    check(std::fabs(force.moment.z) < Real(1e-12),
          "force through the center has zero moment");
    const sph::physics::HydrodynamicForce fluid_pressure_force =
        sph::physics::boundary_hydrodynamic_force(
            particles, cells, domain, Real(0.2), 2, Real(0),
            sph::math::ViscosityScheme::Standard,
            Vec3(Real(0.55), Real(0.5), 0), nullptr, nullptr, false);
    check(fluid_pressure_force.force.x > Real(0),
          "fluid-side pressure still pushes the boundary");
    check(fluid_pressure_force.force.x < force.force.x,
          "fluid-side pressure excludes the wall repulsion term");
    check(std::fabs(sph::physics::drag_coefficient(
                        Vec3(Real(10), 0, 0), Real(1), Real(2), Real(5)) -
                    Real(1)) < Real(1e-12),
          "drag coefficient uses the standard normalization");
}
void test_euler1d_weno_hllc() {
    using namespace sph::math;
    const int cells = 200;
    const Real length = Real(1);
    const Real gamma = Real(1.4);
    auto initialize = [&](Euler1dSolver& solver) {
        for (int i = 0; i < cells; ++i) {
            PrimitiveState state;
            const Real x = (static_cast<Real>(i) + Real(0.5)) * solver.dx();
            if (x < Real(0.5)) {
                state.density = Real(1);
                state.velocity = Real(0);
                state.pressure = Real(1);
            } else {
                state.density = Real(0.125);
                state.velocity = Real(0);
                state.pressure = Real(0.1);
            }
            solver.set_primitive(i, state);
        }
    };
    auto totals = [&](const Euler1dSolver& solver) {
        EulerState sum;
        sum.density = sum.momentum = sum.energy = Real(0);
        for (int i = 0; i < solver.size(); ++i) {
            sum.density += solver.state(i).density * solver.dx();
            sum.momentum += solver.state(i).momentum * solver.dx();
            sum.energy += solver.state(i).energy * solver.dx();
        }
        return sum;
    };
    auto maximum_jump = [&](const Euler1dSolver& solver) {
        Real jump = Real(0);
        for (int i = 1; i < solver.size(); ++i) {
            const Real difference =
                std::fabs(solver.primitive(i).density -
                          solver.primitive(i - 1).density);
            jump = std::max(jump, difference);
        }
        return jump;
    };

    Euler1dSolver high_order(cells, length, gamma);
    Euler1dSolver first_order(cells, length, gamma);
    initialize(high_order);
    initialize(first_order);

    const EulerState before = totals(high_order);
    const Real dt = Real(1e-3);
    for (int step = 0; step < 150; ++step) {
        high_order.step(dt, true);
        first_order.step(dt, false);
    }
    const EulerState after = totals(high_order);
    check(std::fabs(after.density - before.density) < Real(1e-10),
          "WENO/HLLC Euler solver conserves mass");
    check(std::fabs(after.momentum - before.momentum) < Real(1e-10),
          "WENO/HLLC Euler solver conserves momentum");
    check(std::fabs(after.energy - before.energy) < Real(1e-10),
          "WENO/HLLC Euler solver conserves energy");
    bool positive = true;
    Real maximum_density = Real(0);
    for (int i = 0; i < cells; ++i) {
        const PrimitiveState state = high_order.primitive(i);
        positive = positive && state.density > Real(0) && state.pressure > Real(0);
        if (i > cells / 2) maximum_density = std::max(maximum_density, state.density);
    }
    check(positive, "WENO/HLLC Euler states stay positive");
    check(maximum_density > Real(0.2),
          "Sod shock tube develops a compressed region");

    check(maximum_jump(high_order) > maximum_jump(first_order),
          "WENO5 sharpens Sod discontinuities versus first order");

    const EulerFlux flux_kinds[4] = {EulerFlux::Hllc, EulerFlux::Hll,
                                     EulerFlux::Rusanov, EulerFlux::Roe};
    bool flux_checks = true;
    for (int kind = 0; kind < 4; ++kind) {
        Euler1dSolver scheme(cells, length, gamma, flux_kinds[kind]);
        initialize(scheme);
        const EulerState initial = totals(scheme);
        for (int step = 0; step < 100; ++step) scheme.step(dt, true);
        const EulerState final = totals(scheme);
        flux_checks = flux_checks &&
                      std::fabs(final.density - initial.density) < Real(1e-10) &&
                      std::fabs(final.momentum - initial.momentum) < Real(1e-10) &&
                      std::fabs(final.energy - initial.energy) < Real(1e-10);
        for (int i = 0; i < cells; ++i) {
            const PrimitiveState state = scheme.primitive(i);
            flux_checks = flux_checks && state.density > Real(0) &&
                          state.pressure > Real(0);
        }
    }
    check(flux_checks,
          "HLLC/HLL/Rusanov/Roe Euler fluxes conserve and stay positive");

    const FluxLimiter limiters[7] = {
        FluxLimiter::Minmod, FluxLimiter::Superbee, FluxLimiter::VanLeer,
        FluxLimiter::Mc, FluxLimiter::Osher, FluxLimiter::Koren,
        FluxLimiter::VanAlbada};
    bool muscl_positive = true;
    Real minmod_jump = Real(0);
    for (int kind = 0; kind < 7; ++kind) {
        Euler1dSolver muscl(cells, length, gamma, EulerFlux::Hllc,
                            EulerBoundary::Transmissive,
                            EulerReconstruction::Muscl, limiters[kind]);
        initialize(muscl);
        for (int step = 0; step < 100; ++step) muscl.step(dt, true);
        for (int i = 0; i < cells; ++i) {
            const PrimitiveState state = muscl.primitive(i);
            muscl_positive = muscl_positive && std::isfinite(state.density) &&
                             std::isfinite(state.pressure) &&
                             state.density > Real(0) && state.pressure > Real(0);
        }
        if (limiters[kind] == FluxLimiter::Minmod) {
            minmod_jump = maximum_jump(muscl);
        }
    }
    Euler1dSolver first_100(cells, length, gamma, EulerFlux::Hllc,
                            EulerBoundary::Transmissive,
                            EulerReconstruction::FirstOrder);
    initialize(first_100);
    for (int step = 0; step < 100; ++step) first_100.step(dt, false);
    check(muscl_positive, "all MUSCL limiters keep Euler states positive");
    check(minmod_jump > maximum_jump(first_100),
          "MUSCL sharpens Sod discontinuities versus first order");

    Euler1dSolver weno_z(cells, length, gamma, EulerFlux::Hllc,
                         EulerBoundary::Transmissive,
                         EulerReconstruction::WenoZ);
    initialize(weno_z);
    for (int step = 0; step < 100; ++step) weno_z.step(dt, true);
    bool weno_z_positive = true;
    for (int i = 0; i < cells; ++i) {
        const PrimitiveState state = weno_z.primitive(i);
        weno_z_positive = weno_z_positive && std::isfinite(state.density) &&
                          std::isfinite(state.pressure) &&
                          state.density > Real(0) && state.pressure > Real(0);
    }
    check(weno_z_positive, "WENO-Z keeps Euler states positive");
    check(maximum_jump(weno_z) > maximum_jump(first_100),
          "WENO-Z sharpens Sod discontinuities versus first order");
    Euler1dSolver open_tube(cells, length, gamma, EulerFlux::Hllc,
                            EulerBoundary::Transmissive);
    initialize(open_tube);
    for (int step = 0; step < 200; ++step) open_tube.step(dt, true);
    check(open_tube.primitive(60).density < Real(0.9),
          "transmissive Sod rarefaction lowers upstream density");
    check(open_tube.primitive(170).density > Real(0.15),
          "transmissive Sod shock compresses the downstream state");
    check(open_tube.primitive(190).density < Real(0.2),
          "transmissive boundary leaves the far downstream state undisturbed");
}
void test_euler2d_directional_split() {
    using namespace sph::math;
    const int nx = 100;
    const int ny = 16;
    const Real gamma = Real(1.4);
    const Real dt = Real(1e-3);
    Euler2dSolver grid(nx, ny, Real(1), Real(0.16), gamma, EulerFlux::Hllc,
                       EulerBoundary::Transmissive);
    Euler1dSolver reference(nx, Real(1), gamma, EulerFlux::Hllc,
                            EulerBoundary::Transmissive);
    for (int i = 0; i < nx; ++i) {
        const Real x = (static_cast<Real>(i) + Real(0.5)) * grid.dx();
        PrimitiveState2D state2d;
        PrimitiveState state1d;
        if (x < Real(0.5)) {
            state2d.density = state1d.density = Real(1);
            state2d.velocity_x = state1d.velocity = Real(0);
            state2d.velocity_y = Real(0);
            state2d.pressure = state1d.pressure = Real(1);
        } else {
            state2d.density = state1d.density = Real(0.125);
            state2d.velocity_x = state1d.velocity = Real(0);
            state2d.velocity_y = Real(0);
            state2d.pressure = state1d.pressure = Real(0.1);
        }
        for (int j = 0; j < ny; ++j) grid.set_primitive(i, j, state2d);
        reference.set_primitive(i, state1d);
    }
    for (int step = 0; step < 100; ++step) {
        grid.step(dt, true);
        reference.step(dt, true);
    }
    bool matches = true;
    bool transverse_stays_zero = true;
    for (int i = 0; i < nx; ++i) {
        const PrimitiveState2D two = grid.primitive(i, ny / 2);
        const PrimitiveState one = reference.primitive(i);
        matches = matches &&
                  std::fabs(two.density - one.density) < Real(1e-12) &&
                  std::fabs(two.velocity_x - one.velocity) < Real(1e-12) &&
                  std::fabs(two.pressure - one.pressure) < Real(1e-12);
        for (int j = 0; j < ny; ++j) {
            transverse_stays_zero =
                transverse_stays_zero &&
                std::fabs(grid.primitive(i, j).velocity_y) < Real(1e-12);
        }
    }
    check(matches,
          "2D directional splitting matches the 1D solver on y-uniform data");
    check(transverse_stays_zero,
          "2D directional splitting keeps transverse velocity zero");

    Euler2dSolver strang(nx, ny, Real(1), Real(0.16), gamma, EulerFlux::Hllc,
                         EulerBoundary::Transmissive, Splitting::Strang);
    Euler1dSolver reference_strang(nx, Real(1), gamma, EulerFlux::Hllc,
                                   EulerBoundary::Transmissive);
    for (int i = 0; i < nx; ++i) {
        const Real x = (static_cast<Real>(i) + Real(0.5)) * strang.dx();
        PrimitiveState2D state2d;
        PrimitiveState state1d;
        if (x < Real(0.5)) {
            state2d.density = state1d.density = Real(1);
            state2d.velocity_x = state1d.velocity = Real(0);
            state2d.velocity_y = Real(0);
            state2d.pressure = state1d.pressure = Real(1);
        } else {
            state2d.density = state1d.density = Real(0.125);
            state2d.velocity_x = state1d.velocity = Real(0);
            state2d.velocity_y = Real(0);
            state2d.pressure = state1d.pressure = Real(0.1);
        }
        for (int j = 0; j < ny; ++j) strang.set_primitive(i, j, state2d);
        reference_strang.set_primitive(i, state1d);
    }
    for (int step = 0; step < 100; ++step) {
        strang.step(dt, true);
        reference_strang.step(Real(0.5) * dt, true);
        reference_strang.step(Real(0.5) * dt, true);
    }
    bool strang_matches = true;
    for (int i = 0; i < nx; ++i) {
        const PrimitiveState2D two = strang.primitive(i, ny / 2);
        const PrimitiveState one = reference_strang.primitive(i);
        strang_matches =
            strang_matches &&
            std::fabs(two.density - one.density) < Real(1e-12) &&
            std::fabs(two.velocity_x - one.velocity) < Real(1e-12) &&
            std::fabs(two.pressure - one.pressure) < Real(1e-12);
    }
    check(strang_matches,
          "Strang splitting reduces to two half steps on y-uniform data");

    Euler2dSolver muscl_grid(nx, ny, Real(1), Real(0.16), gamma, EulerFlux::Hllc,
                             EulerBoundary::Transmissive, Splitting::Lie,
                             EulerReconstruction::Muscl, FluxLimiter::Minmod);
    Euler1dSolver muscl_reference(nx, Real(1), gamma, EulerFlux::Hllc,
                                  EulerBoundary::Transmissive,
                                  EulerReconstruction::Muscl,
                                  FluxLimiter::Minmod);
    for (int i = 0; i < nx; ++i) {
        const Real x = (static_cast<Real>(i) + Real(0.5)) * muscl_grid.dx();
        PrimitiveState2D state2d;
        PrimitiveState state1d;
        if (x < Real(0.5)) {
            state2d.density = state1d.density = Real(1);
            state2d.velocity_x = state1d.velocity = Real(0);
            state2d.velocity_y = Real(0);
            state2d.pressure = state1d.pressure = Real(1);
        } else {
            state2d.density = state1d.density = Real(0.125);
            state2d.velocity_x = state1d.velocity = Real(0);
            state2d.velocity_y = Real(0);
            state2d.pressure = state1d.pressure = Real(0.1);
        }
        for (int j = 0; j < ny; ++j) muscl_grid.set_primitive(i, j, state2d);
        muscl_reference.set_primitive(i, state1d);
    }
    for (int step = 0; step < 100; ++step) {
        muscl_grid.step(dt, true);
        muscl_reference.step(dt, true);
    }
    bool muscl_matches = true;
    for (int i = 0; i < nx; ++i) {
        const PrimitiveState2D two = muscl_grid.primitive(i, ny / 2);
        const PrimitiveState one = muscl_reference.primitive(i);
        muscl_matches =
            muscl_matches &&
            std::fabs(two.density - one.density) < Real(1e-12) &&
            std::fabs(two.velocity_x - one.velocity) < Real(1e-12) &&
            std::fabs(two.pressure - one.pressure) < Real(1e-12);
    }
    check(muscl_matches,
          "2D MUSCL matches the 1D MUSCL solver on y-uniform data");

    Euler2dSolver vertical(ny, nx, Real(0.16), Real(1), gamma, EulerFlux::Hllc,
                           EulerBoundary::Transmissive, Splitting::Lie);
    Euler1dSolver vertical_reference(nx, Real(1), gamma, EulerFlux::Hllc,
                                    EulerBoundary::Transmissive);
    for (int j = 0; j < nx; ++j) {
        const Real y = (static_cast<Real>(j) + Real(0.5)) * vertical.dy();
        PrimitiveState2D state2d;
        PrimitiveState state1d;
        if (y < Real(0.5)) {
            state2d.density = state1d.density = Real(1);
            state2d.velocity_y = state1d.velocity = Real(0);
            state2d.velocity_x = Real(0);
            state2d.pressure = state1d.pressure = Real(1);
        } else {
            state2d.density = state1d.density = Real(0.125);
            state2d.velocity_y = state1d.velocity = Real(0);
            state2d.velocity_x = Real(0);
            state2d.pressure = state1d.pressure = Real(0.1);
        }
        for (int i = 0; i < ny; ++i) vertical.set_primitive(i, j, state2d);
        vertical_reference.set_primitive(j, state1d);
    }
    for (int step = 0; step < 100; ++step) {
        vertical.step(dt, true);
        vertical_reference.step(dt, true);
    }
    bool vertical_matches = true;
    for (int j = 0; j < nx; ++j) {
        const PrimitiveState2D two = vertical.primitive(ny / 2, j);
        const PrimitiveState one = vertical_reference.primitive(j);
        vertical_matches =
            vertical_matches &&
            std::fabs(two.density - one.density) < Real(1e-12) &&
            std::fabs(two.velocity_y - one.velocity) < Real(1e-12) &&
            std::fabs(two.pressure - one.pressure) < Real(1e-12);
    }
    check(vertical_matches,
          "2D y-sweep matches the 1D solver on x-uniform data");
}
void test_euler2d_two_dimensional_blast() {
    using namespace sph::math;
    const int n = 48;
    const Real gamma = Real(1.4);
    Euler2dSolver grid(n, n, Real(1), Real(1), gamma, EulerFlux::Hllc,
                       EulerBoundary::Periodic, Splitting::Strang);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const Real x = (static_cast<Real>(i) + Real(0.5)) * grid.dx();
            const Real y = (static_cast<Real>(j) + Real(0.5)) * grid.dy();
            const Real radius = std::sqrt((x - Real(0.5)) * (x - Real(0.5)) +
                                          (y - Real(0.5)) * (y - Real(0.5)));
            PrimitiveState2D state;
            state.density = radius < Real(0.15) ? Real(1) : Real(0.125);
            state.velocity_x = Real(0);
            state.velocity_y = Real(0);
            state.pressure = radius < Real(0.15) ? Real(10) : Real(0.1);
            grid.set_primitive(i, j, state);
        }
    }
    for (int step = 0; step < 50; ++step) grid.step(Real(2e-4), true);

    bool positive = true;
    bool mirror_symmetric = true;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const PrimitiveState2D state = grid.primitive(i, j);
            const PrimitiveState2D mirror = grid.primitive(n - 1 - i, j);
            positive = positive && std::isfinite(state.density) &&
                       std::isfinite(state.velocity_x) &&
                       std::isfinite(state.velocity_y) &&
                       std::isfinite(state.pressure) &&
                       state.density > Real(0) && state.pressure > Real(0);
            mirror_symmetric =
                mirror_symmetric &&
                std::fabs(state.density - mirror.density) < Real(1e-10) &&
                std::fabs(state.pressure - mirror.pressure) < Real(1e-10) &&
                std::fabs(state.velocity_x + mirror.velocity_x) < Real(1e-10) &&
                std::fabs(state.velocity_y - mirror.velocity_y) < Real(1e-10);
        }
    }
    check(positive, "2D blast keeps finite positive states");
    check(mirror_symmetric, "2D blast preserves x-mirror symmetry");
}
void test_euler1d_positivity_fallback() {
    using namespace sph::math;
    const int cells = 100;
    Euler1dSolver solver(cells, Real(1), Real(1.4), EulerFlux::Hllc,
                         EulerBoundary::Transmissive,
                         EulerReconstruction::Weno5);
    for (int i = 0; i < cells; ++i) {
        PrimitiveState state;
        const Real x = (static_cast<Real>(i) + Real(0.5)) * solver.dx();
        state.density = Real(1);
        state.velocity = Real(0);
        state.pressure = x < Real(0.5) ? Real(1000) : Real(0.01);
        solver.set_primitive(i, state);
    }
    for (int step = 0; step < 200; ++step) solver.step(Real(1e-4), true);
    bool positive = true;
    for (int i = 0; i < cells; ++i) {
        const PrimitiveState state = solver.primitive(i);
        positive = positive && solver.admissible(solver.state(i)) &&
                   state.density > Real(0) && state.pressure > Real(0);
    }
    check(positive, "strong Euler blast keeps positive states");
    check(solver.fallback_count() > 0,
          "strong Euler blast exercises the first-order fallback");
    EulerState vacuum;
    vacuum.density = Real(1);
    vacuum.momentum = Real(0);
    vacuum.energy = Real(0);
    check(!solver.admissible(vacuum),
          "admissibility rejects a negative-pressure state");
}
void test_density_diffusion() {
    const Real h = Real(0.1);
    const sph::math::CubicSpline kernel(h, 1);
    const Vec3 r(Real(-0.05), 0, 0);
    const Vec3 grad = kernel.gradient(r);
    const Real gain = sph::math::density_diffusion_pair(
        Real(1), Real(2), Real(1), r, grad, h, Real(1), Real(0.1));
    const Real loss = sph::math::density_diffusion_pair(
        Real(2), Real(1), Real(1), r, grad, h, Real(1), Real(0.1));
    check(gain > Real(0),
          "density diffusion raises a light particle beside a dense one");
    check(loss < Real(0),
          "density diffusion lowers a dense particle beside a light one");
    check(sph::math::density_diffusion_pair(
              Real(1), Real(2), Real(1), r, grad, h, Real(1), Real(0)) ==
              Real(0),
          "zero delta disables density diffusion");
}
void test_implicit_viscosity() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 0, 0),
                             sph::Vec3i(1, 0, 0));
    sph::ParticleSet<B> particles;
    const int n = 12;
    const Real spacing = Real(0.05);
    const Real density = Real(1000);
    const Real h = Real(0.1);
    particles.resize(static_cast<sph::Size>(n));
    for (int i = 0; i < n; ++i) {
        particles.position[static_cast<sph::Size>(i)] =
            Vec3(static_cast<Real>(i) * spacing, 0, 0);
        particles.velocity[static_cast<sph::Size>(i)] =
            Vec3(i < n / 2 ? Real(1) : Real(-1), 0, 0);
        particles.mass[static_cast<sph::Size>(i)] = density * spacing;
        particles.density[static_cast<sph::Size>(i)] = density;
        particles.pressure[static_cast<sph::Size>(i)] = Real(0);
        particles.material[static_cast<sph::Size>(i)] = sph::material_fluid;
    }
    sph::neighbor::CellList<B> cells;
    cells.build(particles.position, particles.size(), domain, h);

    auto variance = [&]() {
        Real mean = 0;
        for (int i = 0; i < n; ++i) {
            mean += particles.velocity[static_cast<sph::Size>(i)].x;
        }
        mean /= static_cast<Real>(n);
        Real value = 0;
        for (int i = 0; i < n; ++i) {
            const Real difference =
                particles.velocity[static_cast<sph::Size>(i)].x - mean;
            value += difference * difference;
        }
        return value / static_cast<Real>(n);
    };

    const Real before = variance();
    const sph::physics::ImplicitViscousResult result =
        sph::physics::implicit_viscous_step(
            particles, cells, domain, Real(1e-2), h, 1, Real(1e-4),
            sph::math::ViscosityScheme::Standard,
            sph::linalg::SolverKind::BiCGSTAB,
            sph::linalg::PreconditionerKind::IluZero);
    check(result.converged(), "implicit viscous solve converged");
    check(variance() < before, "implicit viscosity reduces velocity variance");
    check(finite(particles.velocity[0]),
          "implicit viscosity keeps velocities finite");
}
void test_wall_function_coupling() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0),
                             sph::Vec3i(1, 0, 0));
    auto run = [&](bool wall_function) {
        sph::physics::SphSolver<B>::Params params;
        params.dimension = 2;
        params.h = Real(0.1);
        params.rho0 = Real(1000);
        params.c0 = Real(20);
        params.gravity = Vec3();
        params.alpha = Real(0);
        params.kinematic_viscosity = Real(1e-5);
        params.wall_function_enabled = wall_function;
        sph::physics::SphSolver<B> solver(domain, params);
        sph::ParticleSet<B>& particles = solver.particles();
        particles.resize(2);
        particles.position[0] = Vec3(Real(0.5), Real(0.55), 0);
        particles.velocity[0] = Vec3(1, 0, 0);
        particles.mass[0] = Real(2.5);
        particles.density[0] = Real(1000);
        particles.pressure[0] = Real(0);
        particles.material[0] = sph::material_fluid;
        particles.position[1] = Vec3(Real(0.5), Real(0.45), 0);
        particles.velocity[1] = Vec3();
        particles.mass[1] = Real(2.5);
        particles.density[1] = Real(1000);
        particles.pressure[1] = Real(0);
        particles.material[1] = sph::material_boundary;
        solver.reset_density();
        for (int step = 0; step < 5; ++step) solver.step(Real(1e-5));
        return particles.velocity[0].x;
    };
    const Real without_wall_function = run(false);
    const Real with_wall_function = run(true);
    check(with_wall_function < without_wall_function,
          "wall function adds near-wall tangential damping");
}
void test_dynamic_boundary_density() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    auto run = [&](bool dynamic_boundary) {
        sph::physics::SphSolver<B>::Params params;
        params.dimension = 2;
        params.h = Real(0.1);
        params.rho0 = Real(1000);
        params.c0 = Real(20);
        params.gravity = Vec3();
        params.alpha = Real(0);
        params.kinematic_viscosity = Real(0);
        params.density_scheme = sph::math::DensityScheme::Continuity;
        params.clamp_negative_pressure = true;
        params.dynamic_boundary_density = dynamic_boundary;
        sph::physics::SphSolver<B> solver(domain, params);
        sph::ParticleSet<B>& particles = solver.particles();
        particles.resize(2);
        const Vec3 fluid_position(Real(0.55), Real(0.5), 0);
        const Vec3 boundary_position(Real(0.45), Real(0.5), 0);
        particles.position[0] = fluid_position;
        particles.velocity[0] = Vec3(Real(1), 0, 0);
        particles.mass[0] = Real(2.5);
        particles.density[0] = Real(1000);
        particles.pressure[0] = Real(0);
        particles.material[0] = sph::material_fluid;
        particles.position[1] = boundary_position;
        particles.velocity[1] = Vec3();
        particles.mass[1] = Real(2.5);
        particles.density[1] = Real(1000);
        particles.pressure[1] = Real(0);
        particles.material[1] = sph::material_boundary;
        solver.reset_density();
        solver.step(Real(1e-6));
        particles.position[0] = fluid_position;
        particles.position[1] = boundary_position;
        particles.velocity[0] = Vec3(Real(1), 0, 0);
        particles.velocity[1] = Vec3();
        particles.density[0] = Real(1000);
        particles.density[1] = Real(1000);
        for (int step = 0; step < 3; ++step) solver.step(Real(1e-5));
        return particles.density[1];
    };
    const Real static_density = run(false);
    const Real dynamic_density = run(true);
    check(std::fabs(static_density - Real(1000)) < Real(1e-6),
          "static boundary density stays fixed");
    check(std::fabs(dynamic_density - static_density) > Real(1e-6),
          "dynamic boundary density responds to neighboring fluid motion");
}void test_turbulence_transport() {
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0), sph::Vec3i(1, 1, 0));
    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.h = Real(0.2);
    params.rho0 = Real(1000);
    params.c0 = Real(20);
    params.gravity = Vec3();
    params.turbulence_model = sph::turbulence::TurbulenceModel::KEpsilon;
    params.turbulence_transport = true;
    sph::physics::SphSolver<B> solver(domain, params);
    sph::ParticleSet<B>& particles = solver.particles();

    const int nx = 10;
    const int ny = 10;
    const Real spacing = Real(0.1);
    particles.resize(static_cast<sph::Size>(nx * ny));
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * nx + i);
            const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing;
            particles.position[index] =
                Vec3((static_cast<Real>(i) + Real(0.5)) * spacing, y, 0);
            particles.velocity[index] = Vec3(Real(0.1) * y, 0, 0);
            particles.mass[index] = params.rho0 * spacing * spacing;
            particles.density[index] = params.rho0;
            particles.pressure[index] = Real(0);
            particles.material[index] = sph::material_fluid;
            particles.turbulence_k[index] = Real(1e-3);
            particles.turbulence_epsilon[index] = Real(1e-3);
            particles.turbulence_omega[index] = Real(1);
        }
    }
    solver.reset_density();
    for (int step = 0; step < 5; ++step) solver.step(Real(1e-5));
    for (sph::Size i = 0; i < particles.local_count; ++i) {
        check(std::isfinite(particles.turbulence_k[i]) &&
                  particles.turbulence_k[i] > Real(0),
              "k-epsilon transport keeps k positive and finite");
        check(std::isfinite(particles.turbulence_epsilon[i]) &&
                  particles.turbulence_epsilon[i] > Real(0),
              "k-epsilon transport keeps epsilon positive and finite");
        check(std::isfinite(particles.turbulence_omega[i]) &&
                  particles.turbulence_omega[i] > Real(0),
              "k-epsilon transport keeps omega positive and finite");
    }
}
void test_hydrostatic_balance() {
    using namespace sph::math;
    const Real h = Real(0.04);
    const Real spacing = Real(0.02);
    const Real rho0 = Real(1000);
    const Real c0 = Real(20);
    const Real gamma = Real(7);
    const Real gravity = Real(9.81);
    const Real volume = spacing * spacing * spacing;
    const Real mass = rho0 * volume;
    const Real bulk = rho0 * c0 * c0 / gamma;
    const Real pressure0 = rho0 * gravity * Real(0.1);
    const CubicSpline kernel(h, 3);
    const Real rho_center = rho0 * SPH_POW(pressure0 / bulk + Real(1), Real(1) / gamma);

    sph::Vec3 acceleration;
    for (int k = -5; k <= 5; ++k) {
        for (int j = -5; j <= 5; ++j) {
            for (int i = -5; i <= 5; ++i) {
                const sph::Vec3 p(static_cast<Real>(i) * spacing,
                                  static_cast<Real>(j) * spacing,
                                  static_cast<Real>(k) * spacing);
                const sph::Vec3 r = -p;
                const Real rn = norm(r);
                if (rn <= Real(1e-15) || rn >= kernel.support_radius()) continue;
                Real pressure_j = pressure0 - rho0 * gravity * p.y;
                if (pressure_j < Real(0)) pressure_j = Real(0);
                const Real rho_j =
                    rho0 * SPH_POW(pressure_j / bulk + Real(1), Real(1) / gamma);
                acceleration -= pressure_gradient(
                    pressure0, pressure_j, rho_center, rho_j, mass,
                    kernel.gradient(r));
            }
        }
    }
    check(std::fabs(acceleration.y - gravity) < Real(1.0),
          "SPH pressure gradient balances gravity in a hydrostatic column");
    check(std::fabs(acceleration.x) < Real(0.1),
          "hydrostatic pressure has no x acceleration");
}
void test_spatial_operators() {
    using namespace sph::math;
    check(norm(gradient_difference(Real(2), Real(2), Real(1),
                                    sph::Vec3(1, 0, 0))) < Real(1e-15),
          "difference gradient vanishes for a constant field");
    check(norm(curl_difference(sph::Vec3(1, 2, 3), sph::Vec3(1, 2, 3),
                                Real(1), sph::Vec3(1, 0, 0))) < Real(1e-15),
          "difference curl vanishes for a constant vector field");
    check(density_rate(Real(1), sph::Vec3(1, 0, 0), sph::Vec3(1, 0, 0),
                       Real(1), sph::Vec3(1, 0, 0)) == Real(0),
          "continuity rate vanishes for uniform velocity");
    const sph::Mat3 identity = sph::Mat3::identity();
    const sph::Mat3 correction = cspm_correction(identity);
    check(correction(0, 0) == Real(1) && correction(1, 1) == Real(1),
          "CSPM correction is the identity for a unit moment");

    sph::Mat3 diagonal;
    diagonal(0, 0) = Real(2);
    diagonal(1, 1) = Real(4);
    diagonal(2, 2) = Real(8);
    const OperatorCorrection unified =
        make_operator_correction(Real(0.5), diagonal);
    check(unified.zeroth == Real(2),
          "zeroth-order correction inverts the kernel sum");
    check(apply_zeroth_correction(Real(3), unified) == Real(6),
          "zeroth-order correction scales a scalar field");
    const sph::Vec3 corrected_gradient =
        apply_first_correction(sph::Vec3(1, 2, 4), unified);
    check(std::fabs(corrected_gradient.x - Real(0.5)) < Real(1e-15) &&
              std::fabs(corrected_gradient.y - Real(0.5)) < Real(1e-15) &&
              std::fabs(corrected_gradient.z - Real(0.5)) < Real(1e-15),
          "first-order correction applies the inverse kernel moment");

    const Real h = Real(0.2);
    const Real spacing = Real(0.05);
    const Real volume = spacing * spacing * spacing;
    const CubicSpline kernel(h, 3);
    const sph::Vec3 slope(1, 2, 3);
    sph::Vec3 gradient;
    Real divergence = Real(0);
    sph::Mat3 moment;
    for (int k = -8; k <= 8; ++k) {
        for (int j = -8; j <= 8; ++j) {
            for (int i = -8; i <= 8; ++i) {
                const sph::Vec3 p(static_cast<Real>(i) * spacing,
                                  static_cast<Real>(j) * spacing,
                                  static_cast<Real>(k) * spacing);
                const sph::Vec3 r = -p;
                const Real rn = norm(r);
                if (rn <= Real(1e-15) || rn >= kernel.support_radius()) continue;
                const sph::Vec3 grad = kernel.gradient(r);
                gradient += gradient_difference(
                    Real(0), dot(slope, p), volume, grad);
                const sph::Vec3 velocity_i(
                    slope.x * p.x, slope.y * p.y, slope.z * p.z);
                divergence += divergence_difference(
                    velocity_i, sph::Vec3(), volume, grad);
                moment += sph::Mat3::outer(p, grad) * volume;
            }
        }
    }
    check(std::fabs(gradient.x - slope.x) < Real(0.05),
          "SPH gradient reproduces a linear field in x");
    check(std::fabs(gradient.y - slope.y) < Real(0.05),
          "SPH gradient reproduces a linear field in y");
    check(std::fabs(gradient.z - slope.z) < Real(0.05),
          "SPH gradient reproduces a linear field in z");
    check(std::fabs(divergence + (slope.x + slope.y + slope.z)) <
              Real(0.05),
          "SPH divergence reproduces a linear vector field");
    const sph::Vec3 corrected = cspm_correction(moment) * gradient;
    check(norm(corrected - slope) < Real(1e-10),
          "CSPM correction recovers the linear gradient");

    const sph::Vec3 r(Real(0.1), Real(0), Real(0));
    const sph::Vec3 grad = kernel.gradient(r);
    const Real l1 = laplacian(Real(2), Real(1), r, grad, volume, h);
    const Real l2 = laplacian(Real(1), Real(2), -r, -grad, volume, h);
    check(std::fabs(l1 + l2) < Real(1e-12),
          "SPH Laplacian pair contribution flips under particle exchange");
}
void test_naca0012() {
    using namespace sph::preprocess;
    check(naca4_thickness(Real(0), Real(0.12)) == Real(0),
          "NACA thickness vanishes at the leading edge");
    check(naca4_thickness(Real(1), Real(0.12)) < Real(1e-12),
          "NACA thickness closes at the trailing edge");
    Real max_thickness = Real(0);
    for (int i = 1; i < 100; ++i) {
        const Real x = static_cast<Real>(i) / Real(100);
        const Real total = Real(2) * naca4_thickness(x, Real(0.12));
        if (total > max_thickness) max_thickness = total;
    }
    check(max_thickness > Real(0.119) && max_thickness < Real(0.121),
          "NACA0012 maximum thickness is 12 percent chord");
    const std::vector<sph::Vec3> surface = naca0012_surface(50, Real(1));
    check(surface.size() == 98, "NACA0012 surface omits duplicated edge points");
    for (sph::Size i = 0; i < surface.size(); ++i) {
        check(std::isfinite(surface[i].x) && std::isfinite(surface[i].y),
              "NACA0012 surface coordinates are finite");
    }
}
void test_wall_function() {
    using namespace sph::boundary;
    WallFunction wall;
    const Real nu = Real(1e-5);
    const Real u_tau = Real(0.1);
    const Real viscous_distance = Real(1e-5);
    const Real log_distance = Real(1e-2);
    const Real yp_viscous = wall.y_plus(viscous_distance, u_tau, nu);
    check(yp_viscous < wall.y_plus_laminar,
          "wall function viscous sample is below y+ 11.6");
    check(std::fabs(wall.velocity(viscous_distance, u_tau, nu) -
                    u_tau * yp_viscous) < Real(1e-12),
          "wall function uses the viscous sublayer below y+ 11.6");
    check(wall.eddy_viscosity(viscous_distance, u_tau, nu) == Real(0),
          "wall function has no eddy viscosity in the viscous sublayer");
    check(wall.velocity(log_distance, u_tau, nu) > Real(0),
          "wall function log-layer velocity is positive");
    check(wall.eddy_viscosity(log_distance, u_tau, nu) > Real(0),
          "wall function has eddy viscosity in the log layer");
}
void test_more_limiters() {
    using namespace sph::math;
    check(limiter_value(FluxLimiter::Osher, Real(0.5)) == Real(0.5),
          "Osher keeps a small ratio");
    check(limiter_value(FluxLimiter::Osher, Real(3)) == Real(2),
          "Osher clips at two");
    check(std::fabs(limiter_value(FluxLimiter::Koren, Real(0.5)) -
                    Real(2.0 / 3.0)) < Real(1e-12),
          "Koren matches its formula");
    check(std::fabs(limiter_value(FluxLimiter::VanAlbada, Real(0.5)) -
                    Real(0.6)) < Real(1e-12),
          "van Albada matches its formula");
    check(parse_flux_limiter("koren") == FluxLimiter::Koren,
          "Koren limiter parses");
}

void test_more_fluxes() {
    using namespace sph::math;
    const Real gamma = Real(1.4);
    PrimitiveState uniform;
    uniform.density = Real(1);
    uniform.velocity = Real(0.5);
    uniform.pressure = Real(1);
    const EulerState u0 = euler_conserved(uniform, gamma);
    const EulerState physical = euler_physical_flux(u0, gamma);
    const EulerState rusanov = rusanov_flux(u0, u0, gamma);
    const EulerState hll = hll_flux(u0, u0, gamma);
    check(std::fabs(rusanov.density - physical.density) < Real(1e-12),
          "Rusanov reduces to the physical flux for equal states");
    check(std::fabs(hll.density - physical.density) < Real(1e-12),
          "HLL reduces to the physical flux for equal states");
    const EulerState roe = roe_flux(u0, u0, gamma);
    check(std::fabs(roe.density - physical.density) < Real(1e-12),
          "Roe reduces to the physical flux for equal states");

    PrimitiveState left;
    left.density = Real(1);
    left.velocity = Real(0);
    left.pressure = Real(1);
    PrimitiveState right;
    right.density = Real(0.125);
    right.velocity = Real(0);
    right.pressure = Real(0.1);
    const EulerState fl = hll_flux(euler_conserved(left, gamma),
                                  euler_conserved(right, gamma), gamma);
    const EulerState fr = rusanov_flux(euler_conserved(left, gamma),
                                      euler_conserved(right, gamma), gamma);
    const EulerState froe = roe_flux(euler_conserved(left, gamma),
                                    euler_conserved(right, gamma), gamma);
    check(std::isfinite(fl.density) && std::isfinite(fl.energy),
          "HLL Sod interface flux is finite");
    check(std::isfinite(fr.density) && std::isfinite(fr.energy),
          "Rusanov Sod interface flux is finite");
    check(std::isfinite(froe.density) && std::isfinite(froe.energy),
          "Roe Sod interface flux is finite");

    check(entropy_fixed_abs(Real(0), Real(-1), Real(1)) > Real(0),
          "entropy fix regularizes a sonic eigenvalue");
    check(entropy_fixed_abs(Real(10), Real(0), Real(0)) == Real(10),
          "entropy fix leaves eigenvalues outside the sonic range");

    Euler1dSolver rarefaction(100, Real(1), gamma, EulerFlux::Roe,
                              EulerBoundary::Transmissive);
    for (int i = 0; i < 100; ++i) {
        PrimitiveState state;
        state.density = Real(1);
        state.velocity = i < 50 ? Real(-2) : Real(2);
        state.pressure = Real(0.4);
        rarefaction.set_primitive(i, state);
    }
    for (int step = 0; step < 100; ++step) rarefaction.step(Real(1e-4), true);
    bool rarefaction_positive = true;
    for (int i = 0; i < 100; ++i) {
        const PrimitiveState state = rarefaction.primitive(i);
        rarefaction_positive =
            rarefaction_positive && std::isfinite(state.density) &&
            std::isfinite(state.velocity) && std::isfinite(state.pressure) &&
            state.density > Real(0) && state.pressure > Real(0);
    }
    check(rarefaction_positive,
          "Roe transonic rarefaction stays finite and positive");
}

void test_wale() {
    using namespace sph::turbulence;
    WaleModel model;
    sph::Real zero[3][3] = {};
    check(model.turbulent_viscosity(zero) == Real(0),
          "WALE is zero for a zero gradient");
    sph::Real shear[3][3] = {{1, 2, 0}, {0, 1, 0}, {0, 0, -2}};
    check(model.turbulent_viscosity(shear) > Real(0),
          "WALE produces viscosity for shear");
    WaleModel stronger;
    stronger.coefficient = Real(0.65);
    check(stronger.turbulent_viscosity(shear) >
              model.turbulent_viscosity(shear),
          "WALE viscosity grows with the model coefficient");
    check(les_filter_width(Real(0.1), Real(0.4)) == Real(0.4),
          "LES filter width is at least the kernel support");
    check(les_filter_width(Real(0.8), Real(0.4)) == Real(0.8),
          "LES filter width keeps a larger request");
    check(les_filter_width(Real(0), Real(0.4)) == Real(0.4),
          "LES filter width falls back to the support radius");
}
void test_rans_models() {
    using namespace sph::turbulence;
    KepsilonModel ke;
    check(ke.eddy_viscosity(Real(0), Real(1)) == Real(0),
          "k-epsilon is zero without k");
    check(ke.eddy_viscosity(Real(1), Real(1)) > Real(0),
          "k-epsilon eddy viscosity is positive");
    const Real production = ke.production(Real(1), Real(1), Real(1));
    check(production > Real(0), "k-epsilon production is positive");
    check(ke.epsilon_source(Real(1), Real(1), Real(10)) > Real(0),
          "k-epsilon destruction dominates at large production");
    check(ke.diffusion_k(Real(1), Real(1)) > Real(0),
          "k-epsilon k diffusion is positive");

    KomegaSstModel kw;
    check(kw.eddy_viscosity(Real(0), Real(1), Real(1), Real(1)) == Real(0),
          "k-omega SST is zero without k");
    check(kw.eddy_viscosity(Real(1), Real(1), Real(1), Real(1)) > Real(0),
          "k-omega SST eddy viscosity is positive");
    const Real f1 = kw.f1(Real(1), Real(1), Real(1), Real(1), Real(1e-5));
    const Real f2 = kw.f2(Real(1), Real(1), Real(1), Real(1e-5));
    check(f1 >= Real(0) && f1 <= Real(1), "k-omega F1 is bounded");
    check(f2 >= Real(0) && f2 <= Real(1), "k-omega F2 is bounded");
    const Real sst_production = kw.production(Real(1), Real(1), Real(1), f2);
    check(sst_production > Real(0), "k-omega production is positive");
    check(std::isfinite(kw.omega_source(Real(1), Real(1), sst_production, f1)),
          "k-omega source is finite");
}
void test_turbulence_statistics() {
    using namespace sph::turbulence;
    const sph::Real rotation[3][3] = {{0, -1, 0}, {1, 0, 0}, {0, 0, 0}};
    const sph::Vec3 omega = vorticity(rotation);
    check(std::fabs(omega.z - Real(2)) < Real(1e-12),
          "vorticity of solid-body rotation is 2 omega");
    check(std::fabs(q_criterion(rotation) - Real(1)) < Real(1e-12),
          "Q criterion is positive for pure rotation");
    check(lambda2(rotation) < Real(0),
          "Lambda2 is negative in a rotation-dominated flow");
    const sph::Real shear[3][3] = {{0, 1, 0}, {0, 0, 0}, {0, 0, 0}};
    check(std::fabs(q_criterion(shear)) < Real(1e-12),
          "Q criterion vanishes for pure shear");
}
void test_wendland_kernels() {
    using namespace sph::math;
    auto integral = [](auto kernel, int dimension) {
        const Real radius = kernel.support_radius();
        const int samples = 2000;
        const Real dr = radius / static_cast<Real>(samples);
        Real sum = Real(0);
        for (int i = 0; i <= samples; ++i) {
            const Real r = static_cast<Real>(i) * dr;
            Real radial = kernel.value(r);
            for (int d = 1; d < dimension; ++d) radial *= r;
            const Real weight = (i == 0 || i == samples)
                                    ? Real(1)
                                    : (i % 2 == 0 ? Real(2) : Real(4));
            sum += weight * radial;
        }
        sum *= dr / Real(3);
        Real surface = Real(2);
        if (dimension == 2) surface = Real(2) * Real(3.14159265358979323846);
        if (dimension >= 3) surface = Real(4) * Real(3.14159265358979323846);
        return surface * sum;
    };

    WendlandC2 c2(Real(0.1), 2);
    WendlandC4 c4(Real(0.1), 3);
    WendlandC6 c6(Real(0.1), 1);
    check(std::fabs(integral(c2, 2) - Real(1)) < Real(1e-5),
          "Wendland C2 is normalized in 2D");
    check(std::fabs(integral(c4, 3) - Real(1)) < Real(1e-5),
          "Wendland C4 is normalized in 3D");
    check(std::fabs(integral(c6, 1) - Real(1)) < Real(1e-5),
          "Wendland C6 is normalized in 1D");
    check(c2.value(c2.support_radius()) == Real(0),
          "Wendland support is compact");
    check(c4.derivative(Real(0.5) * c4.support_radius()) < Real(0),
          "Wendland derivative is negative inside support");
    CubicSpline cubic(Real(0.1), 2);
    QuinticSpline quintic(Real(0.1), 2);
    Gaussian gaussian(Real(0.1), 2);
    check(std::fabs(cubic.support_radius() - Real(0.2)) < Real(1e-12) &&
              std::fabs(c2.support_radius() - Real(0.2)) < Real(1e-12),
          "cubic and Wendland supports are 2h");
    check(std::fabs(quintic.support_radius() - Real(0.3)) < Real(1e-12),
          "quintic spline support is 3h");
    check(std::fabs(gaussian.support_radius() - Real(0.4)) < Real(1e-12),
          "truncated Gaussian support is 4h");
}
void test_time_integrators() {
    using namespace sph::time;
    auto oscillator = [](Real, const std::vector<Real>& y) {
        return std::vector<Real>{y[1], -y[0]};
    };
    const Real dt = Real(0.05);
    const int steps = 126;
    std::vector<Real> y2{1, 0};
    std::vector<Real> y4{1, 0};
    for (int i = 0; i < steps; ++i) {
        y2 = rk2_step(y2, static_cast<Real>(i) * dt, dt, oscillator);
        y4 = rk4_step(y4, static_cast<Real>(i) * dt, dt, oscillator);
    }
    const Real exact = std::cos(static_cast<Real>(steps) * dt);
    check(std::fabs(y4[0] - exact) < std::fabs(y2[0] - exact),
          "RK4 is more accurate than RK2 on an oscillator");

    std::vector<Real> x{1, 0};
    std::vector<Real> v{0, 0};
    auto acceleration = [](const std::vector<Real>& position) {
        return std::vector<Real>{-position[0], -position[1]};
    };
    const Real energy0 = Real(0.5) * (x[0] * x[0] + x[1] * x[1] +
                                      v[0] * v[0] + v[1] * v[1]);
    for (int i = 0; i < steps; ++i) verlet_step(x, v, dt, acceleration);
    const Real energy1 = Real(0.5) * (x[0] * x[0] + x[1] * x[1] +
                                      v[0] * v[0] + v[1] * v[1]);
    check(std::fabs(energy1 - energy0) < Real(1e-3),
          "velocity Verlet conserves oscillator energy");
    check(parse_time_integrator("verlet") == TimeIntegrator::VelocityVerlet,
          "velocity Verlet time integrator parses");
    check(std::string(time_integrator_name(TimeIntegrator::SymplecticEuler)) ==
              "symplectic-euler",
          "symplectic Euler time integrator name is stable");
}
void test_hllc_riemann() {
    using namespace sph::math;
    const Real gamma = Real(1.4);

    PrimitiveState uniform;
    uniform.density = Real(1);
    uniform.velocity = Real(0.5);
    uniform.pressure = Real(1);
    const EulerState u0 = euler_conserved(uniform, gamma);
    const EulerState f0 = hllc_flux(u0, u0, gamma);
    const EulerState fe = euler_physical_flux(u0, gamma);
    check(std::fabs(f0.density - fe.density) < Real(1e-12),
          "HLLC reduces to the physical flux for equal states");
    check(std::fabs(f0.momentum - fe.momentum) < Real(1e-12),
          "HLLC equal-state momentum flux matches");
    check(std::fabs(f0.energy - fe.energy) < Real(1e-12),
          "HLLC equal-state energy flux matches");

    const int cells = 100;
    const Real dx = Real(1) / static_cast<Real>(cells);
    std::vector<EulerState> state(static_cast<sph::Size>(cells));
    for (int i = 0; i < cells; ++i) {
        const Real x = (static_cast<Real>(i) + Real(0.5)) * dx;
        PrimitiveState p;
        p.density = x < Real(0.5) ? Real(1) : Real(0.125);
        p.velocity = Real(0);
        p.pressure = x < Real(0.5) ? Real(1) : Real(0.1);
        state[static_cast<sph::Size>(i)] = euler_conserved(p, gamma);
    }
    Real initial_mass = Real(0);
    for (int i = 0; i < cells; ++i) {
        initial_mass += euler_primitive(state[static_cast<sph::Size>(i)],
                                        gamma).density * dx;
    }

    const Real dt = Real(0.002);
    for (int step = 0; step < 100; ++step) {
        std::vector<Real> rho(static_cast<sph::Size>(cells));
        std::vector<Real> vel(static_cast<sph::Size>(cells));
        std::vector<Real> pre(static_cast<sph::Size>(cells));
        for (int i = 0; i < cells; ++i) {
            const PrimitiveState p =
                euler_primitive(state[static_cast<sph::Size>(i)], gamma);
            rho[static_cast<sph::Size>(i)] = p.density;
            vel[static_cast<sph::Size>(i)] = p.velocity;
            pre[static_cast<sph::Size>(i)] = p.pressure;
        }
        auto at = [&](const std::vector<Real>& q, int i) {
            if (i < 0) i = 0;
            if (i >= cells) i = cells - 1;
            return q[static_cast<sph::Size>(i)];
        };
        std::vector<EulerState> flux(static_cast<sph::Size>(cells + 1));
        for (int face = 0; face <= cells; ++face) {
            PrimitiveState left;
            PrimitiveState right;
            if (face == 0 || face == cells) {
                const int cell = face == 0 ? 0 : cells - 1;
                left = right = euler_primitive(
                    state[static_cast<sph::Size>(cell)], gamma);
            } else {
                const int l = face - 1;
                const int r = face;
                left.density = limit_linear(at(rho, l - 1), at(rho, l),
                                            at(rho, l + 1),
                                            FluxLimiter::Minmod).right_face;
                left.velocity = limit_linear(at(vel, l - 1), at(vel, l),
                                             at(vel, l + 1),
                                             FluxLimiter::Minmod).right_face;
                left.pressure = limit_linear(at(pre, l - 1), at(pre, l),
                                             at(pre, l + 1),
                                             FluxLimiter::Minmod).right_face;
                right.density = limit_linear(at(rho, r - 1), at(rho, r),
                                             at(rho, r + 1),
                                             FluxLimiter::Minmod).left_face;
                right.velocity = limit_linear(at(vel, r - 1), at(vel, r),
                                              at(vel, r + 1),
                                              FluxLimiter::Minmod).left_face;
                right.pressure = limit_linear(at(pre, r - 1), at(pre, r),
                                              at(pre, r + 1),
                                              FluxLimiter::Minmod).left_face;
            }
            if (left.density < Real(1e-12)) left.density = Real(1e-12);
            if (right.density < Real(1e-12)) right.density = Real(1e-12);
            if (left.pressure < Real(1e-12)) left.pressure = Real(1e-12);
            if (right.pressure < Real(1e-12)) right.pressure = Real(1e-12);
            flux[static_cast<sph::Size>(face)] = hllc_flux(
                euler_conserved(left, gamma),
                euler_conserved(right, gamma), gamma);
        }
        for (int i = 0; i < cells; ++i) {
            const EulerState& fl = flux[static_cast<sph::Size>(i)];
            const EulerState& fr = flux[static_cast<sph::Size>(i + 1)];
            state[static_cast<sph::Size>(i)].density -= dt / dx * (fr.density - fl.density);
            state[static_cast<sph::Size>(i)].momentum -= dt / dx * (fr.momentum - fl.momentum);
            state[static_cast<sph::Size>(i)].energy -= dt / dx * (fr.energy - fl.energy);
        }
    }

    Real final_mass = Real(0);
    Real min_density = Real(1e30);
    Real max_density = Real(0);
    Real min_pressure = Real(1e30);
    Real max_pressure = Real(0);
    for (int i = 0; i < cells; ++i) {
        const PrimitiveState p =
            euler_primitive(state[static_cast<sph::Size>(i)], gamma);
        check(std::isfinite(p.density) && p.density > Real(0),
              "Sod tube density stays positive and finite");
        check(std::isfinite(p.pressure) && p.pressure >= Real(0),
              "Sod tube pressure stays non-negative and finite");
        final_mass += p.density * dx;
        if (p.density < min_density) min_density = p.density;
        if (p.density > max_density) max_density = p.density;
        if (p.pressure < min_pressure) min_pressure = p.pressure;
        if (p.pressure > max_pressure) max_pressure = p.pressure;
    }
    check(std::fabs(final_mass - initial_mass) < Real(1e-10),
          "Sod tube conserves mass");
    check(min_density < Real(0.2) && max_density > Real(0.9),
          "Sod tube develops the expected density spread");
    check(min_pressure < Real(0.2) && max_pressure > Real(0.9),
          "Sod tube develops the expected pressure spread");
}
void test_solver_integration() {
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 1),
                             sph::Vec3i(0, 0, 0));
    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.h = Real(0.2);
    params.density_scheme = sph::math::DensityScheme::Continuity;
    params.pressure_gradient_scheme = sph::math::PressureGradientScheme::Monaghan;
    params.les_enabled = true;
    params.les_model = sph::turbulence::SmagorinskyModel(Real(0.1), params.h);
    params.mls_correction = true;

    sph::physics::SphSolver<B> solver(domain, params);
    sph::ParticleSet<B>& particles = solver.particles();
    particles.resize(4);
    const sph::Vec3 positions[4] = {
        sph::Vec3(0.4, 0.4, 0), sph::Vec3(0.6, 0.4, 0),
        sph::Vec3(0.4, 0.6, 0), sph::Vec3(0.6, 0.6, 0)};
    for (sph::Size i = 0; i < 4; ++i) {
        particles.position[i] = positions[i];
        particles.velocity[i] = sph::Vec3(0.05 * static_cast<sph::Real>(i + 1),
                                         0, 0);
        particles.mass[i] = Real(1);
        particles.density[i] = Real(1000);
        particles.pressure[i] = Real(0);
        particles.material[i] = sph::material_fluid;
    }

    solver.reset_density();
    for (int step = 0; step < 3; ++step) solver.step(Real(1e-5));

    for (sph::Size i = 0; i < particles.local_count; ++i) {
        check(finite(particles.position[i]), "solver position is finite");
        check(finite(particles.velocity[i]), "solver velocity is finite");
        check(std::isfinite(particles.density[i]) && particles.density[i] > 0,
              "solver density is positive and finite");
    }
    params.les_enabled = false;
    params.turbulence_model = sph::turbulence::TurbulenceModel::Wale;
    params.wale_model.filter_width = params.h;
    sph::physics::SphSolver<B> wale_solver(domain, params);
    wale_solver.particles() = particles;
    for (int step = 0; step < 3; ++step) wale_solver.step(Real(1e-5));
    for (sph::Size i = 0; i < wale_solver.particles().local_count; ++i) {
        check(finite(wale_solver.particles().velocity[i]),
              "WALE solver velocity is finite");
        check(std::isfinite(wale_solver.particles().density[i]) &&
                  wale_solver.particles().density[i] > 0,
              "WALE solver density is positive and finite");
    }
    params.turbulence_model =
        sph::turbulence::TurbulenceModel::DynamicSmagorinsky;
    params.dynamic_model.filter_width = params.h;
    sph::physics::SphSolver<B> dynamic_solver(domain, params);
    dynamic_solver.particles() = particles;
    for (int step = 0; step < 3; ++step) dynamic_solver.step(Real(1e-5));
    for (sph::Size i = 0; i < dynamic_solver.particles().local_count; ++i) {
        check(finite(dynamic_solver.particles().velocity[i]),
              "dynamic Smagorinsky solver velocity is finite");
        check(std::isfinite(dynamic_solver.particles().density[i]) &&
                  dynamic_solver.particles().density[i] > 0,
              "dynamic Smagorinsky solver density is positive and finite");
    }

    params.pressure_gradient_scheme =
        sph::math::PressureGradientScheme::Riemann;
    sph::physics::SphSolver<B> riemann_solver(domain, params);
    sph::ParticleSet<B>& rp = riemann_solver.particles();
    rp.resize(2);
    for (sph::Size i = 0; i < 2; ++i) {
        rp.position[i] =
            sph::Vec3(Real(0.45) + Real(0.1) * static_cast<Real>(i), Real(0.5), 0);
        rp.velocity[i] = sph::Vec3(Real(0.01) * static_cast<Real>(i + 1), 0, 0);
        rp.mass[i] = Real(1);
        rp.density[i] = Real(1000);
        rp.pressure[i] = Real(0);
        rp.material[i] = sph::material_fluid;
    }
    riemann_solver.reset_density();
    for (int step = 0; step < 3; ++step) riemann_solver.step(Real(1e-5));
    for (sph::Size i = 0; i < rp.local_count; ++i) {
        check(finite(rp.position[i]), "Riemann pressure position is finite");
        check(std::isfinite(rp.density[i]) && rp.density[i] > 0,
              "Riemann pressure density is positive and finite");
    }

    params.kinematic_viscosity = Real(1000);
    sph::physics::SphSolver<B> viscous_solver(domain, params);
    viscous_solver.particles().resize(1);
    viscous_solver.particles().position[0] = sph::Vec3(0.5, 0.5, 0);
    viscous_solver.particles().mass[0] = Real(1);
    viscous_solver.particles().density[0] = Real(1000);
    viscous_solver.particles().material[0] = sph::material_fluid;
    check(viscous_solver.recommended_dt(Real(1)) < Real(1e-3),
          "viscous CFL limits the time step");

    sph::physics::SphSolver<B>::Params ballistic;
    ballistic.dimension = 2;
    ballistic.h = Real(0.2);
    ballistic.rho0 = Real(1000);
    ballistic.c0 = Real(1);
    ballistic.gravity = sph::Vec3(0, -10, 0);
    ballistic.density_scheme = sph::math::DensityScheme::Continuity;

    const Real dt = Real(1e-4);
    ballistic.time_integrator = sph::time::TimeIntegrator::VelocityVerlet;
    sph::physics::SphSolver<B> verlet_ballistic(domain, ballistic);
    sph::ParticleSet<B>& vp = verlet_ballistic.particles();
    vp.resize(1);
    vp.position[0] = sph::Vec3(0.5, 0.5, 0);
    vp.mass[0] = Real(1);
    vp.density[0] = Real(1000);
    vp.material[0] = sph::material_fluid;
    verlet_ballistic.reset_density();
    verlet_ballistic.step(dt);
    check(std::fabs(vp.position[0].y -
                    (Real(0.5) - Real(0.5) * Real(10) * dt * dt)) < Real(1e-12),
          "velocity Verlet is exact for constant acceleration");

    ballistic.time_integrator = sph::time::TimeIntegrator::SymplecticEuler;
    sph::physics::SphSolver<B> euler_ballistic(domain, ballistic);
    sph::ParticleSet<B>& ep = euler_ballistic.particles();
    ep.resize(1);
    ep.position[0] = sph::Vec3(0.5, 0.5, 0);
    ep.mass[0] = Real(1);
    ep.density[0] = Real(1000);
    ep.material[0] = sph::material_fluid;
    euler_ballistic.reset_density();
    euler_ballistic.step(dt);
    check(std::fabs(ep.position[0].y -
                    (Real(0.5) - Real(10) * dt * dt)) < Real(1e-12),
          "symplectic Euler takes a full acceleration step");
}

void test_turbulence_models() {
    using namespace sph::turbulence;
    SpalartAllmarasModel sa;
    check(sa.eddy_viscosity(Real(0)) == Real(0),
          "SA gives zero eddy viscosity at zero nu_tilde");
    check(sa.eddy_viscosity(Real(1e-2)) > sa.eddy_viscosity(Real(1e-4)),
          "SA eddy viscosity grows with nu_tilde");
    check(sa.production(Real(1e-3), Real(10)) > Real(0),
          "SA production is positive");
    check(sa.destruction(Real(1e-3), Real(0.1)) > Real(0),
          "SA destruction is positive");
    check(sa.diffusion_coefficient(Real(1e-3)) > Real(0),
          "SA diffusion coefficient is positive");

    DdesModel ddes;
    ddes.filter_width = Real(0.2);
    ddes.c_des = Real(0.65);
    const Real fd_rans = ddes.shielding(Real(1), Real(1), Real(0.01));
    check(fd_rans < Real(1e-6), "DDES keeps RANS length near the wall");
    const Real fd_les = ddes.shielding(Real(1e-8), Real(1), Real(1));
    check(fd_les > Real(0.99), "DDES switches to LES away from the wall");
    check(std::fabs(ddes.length_scale(Real(1), Real(1), Real(0.01)) -
                    Real(0.01)) < Real(1e-4),
          "DDES near-wall length is the wall distance");
    check(std::fabs(ddes.length_scale(Real(1e-8), Real(1), Real(1)) -
                    Real(0.13)) < Real(1e-6),
          "DDES far-field length is C_DES times Delta");

    check(parse_turbulence_model("inviscid") == TurbulenceModel::Inviscid,
          "inviscid turbulence model parses");
    check(parse_turbulence_model("ddes") == TurbulenceModel::Ddes,
          "DDES turbulence model parses");
    check(parse_turbulence_model("wale") == TurbulenceModel::Wale,
          "WALE turbulence model parses");
    check(std::string(turbulence_model_name(TurbulenceModel::Wale)) == "wale",
          "WALE turbulence model name is stable");
    check(parse_turbulence_model("dynamic-smagorinsky") ==
              TurbulenceModel::DynamicSmagorinsky,
          "dynamic Smagorinsky turbulence model parses");
    check(std::string(turbulence_model_name(
              TurbulenceModel::DynamicSmagorinsky)) == "dynamic-smagorinsky",
          "dynamic Smagorinsky turbulence model name is stable");
}

void test_weno5() {
    const sph::Real h1 = Real(0.2);
    const sph::Real h2 = Real(0.1);
    sph::Real v1[5];
    sph::Real v2[5];
    for (int k = 0; k < 5; ++k) {
        const sph::Real x1 = (static_cast<sph::Real>(k) - Real(1.5)) * h1;
        const sph::Real x2 = (static_cast<sph::Real>(k) - Real(1.5)) * h2;
        v1[k] = (std::cos(x1 - Real(0.5) * h1) -
                 std::cos(x1 + Real(0.5) * h1)) / h1;
        v2[k] = (std::cos(x2 - Real(0.5) * h2) -
                 std::cos(x2 + Real(0.5) * h2)) / h2;
    }
    const sph::Real exact1 = std::sin(h1);
    const sph::Real exact2 = std::sin(h2);
    const sph::Real e1 = std::fabs(sph::math::weno5_left(v1) - exact1);
    const sph::Real e2 = std::fabs(sph::math::weno5_left(v2) - exact2);
    check(e2 < e1 / Real(8), "WENO5 converges at high order on smooth data");

    const sph::Real step[5] = {0, 0, 0, 1, 1};
    const sph::Real rs = sph::math::weno5_left(step);
    check(rs >= Real(0) && rs <= Real(1),
          "WENO5 reconstruction is bounded at a step");

    const sph::Real linear[5] = {0, 1, 2, 3, 4};
    check(std::fabs(sph::math::weno5_right(linear) - Real(1.5)) <
              Real(1e-12),
          "WENO5 right reconstruction is exact for a linear field");
    const sph::Real reversed[5] = {v1[4], v1[3], v1[2], v1[1], v1[0]};
    check(std::fabs(sph::math::weno5_right(v1) -
                    sph::math::weno5_left(reversed)) < Real(1e-15),
          "WENO5 right reconstruction mirrors the left stencil");

    const sph::Real z1 = std::fabs(sph::math::weno5_z_left(v1) - exact1);
    const sph::Real z2 = std::fabs(sph::math::weno5_z_left(v2) - exact2);
    check(z2 < z1 / Real(8), "WENO-Z converges at high order on smooth data");
    check(z1 <= e1 + Real(1e-15),
          "WENO-Z is no less accurate than WENO-JS on smooth data");
    const sph::Real z_step = sph::math::weno5_z_left(step);
    check(z_step >= Real(0) && z_step <= Real(1),
          "WENO-Z reconstruction is bounded at a step");
    check(std::fabs(sph::math::weno5_z_right(linear) - Real(1.5)) <
              Real(1e-12),
          "WENO-Z right reconstruction is exact for a linear field");
    check(std::fabs(sph::math::weno5_z_right(v1) -
                    sph::math::weno5_z_left(reversed)) < Real(1e-15),
          "WENO-Z right reconstruction mirrors the left stencil");
}

void test_flux_limiters() {
    using namespace sph::math;
    check(limiter_value(FluxLimiter::Minmod, Real(0.5)) == Real(0.5),
          "minmod keeps a small ratio");
    check(limiter_value(FluxLimiter::Minmod, Real(2)) == Real(1),
          "minmod clips a large ratio");
    check(limiter_value(FluxLimiter::Superbee, Real(0.5)) == Real(1),
          "superbee is compressive");
    check(std::fabs(limiter_value(FluxLimiter::VanLeer, Real(0.5)) -
                    Real(2.0 / 3.0)) < Real(1e-12),
          "van Leer matches its formula");
    check(limiter_value(FluxLimiter::Mc, Real(0.5)) == Real(0.75),
          "MC matches its formula");
    check(limiter_value(FluxLimiter::Superbee, Real(-1)) == Real(0),
          "limiters clip local extrema");

    const LinearReconstruction rec =
        limit_linear(Real(0), Real(0.5), Real(1), FluxLimiter::Minmod);
    check(rec.left_face >= Real(0) && rec.left_face <= Real(0.5),
          "limited left face stays in its cell range");
    check(rec.right_face >= Real(0.5) && rec.right_face <= Real(1),
          "limited right face stays in its cell range");

    const LinearReconstruction ext =
        limit_linear(Real(0), Real(1), Real(0), FluxLimiter::Superbee);
    check(ext.left_face == Real(1) && ext.right_face == Real(1),
          "limiter flattens a local extremum");

    check(parse_flux_limiter("superbee") == FluxLimiter::Superbee,
          "superbee limiter parses");
}
void test_dg_advection() {
    const sph::Real pi = Real(3.14159265358979323846);
    const sph::Real length = Real(2) * pi;
    const int cells = 32;
    auto exact = [](sph::Real x) { return std::sin(x); };
    auto error = [&](sph::math::Dg1DAdvection& dg) {
        sph::Real sum = Real(0);
        for (int c = 0; c < dg.cells(); ++c) {
            const sph::Real x = (static_cast<sph::Real>(c) + Real(0.5)) * dg.dx();
            const sph::Real diff = dg.cell_average(c) - exact(x);
            sum += diff * diff * dg.dx();
        }
        return std::sqrt(sum);
    };

    sph::math::Dg1DAdvection dg0(cells, length, Real(1), 0);
    sph::math::Dg1DAdvection dg1(cells, length, Real(1), 1);
    dg0.initialize(exact);
    dg1.initialize(exact);
    const sph::Real mass_before = dg1.total_mass();

    const int steps = 800;
    const sph::Real dt = length / static_cast<sph::Real>(steps);
    for (int i = 0; i < steps; ++i) {
        dg0.step(dt);
        dg1.step(dt);
    }

    check(std::fabs(dg1.total_mass() - mass_before) < Real(1e-10),
          "DG conserves mass over a periodic period");
    check(error(dg1) < error(dg0),
          "DG order 1 beats order 0 on a sine wave");
    check(error(dg1) < Real(0.1),
          "DG order 1 sine-wave error is small");

    sph::math::Dg1DAdvection dg_limited(cells, length, Real(1), 1);
    dg_limited.initialize([](sph::Real x) {
        return x < Real(3.14159265358979323846) ? Real(0) : Real(1);
    });
    const sph::Real dt_limited = dg_limited.stable_dt();
    for (int i = 0; i < 50; ++i) {
        dg_limited.step(dt_limited);
        dg_limited.limit(sph::math::FluxLimiter::Minmod);
    }
    bool bounded = true;
    for (int c = 0; c < dg_limited.cells(); ++c) {
        const sph::Real value = dg_limited.cell_average(c);
        if (value < -Real(0.05) || value > Real(1.05)) bounded = false;
    }
    check(bounded, "limited DG keeps a step within bounds");
}

} // namespace

void test_dg_density_filter() {
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 1),
                             sph::Vec3i(0, 0, 0));
    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.h = Real(0.2);
    params.dg_density_filter = true;
    params.dg_filter_strength = Real(1);
    params.dg_cells_x = 2;
    params.dg_cells_y = 2;
    sph::physics::SphSolver<B> solver(domain, params);
    sph::ParticleSet<B>& particles = solver.particles();
    particles.resize(16);
    Real mean_before = Real(0);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * 4 + i);
            particles.position[index] = sph::Vec3(
                (static_cast<Real>(i) + Real(0.5)) / Real(4),
                (static_cast<Real>(j) + Real(0.5)) / Real(4), Real(0));
            particles.density[index] =
                ((i + j) % 2 == 0) ? Real(1000) : Real(2000);
            particles.mass[index] = Real(1);
            particles.material[index] = sph::material_fluid;
            mean_before += particles.density[index] / Real(16);
        }
    }
    Real variance_before = Real(0);
    for (sph::Size i = 0; i < particles.local_count; ++i) {
        const Real delta = particles.density[i] - mean_before;
        variance_before += delta * delta;
    }

    solver.apply_dg_density_filter(Real(0));

    Real mean_after = Real(0);
    for (sph::Size i = 0; i < particles.local_count; ++i) {
        mean_after += particles.density[i] / Real(16);
    }
    Real variance_after = Real(0);
    for (sph::Size i = 0; i < particles.local_count; ++i) {
        const Real delta = particles.density[i] - mean_after;
        variance_after += delta * delta;
    }
    check(variance_after < variance_before,
          "DG density filter reduces within-cell variance");
    check(std::fabs(mean_after - mean_before) < Real(1e-8),
          "DG density filter preserves the mean");
    check(std::fabs(particles.density[0] - Real(1500)) < Real(1e-8),
          "DG density filter returns the cell average");
}

void test_ghost_fluid_boundary() {
    using namespace sph::boundary;
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 1),
                             sph::Vec3i(0, 0, 0));
    const GhostState slip = mirror_state(
        sph::Vec3(Real(0.1), Real(0.5), Real(0)), sph::Vec3(1, 2, 3),
        Real(1000), Real(100), Real(1), domain, 0, false,
        GhostVelocityModel::FreeSlip);
    check(std::fabs(slip.position.x + Real(0.1)) < Real(1e-12),
          "ghost position is mirrored across the wall");
    check(std::fabs(slip.velocity.x + Real(1)) < Real(1e-12) &&
              std::fabs(slip.velocity.y - Real(2)) < Real(1e-12) &&
              std::fabs(slip.velocity.z - Real(3)) < Real(1e-12),
          "free-slip ghost reverses only the normal velocity");
    check(slip.density == Real(1000) && slip.pressure == Real(100) &&
              slip.mass == Real(1),
          "ghost copies density, pressure and mass");

    const GhostState no_slip = mirror_state(
        sph::Vec3(Real(0.9), Real(0.5), Real(0)), sph::Vec3(1, 2, 3),
        Real(1000), Real(100), Real(1), domain, 0, true,
        GhostVelocityModel::NoSlip);
    check(std::fabs(no_slip.position.x - Real(1.1)) < Real(1e-12),
          "upper-wall ghost position is outside the domain");
    check(std::fabs(no_slip.velocity.x + Real(1)) < Real(1e-12) &&
              std::fabs(no_slip.velocity.y + Real(2)) < Real(1e-12) &&
              std::fabs(no_slip.velocity.z + Real(3)) < Real(1e-12),
          "no-slip ghost reverses the full velocity");

    // Compare the wall-normal pressure acceleration from one mirrored ghost
    // with a row of dynamic boundary particles using the same kernel.
    const sph::math::CubicSpline kernel(Real(0.2), 2);
    const sph::Vec3 fluid_position(Real(0.1), Real(0.5), Real(0));
    const Real fluid_density = Real(1000);
    const Real fluid_pressure = Real(100);
    const Real fluid_mass = Real(1);
    const GhostState ghost = mirror_state(
        fluid_position, sph::Vec3(), fluid_density, fluid_pressure,
        fluid_mass, domain, 0, false, GhostVelocityModel::NoSlip);
    const sph::Vec3 ghost_r = fluid_position - ghost.position;
    const Real ghost_distance = norm(ghost_r);
    const sph::Vec3 ghost_gradient =
        kernel.gradient(ghost_r);
    const sph::Vec3 ghost_acceleration =
        ghost_gradient * (-fluid_mass *
                          (fluid_pressure / (fluid_density * fluid_density) +
                           ghost.pressure / (ghost.density * ghost.density)));

    sph::Vec3 wall_acceleration;
    for (int k = -4; k <= 4; ++k) {
        const sph::Vec3 wall_position(
            Real(0), Real(0.5) + Real(0.05) * static_cast<Real>(k), Real(0));
        const sph::Vec3 r = fluid_position - wall_position;
        const Real distance = norm(r);
        if (distance >= kernel.support_radius()) continue;
        const sph::Vec3 gradient = kernel.gradient(r);
        wall_acceleration +=
            gradient * (-Real(1) *
                        (fluid_pressure / (fluid_density * fluid_density) +
                         Real(100) / (Real(1000) * Real(1000))));
    }
    check(ghost_acceleration.x > Real(0),
          "ghost-fluid pressure pushes away from the wall");
    check(wall_acceleration.x > Real(0),
          "dynamic boundary particles push away from the wall");
    const Real ratio = ghost_acceleration.x / wall_acceleration.x;
    check(ratio > Real(0.05) && ratio < Real(20),
          "ghost-fluid and dynamic-wall accelerations are the same order");

    auto build_particles = [](bool with_wall) {
        sph::ParticleSet<B> particles;
        particles.resize(with_wall ? 10 : 1);
        particles.position[0] = sph::Vec3(Real(0.05), Real(0.5), Real(0));
        particles.mass[0] = Real(10);
        particles.density[0] = Real(1000);
        particles.material[0] = sph::material_fluid;
        if (with_wall) {
            for (int k = -4; k <= 4; ++k) {
                const sph::Size index = static_cast<sph::Size>(k + 5);
                particles.position[index] = sph::Vec3(
                    Real(0), Real(0.5) + Real(0.05) * static_cast<Real>(k),
                    Real(0));
                particles.mass[index] = Real(10);
                particles.density[index] = Real(1000);
                particles.material[index] = sph::material_boundary;
            }
        }
        return particles;
    };

    sph::physics::SphSolver<B>::Params wall_params;
    wall_params.dimension = 2;
    wall_params.h = Real(0.2);
    wall_params.rho0 = Real(100);
    wall_params.c0 = Real(1);
    wall_params.gravity = sph::Vec3();
    wall_params.ghost_fluid_boundary = true;
    sph::physics::SphSolver<B> ghost_solver(domain, wall_params);
    ghost_solver.particles() = build_particles(false);
    ghost_solver.reset_density();
    ghost_solver.step(Real(1e-5));
    check(finite(ghost_solver.particles().velocity[0]) &&
              ghost_solver.particles().velocity[0].x > Real(0),
          "ghost-fluid solver pushes a fluid particle away from the wall");

    wall_params.ghost_fluid_boundary = false;
    sph::physics::SphSolver<B> dynamic_solver(domain, wall_params);
    dynamic_solver.particles() = build_particles(true);
    dynamic_solver.reset_density();
    dynamic_solver.step(Real(1e-5));
    check(finite(dynamic_solver.particles().velocity[0]) &&
              dynamic_solver.particles().velocity[0].x > Real(0),
          "dynamic boundary solver pushes a fluid particle away from the wall");
}

void test_outlet_sponge() {
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.rho0 = Real(1000);
    params.outlet_sponge = true;
    params.outlet_sponge_width = Real(0.2);
    params.outlet_sponge_strength = Real(10);
    sph::physics::SphSolver<B> solver(domain, params);
    sph::boundary::BoundaryConditions boundaries;
    boundaries.x_max =
        sph::boundary::FaceBoundary::outlet(sph::Vec3(Real(2), Real(0), Real(0)));
    solver.set_boundary_conditions(boundaries);
    sph::ParticleSet<B>& particles = solver.particles();
    particles.resize(2);
    particles.position[0] = sph::Vec3(Real(0.95), Real(0.5), Real(0));
    particles.density[0] = Real(2000);
    particles.material[0] = sph::material_fluid;
    particles.position[1] = sph::Vec3(Real(0.5), Real(0.5), Real(0));
    particles.density[1] = Real(2000);
    particles.material[1] = sph::material_fluid;

    solver.apply_outlet_sponge(Real(1e-3));
    check(particles.density[0] > Real(1000) &&
              particles.density[0] < Real(2000),
          "outlet sponge relaxes density toward rest density");
    check(particles.velocity[0].x > Real(0),
          "outlet sponge relaxes velocity toward the outlet state");
    check(particles.density[1] == Real(2000) &&
              particles.velocity[1].x == Real(0),
          "outlet sponge leaves particles outside the layer unchanged");
}

void test_inlet_ramp() {
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 0),
                             sph::Vec3i(0, 0, 0));
    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.inlet_ramp_time = Real(1);
    sph::physics::SphSolver<B> solver(domain, params);
    sph::boundary::BoundaryConditions boundaries;
    boundaries.x_min = sph::boundary::FaceBoundary::inlet(
        sph::Vec3(Real(2), Real(0), Real(0)));
    solver.set_boundary_conditions(boundaries);
    sph::ParticleSet<B>& particles = solver.particles();
    particles.resize(1);
    particles.position[0] = sph::Vec3(Real(-0.01), Real(0.5), Real(0));
    particles.material[0] = sph::material_fluid;

    solver.step(Real(0.25));
    check(std::fabs(particles.velocity[0].x - Real(0.5)) < Real(1e-12),
          "inlet ramp applies a quarter of the target velocity");
    particles.position[0] = sph::Vec3(Real(-0.01), Real(0.5), Real(0));
    particles.velocity[0] = sph::Vec3();
    solver.step(Real(0.25));
    check(std::fabs(particles.velocity[0].x - Real(1)) < Real(1e-12),
          "inlet ramp applies half of the target velocity");
    particles.position[0] = sph::Vec3(Real(-0.01), Real(0.5), Real(0));
    particles.velocity[0] = sph::Vec3();
    solver.step(Real(0.5));
    check(std::fabs(particles.velocity[0].x - Real(2)) < Real(1e-12),
          "inlet ramp reaches the target velocity");
    check(std::fabs(solver.elapsed_time() - Real(1)) < Real(1e-12),
          "solver tracks elapsed time for the ramp");
}

int main() {
    test_boundary_faces();
    test_ghost_fluid_boundary();
    test_outlet_sponge();
    test_inlet_ramp();
    test_discretization_parsing();
    test_smagorinsky();
    test_turbulence_models();
    test_weno5();
    test_flux_limiters();
    test_more_limiters();
    test_spatial_operators();
    test_dg2d();
    test_dg2d_limiter();
    test_dg_sph_coupling();
    test_dg_density_filter();
    test_force_history();
    test_aerodynamic_metrics();
    test_pressure_projection();
    test_turbulence_regimes();
    test_unit_scales();
    test_refinement_criterion();
    test_termination_criteria();
    test_particle_relaxation();
    test_continuity_mls_correction();
    test_particle_refinement();
    test_adaptive_lattice_and_polyline();
    test_hierarchical_cell_list();
    test_variable_smoothing_density();
    test_incompressible_projection();
    test_incompressible_solver_step();
    test_grid_incompressible_projection();
    test_grid_fluid_solver();
    test_grid_circulation();
    test_vortex_panel();
    test_scheme_matrix();
    test_wall_function_coupling();
    test_dynamic_boundary_density();
    test_density_diffusion();
    test_euler1d_weno_hllc();
    test_euler2d_directional_split();
    test_euler2d_two_dimensional_blast();
    test_euler1d_positivity_fallback();
    test_boundary_force();
    test_implicit_viscosity();
    test_turbulence_transport();
    test_hydrostatic_balance();
    test_naca0012();
    test_wall_function();
    test_running_statistics_and_spectrum();
    test_mat3();
    test_dynamic_smagorinsky();
    test_viscosity_schemes();
    test_more_fluxes();
    test_wale();
    test_rans_models();
    test_turbulence_statistics();
    test_wendland_kernels();
    test_time_integrators();
    test_dg_advection();
    test_hllc_riemann();
    test_solver_integration();

    if (failures != 0) {
        std::cerr << failures << " P1 model checks failed\n";
        return 1;
    }
    std::cout << "P1 model checks passed\n";
    return 0;
}
