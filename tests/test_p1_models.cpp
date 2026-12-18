#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "sph/sph.hpp"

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
    check(parse_pressure_gradient_scheme("monaghan") ==
              PressureGradientScheme::Monaghan,
          "monaghan pressure parses");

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
}

} // namespace

int main() {
    test_boundary_faces();
    test_discretization_parsing();
    test_smagorinsky();
    test_solver_integration();

    if (failures != 0) {
        std::cerr << failures << " P1 model checks failed\n";
        return 1;
    }
    std::cout << "P1 model checks passed\n";
    return 0;
}
