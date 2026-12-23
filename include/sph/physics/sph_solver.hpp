#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/boundary/boundary_conditions.hpp"
#include "sph/boundary/ghost_fluid.hpp"
#include "sph/boundary/wall_function.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/macros.hpp"
#include "sph/core/mat3.hpp"
#include "sph/core/types.hpp"
#include "sph/comm/comm.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/math/dg_sph_coupling.hpp"
#include "sph/math/discretization.hpp"
#include "sph/math/kernel.hpp"
#include "sph/math/viscosity.hpp"
#include "sph/neighbor/cell_list.hpp"
#include "sph/physics/eos.hpp"
#include "sph/physics/forces.hpp"
#include "sph/physics/implicit_viscosity.hpp"
#include "sph/physics/pressure_projection.hpp"
#include "sph/time/integrators.hpp"
#include "sph/time/termination.hpp"
#include "sph/turbulence/smagorinsky.hpp"
#include "sph/turbulence/dynamic_smagorinsky.hpp"
#include "sph/turbulence/filter_width.hpp"
#include "sph/turbulence/turbulence_models.hpp"
#include "sph/turbulence/wale.hpp"

namespace sph {
namespace physics {

// Weakly compressible SPH (WCSPH) with dynamic boundary particles.
//
// One step: rebuild neighbours -> density -> pressure -> acceleration ->
// symplectic Euler -> domain containment.
template <class Backend>
class SphSolver {
public:
    using RealView = typename Backend::template View<Real>;
    using Vec3View = typename Backend::template View<Vec3>;
    using IndexView = typename Backend::template View<Index>;

    struct Params {
        int dimension;
        Real h;
        Real rho0;
        Real c0;
        Real gamma;
        Real alpha;
        Real restitution;
        Real cfl;
        time::TerminationCriteria termination;
        time::TimeIntegrator time_integrator;
        Vec3 gravity;
        math::DensityScheme density_scheme;
        Real density_diffusion;
        math::PressureGradientScheme pressure_gradient_scheme;
        Real kinematic_viscosity;
        math::ViscosityScheme viscosity_scheme;
        bool mls_correction;
        bool les_enabled;
        turbulence::SmagorinskyModel les_model;
        turbulence::WaleModel wale_model;
        turbulence::DynamicSmagorinskyModel dynamic_model;
        turbulence::TurbulenceModel turbulence_model;
        turbulence::SpalartAllmarasModel sa_model;
        turbulence::DdesModel ddes_model;
        Real sa_nu_tilde;
        Real sa_wall_distance;
        bool turbulence_transport;
        Real turbulence_sigma_k;
        Real turbulence_sigma_epsilon;
        Real turbulence_sigma_omega;
        Real turbulence_sigma_nu;
        bool wall_function_enabled;
        boundary::WallFunction wall_function;
        bool implicit_viscosity;
        linalg::SolverKind implicit_viscosity_solver;
        linalg::PreconditionerKind implicit_viscosity_preconditioner;
        linalg::SolverOptions implicit_viscosity_options;
        bool ghost_fluid_boundary;
        bool outlet_sponge;
        bool recycle_outflow;
        Real outlet_sponge_width;
        Real outlet_sponge_strength;
        Real inlet_ramp_time;
        bool dg_density_filter;
        Real dg_filter_strength;
        int dg_cells_x;
        int dg_cells_y;
        Vec3 dg_velocity;
        bool implicit_pressure;
        bool clamp_negative_pressure;
        bool boundary_pressure_extrapolation;
        bool dynamic_boundary_density;
        bool incompressible_projection;
        Real projection_relaxation;
        int projection_iterations;
        Real projection_divergence_tolerance;
        bool kutta_mode_constraint;
        Index kutta_upper;
        Index kutta_lower;
        std::vector<Vec3> kutta_mode;
        Real kutta_penalty;
        Real xsph_strength;
        Real particle_shifting;
        Real minimum_separation;
        Vec3 projection_force_center;
        Real projection_force_radius;
        linalg::SolverKind implicit_pressure_solver;
        linalg::PreconditionerKind implicit_pressure_preconditioner;
        linalg::SolverOptions implicit_pressure_options;

        Params()
            : dimension(2), h(Real(0.02)), rho0(Real(1000)), c0(Real(20)),
              gamma(Real(7)), alpha(Real(0.1)), restitution(Real(0.3)),
              cfl(Real(0.25)), termination(),
              time_integrator(time::TimeIntegrator::SymplecticEuler),
              gravity(Real(0), Real(-9.81), Real(0)),
              density_scheme(math::DensityScheme::Summation),
              density_diffusion(Real(0)),
              pressure_gradient_scheme(math::PressureGradientScheme::Symmetric),
              kinematic_viscosity(Real(0)),
              viscosity_scheme(math::ViscosityScheme::Standard),
              mls_correction(false),
              les_enabled(false), les_model(), wale_model(), dynamic_model(),
              turbulence_model(turbulence::TurbulenceModel::Inviscid),
              sa_model(), ddes_model(), sa_nu_tilde(Real(0)),
              sa_wall_distance(Real(1)), turbulence_transport(false),
              turbulence_sigma_k(Real(1)), turbulence_sigma_epsilon(Real(1.3)),
              turbulence_sigma_omega(Real(0.5)), turbulence_sigma_nu(Real(2.0 / 3.0)),
              wall_function_enabled(false), wall_function(),
              implicit_viscosity(false),
              implicit_viscosity_solver(linalg::SolverKind::BiCGSTAB),
              implicit_viscosity_preconditioner(
                  linalg::PreconditionerKind::IluZero),
              implicit_viscosity_options(), ghost_fluid_boundary(false),
              outlet_sponge(false), recycle_outflow(true),
              outlet_sponge_width(Real(0.1)),
              outlet_sponge_strength(Real(10)), inlet_ramp_time(Real(0)),
              dg_density_filter(false),
              dg_filter_strength(Real(0.5)), dg_cells_x(8), dg_cells_y(8),
              dg_velocity(), implicit_pressure(false),
              clamp_negative_pressure(false),
              boundary_pressure_extrapolation(false),
              dynamic_boundary_density(false),
              incompressible_projection(false),
              projection_relaxation(Real(1)),
              projection_iterations(1),
              projection_divergence_tolerance(Real(0)),
              kutta_mode_constraint(false),
              kutta_upper(Index(-1)),
              kutta_lower(Index(-1)),
              kutta_mode(), kutta_penalty(Real(0)), xsph_strength(Real(0)),
              particle_shifting(Real(0)), minimum_separation(Real(0)),
              projection_force_center(),
              projection_force_radius(Real(0)),
              implicit_pressure_solver(linalg::SolverKind::BiCGSTAB),
              implicit_pressure_preconditioner(
                  linalg::PreconditionerKind::IluZero),
              implicit_pressure_options() {}
    };

    SphSolver(const Domain& domain, const Params& params,
              const comm::Comm* communicator = nullptr)
        : domain_(domain), params_(params), communicator_(communicator),
          boundary_conditions_(boundary::BoundaryConditions::reflecting_box(
              domain, params.restitution)),
          density_initialized_(false), density_step_(0) {}

    void refresh_cells() { rebuild_cells(); }

    ParticleSet<Backend>& particles() { return particles_; }
    const ParticleSet<Backend>& particles() const { return particles_; }

    neighbor::CellList<Backend>& cells() { return cells_; }
    const neighbor::CellList<Backend>& cells() const { return cells_; }

    const Params& params() const { return params_; }
    const Domain& domain() const { return domain_; }
    const PressureProjectionResult& last_projection() const {
        return last_projection_;
    }

    const boundary::BoundaryConditions& boundary_conditions() const {
        return boundary_conditions_;
    }

    void set_boundary_conditions(const boundary::BoundaryConditions& conditions) {
        boundary_conditions_ = conditions;
    }

    void reset_density() {
        density_initialized_ = false;
        density_step_ = 0;
    }

    void set_smoothing_length(const std::vector<Real>& values) {
        if (values.size() != particles_.count) return;
        Backend::resize(smoothing_length_, particles_.count);
        backend::HostBuffer<Backend, Real> buffer(smoothing_length_, true);
        for (Size i = 0; i < values.size(); ++i) buffer[i] = values[i];
    }

    void update_density() {
        rebuild_cells();
        compute_density_summation();
    }

    void update_density_continuity(Real dt) {
        rebuild_cells();
        compute_density_continuity(dt);
    }

    void update_acceleration(bool include_pressure = true) {
        rebuild_cells();
        compute_acceleration(include_pressure);
    }

    void step(Real dt) {
        elapsed_time_ += dt;
        if (params_.incompressible_projection) {
            step_incompressible(dt);
        } else if (params_.time_integrator == time::TimeIntegrator::VelocityVerlet) {
            step_velocity_verlet(dt);
        } else {
            step_symplectic_euler(dt);
        }
    }

    // Low-speed incompressible split: advect with non-pressure forces, then
    // project the predicted velocity onto the divergence-free space and use
    // the same correction to keep particle positions consistent.
    void validate_state(const char* stage) {
        const Size n = particles_.local_count;
        if (n == 0) return;
        typename ParticleSet<Backend>::Vec3View position_view =
            particles_.position;
        typename ParticleSet<Backend>::Vec3View velocity_view =
            particles_.velocity;
        typename ParticleSet<Backend>::RealView density_view =
            particles_.density;
        typename ParticleSet<Backend>::RealView pressure_view =
            particles_.pressure;
        typename ParticleSet<Backend>::IndexView material_view =
            particles_.material;
        backend::HostBuffer<Backend, Vec3> position(position_view, false);
        backend::HostBuffer<Backend, Vec3> velocity(velocity_view, false);
        backend::HostBuffer<Backend, Real> density(density_view, false);
        backend::HostBuffer<Backend, Real> pressure(pressure_view, false);
        backend::HostBuffer<Backend, Index> material(material_view, false);
        for (Size i = 0; i < n; ++i) {
            if (material[i] == material_boundary) continue;
            const bool finite =
                std::isfinite(position[i].x) &&
                std::isfinite(position[i].y) &&
                std::isfinite(position[i].z) &&
                std::isfinite(velocity[i].x) &&
                std::isfinite(velocity[i].y) &&
                std::isfinite(velocity[i].z) &&
                std::isfinite(density[i]) &&
                std::isfinite(pressure[i]);
            if (!finite) {
                throw std::runtime_error(
                    std::string("non-finite particle state ") + stage);
            }
        }
    }

    void step_incompressible(Real dt) {
        rebuild_cells();
        if (params_.density_scheme == math::DensityScheme::Summation ||
            !density_initialized_) {
            compute_density_summation();
            density_initialized_ = true;
            ++density_step_;
        } else if (params_.density_scheme == math::DensityScheme::Mixed &&
                   density_step_ % 10 == 0) {
            compute_density_summation();
            ++density_step_;
        } else {
            compute_density_continuity(dt);
            ++density_step_;
        }
        compute_acceleration(false);
        integrate(dt);
        validate_state("after integration");
        rebuild_cells();
        PressureProjectionResult projection;
        Real initial_divergence = Real(-1);
        int total_iterations = 0;
        Real last_residual = Real(0);
        bool projection_converged = true;
        const int projection_count =
            params_.projection_iterations > 0 ? params_.projection_iterations : 1;
        for (int projection_step = 0; projection_step < projection_count;
             ++projection_step) {
            const PressureProjectionResult current =
                incompressible_pressure_projection(
                    particles_, cells_, domain_, params_.h,
                    params_.dimension, params_.rho0, dt,
                    boundary_conditions_, true,
                    params_.implicit_pressure_solver,
                    params_.implicit_pressure_preconditioner,
                    params_.implicit_pressure_options,
                    params_.projection_relaxation,
                    params_.kutta_mode_constraint
                        ? params_.kutta_upper : Index(-1),
                    params_.kutta_mode_constraint
                        ? params_.kutta_lower : Index(-1),
                    params_.kutta_mode_constraint
                        ? &params_.kutta_mode : nullptr,
                    params_.kutta_penalty);
            if (initial_divergence < Real(0)) {
                initial_divergence = current.max_divergence_before;
            }
            total_iterations += current.iterations;
            last_residual = current.residual_norm;
            projection = current;
            projection.max_divergence_before = initial_divergence;
            if (!current.converged) {
                projection_converged = false;
                break;
            }
            if (params_.projection_divergence_tolerance > Real(0) &&
                current.max_divergence_after <=
                    params_.projection_divergence_tolerance *
                        std::max(initial_divergence, Real(1e-30))) {
                break;
            }
        }
        projection.iterations = total_iterations;
        projection.residual_norm = last_residual;
        last_projection_ = projection;
        if (!projection_converged) {
            throw std::runtime_error(
                "incompressible pressure projection did not converge");
        }
        apply_xsph(params_.xsph_strength);
        apply_particle_shifting(params_.particle_shifting);
        if (params_.turbulence_transport) update_turbulence(dt);
        apply_outlet_sponge(dt);
        enforce_domain();
    }

    // Optional main-loop coupling: deposit the particle density on a DG grid,
    // advance it, and blend the interpolated field back.  DG storage is
    // host-only, so particle data crosses the backend boundary through
    // HostBuffer while the SPH loops stay backend-native.
    void apply_dg_density_filter(Real dt) {
        const Real strength = params_.dg_filter_strength < Real(0)
                                  ? Real(0)
                                  : (params_.dg_filter_strength > Real(1)
                                         ? Real(1)
                                         : params_.dg_filter_strength);
        if (strength <= Real(0) || params_.dimension < 2 ||
            params_.dg_cells_x <= 0 || params_.dg_cells_y <= 0 ||
            particles_.local_count == 0) {
            return;
        }
        const Real dx = (domain_.upper.x - domain_.lower.x) /
                        static_cast<Real>(params_.dg_cells_x);
        const Real dy = (domain_.upper.y - domain_.lower.y) /
                        static_cast<Real>(params_.dg_cells_y);
        if (!(dx > Real(0)) || !(dy > Real(0))) return;

        const Size n = particles_.local_count;
        backend::HostBuffer<Backend, Vec3> positions(particles_.position, false);
        backend::HostBuffer<Backend, Real> densities(particles_.density, true);
        std::vector<Vec3> dg_positions;
        std::vector<Real> dg_values;
        dg_positions.reserve(n);
        dg_values.reserve(n);
        for (Size i = 0; i < n; ++i) {
            dg_positions.push_back(positions[i] - domain_.lower);
            dg_values.push_back(densities[i]);
        }
        math::DgSphCoupler dg(params_.dg_cells_x, params_.dg_cells_y, dx, dy,
                              params_.dg_velocity, 1);
        const std::vector<Real> filtered =
            dg.advect(dg_positions, dg_values, dt, 1);
        for (Size i = 0; i < n; ++i) {
            if (filtered[i] > Real(0)) {
                densities[i] = (Real(1) - strength) * densities[i] +
                               strength * filtered[i];
            }
        }
    }
    // Sponge layer at outlet faces: relax density toward the rest value and
    // velocity toward the prescribed outlet state so acoustic waves leave the
    // domain instead of reflecting off the hard boundary clamp.
    void apply_outlet_sponge(Real dt) {
        if (!params_.outlet_sponge || dt <= Real(0) ||
            params_.outlet_sponge_width <= Real(0) ||
            params_.outlet_sponge_strength <= Real(0)) {
            return;
        }
        const Size n = particles_.local_count;
        if (n == 0) return;
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const RealView density = particles_.density;
        const IndexView material = particles_.material;
        const Domain domain = domain_;
        const boundary::BoundaryConditions boundaries = boundary_conditions_;
        const Real rho0 = params_.rho0;
        const Real width = params_.outlet_sponge_width;
        const Real strength = params_.outlet_sponge_strength;
        const int dimension = params_.dimension;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            const Vec3 pi = pos(i);
            for (int axis = 0; axis < dimension; ++axis) {
                if (domain.is_periodic(axis)) continue;
                for (int side = 0; side < 2; ++side) {
                    const bool upper = side == 1;
                    const boundary::FaceBoundary face =
                        boundaries.face(axis, upper);
                    if (face.kind != boundary::BoundaryKind::Outlet &&
                        face.kind != boundary::BoundaryKind::FarField) continue;
                    const Real wall = boundary::component(
                        upper ? domain.upper : domain.lower, axis);
                    const Real inward = upper ? Real(-1) : Real(1);
                    Real distance =
                        (boundary::component(pi, axis) - wall) * inward;
                    if (distance < Real(0)) distance = Real(0);
                    if (distance >= width) continue;
                    const Real taper = Real(1) - distance / width;
                    Real blend = dt * strength * taper * taper;
                    if (blend > Real(1)) blend = Real(1);
                    density(i) += blend * (rho0 - density(i));
                    const Vec3 target = face.velocity;
                    const Vec3 change = target - vel(i);
                    vel(i) += change * blend;
                }
            }
        });
    }
    Real elapsed_time() const { return elapsed_time_; }

    Real recommended_dt(Real dt_max) const {
        const Size n = particles_.local_count;
        if (n == 0) return dt_max;

        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;

        const Real vmax = Backend::template max<Real>(
            n, SPH_DEVICE_LAMBDA(Size i) { return norm(vel(i)); });
        const Real amax = Backend::template max<Real>(
            n, SPH_DEVICE_LAMBDA(Size i) { return norm(acc(i)); });

        Real global_vmax = vmax;
        Real global_amax = amax;
        if (communicator_) {
            global_vmax = communicator_->allreduce_max(vmax);
            global_amax = communicator_->allreduce_max(amax);
        }

        Real h_eff = params_.h;
        if (n > 0 && smoothing_length_.size() == particles_.count) {
            const RealView smoothing = smoothing_length_;
            Real negative_min = Backend::template max<Real>(
                n, SPH_DEVICE_LAMBDA(Size i) { return -smoothing(i); });
            if (communicator_) {
                negative_min = communicator_->allreduce_max(negative_min);
            }
            if (-negative_min > Real(0)) h_eff = -negative_min;
        }
        const Real dt_v = params_.cfl * h_eff / (params_.c0 + global_vmax);
        const Real dt_a = global_amax > Real(0)
                              ? params_.cfl * SPH_SQRT(h_eff / global_amax)
                              : dt_max;
        Real dt = dt_v < dt_a ? dt_v : dt_a;
        Real nu_effective = params_.kinematic_viscosity;
        if (params_.turbulence_model ==
            turbulence::TurbulenceModel::SpalartAllmaras) {
            nu_effective += params_.sa_model.eddy_viscosity(params_.sa_nu_tilde);
        } else if (params_.turbulence_model ==
                   turbulence::TurbulenceModel::Ddes) {
            nu_effective += params_.ddes_model.eddy_viscosity(
                params_.sa_nu_tilde, Real(0), params_.sa_wall_distance);
        }
        if (nu_effective > Real(0)) {
            const Real dt_visc =
                params_.cfl * h_eff * h_eff / nu_effective;
            if (dt_visc < dt) dt = dt_visc;
        }
        return dt < dt_max ? dt : dt_max;
    }

private:
    void rebuild_cells() {
        cells_.build(particles_.position, smoothing_length_, particles_.count,
                     domain_, Real(2) * params_.h);
    }

    void compute_density(Real dt) {
        if (params_.density_scheme == math::DensityScheme::Summation ||
            !density_initialized_) {
            compute_density_summation();
            density_initialized_ = true;
            ++density_step_;
            return;
        }
        if (params_.density_scheme == math::DensityScheme::Mixed &&
            density_step_ % 10 == 0) {
            compute_density_summation();
            ++density_step_;
            return;
        }
        compute_density_continuity(dt);
        ++density_step_;
    }

    void compute_density_summation() {
        const Size n = particles_.local_count;
        if (n == 0) return;

        const Vec3View pos = particles_.position;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const IndexView material = particles_.material;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Real h = params_.h;
        const int dimension = params_.dimension;
        const bool ghost_fluid = params_.ghost_fluid_boundary;
        if (smoothing_length_.size() != particles_.count) {
            Backend::resize(smoothing_length_, particles_.count);
            Backend::fill(smoothing_length_, h);
        }
        const RealView smoothing = smoothing_length_;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            const math::CubicSpline kernel(smoothing(i), dimension);
            const Vec3 pi = pos(i);
            Real rho = mass(i) * kernel.value(Real(0));

            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                if (material(i) == material_boundary &&
                    material(jj) == material_boundary) {
                    return;
                }
                if (ghost_fluid && material(jj) == material_boundary &&
                    boundary::on_domain_face(pos(jj), domain, dimension,
                                             Real(1e-6) * h)) {
                    return;
                }
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                const Real hij = Real(0.5) *
                    (smoothing(i) + smoothing(jj));
                const math::CubicSpline pair_kernel(hij, dimension);
                if (rn < pair_kernel.support_radius()) {
                    rho += mass(jj) * pair_kernel.value(rn);
                }
            });
            if (ghost_fluid && material(i) == material_fluid) {
                for (int axis = 0; axis < dimension; ++axis) {
                    if (domain.is_periodic(axis)) continue;
                    for (int side = 0; side < 2; ++side) {
                        const bool upper = side == 1;
                        const Real wall = boundary::component(
                            upper ? domain.upper : domain.lower, axis);
                        const Real inward = upper ? Real(-1) : Real(1);
                        const Real distance =
                            (boundary::component(pi, axis) - wall) * inward;
                        if (distance <= Real(1e-12) ||
                            Real(2) * distance >= kernel.support_radius()) {
                            continue;
                        }
                        rho += mass(i) * kernel.value(Real(2) * distance);
                    }
                }
            }
            density(i) = rho;
        });
    }

    void compute_density_continuity(Real dt) {
        const Size n = particles_.local_count;
        if (n == 0) return;

        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const IndexView material = particles_.material;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Real h = params_.h;
        const Real c0 = params_.c0;
        const Real delta = params_.density_diffusion;
        const Real rho_floor = params_.rho0 * Real(1e-6);
        const int dimension = params_.dimension;
        const bool ghost_fluid = params_.ghost_fluid_boundary;
        const bool mls_correction = params_.mls_correction;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary &&
                !params_.dynamic_boundary_density) {
                return;
            }

            const math::CubicSpline kernel(h, dimension);
            const Vec3 pi = pos(i);
            const Vec3 vi = vel(i);
            Real rate = Real(0);
            Mat3 correction = Mat3::identity();
            if (mls_correction) {
                Mat3 matrix;
                cells.for_neighbors(i, pi, [&](Index j) {
                    const Size jj = Size(j);
                    const Vec3 r = domain.minimum_image(pi - pos(jj));
                    const Real rn = norm(r);
                    if (rn <= Real(1e-12) ||
                        rn >= kernel.support_radius()) return;
                    const Real rhoj =
                        density(jj) > rho_floor ? density(jj) : rho_floor;
                    matrix += Mat3::outer(r, kernel.gradient(r)) *
                              (-(mass(jj) / rhoj));
                });
                if (dimension == 2) matrix.m[2][2] = Real(1);
                correction = matrix.inverse();
            }

            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                if (ghost_fluid && material(jj) == material_boundary &&
                    boundary::on_domain_face(pos(jj), domain, dimension,
                                             Real(1e-6) * h)) {
                    return;
                }
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                if (rn > Real(1e-12) && rn < kernel.support_radius()) {
                    const Vec3 raw_grad = kernel.gradient(r);
                    const Vec3 grad = mls_correction
                                           ? correction * raw_grad
                                           : raw_grad;
                    rate += mass(jj) * dot(vi - vel(jj), grad);
                    rate += math::density_diffusion_pair(
                        density(i), density(jj), mass(jj), r, grad, h, c0,
                        delta);
                }
            });
            if (ghost_fluid && material(i) == material_fluid) {
                for (int axis = 0; axis < dimension; ++axis) {
                    if (domain.is_periodic(axis)) continue;
                    for (int side = 0; side < 2; ++side) {
                        const bool upper = side == 1;
                        const Real wall = boundary::component(
                            upper ? domain.upper : domain.lower, axis);
                        const Real inward = upper ? Real(-1) : Real(1);
                        const Real distance =
                            (boundary::component(pi, axis) - wall) * inward;
                        if (distance <= Real(1e-12) ||
                            Real(2) * distance >= kernel.support_radius()) {
                            continue;
                        }
                        const boundary::GhostState ghost =
                            boundary::mirror_state(
                                pi, vi, density(i), Real(0), mass(i), domain,
                                axis, upper,
                                boundary::GhostVelocityModel::NoSlip);
                        const Vec3 r = pi - ghost.position;
                        const Vec3 raw_grad = kernel.gradient(r);
                        const Vec3 grad = mls_correction
                                               ? correction * raw_grad
                                               : raw_grad;
                        rate += ghost.mass * dot(vi - ghost.velocity, grad);
                        rate += math::density_diffusion_pair(
                            density(i), ghost.density, ghost.mass, r, grad,
                            h, c0, delta);
                    }
                }
            }

            Real rho = density(i) + dt * rate;
            if (rho < rho_floor) rho = rho_floor;
            density(i) = rho;
        });
    }

    void compute_pressure() {
        const Size n = particles_.local_count;
        if (n == 0) return;

        const RealView density = particles_.density;
        const RealView pressure = particles_.pressure;
        const RealView tke = particles_.turbulence_k;
        const RealView epsilon = particles_.turbulence_epsilon;
        const RealView omega = particles_.turbulence_omega;
        const RealView nu_tilde = particles_.turbulence_nu_tilde;
        const IndexView material = particles_.material;
        const Real rho0 = params_.rho0;
        const Real c0 = params_.c0;
        const Real gamma = params_.gamma;
        const bool clamp_negative = params_.clamp_negative_pressure;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            const Real rho = density(i);
            if (material(i) == material_boundary) {
                pressure(i) = boundary_pressure(rho, rho0, c0);
            } else {
                Real p = tait_pressure(rho, rho0, c0, gamma);
                if (clamp_negative && p < Real(0)) p = Real(0);
                pressure(i) = p;
            }
        });
    }

    void extrapolate_pressure() {
        if (!params_.boundary_pressure_extrapolation) return;
        extrapolate_boundary_pressure(particles_, cells_, domain_, params_.h,
                                     params_.dimension);
    }

    void compute_acceleration(bool include_pressure = true) {
        const Size n = particles_.local_count;
        if (n == 0) return;
        if (smoothing_length_.size() != particles_.count) {
            Backend::resize(smoothing_length_, particles_.count);
            Backend::fill(smoothing_length_, params_.h);
        }
        const RealView smoothing = smoothing_length_;

        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const RealView pressure = particles_.pressure;
        const RealView tke = particles_.turbulence_k;
        const RealView epsilon = particles_.turbulence_epsilon;
        const RealView omega = particles_.turbulence_omega;
        const RealView nu_tilde = particles_.turbulence_nu_tilde;
        const IndexView material = particles_.material;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Vec3 gravity = params_.gravity;
        const Real h = params_.h;
        const Real c0 = params_.c0;
        const Real alpha = params_.alpha;
        const Real rho_floor = params_.rho0 * Real(1e-6);
        const int dimension = params_.dimension;
        const math::PressureGradientScheme pressure_scheme =
            params_.pressure_gradient_scheme;
        const bool les_enabled = params_.les_enabled;
        const Real molecular_viscosity = params_.kinematic_viscosity;
        const Real explicit_viscosity =
            params_.implicit_viscosity ? Real(0) : molecular_viscosity;
        const math::ViscosityScheme viscosity_scheme = params_.viscosity_scheme;
        const bool mls_correction = params_.mls_correction;
        const bool ghost_fluid = params_.ghost_fluid_boundary;
        const bool pressure_enabled = include_pressure;
        const boundary::BoundaryConditions boundaries =
            boundary_conditions_;
        const turbulence::SmagorinskyModel les_model = params_.les_model;
        const turbulence::WaleModel wale_model = params_.wale_model;
        const turbulence::DynamicSmagorinskyModel dynamic_model =
            params_.dynamic_model;
        const turbulence::TurbulenceModel turbulence_model =
            params_.turbulence_model;
        const turbulence::SpalartAllmarasModel sa_model = params_.sa_model;
        const turbulence::DdesModel ddes_model = params_.ddes_model;
        const Real sa_nu_tilde = params_.sa_nu_tilde;
        const Real sa_wall_distance = params_.sa_wall_distance;
        const bool turbulence_transport = params_.turbulence_transport;
        const bool wall_function_enabled = params_.wall_function_enabled;
        const boundary::WallFunction wall_function = params_.wall_function;
        if (turbulence_transport &&
            strain_magnitude_.size() != particles_.count) {
            Backend::resize(strain_magnitude_, particles_.count);
        }
        const RealView strain_view = strain_magnitude_;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) {
                acc(i) = Vec3();
                return;
            }

            const math::CubicSpline kernel_i(smoothing(i), dimension);
            const Real les_width = turbulence::les_filter_width(
                les_model.filter_width, kernel_i.support_radius());
            const Vec3 pi = pos(i);
            const Vec3 vi = vel(i);
            const Real rhoi = density(i) > rho_floor ? density(i) : rho_floor;
            const Real pi_p = pressure(i);
            Vec3 a = gravity;
            Real alpha_eff = alpha;

            const bool needs_gradient =
                les_enabled ||
                turbulence_model == turbulence::TurbulenceModel::Smagorinsky ||
                turbulence_model ==
                    turbulence::TurbulenceModel::DynamicSmagorinsky ||
                turbulence_model == turbulence::TurbulenceModel::Wale ||
                turbulence_model == turbulence::TurbulenceModel::SpalartAllmaras ||
                turbulence_model == turbulence::TurbulenceModel::Ddes ||
                turbulence_model == turbulence::TurbulenceModel::KEpsilon ||
                turbulence_model == turbulence::TurbulenceModel::KOmegaSst ||
                turbulence_transport;
            if (needs_gradient) {
                Real gradient[3][3] = {};
                cells.for_neighbors(i, pi, [&](Index j) {
                    const Size jj = Size(j);
                    const Vec3 r = domain.minimum_image(pi - pos(jj));
                    const Real rn = norm(r);
                    const math::CubicSpline kernel_ij(
                        Real(0.5) * (smoothing(i) + smoothing(jj)),
                        dimension);
                    if (rn <= Real(1e-12) ||
                        rn >= kernel_ij.support_radius()) return;

                    const Vec3 grad = kernel_ij.gradient(r);
                    const Real rhoj = density(jj) > rho_floor
                                          ? density(jj)
                                          : rho_floor;
                    const Real factor = mass(jj) / rhoj;
                    const Vec3 dv = vel(jj) - vi;
                    gradient[0][0] += factor * dv.x * grad.x;
                    gradient[0][1] += factor * dv.x * grad.y;
                    gradient[0][2] += factor * dv.x * grad.z;
                    gradient[1][0] += factor * dv.y * grad.x;
                    gradient[1][1] += factor * dv.y * grad.y;
                    gradient[1][2] += factor * dv.y * grad.z;
                    gradient[2][0] += factor * dv.z * grad.x;
                    gradient[2][1] += factor * dv.z * grad.y;
                    gradient[2][2] += factor * dv.z * grad.z;
                });
                if (turbulence_transport) {
                    strain_view(i) = les_model.strain_rate_magnitude(gradient);
                }
                Real nu_t = Real(0);
                if (les_enabled &&
                    turbulence_model == turbulence::TurbulenceModel::Inviscid) {
                    turbulence::SmagorinskyModel model = les_model;
                    model.filter_width = les_width;
                    nu_t = model.turbulent_viscosity(gradient);
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::Smagorinsky) {
                    turbulence::SmagorinskyModel model = les_model;
                    model.filter_width = les_width;
                    nu_t = model.turbulent_viscosity(gradient);
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::Wale) {
                    turbulence::WaleModel model = wale_model;
                    model.filter_width = les_width;
                    nu_t = model.turbulent_viscosity(gradient);
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::DynamicSmagorinsky) {
                    Vec3 filtered_velocity;
                    Mat3 filtered_outer;
                    Real weight_sum = Real(0);
                    cells.for_neighbors(i, pi, [&](Index j) {
                        const Size jj = Size(j);
                        const Vec3 r = domain.minimum_image(pi - pos(jj));
                        const Real rn = norm(r);
                        const math::CubicSpline kernel_ij(
                            Real(0.5) * (smoothing(i) + smoothing(jj)),
                            dimension);
                        if (rn >= kernel_ij.support_radius()) return;
                        const Real rhoj = density(jj) > rho_floor
                                              ? density(jj)
                                              : rho_floor;
                        const Real weight =
                            (mass(jj) / rhoj) * kernel_ij.value(rn);
                        filtered_velocity += weight * vel(jj);
                        filtered_outer +=
                            Mat3::outer(vel(jj), vel(jj)) * weight;
                        weight_sum += weight;
                    });
                    if (weight_sum > Real(0)) {
                        const Real inv_weight = Real(1) / weight_sum;
                        filtered_velocity *= inv_weight;
                        filtered_outer = filtered_outer * inv_weight;
                    }
                    const Mat3 resolved_outer =
                        Mat3::outer(filtered_velocity, filtered_velocity);
                    Real leonard[3][3];
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            leonard[a][b] = filtered_outer.m[a][b] -
                                            resolved_outer.m[a][b];
                        }
                    }
                    turbulence::DynamicSmagorinskyModel model =
                        dynamic_model;
                    model.filter_width = les_width;
                    const Real coefficient = model.coefficient(
                        leonard, gradient, gradient);
                    nu_t = model.turbulent_viscosity(gradient, coefficient);
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::SpalartAllmaras) {
                    nu_t = sa_model.eddy_viscosity(sa_nu_tilde);
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::Ddes) {
                    const Real strain =
                        les_model.strain_rate_magnitude(gradient);
                    nu_t = ddes_model.eddy_viscosity(
                        sa_nu_tilde, strain, sa_wall_distance);
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::KEpsilon) {
                    const Real kk = tke(i) > Real(1e-8) ? tke(i) : Real(1e-8);
                    const Real ee =
                        epsilon(i) > Real(1e-10) ? epsilon(i) : Real(1e-10);
                    nu_t = Real(0.09) * kk * kk / ee;
                } else if (turbulence_model ==
                           turbulence::TurbulenceModel::KOmegaSst) {
                    const Real kk = tke(i) > Real(1e-8) ? tke(i) : Real(1e-8);
                    const Real oo = omega(i) > Real(1e-8) ? omega(i) : Real(1e-8);
                    nu_t = kk / oo;
                }
                alpha_eff += Real(2) * nu_t / (c0 * h);
            }

            Mat3 correction = Mat3::identity();
            if (mls_correction) {
                Mat3 matrix;
                cells.for_neighbors(i, pi, [&](Index j) {
                    const Size jj = Size(j);
                    const Vec3 r = domain.minimum_image(pi - pos(jj));
                    const Real rn = norm(r);
                    const math::CubicSpline kernel_ij(
                        Real(0.5) * (smoothing(i) + smoothing(jj)),
                        dimension);
                    if (rn <= Real(1e-12) ||
                        rn >= kernel_ij.support_radius()) return;
                    const Real rhoj = density(jj) > rho_floor ? density(jj) : rho_floor;
                    matrix += Mat3::outer(r, kernel_ij.gradient(r)) *
                              (-(mass(jj) / rhoj));
                });
                if (dimension == 2) matrix.m[2][2] = Real(1);
                correction = matrix.inverse();
            }

            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                if (ghost_fluid && material(jj) == material_boundary &&
                    boundary::on_domain_face(pos(jj), domain, dimension,
                                             Real(1e-6) * h)) {
                    return;
                }
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                const math::CubicSpline kernel_ij(
                    Real(0.5) * (smoothing(i) + smoothing(jj)),
                    dimension);
                if (rn <= Real(1e-12) ||
                    rn >= kernel_ij.support_radius()) return;

                const Vec3 raw_grad = kernel_ij.gradient(r);
                const Vec3 grad = mls_correction ? correction * raw_grad : raw_grad;
                const Real rhoj = density(jj) > rho_floor ? density(jj) : rho_floor;
                const Real pj = pressure(jj);

                Real viscosity = Real(0);
                const Vec3 vij = vi - vel(jj);
                const Real vr = dot(vij, r);
                if (vr < Real(0)) {
                    const Real mu = h * vr / (rn * rn + Real(0.01) * h * h);
                    viscosity = -alpha_eff * c0 * mu / (Real(0.5) * (rhoi + rhoj));
                }

                Real pressure_term = Real(0);
                if (pressure_enabled) {
                    if (pressure_scheme ==
                        math::PressureGradientScheme::Symmetric) {
                        pressure_term =
                            pi_p / (rhoi * rhoi) + pj / (rhoj * rhoj);
                    } else if (pressure_scheme ==
                               math::PressureGradientScheme::Monaghan) {
                        pressure_term = (pi_p + pj) / (rhoi * rhoj);
                    } else {
                        const Real vdot = dot(vij, r) / (rn + Real(1e-30));
                        Real p_star = Real(0.5) * (pi_p + pj) +
                                      Real(0.25) * (rhoi + rhoj) * c0 * vdot;
                        if (p_star < Real(0)) p_star = Real(0);
                        pressure_term = Real(2) * p_star / (rhoi * rhoj);
                    }
                }
                const Real term = pressure_term + viscosity;
                a -= grad * (mass(jj) * term);

                if (explicit_viscosity > Real(0)) {
                    const Real mu_i = explicit_viscosity * rhoi;
                    const Real mu_j = explicit_viscosity * rhoj;
                    const Real coefficient = math::viscosity_pair_coefficient(
                        viscosity_scheme, r, grad, mass(jj), rhoi, rhoj,
                        mu_i, mu_j, h);
                    a += (vi - vel(jj)) * coefficient;
                }
                if (wall_function_enabled && molecular_viscosity > Real(0) &&
                    material(jj) == material_boundary) {
                    const Vec3 relative = vi - vel(jj);
                    const Vec3 normal = rn > Real(1e-12) ? r / rn : Vec3();
                    const Vec3 tangential =
                        relative - normal * dot(relative, normal);
                    const Real speed = norm(tangential);
                    if (speed > Real(1e-12)) {
                        const Real u_tau =
                            SPH_SQRT(molecular_viscosity * speed / rn);
                        const Real nu_wall = wall_function.eddy_viscosity(
                            rn, u_tau, molecular_viscosity);
                        if (nu_wall > Real(0)) {
                            const Real mu_wall = nu_wall * rhoi;
                            const Real coefficient =
                                math::viscosity_pair_coefficient(
                                    viscosity_scheme, r, grad, mass(jj), rhoi,
                                    rhoj, mu_wall, mu_wall, h);
                            a += tangential * coefficient;
                        }
                    }
                }
            });

            if (ghost_fluid && material(i) == material_fluid) {
                for (int axis = 0; axis < dimension; ++axis) {
                    if (domain.is_periodic(axis)) continue;
                    for (int side = 0; side < 2; ++side) {
                        const bool upper = side == 1;
                        const Real wall = boundary::component(
                            upper ? domain.upper : domain.lower, axis);
                        const Real inward = upper ? Real(-1) : Real(1);
                        const Real distance =
                            (boundary::component(pi, axis) - wall) * inward;
                        if (distance <= Real(1e-12) ||
                            Real(2) * distance >= kernel_i.support_radius()) {
                            continue;
                        }
                        const boundary::FaceBoundary face =
                            boundaries.face(axis, upper);
                        const boundary::GhostVelocityModel model =
                            face.kind == boundary::BoundaryKind::SlipWall
                                ? boundary::GhostVelocityModel::FreeSlip
                                : boundary::GhostVelocityModel::NoSlip;
                        const boundary::GhostState ghost =
                            boundary::mirror_state(
                                pi, vi, rhoi, pi_p, mass(i), domain, axis,
                                upper, model);
                        const Vec3 r = pi - ghost.position;
                        const Real rn = norm(r);
                        if (rn <= Real(1e-12) ||
                            rn >= kernel_i.support_radius()) {
                            continue;
                        }
                        const Vec3 raw_grad = kernel_i.gradient(r);
                        const Vec3 grad = mls_correction
                                              ? correction * raw_grad
                                              : raw_grad;
                        const Real rhoj = ghost.density > rho_floor
                                              ? ghost.density
                                              : rho_floor;
                        const Real pj = ghost.pressure;

                        Real viscosity = Real(0);
                        const Vec3 vij = vi - ghost.velocity;
                        const Real vr = dot(vij, r);
                        if (vr < Real(0)) {
                            const Real mu =
                                h * vr / (rn * rn + Real(0.01) * h * h);
                            viscosity = -alpha_eff * c0 * mu /
                                        (Real(0.5) * (rhoi + rhoj));
                        }

                        Real pressure_term = Real(0);
                        if (pressure_enabled) {
                            if (pressure_scheme ==
                                math::PressureGradientScheme::Symmetric) {
                                pressure_term =
                                    pi_p / (rhoi * rhoi) + pj / (rhoj * rhoj);
                            } else if (pressure_scheme ==
                                       math::PressureGradientScheme::Monaghan) {
                                pressure_term = (pi_p + pj) / (rhoi * rhoj);
                            } else {
                                const Real vdot =
                                    dot(vij, r) / (rn + Real(1e-30));
                                Real p_star = Real(0.5) * (pi_p + pj) +
                                              Real(0.25) * (rhoi + rhoj) * c0 *
                                                  vdot;
                                if (p_star < Real(0)) p_star = Real(0);
                                pressure_term =
                                    Real(2) * p_star / (rhoi * rhoj);
                            }
                        }
                        a -= grad * (ghost.mass * (pressure_term + viscosity));

                        if (explicit_viscosity > Real(0)) {
                            const Real mu_i = explicit_viscosity * rhoi;
                            const Real mu_j = explicit_viscosity * rhoj;
                            const Real coefficient =
                                math::viscosity_pair_coefficient(
                                    viscosity_scheme, r, grad, ghost.mass,
                                    rhoi, rhoj, mu_i, mu_j, h);
                            a += (vi - ghost.velocity) * coefficient;
                        }
                    }
                }
            }

            acc(i) = a;
        });
    }

    void step_symplectic_euler(Real dt) {
        rebuild_cells();
        compute_density(dt);
        if (params_.dg_density_filter) apply_dg_density_filter(dt);
        compute_pressure();
        extrapolate_pressure();
        compute_acceleration();
        integrate(dt);
        finish_step(dt);
    }

    void step_velocity_verlet(Real dt) {
        rebuild_cells();
        compute_density(dt);
        if (params_.dg_density_filter) apply_dg_density_filter(dt);
        compute_pressure();
        extrapolate_pressure();
        compute_acceleration();
        integrate_half_kick_and_drift(dt);
        // Re-evaluate forces at the new positions.  A zero density step keeps a
        // continuity update from advancing twice; summation density is still
        // recomputed from the new positions.
        rebuild_cells();
        compute_density(Real(0));
        compute_pressure();
        extrapolate_pressure();
        compute_acceleration();
        integrate_half_kick(dt);
        finish_step(dt);
    }

    void finish_step(Real dt) {
        if (params_.implicit_viscosity && params_.kinematic_viscosity > Real(0)) {
            const ImplicitViscousResult result = implicit_viscous_step(
                particles_, cells_, domain_, params_.kinematic_viscosity,
                params_.h, params_.dimension, dt, params_.viscosity_scheme,
                params_.implicit_viscosity_solver,
                params_.implicit_viscosity_preconditioner,
                params_.implicit_viscosity_options);
            if (!result.converged()) {
                throw std::runtime_error(
                    "implicit viscous solve did not converge");
            }
        }
        if (params_.implicit_pressure) {
            const PressureProjectionResult projection =
                implicit_pressure_projection(
                    particles_, cells_, domain_, params_.h, params_.dimension,
                    params_.rho0, dt, params_.implicit_pressure_solver,
                    params_.implicit_pressure_preconditioner,
                    params_.implicit_pressure_options);
            last_projection_ = projection;
        if (!projection.converged) {
                throw std::runtime_error(
                    "implicit pressure projection did not converge");
            }
        }
        if (params_.turbulence_transport) update_turbulence(dt);
        apply_xsph(params_.xsph_strength);
        apply_particle_shifting(params_.particle_shifting);
        apply_minimum_separation(params_.minimum_separation);
        apply_outlet_sponge(dt);
        enforce_domain();
    }

    void integrate_half_kick_and_drift(Real dt) {
        const Size n = particles_.local_count;
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;
        const IndexView material = particles_.material;
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            vel(i) = vel(i) + acc(i) * (Real(0.5) * dt);
            pos(i) = pos(i) + vel(i) * dt;
        });
    }

    void integrate_half_kick(Real dt) {
        const Size n = particles_.local_count;
        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;
        const IndexView material = particles_.material;
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            vel(i) = vel(i) + acc(i) * (Real(0.5) * dt);
        });
    }
    void integrate(Real dt) {
        const Size n = particles_.local_count;
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;
        const IndexView material = particles_.material;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            const Vec3 v = vel(i) + acc(i) * dt;
            vel(i) = v;
            pos(i) = pos(i) + v * dt;
        });
    }

    // XSPH velocity smoothing: damp sub-resolution velocity noise without
    // changing the projected mean flow.
    void apply_xsph(Real strength) {
        if (!(strength > Real(0))) return;
        const Size n = particles_.local_count;
        if (n == 0) return;
        if (smoothing_length_.size() != particles_.count) {
            Backend::resize(smoothing_length_, particles_.count);
            Backend::fill(smoothing_length_, params_.h);
        }
        const RealView smoothing = smoothing_length_;
        if (velocity_delta_.size() != particles_.count) {
            Backend::resize(velocity_delta_, particles_.count);
        }
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const IndexView material = particles_.material;
        const Vec3View delta = velocity_delta_;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Real rho_floor = params_.rho0 * Real(1e-6);
        const int dimension = params_.dimension;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) {
                delta(i) = Vec3();
                return;
            }
            const Vec3 pi = pos(i);
            const Vec3 vi = vel(i);
            Vec3 value;
            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                if (jj == i || jj >= n) return;
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                const math::CubicSpline kernel_ij(
                    Real(0.5) * (smoothing(i) + smoothing(jj)),
                    dimension);
                if (rn <= Real(1e-12) ||
                    rn >= kernel_ij.support_radius()) return;
                const Real rhoj = density(jj) > rho_floor ? density(jj) : rho_floor;
                value += (vel(jj) - vi) *
                    ((mass(jj) / rhoj) * kernel_ij.value(rn));
            });
            delta(i) = value;
        });
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            vel(i) += strength * delta(i);
        });
    }
    // Shift particles down the SPH concentration gradient.  This regularizes
    // particle clustering in long incompressible runs while leaving boundary
    // particles fixed.
    void apply_particle_shifting(Real strength) {
        if (!(strength > Real(0))) return;
        const Size n = particles_.local_count;
        if (n == 0) return;
        if (smoothing_length_.size() != particles_.count) {
            Backend::resize(smoothing_length_, particles_.count);
            Backend::fill(smoothing_length_, params_.h);
        }
        const RealView smoothing = smoothing_length_;
        if (position_delta_.size() != particles_.count) {
            Backend::resize(position_delta_, particles_.count);
        }
        const Vec3View pos = particles_.position;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const IndexView material = particles_.material;
        const Vec3View delta = position_delta_;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Real rho_floor = params_.rho0 * Real(1e-6);
        const int dimension = params_.dimension;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) {
                delta(i) = Vec3();
                return;
            }
            const Vec3 pi = pos(i);
            Vec3 gradient;
            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                if (jj == i || jj >= n) return;
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                const math::CubicSpline kernel_ij(
                    Real(0.5) * (smoothing(i) + smoothing(jj)),
                    dimension);
                if (rn <= Real(1e-12) ||
                    rn >= kernel_ij.support_radius()) return;
                const Real rhoj = density(jj) > rho_floor ? density(jj) : rho_floor;
                gradient += kernel_ij.gradient(r) * (mass(jj) / rhoj);
            });
            Vec3 shift = gradient * (-strength * smoothing(i) * smoothing(i));
            const Real limit = Real(0.1) * smoothing(i);
            const Real length = norm(shift);
            if (length > limit) shift *= limit / length;
            delta(i) = shift;
        });
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            pos(i) += delta(i);
        });
    }
    void apply_minimum_separation(Real min_distance) {
        if (!(min_distance > Real(0))) return;
        const Size n = particles_.local_count;
        if (n == 0) return;
        if (position_delta_.size() != particles_.count) {
            Backend::resize(position_delta_, particles_.count);
        }
        const Vec3View pos = particles_.position;
        const IndexView material = particles_.material;
        const Vec3View delta = position_delta_;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) {
                delta(i) = Vec3();
                return;
            }
            const Vec3 pi = pos(i);
            Vec3 correction;
            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                if (jj == i || jj >= n) return;
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                if (rn >= min_distance) return;
                Vec3 dir = rn > Real(1e-12) ? r / rn : Vec3(Real(1), Real(0), Real(0));
                const Real overlap = min_distance - rn;
                const Real share = material(jj) == material_boundary
                                      ? Real(1)
                                      : Real(0.5);
                correction += dir * (share * overlap);
            });
            const Real limit = Real(0.25) * min_distance;
            const Real length = norm(correction);
            if (length > limit) correction *= limit / length;
            delta(i) = correction;
        });
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            pos(i) += delta(i);
        });
    }
    void update_turbulence(Real dt) {
        const Size n = particles_.local_count;
        if (n == 0) return;
        if (smoothing_length_.size() != particles_.count) {
            Backend::resize(smoothing_length_, particles_.count);
            Backend::fill(smoothing_length_, params_.h);
        }
        const RealView smoothing = smoothing_length_;
        const Vec3View pos = particles_.position;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const RealView tke = particles_.turbulence_k;
        const RealView epsilon = particles_.turbulence_epsilon;
        const RealView omega = particles_.turbulence_omega;
        const RealView nu_tilde = particles_.turbulence_nu_tilde;
        const IndexView material = particles_.material;
        const RealView strain = strain_magnitude_;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const int dimension = params_.dimension;
        const Real molecular = params_.kinematic_viscosity;
        const Real sigma_k = params_.turbulence_sigma_k;
        const Real sigma_e = params_.turbulence_sigma_epsilon;
        const Real sigma_o = params_.turbulence_sigma_omega;
        const Real sigma_n = params_.turbulence_sigma_nu;
        const Real rho_floor = params_.rho0 * Real(1e-6);
        const turbulence::TurbulenceModel model = params_.turbulence_model;
        const turbulence::SpalartAllmarasModel sa = params_.sa_model;
        const turbulence::DdesModel ddes = params_.ddes_model;
        const Real wall_distance = params_.sa_wall_distance;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            const Vec3 pi = pos(i);
            Real kk = tke(i) > Real(1e-8) ? tke(i) : Real(1e-8);
            Real ee = epsilon(i) > Real(1e-10) ? epsilon(i) : Real(1e-10);
            Real oo = omega(i) > Real(1e-8) ? omega(i) : Real(1e-8);
            Real nt = nu_tilde(i) > Real(0) ? nu_tilde(i) : Real(0);
            const Real s = strain(i);

            Real nut = Real(0);
            if (model == turbulence::TurbulenceModel::KEpsilon) {
                nut = Real(0.09) * kk * kk / ee;
            } else if (model == turbulence::TurbulenceModel::KOmegaSst) {
                nut = kk / oo;
            } else if (model == turbulence::TurbulenceModel::SpalartAllmaras) {
                nut = sa.eddy_viscosity(nt);
            } else if (model == turbulence::TurbulenceModel::Ddes) {
                nut = ddes.eddy_viscosity(nt, s, wall_distance);
            }

            const Real production = Real(2) * nut * s * s;
            Real source_k = Real(0);
            Real source_e = Real(0);
            Real source_o = Real(0);
            Real source_n = Real(0);
            if (model == turbulence::TurbulenceModel::KEpsilon) {
                source_k = production - ee;
                source_e = Real(1.44) * (ee / kk) * production -
                           Real(1.92) * ee * ee / kk;
            } else if (model == turbulence::TurbulenceModel::KOmegaSst) {
                source_k = production - Real(0.09) * kk * oo;
                source_o = Real(0.52) * (oo / kk) * production -
                           Real(0.075) * oo * oo;
            } else if (model == turbulence::TurbulenceModel::SpalartAllmaras ||
                       model == turbulence::TurbulenceModel::Ddes) {
                source_n = sa.production(nt, s) - sa.destruction(nt, wall_distance);
            }

            const Real gamma_k = molecular + nut / sigma_k;
            const Real gamma_e = molecular + nut / sigma_e;
            const Real gamma_o = molecular + nut / sigma_o;
            const Real gamma_n = molecular + nut / sigma_n;
            Real diffusion_k = Real(0);
            Real diffusion_e = Real(0);
            Real diffusion_o = Real(0);
            Real diffusion_n = Real(0);
            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                const Real hij = Real(0.5) *
                    (smoothing(i) + smoothing(jj));
                const math::CubicSpline kernel_ij(hij, dimension);
                if (rn <= Real(1e-12) ||
                    rn >= kernel_ij.support_radius()) return;
                const Vec3 grad = kernel_ij.gradient(r);
                const Real rhoj = density(jj) > rho_floor ? density(jj) : rho_floor;
                const Real volume = mass(jj) / rhoj;
                const Real laplace =
                    dot(r, grad) / (rn * rn + Real(0.01) * hij * hij);
                diffusion_k += volume * gamma_k * (kk - tke(jj)) * laplace;
                diffusion_e += volume * gamma_e * (ee - epsilon(jj)) * laplace;
                diffusion_o += volume * gamma_o * (oo - omega(jj)) * laplace;
                diffusion_n += volume * gamma_n * (nt - nu_tilde(jj)) * laplace;
            });

            tke(i) = kk + dt * (source_k + diffusion_k);
            epsilon(i) = ee + dt * (source_e + diffusion_e);
            omega(i) = oo + dt * (source_o + diffusion_o);
            nu_tilde(i) = nt + dt * (source_n + diffusion_n);
            if (tke(i) < Real(1e-8)) tke(i) = Real(1e-8);
            if (epsilon(i) < Real(1e-10)) epsilon(i) = Real(1e-10);
            if (omega(i) < Real(1e-8)) omega(i) = Real(1e-8);
            if (nu_tilde(i) < Real(0)) nu_tilde(i) = Real(0);
        });
    }
    void enforce_domain() {
        const Size n = particles_.local_count;
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const RealView density = particles_.density;
        const RealView pressure = particles_.pressure;
        const IndexView material = particles_.material;
        const Domain domain = domain_;
        const boundary::BoundaryConditions bc = boundary_conditions_;
        const bool recycle_outflow = params_.recycle_outflow;
        const Real rho0 = params_.rho0;
        const Real h = params_.h;
        Real ramp = Real(1);
        if (params_.inlet_ramp_time > Real(0)) {
            ramp = elapsed_time_ / params_.inlet_ramp_time;
            if (ramp > Real(1)) ramp = Real(1);
        }
        boundary::FaceBoundary x_min = bc.x_min;
        boundary::FaceBoundary x_max = bc.x_max;
        boundary::FaceBoundary y_min = bc.y_min;
        boundary::FaceBoundary y_max = bc.y_max;
        boundary::FaceBoundary z_min = bc.z_min;
        boundary::FaceBoundary z_max = bc.z_max;
        if (x_min.kind == boundary::BoundaryKind::Inlet ||
            x_min.kind == boundary::BoundaryKind::FarField) x_min.velocity *= ramp;
        if (x_max.kind == boundary::BoundaryKind::Inlet ||
            x_max.kind == boundary::BoundaryKind::FarField) x_max.velocity *= ramp;
        if (y_min.kind == boundary::BoundaryKind::Inlet ||
            y_min.kind == boundary::BoundaryKind::FarField) y_min.velocity *= ramp;
        if (y_max.kind == boundary::BoundaryKind::Inlet ||
            y_max.kind == boundary::BoundaryKind::FarField) y_max.velocity *= ramp;
        if (z_min.kind == boundary::BoundaryKind::Inlet ||
            z_min.kind == boundary::BoundaryKind::FarField) z_min.velocity *= ramp;
        if (z_max.kind == boundary::BoundaryKind::Inlet ||
            z_max.kind == boundary::BoundaryKind::FarField) z_max.velocity *= ramp;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;

            Vec3 p = domain.wrap(pos(i));
            Vec3 v = vel(i);
            bool recycled = false;

            if (domain.axis_active(0) && !domain.is_periodic(0)) {
                const bool can_recycle_x =
                    recycle_outflow &&
                    (x_max.kind == boundary::BoundaryKind::Outlet ||
                     x_max.kind == boundary::BoundaryKind::FarField) &&
                    (x_min.kind == boundary::BoundaryKind::Inlet ||
                     x_min.kind == boundary::BoundaryKind::FarField);
                if (can_recycle_x && p.x > domain.upper.x) {
                    p.x = domain.lower.x + h;
                    v = x_min.velocity;
                    recycled = true;
                } else {
                    boundary::apply_face_boundary(p.x, v, 0, domain.lower.x,
                                                  Real(-1), x_min);
                    boundary::apply_face_boundary(p.x, v, 0, domain.upper.x,
                                                  Real(1), x_max);
                }
            }
            if (domain.axis_active(1) && !domain.is_periodic(1)) {
                const bool can_recycle_y =
                    recycle_outflow &&
                    y_min.kind == boundary::BoundaryKind::FarField &&
                    y_max.kind == boundary::BoundaryKind::FarField;
                if (can_recycle_y && p.y > domain.upper.y) {
                    p.y = domain.lower.y + h;
                    v = y_min.velocity;
                    recycled = true;
                } else if (can_recycle_y && p.y < domain.lower.y) {
                    p.y = domain.upper.y - h;
                    v = y_max.velocity;
                    recycled = true;
                } else {
                    boundary::apply_face_boundary(p.y, v, 1, domain.lower.y,
                                                  Real(-1), y_min);
                    boundary::apply_face_boundary(p.y, v, 1, domain.upper.y,
                                                  Real(1), y_max);
                }
            }
            if (domain.axis_active(2) && !domain.is_periodic(2)) {
                boundary::apply_face_boundary(p.z, v, 2, domain.lower.z,
                                              Real(-1), z_min);
                boundary::apply_face_boundary(p.z, v, 2, domain.upper.z,
                                              Real(1), z_max);
            }

            if (recycled) {
                density(i) = rho0;
                pressure(i) = Real(0);
            }
            pos(i) = p;
            vel(i) = v;
        });
    }

    Domain domain_;
    Params params_;
    const comm::Comm* communicator_;
    boundary::BoundaryConditions boundary_conditions_;
    bool density_initialized_;
    int density_step_;
    ParticleSet<Backend> particles_;
    neighbor::CellList<Backend> cells_;
    RealView strain_magnitude_;
    RealView smoothing_length_;
    Vec3View velocity_delta_;
    Vec3View position_delta_;
    PressureProjectionResult last_projection_;
    Real elapsed_time_ = Real(0);
};

} // namespace physics
} // namespace sph
