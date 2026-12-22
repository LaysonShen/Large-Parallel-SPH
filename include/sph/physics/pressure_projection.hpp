#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/boundary/boundary_conditions.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/linalg/iterative_solver.hpp"
#include "sph/linalg/sparse_matrix.hpp"
#include "sph/math/kernel.hpp"
#include "sph/neighbor/cell_list.hpp"

namespace sph {
namespace physics {

struct PressureProjectionResult {
    int iterations;
    Real residual_norm;
    bool converged;
    Real max_density_error;
    Real max_divergence_before;
    Real max_divergence_after;
    Real max_velocity_change;
    Real pressure_min;
    Real pressure_max;
    Vec3 body_force;
    Vec3 body_moment;
    Real circulation;

    PressureProjectionResult()
        : iterations(0), residual_norm(Real(0)), converged(false),
          max_density_error(Real(0)), max_divergence_before(Real(0)),
          max_divergence_after(Real(0)), max_velocity_change(Real(0)),
          pressure_min(Real(0)),
          pressure_max(Real(0)), body_force(), body_moment(),
          circulation(Real(0)) {}
};

// Density-invariance pressure projection.  The SPH pressure Laplacian is
// assembled on the host, a correction pressure is solved with the configured
// Krylov method, and the particle velocities are corrected by -dt/rho0 grad(p).
// Wall neighbours use a homogeneous Neumann condition; uncompressed particles
// are treated as a p=0 free surface.
template <class Backend>
PressureProjectionResult implicit_pressure_projection(
        ParticleSet<Backend>& particles, const neighbor::CellList<Backend>& cells,
        const Domain& domain, Real h, int dimension, Real rho0, Real dt,
        linalg::SolverKind solver_kind = linalg::SolverKind::BiCGSTAB,
        linalg::PreconditionerKind preconditioner =
            linalg::PreconditionerKind::IluZero,
        const linalg::SolverOptions& options = linalg::SolverOptions(),
        Real relaxation = Real(1), Index kutta_upper = Index(-1),
        Index kutta_lower = Index(-1),
        const std::vector<Vec3>* kutta_mode = nullptr,
        Real kutta_penalty = Real(0)) {
    PressureProjectionResult result;
    const Size n = particles.local_count;
    if (n == 0 || !(dt > Real(0)) || !(rho0 > Real(0))) return result;
    if (!(relaxation > Real(0))) relaxation = Real(1);
    if (relaxation > Real(1)) relaxation = Real(1);
    const bool kutta_indices =
        kutta_upper >= 0 && kutta_lower >= 0 &&
        static_cast<Size>(kutta_upper) < n &&
        static_cast<Size>(kutta_lower) < n &&
        kutta_upper != kutta_lower;
    const bool kutta_mode_valid =
        kutta_mode != nullptr && kutta_mode->size() == n;
    const bool kutta =
        kutta_indices && (kutta_mode_valid || kutta_penalty > Real(0));

    neighbor::HostCellList host_cells(cells);
    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::RealView mass_view = particles.mass;
    typename ParticleSet<Backend>::RealView density_view = particles.density;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    backend::HostBuffer<Backend, Vec3> position(position_view, false);
    backend::HostBuffer<Backend, Vec3> velocity(velocity_view, true);
    backend::HostBuffer<Backend, Real> mass(mass_view, false);
    backend::HostBuffer<Backend, Real> density(density_view, false);
    backend::HostBuffer<Backend, Index> material(material_view, false);

    const math::CubicSpline kernel(h, dimension);
    const Real rho_floor = Real(1e-6);
    std::vector<Real> local_density(n, Real(0));
    for (Size i = 0; i < n; ++i) {
        const Vec3 pi = position[i];
        Real value = mass[i] * kernel.value(Real(0));
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j == i) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn < kernel.support_radius()) value += mass[j] * kernel.value(rn);
        });
        local_density[i] = value > rho_floor ? value : rho_floor;
    }

    linalg::SparseMatrixBuilder builder(static_cast<Index>(n),
                                       static_cast<Index>(n));
    std::vector<Real> rhs(n, Real(0));
    std::vector<Real> kutta_column(n, Real(0));
    std::vector<bool> active(n, false);
    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) {
            builder.add(static_cast<Index>(i), static_cast<Index>(i), Real(1));
            continue;
        }
        const Real error = local_density[i] - rho0;
        if (error > result.max_density_error) result.max_density_error = error;
        if (error <= Real(0)) {
            builder.add(static_cast<Index>(i), static_cast<Index>(i), Real(1));
            continue;
        }

        const Vec3 pi = position[i];
        Real diagonal = Real(0);
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j == i || j >= n) return;
            if (material[j] == material_boundary) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= kernel.support_radius()) return;
            const Vec3 grad = kernel.gradient(r);
            const Real volume_j = mass[j] / local_density[j];
            const Real coefficient =
                Real(2) * volume_j * dot(r, grad) /
                (dot(r, r) + Real(0.01) * h * h);
            builder.add(static_cast<Index>(i), static_cast<Index>(j),
                        coefficient);
            diagonal -= coefficient;
        });
        if (diagonal <= Real(0)) {
            builder.add(static_cast<Index>(i), static_cast<Index>(i), Real(1));
            continue;
        }
        builder.add(static_cast<Index>(i), static_cast<Index>(i),
                    diagonal + Real(1e-10) * diagonal);
        active[i] = true;
        rhs[i] = rho0 * error / (dt * dt);
    }

    Size active_count = 0;
    Real rhs_mean = Real(0);
    for (Size i = 0; i < n; ++i) {
        if (!active[i]) continue;
        ++active_count;
        rhs_mean += rhs[i];
    }
    if (active_count > 0) {
        rhs_mean /= static_cast<Real>(active_count);
        for (Size i = 0; i < n; ++i) {
            if (active[i]) rhs[i] -= rhs_mean;
        }
    }

    const Eigen::SparseMatrix<Real> matrix = builder.compressed();
    std::vector<Real> pressure;
    const linalg::SolverResult solved = linalg::solve_sparse(
        matrix, rhs, pressure, solver_kind, preconditioner, options);
    if (active_count > 0) {
        Real pressure_mean = Real(0);
        for (Size i = 0; i < n; ++i) {
            if (active[i]) pressure_mean += pressure[i];
        }
        pressure_mean /= static_cast<Real>(active_count);
        for (Size i = 0; i < n; ++i) {
            if (active[i]) pressure[i] -= pressure_mean;
        }
    }
    result.iterations = solved.iterations;
    result.residual_norm = solved.residual_norm;
    result.converged = solved.converged;

    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) continue;
        const Vec3 pi = position[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j <= i || j >= n) return;
            if (material[j] == material_boundary) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= kernel.support_radius()) return;
            const Real coefficient = (dt / rho0) * mass[i] * mass[j] *
                                     (pressure[j] - pressure[i]);
            const Vec3 impulse = kernel.gradient(r) * coefficient;
            velocity[i] -= impulse / mass[i];
            velocity[j] += impulse / mass[j];
        });
    }    return result;
}

namespace detail {

// 0: homogeneous Neumann (walls, inlets), 1: homogeneous Dirichlet
// (outlet/far-field/open faces).  Obstacle boundary particles are walls.
inline int pressure_boundary_mode(
        const Vec3& p, const Domain& domain, int dimension,
        const boundary::BoundaryConditions& boundaries, Real tolerance) {
    bool on_face = false;
    bool dirichlet = false;
    for (int axis = 0; axis < dimension; ++axis) {
        if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
        const Real coordinate = boundary::component(p, axis);
        for (int side = 0; side < 2; ++side) {
            const bool upper = side == 1;
            const Real wall = boundary::component(
                upper ? domain.upper : domain.lower, axis);
            if (std::fabs(coordinate - wall) > tolerance) continue;
            on_face = true;
            const boundary::BoundaryKind kind =
                boundaries.face(axis, upper).kind;
            if (kind == boundary::BoundaryKind::Outlet ||
                kind == boundary::BoundaryKind::FarField ||
                kind == boundary::BoundaryKind::Open) {
                dirichlet = true;
            }
        }
    }
    (void)on_face;
    return dirichlet ? 1 : 0;
}

} // namespace detail

// Divergence-based incompressible SPH projection:
//   M p = -(rho0/dt) div(v*),  M = -Laplacian_SPH,
//   v = v* - (dt/rho0) grad_SPH(p).
// Wall and inlet faces use homogeneous Neumann pressure; outlet, far-field
// and open faces use homogeneous Dirichlet pressure.  When requested, the
// particle positions are advanced with the same velocity correction so the
// advected configuration remains consistent with the projected velocity.
template <class Backend>
PressureProjectionResult incompressible_pressure_projection(
        ParticleSet<Backend>& particles, const neighbor::CellList<Backend>& cells,
        const Domain& domain, Real h, int dimension, Real rho0, Real dt,
        const boundary::BoundaryConditions& boundaries,
        bool correct_positions = false,
        linalg::SolverKind solver_kind = linalg::SolverKind::BiCGSTAB,
        linalg::PreconditionerKind preconditioner =
            linalg::PreconditionerKind::IluZero,
        const linalg::SolverOptions& options = linalg::SolverOptions(),
        Real relaxation = Real(1), Index kutta_upper = Index(-1),
        Index kutta_lower = Index(-1),
        const std::vector<Vec3>* kutta_mode = nullptr,
        Real kutta_penalty = Real(0)) {
    PressureProjectionResult result;
    const Size n = particles.local_count;
    if (n == 0 || !(dt > Real(0)) || !(rho0 > Real(0))) return result;
    if (!(relaxation > Real(0))) relaxation = Real(1);
    if (relaxation > Real(1)) relaxation = Real(1);
    const bool kutta_indices =
        kutta_upper >= 0 && kutta_lower >= 0 &&
        static_cast<Size>(kutta_upper) < n &&
        static_cast<Size>(kutta_lower) < n &&
        kutta_upper != kutta_lower;
    const bool kutta_mode_valid =
        kutta_mode != nullptr && kutta_mode->size() == n;
    const bool kutta =
        kutta_indices && (kutta_mode_valid || kutta_penalty > Real(0));

    neighbor::HostCellList host_cells(cells);
    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::RealView mass_view = particles.mass;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    backend::HostBuffer<Backend, Vec3> position(position_view, correct_positions);
    backend::HostBuffer<Backend, Vec3> velocity(velocity_view, true);
    backend::HostBuffer<Backend, Real> mass(mass_view, false);
    backend::HostBuffer<Backend, Real> pressure(pressure_view, true);
    backend::HostBuffer<Backend, Index> material(material_view, false);

    const math::CubicSpline kernel(h, dimension);
    const Real support = kernel.support_radius();
    const Real epsilon = Real(0.01) * h * h;
    const Real wall_tolerance = Real(1e-6) * h;

    std::vector<Real> volume(n, Real(0));
    std::vector<int> boundary_mode(n, 0);
    for (Size i = 0; i < n; ++i) {
        volume[i] = mass[i] / rho0;
        if (material[i] == material_boundary) {
            boundary_mode[i] = detail::pressure_boundary_mode(
                position[i], domain, dimension, boundaries, wall_tolerance);
        }
    }

    auto divergence = [&](Size i) {
        Real value = Real(0);
        const Vec3 pi = position[i];
        const Vec3 vi = velocity[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j == i || j >= n) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= support) return;
            const Vec3 grad = kernel.gradient(r);
            value += volume[j] * dot(velocity[j] - vi, grad);
        });
        for (int axis = 0; axis < dimension; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            for (int side = 0; side < 2; ++side) {
                const bool upper = side == 1;
                const Real wall = boundary::component(
                    upper ? domain.upper : domain.lower, axis);
                const Real inward = upper ? Real(-1) : Real(1);
                const Real distance =
                    (boundary::component(pi, axis) - wall) * inward;
                if (distance <= Real(1e-12) || distance >= support) continue;
                const boundary::FaceBoundary face = boundaries.face(axis, upper);
                if (face.kind != boundary::BoundaryKind::Inlet &&
                    face.kind != boundary::BoundaryKind::Outlet &&
                    face.kind != boundary::BoundaryKind::FarField &&
                    face.kind != boundary::BoundaryKind::Open) {
                    continue;
                }
                const Vec3 r = Vec3(
                    axis == 0 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0),
                    axis == 1 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0),
                    axis == 2 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0));
                const Vec3 grad = kernel.gradient(r);
                const Vec3 ghost_velocity =
                    (face.kind == boundary::BoundaryKind::Outlet ||
                     face.kind == boundary::BoundaryKind::Open)
                        ? vi
                        : face.velocity;
                value += volume[i] * dot(ghost_velocity - vi, grad);
            }
        }
        return value;
    };
    auto divergence_mode = [&](Size i) {
        Real value = Real(0);
        const Vec3 pi = position[i];
        const Vec3 mi = (*kutta_mode)[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j == i || j >= n) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= support) return;
            const Vec3 grad = kernel.gradient(r);
            value += volume[j] * dot((*kutta_mode)[j] - mi, grad);
        });
        return value;
    };

    linalg::SparseMatrixBuilder builder(static_cast<Index>(n),
                                       static_cast<Index>(n));
    std::vector<Real> rhs(n, Real(0));
    std::vector<Real> kutta_column(n, Real(0));
    std::vector<bool> active(n, false);
    bool has_fluid_dirichlet = false;

    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) {
            builder.add(static_cast<Index>(i), static_cast<Index>(i), Real(1));
            continue;
        }
        const Real div = divergence(i);
        const Real magnitude = std::fabs(div);
        if (magnitude > result.max_divergence_before) {
            result.max_divergence_before = magnitude;
        }

        const Vec3 pi = position[i];
        Real diagonal = Real(0);

        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j == i || j >= n) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= support) return;
            const Vec3 grad = kernel.gradient(r);
            const Real coefficient =
                Real(2) * volume[j] * dot(r, grad) / (dot(r, r) + epsilon);
            if (material[j] == material_boundary) {
                if (boundary_mode[j] != 0) diagonal -= coefficient;
            } else {
                builder.add(static_cast<Index>(i), static_cast<Index>(j),
                            coefficient);
                diagonal -= coefficient;
            }
        });
        for (int axis = 0; axis < dimension; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            for (int side = 0; side < 2; ++side) {
                const bool upper = side == 1;
                const Real wall = boundary::component(
                    upper ? domain.upper : domain.lower, axis);
                const Real inward = upper ? Real(-1) : Real(1);
                const Real distance =
                    (boundary::component(pi, axis) - wall) * inward;
                if (distance <= Real(1e-12) || distance >= support) continue;
                const boundary::FaceBoundary face = boundaries.face(axis, upper);
                if (face.kind != boundary::BoundaryKind::Outlet &&
                    face.kind != boundary::BoundaryKind::FarField &&
                    face.kind != boundary::BoundaryKind::Open) {
                    continue;
                }
                const Vec3 r = Vec3(
                    axis == 0 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0),
                    axis == 1 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0),
                    axis == 2 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0));
                const Vec3 grad = kernel.gradient(r);
                const Real coefficient =
                    Real(2) * volume[i] * dot(r, grad) /
                    (dot(r, r) + epsilon);
                diagonal -= coefficient;
            }
        }

        if (!(diagonal > Real(0))) {
            builder.add(static_cast<Index>(i), static_cast<Index>(i), Real(1));
            continue;
        }
        builder.add(static_cast<Index>(i), static_cast<Index>(i),
                    diagonal + Real(1e-10) * diagonal);
        rhs[i] = -(rho0 / dt) * div;
        active[i] = true;
        if (kutta_mode_valid) kutta_column[i] = -(rho0 / dt) * divergence_mode(i);
    }

    if (kutta && kutta_penalty > Real(0)) {
        const Real penalty = kutta_penalty * (rho0 / (dt * h));
        builder.add(kutta_upper, kutta_upper, penalty);
        builder.add(kutta_lower, kutta_lower, penalty);
        builder.add(kutta_upper, kutta_lower, -penalty);
        builder.add(kutta_lower, kutta_upper, -penalty);
    }

    for (Size i = 0; i < n; ++i) {
        if (!active[i]) continue;
        const Vec3 pi = position[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j >= n || material[j] != material_boundary) return;
            if (boundary_mode[j] != 0) has_fluid_dirichlet = true;
        });
    }

    Size active_count = 0;
    Real rhs_mean = Real(0);
    for (Size i = 0; i < n; ++i) {
        if (!active[i]) continue;
        ++active_count;
        rhs_mean += rhs[i];
    }
    if (!has_fluid_dirichlet && active_count > 0) {
        rhs_mean /= static_cast<Real>(active_count);
        for (Size i = 0; i < n; ++i) {
            if (active[i]) rhs[i] -= rhs_mean;
        }
    }

    const Eigen::SparseMatrix<Real> matrix = builder.compressed();
    std::vector<Real> solved_pressure;
    const linalg::SolverResult solved = linalg::solve_sparse(
        matrix, rhs, solved_pressure, solver_kind, preconditioner, options);
    result.iterations = solved.iterations;
    result.residual_norm = solved.residual_norm;
    result.converged = solved.converged;

    Real kutta_strength = Real(0);
    if (kutta_mode_valid && !(kutta_penalty > Real(0))) {
        std::vector<Real> mode_rhs = kutta_column;
        if (!has_fluid_dirichlet && active_count > 0) {
            Real mode_mean = Real(0);
            for (Size i = 0; i < n; ++i) {
                if (active[i]) mode_mean += mode_rhs[i];
            }
            mode_mean /= static_cast<Real>(active_count);
            for (Size i = 0; i < n; ++i) {
                if (active[i]) mode_rhs[i] -= mode_mean;
            }
        }
        std::vector<Real> mode_pressure;
        linalg::SolverOptions mode_options = options;
        mode_options.max_iterations =
            std::min(options.max_iterations, 100);
        const linalg::SolverResult mode_solved = linalg::solve_sparse(
            matrix, mode_rhs, mode_pressure, solver_kind, preconditioner,
            mode_options);
        if (mode_solved.converged) {
            const Real denominator =
                mode_pressure[kutta_upper] - mode_pressure[kutta_lower];
            const Real numerator =
                solved_pressure[kutta_upper] - solved_pressure[kutta_lower];
            if (std::fabs(denominator) > Real(1e-30)) {
                kutta_strength = -relaxation * numerator / denominator;
                for (Size i = 0; i < n; ++i) {
                    solved_pressure[i] += kutta_strength * mode_pressure[i];
                }
            }
        }
        result.circulation = kutta_strength;
    }

    if (!has_fluid_dirichlet && active_count > 0) {
        Real pressure_mean = Real(0);
        for (Size i = 0; i < n; ++i) {
            if (active[i]) pressure_mean += solved_pressure[i];
        }
        pressure_mean /= static_cast<Real>(active_count);
        for (Size i = 0; i < n; ++i) {
            if (active[i]) solved_pressure[i] -= pressure_mean;
        }
    }

    result.pressure_min = Real(0);
    result.pressure_max = Real(0);
    bool first_pressure = true;
    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) {
            pressure[i] = Real(0);
            continue;
        }
        const Vec3 pi = position[i];
        Vec3 pressure_gradient;
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j == i || j >= n) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= support) return;
            const Vec3 grad = kernel.gradient(r);
            Real pj = solved_pressure[j];
            if (material[j] == material_boundary) {
                pj = boundary_mode[j] != 0 ? Real(0) : solved_pressure[i];
            }
            pressure_gradient += volume[j] * (pj - solved_pressure[i]) * grad;
        });
        for (int axis = 0; axis < dimension; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            for (int side = 0; side < 2; ++side) {
                const bool upper = side == 1;
                const Real wall = boundary::component(
                    upper ? domain.upper : domain.lower, axis);
                const Real inward = upper ? Real(-1) : Real(1);
                const Real distance =
                    (boundary::component(pi, axis) - wall) * inward;
                if (distance <= Real(1e-12) || distance >= support) continue;
                const boundary::FaceBoundary face = boundaries.face(axis, upper);
                if (face.kind != boundary::BoundaryKind::Outlet &&
                    face.kind != boundary::BoundaryKind::FarField &&
                    face.kind != boundary::BoundaryKind::Open) {
                    continue;
                }
                const Vec3 r = Vec3(
                    axis == 0 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0),
                    axis == 1 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0),
                    axis == 2 ? (upper ? -Real(2) * distance : Real(2) * distance)
                              : Real(0));
                const Vec3 grad = kernel.gradient(r);
                pressure_gradient +=
                    volume[i] * (Real(0) - solved_pressure[i]) * grad;
            }
        }
        const Vec3 old_velocity = velocity[i];
        Vec3 new_velocity =
            old_velocity - pressure_gradient * (relaxation * dt / rho0);
        if (kutta) new_velocity +=
            (*kutta_mode)[i] * kutta_strength;
        if (correct_positions) {
            position[i] += (new_velocity - old_velocity) * dt;
        }
        velocity[i] = new_velocity;
        const Real velocity_change = norm(new_velocity - old_velocity);
        if (velocity_change > result.max_velocity_change) {
            result.max_velocity_change = velocity_change;
        }
        pressure[i] = solved_pressure[i];
        if (first_pressure) {
            result.pressure_min = solved_pressure[i];
            result.pressure_max = solved_pressure[i];
            first_pressure = false;
        } else {
            if (solved_pressure[i] < result.pressure_min) {
                result.pressure_min = solved_pressure[i];
            }
            if (solved_pressure[i] > result.pressure_max) {
                result.pressure_max = solved_pressure[i];
            }
        }
    }

    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) continue;
        const Real magnitude = std::fabs(divergence(i));
        if (magnitude > result.max_divergence_after) {
            result.max_divergence_after = magnitude;
        }
    }
    return result;
}
} // namespace physics
} // namespace sph
