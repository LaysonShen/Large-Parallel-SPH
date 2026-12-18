#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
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

    PressureProjectionResult()
        : iterations(0), residual_norm(Real(0)), converged(false),
          max_density_error(Real(0)) {}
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
        const linalg::SolverOptions& options = linalg::SolverOptions()) {
    PressureProjectionResult result;
    const Size n = particles.local_count;
    if (n == 0 || !(dt > Real(0)) || !(rho0 > Real(0))) return result;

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

} // namespace physics
} // namespace sph
