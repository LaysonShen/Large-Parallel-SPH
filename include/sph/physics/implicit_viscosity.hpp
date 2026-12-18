#pragma once

#include <algorithm>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/linalg/iterative_solver.hpp"
#include "sph/linalg/sparse_matrix.hpp"
#include "sph/math/kernel.hpp"
#include "sph/math/viscosity.hpp"
#include "sph/neighbor/cell_list.hpp"

namespace sph {
namespace physics {

struct ImplicitViscousResult {
    linalg::SolverResult x;
    linalg::SolverResult y;
    linalg::SolverResult z;

    bool converged() const {
        return x.converged && y.converged && z.converged;
    }
};

// Backward-Euler viscous diffusion:
//   (I - dt * A_visc) v^{n+1} = v^n
// where A_visc is the SPH viscous acceleration operator.  Boundary and ghost
// velocities are known values moved to the right-hand side.  The matrix is
// assembled on the host from a HostCellList snapshot and solved with the Eigen
// sparse Krylov backend; the updated velocity is uploaded to the Backend view.
template <class Backend>
ImplicitViscousResult implicit_viscous_step(
        ParticleSet<Backend>& particles,
        const neighbor::CellList<Backend>& cells, const Domain& domain,
        Real kinematic_viscosity, Real h, int dimension, Real dt,
        math::ViscosityScheme scheme,
        linalg::SolverKind solver_kind = linalg::SolverKind::BiCGSTAB,
        linalg::PreconditionerKind preconditioner =
            linalg::PreconditionerKind::IluZero,
        const linalg::SolverOptions& options = linalg::SolverOptions()) {
    ImplicitViscousResult result;
    result.x.converged = true;
    result.y.converged = true;
    result.z.converged = true;
    if (kinematic_viscosity <= Real(0) || dt <= Real(0)) return result;

    const Size n = particles.local_count;
    if (n == 0) return result;

    neighbor::HostCellList host_cells(cells);
    backend::HostBuffer<Backend, Vec3> position(particles.position, false);
    backend::HostBuffer<Backend, Vec3> velocity(particles.velocity, true);
    backend::HostBuffer<Backend, Real> mass(particles.mass, false);
    backend::HostBuffer<Backend, Real> density(particles.density, false);
    backend::HostBuffer<Backend, Index> material(particles.material, false);

    const Real rho_floor = Real(1e-6);
    const math::CubicSpline kernel(h, dimension);
    linalg::SparseMatrixBuilder builder(n, n);
    std::vector<Real> rhs_x(n, Real(0));
    std::vector<Real> rhs_y(n, Real(0));
    std::vector<Real> rhs_z(n, Real(0));

    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) {
            builder.add(static_cast<Index>(i), static_cast<Index>(i), Real(1));
            rhs_x[i] = velocity[i].x;
            rhs_y[i] = velocity[i].y;
            rhs_z[i] = velocity[i].z;
            continue;
        }

        Real diagonal = Real(1);
        Vec3 rhs = velocity[i];
        const Vec3 pi = position[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= kernel.support_radius()) return;
            const Vec3 grad = kernel.gradient(r);
            const Real rhoi = density[i] > rho_floor ? density[i] : rho_floor;
            const Real rhoj = density[j] > rho_floor ? density[j] : rho_floor;
            const Real mu_i = kinematic_viscosity * rhoi;
            const Real mu_j = kinematic_viscosity * rhoj;
            const Real coefficient = math::viscosity_pair_coefficient(
                scheme, r, grad, mass[j], rhoi, rhoj, mu_i, mu_j, h);
            diagonal -= dt * coefficient;
            if (j < n && material[j] != material_boundary) {
                builder.add(static_cast<Index>(i), static_cast<Index>(j),
                            dt * coefficient);
            } else {
                rhs -= velocity[j] * (dt * coefficient);
            }
        });
        builder.add(static_cast<Index>(i), static_cast<Index>(i), diagonal);
        rhs_x[i] = rhs.x;
        rhs_y[i] = rhs.y;
        rhs_z[i] = rhs.z;
    }

    const Eigen::SparseMatrix<Real> matrix = builder.compressed();
    std::vector<Real> solution_x;
    std::vector<Real> solution_y;
    std::vector<Real> solution_z;
    result.x = linalg::solve_sparse(matrix, rhs_x, solution_x, solver_kind,
                                   preconditioner, options);
    result.y = linalg::solve_sparse(matrix, rhs_y, solution_y, solver_kind,
                                   preconditioner, options);
    result.z = linalg::solve_sparse(matrix, rhs_z, solution_z, solver_kind,
                                   preconditioner, options);
    if (!result.converged()) return result;

    for (Size i = 0; i < n; ++i) {
        velocity[i] = Vec3(solution_x[i], solution_y[i], solution_z[i]);
    }
    return result;
}

} // namespace physics
} // namespace sph
