#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/linalg/distributed_matrix.hpp"
#include "sph/linalg/iterative_solver.hpp"

namespace sph {
namespace linalg {

template <class Comm>
Real distributed_dot(const std::vector<Real>& a, const std::vector<Real>& b,
                     const Comm& comm) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("distributed dot vector size mismatch");
    }
    Real local = Real(0);
    for (Size i = 0; i < a.size(); ++i) local += a[i] * b[i];
    return comm.allreduce_sum(local);
}

// Conjugate gradients for a row-distributed SPD matrix.  Each rank owns a
// contiguous row range and the matrix performs its own halo exchange.
template <class Comm>
SolverResult distributed_cg(const DistributedCsrMatrix& matrix,
                            const std::vector<Real>& rhs,
                            std::vector<Real>& solution,
                            const Comm& comm,
                            const SolverOptions& options = SolverOptions()) {
    if (rhs.size() != matrix.local_rows) {
        throw std::invalid_argument("distributed CG right-hand side size mismatch");
    }
    solution.assign(matrix.local_rows, Real(0));

    const Real rhs_norm_squared = distributed_dot(rhs, rhs, comm);
    if (rhs_norm_squared <= Real(0)) {
        SolverResult result;
        result.iterations = 0;
        result.residual_norm = Real(0);
        result.converged = true;
        return result;
    }
    const Real rhs_norm = std::sqrt(rhs_norm_squared);

    std::vector<Real> residual = rhs;
    std::vector<Real> direction = residual;
    Real residual_squared = distributed_dot(residual, residual, comm);

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        const std::vector<Real> product = matrix.multiply(direction, comm);
        const Real curvature = distributed_dot(direction, product, comm);
        if (curvature <= Real(0)) break;
        const Real alpha = residual_squared / curvature;
        for (Size i = 0; i < matrix.local_rows; ++i) {
            solution[i] += alpha * direction[i];
            residual[i] -= alpha * product[i];
        }
        const Real next_residual_squared =
            distributed_dot(residual, residual, comm);
        const Real residual_norm = std::sqrt(next_residual_squared);
        if (residual_norm <= options.relative_tolerance * rhs_norm) {
            SolverResult result;
            result.iterations = iteration;
            result.residual_norm = residual_norm;
            result.converged = true;
            return result;
        }
        const Real beta = next_residual_squared / residual_squared;
        for (Size i = 0; i < matrix.local_rows; ++i) {
            direction[i] = residual[i] + beta * direction[i];
        }
        residual_squared = next_residual_squared;
    }

    SolverResult result;
    result.iterations = options.max_iterations;
    result.residual_norm = std::sqrt(residual_squared);
    result.converged = false;
    return result;
}

// BiCGSTAB for the same row-distributed matrix, for nonsymmetric systems.
template <class Comm>
SolverResult distributed_bicgstab(
        const DistributedCsrMatrix& matrix, const std::vector<Real>& rhs,
        std::vector<Real>& solution, const Comm& comm,
        const SolverOptions& options = SolverOptions()) {
    if (rhs.size() != matrix.local_rows) {
        throw std::invalid_argument(
            "distributed BiCGSTAB right-hand side size mismatch");
    }
    solution.assign(matrix.local_rows, Real(0));

    const Real rhs_norm_squared = distributed_dot(rhs, rhs, comm);
    if (rhs_norm_squared <= Real(0)) {
        SolverResult result;
        result.iterations = 0;
        result.residual_norm = Real(0);
        result.converged = true;
        return result;
    }
    const Real rhs_norm = std::sqrt(rhs_norm_squared);

    std::vector<Real> residual = rhs;
    std::vector<Real> shadow = residual;
    std::vector<Real> direction = residual;
    std::vector<Real> product(matrix.local_rows, Real(0));
    Real rho = Real(1);
    Real alpha = Real(1);
    Real omega = Real(1);

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        const Real rho_next = distributed_dot(shadow, residual, comm);
        if (std::fabs(rho_next) < Real(1e-30)) break;
        if (iteration == 1) {
            direction = residual;
        } else {
            const Real beta = (rho_next / rho) * (alpha / omega);
            for (Size i = 0; i < matrix.local_rows; ++i) {
                direction[i] =
                    residual[i] + beta * (direction[i] - omega * product[i]);
            }
        }
        product = matrix.multiply(direction, comm);
        const Real shadow_product =
            distributed_dot(shadow, product, comm);
        if (std::fabs(shadow_product) < Real(1e-30)) break;
        alpha = rho_next / shadow_product;

        std::vector<Real> intermediate(matrix.local_rows);
        for (Size i = 0; i < matrix.local_rows; ++i) {
            intermediate[i] = residual[i] - alpha * product[i];
        }
        const Real intermediate_norm =
            std::sqrt(distributed_dot(intermediate, intermediate, comm));
        if (intermediate_norm <= options.relative_tolerance * rhs_norm) {
            for (Size i = 0; i < matrix.local_rows; ++i) {
                solution[i] += alpha * direction[i];
            }
            SolverResult result;
            result.iterations = iteration;
            result.residual_norm = intermediate_norm;
            result.converged = true;
            return result;
        }

        const std::vector<Real> t = matrix.multiply(intermediate, comm);
        const Real t_norm_squared = distributed_dot(t, t, comm);
        if (t_norm_squared <= Real(0)) break;
        omega = distributed_dot(t, intermediate, comm) / t_norm_squared;
        for (Size i = 0; i < matrix.local_rows; ++i) {
            solution[i] += alpha * direction[i] + omega * intermediate[i];
            residual[i] = intermediate[i] - omega * t[i];
        }
        const Real residual_norm =
            std::sqrt(distributed_dot(residual, residual, comm));
        if (residual_norm <= options.relative_tolerance * rhs_norm) {
            SolverResult result;
            result.iterations = iteration;
            result.residual_norm = residual_norm;
            result.converged = true;
            return result;
        }
        rho = rho_next;
    }

    SolverResult result;
    result.iterations = options.max_iterations;
    result.residual_norm = std::sqrt(distributed_dot(residual, residual, comm));
    result.converged = false;
    return result;
}
} // namespace linalg
} // namespace sph
