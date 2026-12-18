#pragma once

#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/linalg/sparse_matrix.hpp"

#if defined(SPH_HAS_EIGEN)
#include <Eigen/IterativeLinearSolvers>
#endif

namespace sph {
namespace linalg {

enum class SolverKind {
    ConjugateGradient,
    BiCGSTAB
};

struct SolverOptions {
    Real relative_tolerance;
    int max_iterations;

    SolverOptions()
        : relative_tolerance(Real(1e-10)), max_iterations(1000) {}
};

struct SolverResult {
    int iterations;
    Real residual_norm;
    bool converged;

    SolverResult() : iterations(0), residual_norm(Real(0)), converged(false) {}
};

#if defined(SPH_HAS_EIGEN)

// Solve A x = b with Eigen's iterative solvers.  x starts from zero and is
// overwritten with the solution.  The default preconditioner is Jacobi
// (diagonal), which keeps the interface usable for both SPD and nonsymmetric
// systems; specialized preconditioners can be added behind this API.
inline SolverResult solve_sparse(
        const Eigen::SparseMatrix<Real>& matrix,
        const std::vector<Real>& rhs,
        std::vector<Real>& solution,
        SolverKind kind = SolverKind::ConjugateGradient,
        const SolverOptions& options = SolverOptions()) {
    if (matrix.rows() != matrix.cols()) {
        throw std::invalid_argument("iterative solvers require a square matrix");
    }
    if (rhs.size() != static_cast<Size>(matrix.rows())) {
        throw std::invalid_argument("right-hand side size does not match the matrix");
    }
    if (!(options.relative_tolerance >= Real(0))) {
        throw std::invalid_argument("solver tolerance must be non-negative");
    }
    if (options.max_iterations <= 0) {
        throw std::invalid_argument("solver max_iterations must be positive");
    }

    const Eigen::Map<const Eigen::VectorXd> b(rhs.data(),
                                             static_cast<Eigen::Index>(rhs.size()));
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());

    SolverResult result;
    if (kind == SolverKind::ConjugateGradient) {
        Eigen::ConjugateGradient<
            Eigen::SparseMatrix<Real>,
            Eigen::Lower | Eigen::Upper,
            Eigen::DiagonalPreconditioner<Real> > solver;
        solver.setTolerance(options.relative_tolerance);
        solver.setMaxIterations(options.max_iterations);
        solver.compute(matrix);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("Eigen CG factorization failed");
        }
        x = solver.solve(b);
        result.iterations = static_cast<int>(solver.iterations());
        result.residual_norm = solver.error();
        result.converged = solver.info() == Eigen::Success;
    } else {
        Eigen::BiCGSTAB<
            Eigen::SparseMatrix<Real>,
            Eigen::DiagonalPreconditioner<Real> > solver;
        solver.setTolerance(options.relative_tolerance);
        solver.setMaxIterations(options.max_iterations);
        solver.compute(matrix);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("Eigen BiCGSTAB factorization failed");
        }
        x = solver.solve(b);
        result.iterations = static_cast<int>(solver.iterations());
        result.residual_norm = solver.error();
        result.converged = solver.info() == Eigen::Success;
    }

    solution.assign(x.data(), x.data() + x.size());
    return result;
}

inline Real residual_norm(const Eigen::SparseMatrix<Real>& matrix,
                          const std::vector<Real>& solution,
                          const std::vector<Real>& rhs) {
    if (solution.size() != rhs.size() ||
        rhs.size() != static_cast<Size>(matrix.rows())) {
        throw std::invalid_argument("residual vectors do not match the matrix");
    }
    const Eigen::Map<const Eigen::VectorXd> x(
        solution.data(), static_cast<Eigen::Index>(solution.size()));
    const Eigen::Map<const Eigen::VectorXd> b(
        rhs.data(), static_cast<Eigen::Index>(rhs.size()));
    return (matrix * x - b).norm();
}

#endif

} // namespace linalg
} // namespace sph
