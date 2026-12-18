#pragma once

#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/linalg/preconditioner.hpp"
#include "sph/linalg/sparse_matrix.hpp"

#if defined(SPH_HAS_EIGEN)
#include <Eigen/IterativeLinearSolvers>
#include <unsupported/Eigen/IterativeSolvers>
#endif

namespace sph {
namespace linalg {

enum class SolverKind {
    ConjugateGradient,
    BiCGSTAB,
    Gmres
};

enum class PreconditionerKind {
    Jacobi,
    Ssor,
    IluZero,
    Amg,
    Ilu
};

struct SolverOptions {
    Real relative_tolerance;
    Real absolute_tolerance;
    int max_iterations;

    SolverOptions()
        : relative_tolerance(Real(1e-10)), absolute_tolerance(Real(0)),
          max_iterations(1000) {}
};

struct SolverResult {
    int iterations;
    Real residual_norm;
    bool converged;

    SolverResult() : iterations(0), residual_norm(Real(0)), converged(false) {}
};

#if defined(SPH_HAS_EIGEN)

namespace detail {

inline void validate(const Eigen::SparseMatrix<Real>& matrix,
                     const std::vector<Real>& rhs,
                     const SolverOptions& options) {
    if (matrix.rows() != matrix.cols()) {
        throw std::invalid_argument("iterative solvers require a square matrix");
    }
    if (rhs.size() != static_cast<Size>(matrix.rows())) {
        throw std::invalid_argument(
            "right-hand side size does not match the matrix");
    }
    if (!(options.relative_tolerance >= Real(0)) ||
        !(options.absolute_tolerance >= Real(0))) {
        throw std::invalid_argument("solver tolerances must be non-negative");
    }
    if (options.max_iterations <= 0) {
        throw std::invalid_argument("solver max_iterations must be positive");
    }
}

template <class Solver>
SolverResult run(Solver& solver, const Eigen::SparseMatrix<Real>& matrix,
                 const Eigen::VectorXd& rhs, Eigen::VectorXd& solution,
                 const SolverOptions& options) {
    solver.setTolerance(options.relative_tolerance);
    solver.setMaxIterations(options.max_iterations);
    solver.compute(matrix);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen iterative solver factorization failed");
    }
    solution = solver.solve(rhs);
    SolverResult result;
    result.iterations = static_cast<int>(solver.iterations());
    result.residual_norm = solver.error();
    const Real absolute_residual = (matrix * solution - rhs).norm();
    result.converged = solver.info() == Eigen::Success &&
                       (result.residual_norm <=
                            options.relative_tolerance ||
                        absolute_residual <=
                            options.absolute_tolerance);
    return result;
}

} // namespace detail

// Symmetric successive over-relaxation smoother/preconditioner.
class SsorSmoother {
public:
    typedef int StorageIndex;
    enum {
        ColsAtCompileTime = Eigen::Dynamic,
        MaxColsAtCompileTime = Eigen::Dynamic
    };

    explicit SsorSmoother(Real omega = Real(1))
        : omega_(omega), initialized_(false) {
        if (!(omega_ > Real(0) && omega_ < Real(2))) {
            throw std::invalid_argument("SSOR omega must be in (0, 2)");
        }
    }

    void compute(const Eigen::SparseMatrix<Real>& matrix) {
        if (matrix.rows() != matrix.cols()) {
            throw std::invalid_argument("SSOR requires a square matrix");
        }
        diagonal_.resize(matrix.rows());
        diagonal_.setZero();
        std::vector<Eigen::Triplet<Real> > lower;
        std::vector<Eigen::Triplet<Real> > upper;
        for (int k = 0; k < matrix.outerSize(); ++k) {
            for (Eigen::SparseMatrix<Real>::InnerIterator it(matrix, k); it; ++it) {
                const Index row = static_cast<Index>(it.row());
                const Index column = static_cast<Index>(it.col());
                if (row == column) {
                    diagonal_[row] = it.value();
                    lower.push_back(Eigen::Triplet<Real>(
                        it.row(), it.col(), it.value() / omega_));
                    upper.push_back(Eigen::Triplet<Real>(
                        it.row(), it.col(), it.value() / omega_));
                } else if (row > column) {
                    lower.push_back(Eigen::Triplet<Real>(
                        it.row(), it.col(), it.value()));
                } else {
                    upper.push_back(Eigen::Triplet<Real>(
                        it.row(), it.col(), it.value()));
                }
            }
        }
        for (Index i = 0; i < matrix.rows(); ++i) {
            if (diagonal_[i] == Real(0)) {
                throw std::runtime_error("SSOR found a zero diagonal entry");
            }
        }
        lower_.resize(matrix.rows(), matrix.cols());
        upper_.resize(matrix.rows(), matrix.cols());
        lower_.setFromTriplets(lower.begin(), lower.end());
        upper_.setFromTriplets(upper.begin(), upper.end());
        scaled_diagonal_ = diagonal_ / omega_;
        initialized_ = true;
    }

    Eigen::Index rows() const { return lower_.rows(); }
    Eigen::Index cols() const { return lower_.cols(); }
    Eigen::ComputationInfo info() const {
        return initialized_ ? Eigen::Success : Eigen::NumericalIssue;
    }

    template <typename Rhs>
    const Eigen::Solve<SsorSmoother, Rhs> solve(
            const Eigen::MatrixBase<Rhs>& rhs) const {
        return Eigen::Solve<SsorSmoother, Rhs>(*this, rhs.derived());
    }

    template <class Rhs, class Dest>
    void _solve_impl(const Rhs& rhs, Dest& dest) const {
        Eigen::VectorXd y =
            lower_.triangularView<Eigen::Lower>().solve(rhs);
        y = scaled_diagonal_.cwiseProduct(y);
        dest = upper_.triangularView<Eigen::Upper>().solve(y);
    }

    std::vector<Real> apply(const std::vector<Real>& rhs) const {
        if (rhs.size() != static_cast<Size>(lower_.rows())) {
            throw std::invalid_argument("SSOR rhs size does not match the matrix");
        }
        const Eigen::Map<const Eigen::VectorXd> b(
            rhs.data(), static_cast<Eigen::Index>(rhs.size()));
        Eigen::VectorXd x;
        _solve_impl(b, x);
        return std::vector<Real>(x.data(), x.data() + x.size());
    }

private:
    Real omega_;
    Eigen::SparseMatrix<Real> lower_;
    Eigen::SparseMatrix<Real> upper_;
    Eigen::VectorXd diagonal_;
    Eigen::VectorXd scaled_diagonal_;
    bool initialized_;
};

inline SolverResult solve_sparse(
        const Eigen::SparseMatrix<Real>& matrix,
        const std::vector<Real>& rhs,
        std::vector<Real>& solution,
        SolverKind kind,
        PreconditionerKind preconditioner,
        const SolverOptions& options = SolverOptions()) {
    detail::validate(matrix, rhs, options);
    const Eigen::Map<const Eigen::VectorXd> b(
        rhs.data(), static_cast<Eigen::Index>(rhs.size()));
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());

    SolverResult result;
    if (kind == SolverKind::ConjugateGradient) {
        if (preconditioner == PreconditionerKind::Jacobi) {
            Eigen::ConjugateGradient<
                Eigen::SparseMatrix<Real>,
                Eigen::Lower | Eigen::Upper,
                Eigen::DiagonalPreconditioner<Real> > solver;
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::Amg) {
            Eigen::ConjugateGradient<
                Eigen::SparseMatrix<Real>,
                Eigen::Lower | Eigen::Upper,
                AmgPreconditioner> solver;
            result = detail::run(solver, matrix, b, x, options);
        } else {
            throw std::invalid_argument(
                "CG supports only the Jacobi or AMG preconditioner");
        }
    } else if (kind == SolverKind::BiCGSTAB) {
        if (preconditioner == PreconditionerKind::Jacobi) {
            Eigen::BiCGSTAB<
                Eigen::SparseMatrix<Real>,
                Eigen::DiagonalPreconditioner<Real> > solver;
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::Ssor) {
            Eigen::BiCGSTAB<
                Eigen::SparseMatrix<Real>,
                SsorSmoother> solver;
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::IluZero) {
            Eigen::BiCGSTAB<
                Eigen::SparseMatrix<Real>,
                Ilu0Preconditioner> solver;
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::Amg) {
            Eigen::BiCGSTAB<
                Eigen::SparseMatrix<Real>,
                AmgPreconditioner> solver;
            result = detail::run(solver, matrix, b, x, options);
        } else {
            Eigen::BiCGSTAB<
                Eigen::SparseMatrix<Real>,
                Eigen::IncompleteLUT<Real> > solver;
            result = detail::run(solver, matrix, b, x, options);
        }
    } else {
        if (preconditioner == PreconditionerKind::Jacobi) {
            Eigen::GMRES<
                Eigen::SparseMatrix<Real>,
                Eigen::DiagonalPreconditioner<Real> > solver;
            solver.set_restart(50);
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::Ssor) {
            Eigen::GMRES<
                Eigen::SparseMatrix<Real>,
                SsorSmoother> solver;
            solver.set_restart(50);
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::IluZero) {
            Eigen::GMRES<
                Eigen::SparseMatrix<Real>,
                Ilu0Preconditioner> solver;
            solver.set_restart(50);
            result = detail::run(solver, matrix, b, x, options);
        } else if (preconditioner == PreconditionerKind::Amg) {
            Eigen::GMRES<
                Eigen::SparseMatrix<Real>,
                AmgPreconditioner> solver;
            solver.set_restart(50);
            result = detail::run(solver, matrix, b, x, options);
        } else {
            Eigen::GMRES<
                Eigen::SparseMatrix<Real>,
                Eigen::IncompleteLUT<Real> > solver;
            solver.set_restart(50);
            result = detail::run(solver, matrix, b, x, options);
        }
    }

    solution.assign(x.data(), x.data() + x.size());
    return result;
}

inline SolverResult solve_sparse(
        const Eigen::SparseMatrix<Real>& matrix,
        const std::vector<Real>& rhs,
        std::vector<Real>& solution,
        SolverKind kind = SolverKind::ConjugateGradient,
        const SolverOptions& options = SolverOptions()) {
    return solve_sparse(matrix, rhs, solution, kind,
                        PreconditionerKind::Jacobi, options);
}

// Red-black SOR: requires the matrix graph to be bipartite (for example a
// five-point Poisson stencil).  Red rows are updated from old black values,
// then black rows see the new red values.
inline SolverResult red_black_sor_solve(
        const Eigen::SparseMatrix<Real>& matrix,
        const std::vector<Real>& rhs,
        std::vector<Real>& solution,
        Real omega = Real(1.5),
        const SolverOptions& options = SolverOptions()) {
    detail::validate(matrix, rhs, options);
    if (!(omega > Real(0) && omega < Real(2))) {
        throw std::invalid_argument("SOR omega must be in (0, 2)");
    }
    const Eigen::Index n = matrix.rows();
    std::vector<std::vector<Eigen::Index> > adjacency(
        static_cast<Size>(n));
    for (Eigen::Index k = 0; k < matrix.outerSize(); ++k) {
        for (Eigen::SparseMatrix<Real>::InnerIterator it(matrix, k); it; ++it) {
            if (it.row() == it.col()) continue;
            adjacency[static_cast<Size>(it.row())].push_back(it.col());
            adjacency[static_cast<Size>(it.col())].push_back(it.row());
        }
    }
    std::vector<int> color(static_cast<Size>(n), -1);
    for (Eigen::Index seed = 0; seed < n; ++seed) {
        if (color[static_cast<Size>(seed)] >= 0) continue;
        color[static_cast<Size>(seed)] = 0;
        std::vector<Eigen::Index> queue(1, seed);
        for (Size q = 0; q < queue.size(); ++q) {
            const Eigen::Index node = queue[q];
            for (Size a = 0; a < adjacency[static_cast<Size>(node)].size(); ++a) {
                const Eigen::Index next = adjacency[static_cast<Size>(node)][a];
                if (color[static_cast<Size>(next)] < 0) {
                    color[static_cast<Size>(next)] =
                        1 - color[static_cast<Size>(node)];
                    queue.push_back(next);
                } else if (color[static_cast<Size>(next)] ==
                           color[static_cast<Size>(node)]) {
                    throw std::invalid_argument(
                        "red-black SOR requires a bipartite matrix graph");
                }
            }
        }
    }

    const Eigen::Map<const Eigen::VectorXd> b(
        rhs.data(), static_cast<Eigen::Index>(rhs.size()));
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    const Real rhs_norm = b.norm() > Real(0) ? b.norm() : Real(1);
    const Eigen::SparseMatrix<Real, Eigen::RowMajor> rows(matrix);
    SolverResult result;
    for (int iteration = 1; iteration <= options.max_iterations;
         ++iteration) {
        for (int sweep_color = 0; sweep_color < 2; ++sweep_color) {
            for (Eigen::Index i = 0; i < n; ++i) {
                if (color[static_cast<Size>(i)] != sweep_color) continue;
                Real diagonal = Real(0);
                Real off_diagonal = Real(0);
                for (Eigen::SparseMatrix<Real, Eigen::RowMajor>::InnerIterator
                         it(rows, i);
                     it; ++it) {
                    if (it.col() == i) {
                        diagonal = it.value();
                    } else {
                        off_diagonal += it.value() * x[it.col()];
                    }
                }
                if (std::fabs(diagonal) < Real(1e-30)) {
                    throw std::runtime_error(
                        "red-black SOR encountered a zero diagonal");
                }
                x[i] = (Real(1) - omega) * x[i] +
                       omega * (b[i] - off_diagonal) / diagonal;
            }
        }
        result.iterations = iteration;
        const Real absolute_residual = (matrix * x - b).norm();
        result.residual_norm = absolute_residual / rhs_norm;
        if (result.residual_norm <= options.relative_tolerance ||
            absolute_residual <= options.absolute_tolerance) {
            result.converged = true;
            break;
        }
    }
    solution.assign(x.data(), x.data() + n);
    return result;
}
// Sequential Gauss-Seidel/SOR iteration for a general sparse matrix.
inline SolverResult sor_solve(const Eigen::SparseMatrix<Real>& matrix,
                              const std::vector<Real>& rhs,
                              std::vector<Real>& solution,
                              Real omega = Real(1.2),
                              const SolverOptions& options = SolverOptions()) {
    detail::validate(matrix, rhs, options);
    if (!(omega > Real(0) && omega < Real(2))) {
        throw std::invalid_argument("SOR omega must be in (0, 2)");
    }
    const Eigen::Index n = matrix.rows();
    const Eigen::Map<const Eigen::VectorXd> b(
        rhs.data(), static_cast<Eigen::Index>(rhs.size()));
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    const Real rhs_norm = b.norm() > Real(0) ? b.norm() : Real(1);
    const Eigen::SparseMatrix<Real, Eigen::RowMajor> rows(matrix);

    SolverResult result;
    for (int iteration = 1; iteration <= options.max_iterations;
         ++iteration) {
        for (Eigen::Index i = 0; i < n; ++i) {
            Real diagonal = Real(0);
            Real off_diagonal = Real(0);
            for (Eigen::SparseMatrix<Real, Eigen::RowMajor>::InnerIterator it(
                     rows, i);
                 it; ++it) {
                if (it.col() == i) {
                    diagonal = it.value();
                } else {
                    off_diagonal += it.value() * x[it.col()];
                }
            }
            if (std::fabs(diagonal) < Real(1e-30)) {
                throw std::runtime_error("SOR encountered a zero diagonal");
            }
            x[i] = (Real(1) - omega) * x[i] +
                   omega * (b[i] - off_diagonal) / diagonal;
        }
        result.iterations = iteration;
        const Real absolute_residual = (matrix * x - b).norm();
        result.residual_norm = absolute_residual / rhs_norm;
        if (result.residual_norm <= options.relative_tolerance ||
            absolute_residual <= options.absolute_tolerance) {
            result.converged = true;
            break;
        }
    }
    solution.assign(x.data(), x.data() + n);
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
