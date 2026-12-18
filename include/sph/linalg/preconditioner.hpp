#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include "sph/core/types.hpp"

namespace sph {
namespace linalg {

// ILU(0): incomplete LU with the sparsity pattern of the original matrix.
// It follows Eigen's preconditioner interface and can be plugged into
// BiCGSTAB or GMRES.
class Ilu0Preconditioner {
public:
    typedef int StorageIndex;
    enum {
        ColsAtCompileTime = Eigen::Dynamic,
        MaxColsAtCompileTime = Eigen::Dynamic
    };

    Ilu0Preconditioner() : n_(0), initialized_(false) {}

    template <class MatType>
    Ilu0Preconditioner& compute(const MatType& matrix) {
        Eigen::SparseMatrix<Real, Eigen::RowMajor> rows(matrix);
        n_ = static_cast<Size>(rows.rows());
        if (rows.cols() != rows.rows()) {
            throw std::invalid_argument("ILU(0) requires a square matrix");
        }

        row_begin_.assign(n_ + 1, 0);
        cols_.clear();
        values_.clear();
        diagonal_.assign(n_, 0);
        for (Size i = 0; i < n_; ++i) {
            row_begin_[i + 1] =
                row_begin_[i] + static_cast<Size>(rows.row(i).nonZeros());
            for (typename Eigen::SparseMatrix<Real, Eigen::RowMajor>::InnerIterator
                     it(rows, static_cast<Eigen::Index>(i));
                 it; ++it) {
                cols_.push_back(static_cast<Index>(it.col()));
                values_.push_back(it.value());
            }
        }

        for (Size i = 0; i < n_; ++i) {
            const auto begin = cols_.begin() + static_cast<std::ptrdiff_t>(row_begin_[i]);
            const auto end = cols_.begin() + static_cast<std::ptrdiff_t>(row_begin_[i + 1]);
            const auto it = std::lower_bound(begin, end, static_cast<Index>(i));
            if (it == end || *it != static_cast<Index>(i)) {
                throw std::runtime_error("ILU(0) requires a diagonal entry");
            }
            diagonal_[i] = static_cast<Size>(it - cols_.begin());
        }

        for (Size i = 0; i < n_; ++i) {
            for (Size p = row_begin_[i]; p < row_begin_[i + 1]; ++p) {
                const Index k = cols_[p];
                if (k >= static_cast<Index>(i)) break;
                const Size kk = static_cast<Size>(k);
                const Real pivot = values_[diagonal_[kk]];
                if (std::fabs(pivot) < Real(1e-30)) {
                    throw std::runtime_error("ILU(0) encountered a zero pivot");
                }
                values_[p] /= pivot;
                const Real multiplier = values_[p];
                for (Size q = row_begin_[kk]; q < row_begin_[kk + 1]; ++q) {
                    const Index j = cols_[q];
                    if (j <= k) continue;
                    const auto begin =
                        cols_.begin() + static_cast<std::ptrdiff_t>(row_begin_[i]);
                    const auto end =
                        cols_.begin() + static_cast<std::ptrdiff_t>(row_begin_[i + 1]);
                    const auto pos = std::lower_bound(begin, end, j);
                    if (pos != end && *pos == j) {
                        values_[static_cast<Size>(pos - cols_.begin())] -=
                            multiplier * values_[q];
                    }
                }
            }
        }
        initialized_ = true;
        return *this;
    }

    template <typename Rhs>
    const Eigen::Solve<Ilu0Preconditioner, Rhs> solve(
            const Eigen::MatrixBase<Rhs>& rhs) const {
        return Eigen::Solve<Ilu0Preconditioner, Rhs>(*this, rhs.derived());
    }

    template <class Rhs, class Dest>
    void _solve_impl(const Rhs& rhs, Dest& dest) const {
        if (!initialized_) {
            throw std::runtime_error("ILU(0) preconditioner is not initialized");
        }
        Eigen::Matrix<Real, Eigen::Dynamic, 1> y(
            static_cast<Eigen::Index>(n_));
        for (Size i = 0; i < n_; ++i) {
            Real sum = rhs(static_cast<Eigen::Index>(i));
            for (Size p = row_begin_[i]; p < diagonal_[i]; ++p) {
                sum -= values_[p] * y(static_cast<Eigen::Index>(cols_[p]));
            }
            y(static_cast<Eigen::Index>(i)) = sum;
        }
        for (Size ii = n_; ii > 0; --ii) {
            const Size i = ii - 1;
            Real sum = y(static_cast<Eigen::Index>(i));
            for (Size p = diagonal_[i] + 1; p < row_begin_[i + 1]; ++p) {
                sum -= values_[p] * dest(static_cast<Eigen::Index>(cols_[p]));
            }
            dest(static_cast<Eigen::Index>(i)) =
                sum / values_[diagonal_[i]];
        }
    }

    Eigen::Index rows() const { return static_cast<Eigen::Index>(n_); }
    Eigen::Index cols() const { return static_cast<Eigen::Index>(n_); }
    Eigen::ComputationInfo info() const {
        return initialized_ ? Eigen::Success : Eigen::NumericalIssue;
    }

private:
    Size n_;
    std::vector<Size> row_begin_;
    std::vector<Index> cols_;
    std::vector<Real> values_;
    std::vector<Size> diagonal_;
    bool initialized_;
};

// Two-level algebraic multigrid preconditioner.  Fine nodes are aggregated
// in pairs, the coarse operator is R A P with P the piecewise-constant
// prolongation, and the V-cycle uses damped Jacobi smoothing plus an exact
// coarse solve.  It is intentionally small but follows the AMG structure.
class AmgPreconditioner {
public:
    typedef int StorageIndex;
    enum {
        ColsAtCompileTime = Eigen::Dynamic,
        MaxColsAtCompileTime = Eigen::Dynamic
    };

    AmgPreconditioner()
        : n_(0), coarse_size_(0), omega_(Real(0.67)), sweeps_(2),
          initialized_(false) {}

    template <class MatType>
    AmgPreconditioner& compute(const MatType& matrix) {
        A_ = Eigen::SparseMatrix<Real>(matrix);
        A_.makeCompressed();
        n_ = static_cast<Size>(A_.rows());
        if (A_.cols() != A_.rows()) {
            throw std::invalid_argument("AMG requires a square matrix");
        }
        coarse_size_ = (n_ + 1) / 2;

        std::vector<Eigen::Triplet<Real> > triplets;
        triplets.reserve(n_);
        for (Size i = 0; i < n_; ++i) {
            triplets.push_back(Eigen::Triplet<Real>(
                static_cast<Eigen::Index>(i),
                static_cast<Eigen::Index>(i / 2), Real(1)));
        }
        P_.resize(static_cast<Eigen::Index>(n_),
                  static_cast<Eigen::Index>(coarse_size_));
        P_.setFromTriplets(triplets.begin(), triplets.end());
        P_.makeCompressed();
        R_ = P_.transpose();
        coarse_ = R_ * A_ * P_;
        coarse_.makeCompressed();

        inverse_diagonal_.resize(static_cast<Eigen::Index>(n_));
        for (Size i = 0; i < n_; ++i) {
            const Real diagonal = A_.coeff(
                static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
            inverse_diagonal_(static_cast<Eigen::Index>(i)) =
                std::fabs(diagonal) > Real(1e-30) ? Real(1) / diagonal : Real(0);
        }

        coarse_solver_.compute(coarse_);
        if (coarse_solver_.info() != Eigen::Success) {
            throw std::runtime_error("AMG coarse solve factorization failed");
        }
        initialized_ = true;
        return *this;
    }

    template <typename Rhs>
    const Eigen::Solve<AmgPreconditioner, Rhs> solve(
            const Eigen::MatrixBase<Rhs>& rhs) const {
        return Eigen::Solve<AmgPreconditioner, Rhs>(*this, rhs.derived());
    }

    template <class Rhs, class Dest>
    void _solve_impl(const Rhs& rhs, Dest& dest) const {
        if (!initialized_) {
            throw std::runtime_error("AMG preconditioner is not initialized");
        }
        const Eigen::VectorXd b = rhs;
        Eigen::VectorXd x = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(n_));
        smooth(b, x);
        const Eigen::VectorXd residual = b - A_ * x;
        const Eigen::VectorXd coarse_rhs = R_ * residual;
        const Eigen::VectorXd coarse_error = coarse_solver_.solve(coarse_rhs);
        x += P_ * coarse_error;
        smooth(b, x);
        dest = x;
    }

    Eigen::Index rows() const { return static_cast<Eigen::Index>(n_); }
    Eigen::Index cols() const { return static_cast<Eigen::Index>(n_); }
    Eigen::ComputationInfo info() const {
        return initialized_ ? Eigen::Success : Eigen::NumericalIssue;
    }

private:
    void smooth(const Eigen::VectorXd& b, Eigen::VectorXd& x) const {
        for (int sweep = 0; sweep < sweeps_; ++sweep) {
            x += omega_ * inverse_diagonal_.asDiagonal() * (b - A_ * x);
        }
    }

    Size n_;
    Size coarse_size_;
    Real omega_;
    int sweeps_;
    bool initialized_;
    Eigen::SparseMatrix<Real> A_;
    Eigen::SparseMatrix<Real> P_;
    Eigen::SparseMatrix<Real> R_;
    Eigen::SparseMatrix<Real> coarse_;
    Eigen::VectorXd inverse_diagonal_;
    Eigen::SparseLU<Eigen::SparseMatrix<Real> > coarse_solver_;
};
} // namespace linalg
} // namespace sph
