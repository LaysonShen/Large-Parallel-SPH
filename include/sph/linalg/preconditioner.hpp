#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Sparse>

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

} // namespace linalg
} // namespace sph
