#pragma once

#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"

#if defined(SPH_HAS_EIGEN)
#include <Eigen/Sparse>
#endif

namespace sph {
namespace linalg {

struct MatrixEntry {
    Index row;
    Index column;
    Real value;

    MatrixEntry(Index r, Index c, Real v) : row(r), column(c), value(v) {}
};

// Host-side triplet builder.  Duplicate entries are summed when the matrix is
// compressed, which matches the usual finite-element/finite-volume assembly.
class SparseMatrixBuilder {
public:
    SparseMatrixBuilder(Index rows, Index columns)
        : rows_(rows), columns_(columns) {
        if (rows < 0 || columns < 0) {
            throw std::invalid_argument("sparse matrix dimensions must be non-negative");
        }
    }

    void add(Index row, Index column, Real value) {
        if (row < 0 || row >= rows_ || column < 0 || column >= columns_) {
            throw std::out_of_range("sparse matrix entry is outside the matrix");
        }
        entries_.push_back(MatrixEntry(row, column, value));
    }

    Index rows() const { return rows_; }
    Index columns() const { return columns_; }
    const std::vector<MatrixEntry>& entries() const { return entries_; }

#if defined(SPH_HAS_EIGEN)
    Eigen::SparseMatrix<Real> compressed() const {
        Eigen::SparseMatrix<Real> matrix(rows_, columns_);
        std::vector<Eigen::Triplet<Real> > triplets;
        triplets.reserve(entries_.size());
        for (Size i = 0; i < entries_.size(); ++i) {
            triplets.push_back(Eigen::Triplet<Real>(
                entries_[i].row, entries_[i].column, entries_[i].value));
        }
        matrix.setFromTriplets(triplets.begin(), triplets.end());
        matrix.makeCompressed();
        return matrix;
    }
#endif

private:
    Index rows_;
    Index columns_;
    std::vector<MatrixEntry> entries_;
};

} // namespace linalg
} // namespace sph
