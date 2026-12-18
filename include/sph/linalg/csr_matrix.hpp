#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/linalg/sparse_matrix.hpp"

namespace sph {
namespace linalg {

// Backend-resident CSR matrix.  Assembly happens on the host, then the row
// offsets, column indices and values are copied into Backend::View storage so
// matrix-vector products can run through Backend::for_each.
template <class Backend>
class CsrMatrix {
public:
    using IndexView = typename Backend::template View<Index>;
    using ValueView = typename Backend::template View<Real>;

    CsrMatrix()
        : rows_(0),
          columns_(0),
          row_offsets_(Backend::template make_view<Index>(1)),
          column_indices_(Backend::template make_view<Index>(0)),
          values_(Backend::template make_view<Real>(0)) {}

    CsrMatrix(Index rows, Index columns,
              const std::vector<Index>& row_offsets,
              const std::vector<Index>& column_indices,
              const std::vector<Real>& values)
        : rows_(rows), columns_(columns) {
        if (rows < 0 || columns < 0) {
            throw std::invalid_argument(
                "CSR matrix dimensions must be non-negative");
        }
        if (row_offsets.size() != static_cast<Size>(rows + 1)) {
            throw std::invalid_argument("CSR row offsets must have rows + 1 entries");
        }
        if (column_indices.size() != values.size()) {
            throw std::invalid_argument(
                "CSR column indices and values must have equal length");
        }
        if (row_offsets[0] != 0 ||
            row_offsets.back() != static_cast<Index>(values.size())) {
            throw std::invalid_argument("CSR row offsets do not match the values");
        }
        for (Index row = 0; row < rows; ++row) {
            if (row_offsets[static_cast<Size>(row)] >
                row_offsets[static_cast<Size>(row + 1)]) {
                throw std::invalid_argument("CSR row offsets must not decrease");
            }
        }
        for (Size k = 0; k < column_indices.size(); ++k) {
            if (column_indices[k] < 0 || column_indices[k] >= columns) {
                throw std::out_of_range("CSR column index is outside the matrix");
            }
        }
        row_offsets_ = upload(row_offsets);
        column_indices_ = upload(column_indices);
        values_ = upload(values);
    }

    static CsrMatrix from_builder(const SparseMatrixBuilder& builder) {
        std::vector<MatrixEntry> entries = builder.entries();
        std::sort(entries.begin(), entries.end(),
                  [](const MatrixEntry& a, const MatrixEntry& b) {
                      if (a.row != b.row) return a.row < b.row;
                      return a.column < b.column;
                  });

        std::vector<Index> row_counts(static_cast<Size>(builder.rows()), 0);
        std::vector<Index> columns;
        std::vector<Real> values;
        Index last_row = -1;
        Index last_column = -1;
        for (Size k = 0; k < entries.size(); ++k) {
            const MatrixEntry& entry = entries[k];
            if (entry.row == last_row && entry.column == last_column) {
                values.back() += entry.value;
            } else {
                columns.push_back(entry.column);
                values.push_back(entry.value);
                ++row_counts[static_cast<Size>(entry.row)];
                last_row = entry.row;
                last_column = entry.column;
            }
        }

        std::vector<Index> offsets(static_cast<Size>(builder.rows()) + 1, 0);
        for (Index row = 0; row < builder.rows(); ++row) {
            offsets[static_cast<Size>(row + 1)] =
                offsets[static_cast<Size>(row)] +
                row_counts[static_cast<Size>(row)];
        }
        return CsrMatrix(builder.rows(), builder.columns(), offsets, columns,
                         values);
    }

    Index rows() const { return rows_; }
    Index columns() const { return columns_; }
    Index nonzeros() const { return static_cast<Index>(values_.size()); }

    const IndexView& row_offsets() const { return row_offsets_; }
    const IndexView& column_indices() const { return column_indices_; }
    const ValueView& values() const { return values_; }

    void multiply(const ValueView& x, ValueView& y) const {
        if (x.size() < static_cast<Size>(columns_)) {
            throw std::invalid_argument(
                "CSR multiply input is shorter than the column count");
        }
        if (y.size() < static_cast<Size>(rows_)) {
            throw std::invalid_argument(
                "CSR multiply output is shorter than the row count");
        }
        const IndexView offsets = row_offsets_;
        const IndexView columns = column_indices_;
        const ValueView values = values_;
        Backend::for_each(rows_, SPH_DEVICE_LAMBDA(Index row) {
            Real sum = Real(0);
            for (Index k = offsets(row); k < offsets(row + 1); ++k) {
                sum += values(k) * x(columns(k));
            }
            y(row) = sum;
        });
    }

private:
    template <class T>
    static typename Backend::template View<T> upload(
        const std::vector<T>& source) {
        typename Backend::template View<T> device =
            Backend::template make_view<T>(source.size());
        typename Backend::template HostView<T> host =
            Backend::template make_host<T>(source.size());
        for (Size i = 0; i < source.size(); ++i) {
            Backend::template host_at<T>(host, i) = source[i];
        }
        Backend::template copy_from_host<T>(device, host);
        return device;
    }

    Index rows_;
    Index columns_;
    IndexView row_offsets_;
    IndexView column_indices_;
    ValueView values_;
};

} // namespace linalg
} // namespace sph
