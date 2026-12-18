#pragma once

#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sph/core/types.hpp"

namespace sph {
namespace linalg {

// Contiguous global row ownership.  offsets[r] is the first row owned by rank
// r and offsets[r + 1] is one past its last row.
struct RowPartition {
    std::vector<Size> offsets;

    RowPartition() { offsets.push_back(0); }
    explicit RowPartition(std::vector<Size> values)
        : offsets(std::move(values)) {
        if (offsets.empty()) offsets.push_back(0);
    }

    static RowPartition uniform(Size global_size, int rank_count) {
        if (rank_count <= 0) {
            throw std::invalid_argument("row partition needs at least one rank");
        }
        std::vector<Size> values(static_cast<std::size_t>(rank_count) + 1, 0);
        for (int rank = 0; rank <= rank_count; ++rank) {
            values[static_cast<std::size_t>(rank)] =
                global_size * static_cast<Size>(rank) /
                static_cast<Size>(rank_count);
        }
        return RowPartition(std::move(values));
    }

    int rank_count() const {
        return offsets.empty() ? 0 : static_cast<int>(offsets.size()) - 1;
    }
    Size global_size() const { return offsets.empty() ? 0 : offsets.back(); }
    Size local_size(int rank) const {
        return offsets[static_cast<std::size_t>(rank) + 1] -
               offsets[static_cast<std::size_t>(rank)];
    }
    Size local_to_global(int rank, Size local) const {
        return offsets[static_cast<std::size_t>(rank)] + local;
    }
    int owner(Size global) const {
        const auto it = std::upper_bound(offsets.begin(), offsets.end(), global);
        int rank = static_cast<int>(it - offsets.begin()) - 1;
        if (rank < 0) rank = 0;
        if (rank >= rank_count()) rank = rank_count() - 1;
        return rank;
    }
};

// Row-owned CSR matrix with global column indices.  setup_exchange() discovers
// which neighbours need which rows, and multiply() performs the halo exchange
// before the local SpMV.
struct DistributedCsrMatrix {
    RowPartition partition;
    int rank;
    Size local_rows;
    std::vector<Size> row_begin;
    std::vector<Index> columns;
    std::vector<Real> values;

    std::vector<int> neighbors;
    std::vector<std::vector<Size> > send_indices;
    std::vector<std::vector<Index> > recv_globals;

    DistributedCsrMatrix() : rank(0), local_rows(0) { row_begin.push_back(0); }

    void add_row(const std::vector<Index>& row_columns,
                 const std::vector<Real>& row_values) {
        if (row_columns.size() != row_values.size()) {
            throw std::invalid_argument("CSR row size mismatch");
        }
        columns.insert(columns.end(), row_columns.begin(), row_columns.end());
        values.insert(values.end(), row_values.begin(), row_values.end());
        row_begin.push_back(columns.size());
        ++local_rows;
    }

    template <class Comm>
    void setup_exchange(const Comm& comm) {
        const int size = comm.size();
        send_indices.assign(static_cast<std::size_t>(size), std::vector<Size>());
        recv_globals.assign(static_cast<std::size_t>(size), std::vector<Index>());

        for (Size p = 0; p < columns.size(); ++p) {
            const Index global = columns[p];
            const int owner = partition.owner(static_cast<Size>(global));
            if (owner == rank) continue;
            std::vector<Index>& needed = recv_globals[static_cast<std::size_t>(owner)];
            if (std::find(needed.begin(), needed.end(), global) == needed.end()) {
                needed.push_back(global);
            }
        }
        for (int other = 0; other < size; ++other) {
            std::vector<Index>& needed = recv_globals[static_cast<std::size_t>(other)];
            std::sort(needed.begin(), needed.end());
            needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        }

        for (int other = 0; other < size; ++other) {
            if (other == rank) continue;
            int send_count =
                static_cast<int>(recv_globals[static_cast<std::size_t>(other)].size());
            int recv_count = 0;
            comm.send_recv(&send_count, static_cast<int>(sizeof(int)), other, 9100,
                           &recv_count, static_cast<int>(sizeof(int)), other, 9100);
            std::vector<Index> requested(static_cast<std::size_t>(recv_count));
            if (send_count > 0 || recv_count > 0) {
                comm.send_recv(
                    recv_globals[static_cast<std::size_t>(other)].data(),
                    static_cast<int>(static_cast<std::size_t>(send_count) *
                                     sizeof(Index)),
                    other, 9101, requested.data(),
                    static_cast<int>(static_cast<std::size_t>(recv_count) *
                                     sizeof(Index)),
                    other, 9101);
            }
            for (Size k = 0; k < requested.size(); ++k) {
                const Size global = static_cast<Size>(requested[k]);
                if (partition.owner(global) != rank) {
                    throw std::runtime_error(
                        "distributed matrix received a request for a non-owned row");
                }
                send_indices[static_cast<std::size_t>(other)].push_back(
                    global - partition.offsets[static_cast<std::size_t>(rank)]);
            }
        }

        neighbors.clear();
        for (int other = 0; other < size; ++other) {
            if (other == rank) continue;
            if (!send_indices[static_cast<std::size_t>(other)].empty() ||
                !recv_globals[static_cast<std::size_t>(other)].empty()) {
                neighbors.push_back(other);
            }
        }
    }

    template <class Comm>
    std::vector<Real> multiply(const std::vector<Real>& x,
                               const Comm& comm) const {
        if (x.size() != local_rows) {
            throw std::invalid_argument("distributed SpMV vector size mismatch");
        }
        std::map<Index, Real> ghosts;
        for (Size n = 0; n < neighbors.size(); ++n) {
            const int other = neighbors[n];
            const std::vector<Size>& send_rows =
                send_indices[static_cast<std::size_t>(other)];
            const std::vector<Index>& recv_rows =
                recv_globals[static_cast<std::size_t>(other)];
            std::vector<Real> send(send_rows.size());
            for (Size k = 0; k < send_rows.size(); ++k) send[k] = x[send_rows[k]];
            std::vector<Real> recv(recv_rows.size());
            comm.send_recv(
                send.data(),
                static_cast<int>(send.size() * sizeof(Real)), other, 9200,
                recv.data(),
                static_cast<int>(recv.size() * sizeof(Real)), other, 9200);
            for (Size k = 0; k < recv_rows.size(); ++k) {
                ghosts[recv_rows[k]] = recv[k];
            }
        }

        std::vector<Real> y(local_rows, Real(0));
        for (Size i = 0; i < local_rows; ++i) {
            for (Size p = row_begin[i]; p < row_begin[i + 1]; ++p) {
                const Index global = columns[p];
                const int owner = partition.owner(static_cast<Size>(global));
                const Real value =
                    owner == rank
                        ? x[static_cast<Size>(global) -
                            partition.offsets[static_cast<std::size_t>(rank)]]
                        : ghosts[global];
                y[i] += values[p] * value;
            }
        }
        return y;
    }
};

} // namespace linalg
} // namespace sph
