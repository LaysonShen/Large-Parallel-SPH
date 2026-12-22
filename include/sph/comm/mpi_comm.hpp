#pragma once

#include "sph/comm/comm.hpp"
#include "sph/comm/serial_comm.hpp"

#if defined(SPH_HAS_MPI)
#include <limits>
#include <stdexcept>
#include <vector>
#include <mpi.h>
#endif

namespace sph {
namespace comm {

#if defined(SPH_HAS_MPI)

// Thin wrapper around an MPI communicator.  MPI itself is initialized and
// finalized through the helpers below; this class does not own MPI_COMM_WORLD.
class MpiComm final : public Comm {
public:
    explicit MpiComm(MPI_Comm communicator = MPI_COMM_WORLD)
        : communicator_(communicator), rank_(0), size_(1) {
        MPI_Comm_rank(communicator_, &rank_);
        MPI_Comm_size(communicator_, &size_);
    }

    int rank() const override { return rank_; }
    int size() const override { return size_; }

    void barrier() const override { MPI_Barrier(communicator_); }
    void abort(int code) const override { MPI_Abort(communicator_, code); }

    Real allreduce_sum(Real value) const override {
        Real result = Real(0);
        MPI_Allreduce(&value, &result, 1, real_datatype(), MPI_SUM, communicator_);
        return result;
    }

    Real allreduce_max(Real value) const override {
        Real result = Real(0);
        MPI_Allreduce(&value, &result, 1, real_datatype(), MPI_MAX, communicator_);
        return result;
    }

    void bcast(Real& value) const override {
        MPI_Bcast(&value, 1, real_datatype(), 0, communicator_);
    }

    void send_recv(const void* send_data, int send_count, int dest,
                   int send_tag, void* recv_data, int recv_count,
                   int source, int recv_tag) const override {
        MPI_Sendrecv(send_data, send_count, MPI_BYTE, dest, send_tag,
                     recv_data, recv_count, MPI_BYTE, source, recv_tag,
                     communicator_, MPI_STATUS_IGNORE);
    }

    std::vector<unsigned char> gather_bytes(const void* data,
                                            Size bytes) const override {
        if (bytes > 0 && data == nullptr) {
            throw std::invalid_argument(
                "MpiComm::gather_bytes received null data");
        }
        const unsigned long long local =
            static_cast<unsigned long long>(bytes);
        unsigned long long largest = 0;
        unsigned long long total = 0;
        MPI_Allreduce(&local, &largest, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                      communicator_);
        MPI_Allreduce(&local, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                      communicator_);
        const unsigned long long limit =
            static_cast<unsigned long long>(std::numeric_limits<int>::max());
        if (largest > limit || total > limit) {
            throw std::runtime_error(
                "MpiComm::gather_bytes buffer exceeds the MPI int count range");
        }

        std::vector<unsigned long long> lengths;
        if (rank_ == 0) {
            lengths.resize(static_cast<Size>(size_));
        }
        MPI_Gather(&local, 1, MPI_UNSIGNED_LONG_LONG,
                   rank_ == 0 && !lengths.empty() ? lengths.data() : nullptr,
                   1, MPI_UNSIGNED_LONG_LONG, 0, communicator_);

        std::vector<int> counts;
        std::vector<int> displacements;
        std::vector<unsigned char> result;
        if (rank_ == 0) {
            result.resize(static_cast<Size>(total));
            counts.resize(static_cast<Size>(size_));
            displacements.resize(static_cast<Size>(size_));
            int offset = 0;
            for (int rank = 0; rank < size_; ++rank) {
                counts[static_cast<Size>(rank)] =
                    static_cast<int>(lengths[static_cast<Size>(rank)]);
                displacements[static_cast<Size>(rank)] = offset;
                offset += counts[static_cast<Size>(rank)];
            }
        }

        unsigned char dummy = 0;
        const void* send_buffer = bytes > 0 ? data : &dummy;
        void* receive_buffer =
            !result.empty() ? static_cast<void*>(result.data()) : &dummy;
        MPI_Gatherv(send_buffer, static_cast<int>(bytes), MPI_BYTE,
                    receive_buffer,
                    rank_ == 0 && !counts.empty() ? counts.data() : nullptr,
                    rank_ == 0 && !displacements.empty()
                        ? displacements.data()
                        : nullptr,
                    MPI_BYTE, 0, communicator_);
        return result;
    }

    MPI_Comm communicator() const { return communicator_; }
    MPI_Comm handle() const { return communicator_; }

private:
    static MPI_Datatype real_datatype() { return MPI_DOUBLE; }

    MPI_Comm communicator_;
    int rank_;
    int size_;
};

#else

// Keep MPI-facing code source-compatible in a serial build.
using MpiComm = SerialComm;

#endif

// Idempotent process-level MPI helpers.  In a serial build they are no-ops.
inline bool initialized() {
#if defined(SPH_HAS_MPI)
    int flag = 0;
    MPI_Initialized(&flag);
    return flag != 0;
#else
    return true;
#endif
}

inline bool finalized() {
#if defined(SPH_HAS_MPI)
    int flag = 0;
    MPI_Finalized(&flag);
    return flag != 0;
#else
    return false;
#endif
}

inline bool initialize(int& argc, char**& argv) {
#if defined(SPH_HAS_MPI)
    if (finalized()) return false;
    if (!initialized()) return MPI_Init(&argc, &argv) == MPI_SUCCESS;
    return true;
#else
    (void)argc;
    (void)argv;
    return true;
#endif
}

inline bool initialize() {
    int argc = 0;
    char** argv = nullptr;
    return initialize(argc, argv);
}

inline void finalize() {
#if defined(SPH_HAS_MPI)
    if (finalized() || !initialized()) return;
    MPI_Finalize();
#endif
}

} // namespace comm
} // namespace sph
