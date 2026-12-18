#pragma once

#include "sph/comm/comm.hpp"
#include "sph/comm/serial_comm.hpp"

#if defined(SPH_HAS_MPI)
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
