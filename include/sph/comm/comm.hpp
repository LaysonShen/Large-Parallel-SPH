#pragma once

#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"

namespace sph {
namespace comm {

// Minimal collective-communication contract for host-side solver logic.
// Implementations must be called collectively by every rank.
class Comm {
public:
    virtual ~Comm() {}

    virtual int rank() const = 0;
    virtual int size() const = 0;

    virtual void barrier() const = 0;
    virtual void abort(int code) const = 0;

    virtual Real allreduce_sum(Real value) const = 0;
    virtual Real allreduce_max(Real value) const = 0;

    // Broadcast from rank 0.
    virtual void bcast(Real& value) const = 0;

    // Blocking pairwise exchange of byte buffers. Counts are in bytes. This is
    // the primitive used by halo exchange and particle migration; it maps to
    // MPI_Sendrecv and avoids the deadlock of separate blocking sends.
    virtual void send_recv(const void* send_data, int send_count, int dest,
                           int send_tag, void* recv_data, int recv_count,
                           int source, int recv_tag) const = 0;

    // Collective gather of variable-length byte buffers to rank 0.  The
    // result on rank 0 is the concatenation of rank 0..size-1 buffers in rank
    // order; every other rank receives an empty vector.  Counts are in bytes.
    // The default keeps older Comm subclasses source-compatible; concrete
    // implementations used for distributed output override it.
    virtual std::vector<unsigned char> gather_bytes(const void*, Size) const {
        throw std::runtime_error("Comm::gather_bytes is not implemented");
    }
};

} // namespace comm
} // namespace sph
