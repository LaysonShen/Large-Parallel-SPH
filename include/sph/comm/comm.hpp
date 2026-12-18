#pragma once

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

    virtual Real allreduce_sum(Real value) const = 0;
    virtual Real allreduce_max(Real value) const = 0;

    // Broadcast from rank 0.
    virtual void bcast(Real& value) const = 0;
};

} // namespace comm
} // namespace sph
