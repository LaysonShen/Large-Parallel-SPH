#pragma once

#include "sph/comm/comm.hpp"

namespace sph {
namespace comm {

// Single-rank communication implementation used by serial builds and tests.
class SerialComm final : public Comm {
public:
    int rank() const override { return 0; }
    int size() const override { return 1; }

    void barrier() const override {}

    Real allreduce_sum(Real value) const override { return value; }
    Real allreduce_max(Real value) const override { return value; }

    void bcast(Real&) const override {}
};

} // namespace comm
} // namespace sph
