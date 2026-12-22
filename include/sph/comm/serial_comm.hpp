#pragma once

#include <cstring>
#include <stdexcept>
#include <vector>

#include "sph/comm/comm.hpp"

namespace sph {
namespace comm {

// Single-rank communication implementation used by serial builds and tests.
class SerialComm final : public Comm {
public:
    int rank() const override { return 0; }
    int size() const override { return 1; }

    void barrier() const override {}
    void abort(int) const override {}

    Real allreduce_sum(Real value) const override { return value; }
    Real allreduce_max(Real value) const override { return value; }

    void bcast(Real&) const override {}

    void send_recv(const void* send_data, int send_count, int dest,
                   int send_tag, void* recv_data, int recv_count,
                   int source, int recv_tag) const override {
        (void)send_tag;
        (void)recv_tag;
        if (dest != 0 || source != 0) {
            throw std::runtime_error("SerialComm cannot communicate with another rank");
        }
        const int count = send_count < recv_count ? send_count : recv_count;
        if (count > 0) {
            std::memmove(recv_data, send_data, static_cast<std::size_t>(count));
        }
    }

    std::vector<unsigned char> gather_bytes(const void* data,
                                            Size bytes) const override {
        if (bytes > 0 && data == nullptr) {
            throw std::invalid_argument(
                "SerialComm::gather_bytes received null data");
        }
        std::vector<unsigned char> result(bytes);
        if (bytes > 0) {
            std::memcpy(result.data(), data, bytes);
        }
        return result;
    }
};

} // namespace comm
} // namespace sph
