#pragma once

#include <cstddef>
#include <type_traits>
#include <vector>

#include "sph/comm/comm.hpp"

namespace sph {
namespace comm {

// Edge-coloured pairwise exchange.  MPI_Sendrecv needs both endpoints of an
// edge to call it at the same time.  A slab has edges (i, i+1); colouring each
// edge by min(i, i+1) % 2 lets every rank exchange at most one edge per phase.
inline bool slab_edge_phase(int rank, int peer, int phase) {
    if (peer < 0 || peer == rank) return false;
    const int edge = rank < peer ? rank : peer;
    return (edge & 1) == phase;
}

// Exchange one edge. Both endpoints must call this with the same peer and tag.
// T must be trivially copyable because the payload is exchanged as raw bytes.
template <class T>
std::vector<T> exchange_edge(const Comm& comm, int peer,
                             const std::vector<T>& outgoing, int tag) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "exchange_edge requires a trivially copyable payload");

    int send_count = static_cast<int>(outgoing.size());
    int recv_count = 0;
    comm.send_recv(&send_count, static_cast<int>(sizeof(send_count)), peer, tag,
                   &recv_count, static_cast<int>(sizeof(recv_count)), peer, tag);

    std::vector<T> incoming(static_cast<std::size_t>(recv_count));
    T send_dummy = T();
    T recv_dummy = T();
    const void* send_ptr = outgoing.empty() ? &send_dummy : outgoing.data();
    void* recv_ptr = incoming.empty() ? &recv_dummy : incoming.data();
    comm.send_recv(send_ptr, send_count * static_cast<int>(sizeof(T)), peer,
                   tag + 1, recv_ptr,
                   recv_count * static_cast<int>(sizeof(T)), peer, tag + 1);
    return incoming;
}

} // namespace comm
} // namespace sph
