#pragma once

#include <type_traits>
#include <vector>

#include "sph/comm/comm.hpp"
#include "sph/comm/pairwise_exchange.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace comm {

// Host-side ghost particle received from a neighbouring slab.
//
// It carries every per-particle field the solver reads while evaluating
// forces, plus owner_rank so a ghost can be traced back to the rank that
// supplied it (and migrated later).  The struct is trivially copyable on
// purpose: it travels through Comm::send_recv as raw bytes.
struct GhostParticle {
    Vec3 position;
    Vec3 velocity;
    Vec3 acceleration;
    Real mass;
    Real density;
    Real pressure;
    Real h;
    Index material;
    int owner_rank;
};

namespace detail {

// Copy the first elements of a backend view into a host vector.
template <class Backend, class T>
void copy_field_to_host(std::vector<T>& out,
                        const typename Backend::template View<T>& view) {
    if (out.empty() || view.size() == 0) return;

    typename Backend::template HostView<T> host =
        Backend::template make_host<T>(view.size());
    Backend::template copy_to_host<T>(host, view);

    const Size n = out.size() < host.size() ? out.size() : host.size();
    for (Size i = 0; i < n; ++i) {
        out[i] = Backend::template host_at<T>(host, i);
    }
}

inline void append(std::vector<GhostParticle>& dst,
                   const std::vector<GhostParticle>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

} // namespace detail

// Exchange one halo layer of particles between neighbouring x-slabs.
//
// Every rank packs the particles within `halo_width` of its lower boundary
// (sent to the lower neighbour) and within `halo_width` of its upper boundary
// (sent to the upper neighbour).  Edge-coloured pairwise exchange
// (exchange_edge / slab_edge_phase) guarantees that a rank talks to at most
// one peer per phase.  The periodic wrap edge (rank 0 <-> rank size-1) is
// exchanged afterwards with its own tag, so rank 0 never has to talk to both
// its normal upper neighbour and its wrapped lower neighbour at once.
//
// Callers usually pass halo_width = 2h.  With very thin slabs a particle can
// sit inside both halo layers and therefore arrive twice; the caller is
// responsible for de-duplicating by position if that matters.
//
// Returns the ghosts received from both neighbours as host-side PODs.
template <class Backend>
std::vector<GhostParticle> exchange_slab_halo(
        const ParticleSet<Backend>& particles,
        const SlabDecomposition& slabs,
        const Comm& comm,
        Real halo_width,
        int tag = 100,
        const std::vector<Real>* smoothing_lengths = nullptr) {
    static_assert(std::is_trivially_copyable<GhostParticle>::value,
                  "GhostParticle must stay trivially copyable");

    std::vector<GhostParticle> ghosts;

    const int rank = comm.rank();
    const int size = slabs.size();
    if (size <= 1 || comm.size() <= 1) return ghosts;
    if (rank < 0 || rank >= size) return ghosts;
    if (!(halo_width > Real(0))) return ghosts;

    const SlabBounds bounds = slabs.bounds(rank);
    const Real lower = bounds.lower;
    const Real upper = bounds.upper;

    // Non-wrapping neighbours drive the even/odd phases; the periodic wrap
    // edge is exchanged afterwards.  Packing uses the effective peer instead,
    // so rank 0 still fills lower_out when the slab is periodic (that buffer
    // goes to rank size-1 in the wrap phase).
    const bool periodic = slabs.periodic();
    const int lower_normal = rank > 0 ? rank - 1 : -1;
    const int upper_normal = rank + 1 < size ? rank + 1 : -1;
    const int lower_peer = lower_normal >= 0 ? lower_normal
                                             : (periodic ? size - 1 : -1);
    const int upper_peer = upper_normal >= 0 ? upper_normal
                                             : (periodic ? 0 : -1);

    const Size n = particles.count;
    std::vector<Vec3> position(n), velocity(n), acceleration(n);
    std::vector<Real> mass(n), density(n), pressure(n);
    std::vector<Index> material(n);

    detail::copy_field_to_host<Backend, Vec3>(position, particles.position);
    detail::copy_field_to_host<Backend, Vec3>(velocity, particles.velocity);
    detail::copy_field_to_host<Backend, Vec3>(acceleration, particles.acceleration);
    detail::copy_field_to_host<Backend, Real>(mass, particles.mass);
    detail::copy_field_to_host<Backend, Real>(density, particles.density);
    detail::copy_field_to_host<Backend, Real>(pressure, particles.pressure);
    detail::copy_field_to_host<Backend, Index>(material, particles.material);

    std::vector<GhostParticle> lower_out;
    std::vector<GhostParticle> upper_out;

    for (Size i = 0; i < n; ++i) {
        GhostParticle ghost;
        ghost.position = position[i];
        ghost.velocity = velocity[i];
        ghost.acceleration = acceleration[i];
        ghost.mass = mass[i];
        ghost.density = density[i];
        ghost.pressure = pressure[i];
        ghost.h = (smoothing_lengths && i < smoothing_lengths->size())
                      ? (*smoothing_lengths)[i]
                      : Real(0);
        ghost.material = material[i];
        ghost.owner_rank = rank;

        const bool near_lower = position[i].x - lower <= halo_width;
        const bool near_upper = upper - position[i].x <= halo_width;

        if (near_lower && lower_peer >= 0 && lower_peer != rank) {
            lower_out.push_back(ghost);
        }
        if (near_upper && upper_peer >= 0 && upper_peer != rank) {
            upper_out.push_back(ghost);
        }
    }

    // Normal even/odd edge phases: edges (0,1), (2,3), ... then (1,2), (3,4), ...
    for (int phase = 0; phase < 2; ++phase) {
        if (lower_normal >= 0 && slab_edge_phase(rank, lower_normal, phase)) {
            detail::append(ghosts,
                           exchange_edge(comm, lower_normal, lower_out, tag));
        }
        if (upper_normal >= 0 && slab_edge_phase(rank, upper_normal, phase)) {
            detail::append(ghosts,
                           exchange_edge(comm, upper_normal, upper_out, tag));
        }
    }

    // Periodic wrap edge, after the normal phases and on its own tags.
    if (periodic) {
        const int wrap_tag = tag + 2;
        if (rank == 0) {
            detail::append(ghosts,
                           exchange_edge(comm, size - 1, lower_out, wrap_tag));
        } else if (rank == size - 1) {
            detail::append(ghosts,
                           exchange_edge(comm, 0, upper_out, wrap_tag));
        }
    }

    return ghosts;
}

} // namespace comm
} // namespace sph
