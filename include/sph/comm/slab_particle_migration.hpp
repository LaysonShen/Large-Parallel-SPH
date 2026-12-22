#pragma once

#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/comm/comm.hpp"
#include "sph/comm/pairwise_exchange.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace comm {

// Result of one slab migration pass.  remaining is the final number of
// particles held by this rank after outgoing particles were removed and
// incoming particles were appended.
struct SlabMigrationStats {
    Size sent_lower;
    Size sent_upper;
    Size received_lower;
    Size received_upper;
    Size remaining;

    SlabMigrationStats()
        : sent_lower(0),
          sent_upper(0),
          received_lower(0),
          received_upper(0),
          remaining(0) {}
};

namespace slab_migration_detail {

// One complete particle record.  Keep this trivially copyable: it is sent as
// raw bytes through Comm::send_recv.
struct Payload {
    Vec3 position;
    Vec3 velocity;
    Vec3 acceleration;
    Real mass;
    Real density;
    Real pressure;
    Real h;
    Index material;
};

inline bool is_periodic_wrap_edge(const SlabDecomposition& slabs, int a, int b) {
    return slabs.periodic() && slabs.size() > 2 &&
           ((a == 0 && b == slabs.size() - 1) ||
            (a == slabs.size() - 1 && b == 0));
}

inline void append(std::vector<Payload>& destination,
                   const std::vector<Payload>& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

} // namespace slab_migration_detail

// Migrate particles across a one-dimensional slab decomposition.
//
// Ownership is [local_begin, local_end).  Particles below local_begin go to
// the lower neighbour and particles at/above local_end go to the upper
// neighbour.  A particle at a domain edge with no neighbour in that direction
// is retained rather than dropped.  Periodic wrap edges are exchanged in a
// separate phase from the ordinary (i, i+1) edges.
//
// Ordering is deterministic: particles that stay keep their original order,
// followed by particles received from the lower side, then from the upper
// side.  Within each group, the peer's outgoing order is preserved.
template <class Backend>
SlabMigrationStats migrate_slab_particles(ParticleSet<Backend>& particles,
                                          const SlabDecomposition& slabs,
                                          const Comm& comm,
                                          int tag = 200, bool trace = false,
                                          std::vector<Real>* smoothing_lengths = nullptr) {
    using slab_migration_detail::Payload;

    static_assert(std::is_trivially_copyable<Payload>::value,
                  "slab migration payload must be trivially copyable");

    if (slabs.size() <= 0 || comm.size() != slabs.size()) {
        throw std::invalid_argument(
            "slab decomposition size must match communicator size");
    }

    const int rank = comm.rank();
    if (rank < 0 || rank >= slabs.size()) {
        throw std::invalid_argument(
            "communicator rank is outside the slab decomposition");
    }
    if (tag < 0) {
        throw std::invalid_argument("slab migration tag must be non-negative");
    }

    const Size local_count = particles.size();
    std::vector<Payload> local(local_count);

    // Stage every field on the host before changing the ParticleSet storage.
    {
        backend::HostBuffer<Backend, Vec3> host_position(particles.position, false);
        backend::HostBuffer<Backend, Vec3> host_velocity(particles.velocity, false);
        backend::HostBuffer<Backend, Vec3> host_acceleration(particles.acceleration, false);
        backend::HostBuffer<Backend, Real> host_mass(particles.mass, false);
        backend::HostBuffer<Backend, Real> host_density(particles.density, false);
        backend::HostBuffer<Backend, Real> host_pressure(particles.pressure, false);
        backend::HostBuffer<Backend, Index> host_material(particles.material, false);

        for (Size i = 0; i < local_count; ++i) {
            Payload& payload = local[i];
            payload.position = Backend::template host_at<Vec3>(host_position.host(), i);
            payload.velocity = Backend::template host_at<Vec3>(host_velocity.host(), i);
            payload.acceleration =
                Backend::template host_at<Vec3>(host_acceleration.host(), i);
            payload.mass = Backend::template host_at<Real>(host_mass.host(), i);
            payload.density = Backend::template host_at<Real>(host_density.host(), i);
            payload.pressure = Backend::template host_at<Real>(host_pressure.host(), i);
            payload.h = (smoothing_lengths && i < smoothing_lengths->size())
                            ? (*smoothing_lengths)[i]
                            : Real(0);
            payload.material = Backend::template host_at<Index>(host_material.host(), i);
        }
    }

    Real local_begin = Real(0);
    Real local_end = Real(0);
    slabs.bounds(rank, local_begin, local_end);

    int lower = slabs.lower_neighbor(rank);
    int upper = slabs.upper_neighbor(rank);

    // A one-rank periodic decomposition reports rank itself as both
    // neighbours.  Treat that as "no exchange" rather than sending to self.
    if (lower == rank) lower = -1;
    if (upper == rank) upper = -1;

    std::vector<Payload> stay;
    std::vector<Payload> send_lower;
    std::vector<Payload> send_upper;
    stay.reserve(local.size());
    send_lower.reserve(local.size());
    send_upper.reserve(local.size());

    for (Size i = 0; i < local.size(); ++i) {
        const Payload& payload = local[i];
        if (payload.position.x < local_begin) {
            if (lower >= 0) {
                send_lower.push_back(payload);
            } else {
                stay.push_back(payload);
            }
        } else if (payload.position.x >= local_end) {
            if (upper >= 0) {
                send_upper.push_back(payload);
            } else {
                stay.push_back(payload);
            }
        } else {
            stay.push_back(payload);
        }
    }

    std::vector<Payload> received_lower;
    std::vector<Payload> received_upper;

    const auto exchange_with_peer = [&](int peer, int exchange_tag) {
        if (peer < 0) return;

        std::vector<Payload> outgoing;
        if (peer == lower) slab_migration_detail::append(outgoing, send_lower);
        if (peer == upper) slab_migration_detail::append(outgoing, send_upper);

        if (outgoing.size() >
            static_cast<Size>(std::numeric_limits<int>::max())) {
            throw std::length_error("slab migration payload exceeds int count range");
        }

        if (trace) {
            std::cerr << "rank " << rank << " migrate_exchange_begin peer="
                      << peer << " tag=" << exchange_tag << std::endl;
        }
        const std::vector<Payload> incoming =
            exchange_edge(comm, peer, outgoing, exchange_tag);
        if (trace) {
            std::cerr << "rank " << rank << " migrate_exchange_end peer="
                      << peer << " tag=" << exchange_tag << std::endl;
        }

        // For a two-rank periodic slab the same peer is both neighbours.
        // Count that exchange on the lower side so the two counters never
        // double-count one incoming payload.
        if (peer == lower) {
            received_lower.insert(received_lower.end(), incoming.begin(), incoming.end());
        } else if (peer == upper) {
            received_upper.insert(received_upper.end(), incoming.begin(), incoming.end());
        }
    };

    // Ordinary slab edges, coloured so a rank participates in at most one
    // exchange per phase.  The periodic wrap edge is excluded here.
    for (int phase = 0; phase < 2; ++phase) {
        int peer = -1;
        if (lower >= 0 &&
            !slab_migration_detail::is_periodic_wrap_edge(slabs, rank, lower) &&
            slab_edge_phase(rank, lower, phase)) {
            peer = lower;
        } else if (upper >= 0 &&
                   !slab_migration_detail::is_periodic_wrap_edge(slabs, rank, upper) &&
                   slab_edge_phase(rank, upper, phase)) {
            peer = upper;
        }

        if (peer >= 0) exchange_with_peer(peer, tag + phase * 2);
    }

    // The wrap edge (last, 0) is a separate phase.  For two ranks it is the
    // same as the ordinary edge and was already handled above.
    if (slabs.periodic() && slabs.size() > 2) {
        int peer = -1;
        if (rank == 0) peer = slabs.size() - 1;
        else if (rank == slabs.size() - 1) peer = 0;
        if (peer >= 0) exchange_with_peer(peer, tag + 4);
    }

    std::vector<Payload> result;
    result.reserve(stay.size() + received_lower.size() + received_upper.size());
    result.insert(result.end(), stay.begin(), stay.end());
    result.insert(result.end(), received_lower.begin(), received_lower.end());
    result.insert(result.end(), received_upper.begin(), received_upper.end());

    SlabMigrationStats stats;
    stats.sent_lower = send_lower.size();
    stats.sent_upper = send_upper.size();
    stats.received_lower = received_lower.size();
    stats.received_upper = received_upper.size();
    stats.remaining = result.size();

    // Rebuild all SoA fields on the host and upload once.
    particles.resize(result.size());
    if (smoothing_lengths) {
        smoothing_lengths->resize(result.size());
        for (Size i = 0; i < result.size(); ++i) {
            (*smoothing_lengths)[i] = result[i].h;
        }
    }
    if (!result.empty()) {
        backend::HostVector<Backend, Vec3> host_position(result.size());
        backend::HostVector<Backend, Vec3> host_velocity(result.size());
        backend::HostVector<Backend, Vec3> host_acceleration(result.size());
        backend::HostVector<Backend, Real> host_mass(result.size());
        backend::HostVector<Backend, Real> host_density(result.size());
        backend::HostVector<Backend, Real> host_pressure(result.size());
        backend::HostVector<Backend, Index> host_material(result.size());

        for (Size i = 0; i < result.size(); ++i) {
            host_position[i] = result[i].position;
            host_velocity[i] = result[i].velocity;
            host_acceleration[i] = result[i].acceleration;
            host_mass[i] = result[i].mass;
            host_density[i] = result[i].density;
            host_pressure[i] = result[i].pressure;
            host_material[i] = result[i].material;
        }

        backend::upload(particles.position, host_position);
        backend::upload(particles.velocity, host_velocity);
        backend::upload(particles.acceleration, host_acceleration);
        backend::upload(particles.mass, host_mass);
        backend::upload(particles.density, host_density);
        backend::upload(particles.pressure, host_pressure);
        backend::upload(particles.material, host_material);
    }

    return stats;
}

} // namespace comm
} // namespace sph
