#pragma once

#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/comm/slab_halo_exchange.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace comm {
namespace distributed_detail {

template <class Backend, class T>
void copy_prefix(typename Backend::template View<T> source,
                 typename Backend::template View<T>& destination, Size n) {
    backend::HostBuffer<Backend, T> host_source(source, false);
    backend::HostVector<Backend, T> host_destination(n);
    for (Size i = 0; i < n; ++i) {
        host_destination[i] = host_source[i];
    }
    backend::upload(destination, host_destination);
}

template <class Backend, class T, class Fill>
void assemble_with_tail(typename Backend::template View<T> local,
                        typename Backend::template View<T>& output,
                        Size local_count, Size total_count, const Fill& fill) {
    backend::HostBuffer<Backend, T> host_local(local, false);
    backend::HostVector<Backend, T> host_output(total_count);
    for (Size i = 0; i < local_count; ++i) {
        host_output[i] = host_local[i];
    }
    for (Size k = local_count; k < total_count; ++k) {
        host_output[k] = fill(k - local_count);
    }
    backend::upload(output, host_output);
}

} // namespace distributed_detail

// Build a solver particle set containing owned particles followed by ghosts.
// local_count records the owned prefix so solver loops skip ghosts.
template <class Backend>
ParticleSet<Backend> make_local_with_ghosts(
        const ParticleSet<Backend>& local,
        const std::vector<GhostParticle>& ghosts) {
    const Size local_count = local.count;
    const Size total_count = local_count + ghosts.size();

    ParticleSet<Backend> output;
    output.resize(total_count);
    output.set_local_count(local_count);

    distributed_detail::assemble_with_tail<Backend, Vec3>(
        local.position, output.position, local_count, total_count,
        [&](Size k) -> Vec3 { return ghosts[k].position; });
    distributed_detail::assemble_with_tail<Backend, Vec3>(
        local.velocity, output.velocity, local_count, total_count,
        [&](Size k) -> Vec3 { return ghosts[k].velocity; });
    distributed_detail::assemble_with_tail<Backend, Vec3>(
        local.acceleration, output.acceleration, local_count, total_count,
        [&](Size k) -> Vec3 { return ghosts[k].acceleration; });
    distributed_detail::assemble_with_tail<Backend, Real>(
        local.mass, output.mass, local_count, total_count,
        [&](Size k) -> Real { return ghosts[k].mass; });
    distributed_detail::assemble_with_tail<Backend, Real>(
        local.density, output.density, local_count, total_count,
        [&](Size k) -> Real { return ghosts[k].density; });
    distributed_detail::assemble_with_tail<Backend, Real>(
        local.pressure, output.pressure, local_count, total_count,
        [&](Size k) -> Real { return ghosts[k].pressure; });
    distributed_detail::assemble_with_tail<Backend, Index>(
        local.material, output.material, local_count, total_count,
        [&](Size k) -> Index { return ghosts[k].material; });

    return output;
}

// Copy the owned prefix back into a standalone ParticleSet.
template <class Backend>
ParticleSet<Backend> extract_owned_particles(
        const ParticleSet<Backend>& particles) {
    const Size n = particles.local_count;

    ParticleSet<Backend> output;
    output.resize(n);

    distributed_detail::copy_prefix<Backend, Vec3>(
        particles.position, output.position, n);
    distributed_detail::copy_prefix<Backend, Vec3>(
        particles.velocity, output.velocity, n);
    distributed_detail::copy_prefix<Backend, Vec3>(
        particles.acceleration, output.acceleration, n);
    distributed_detail::copy_prefix<Backend, Real>(
        particles.mass, output.mass, n);
    distributed_detail::copy_prefix<Backend, Real>(
        particles.density, output.density, n);
    distributed_detail::copy_prefix<Backend, Real>(
        particles.pressure, output.pressure, n);
    distributed_detail::copy_prefix<Backend, Index>(
        particles.material, output.material, n);

    return output;
}

} // namespace comm
} // namespace sph
