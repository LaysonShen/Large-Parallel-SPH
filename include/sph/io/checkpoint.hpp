#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace io {

// "SPHC" magic value and on-disk format version stored in CheckpointMetadata.
constexpr std::uint32_t checkpoint_magic = 0x53504843u;
constexpr std::uint32_t checkpoint_version = 1u;

// On-disk checkpoint header.  The magic/version pair identifies the format;
// the remaining fields describe the distributed state that produced the file.
// particle_count is always the number of OWNED particles in the file (ghost
// particles are never written), and read_checkpoint() fills it in from the
// file header.
struct CheckpointMetadata {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t step;
    Real dt;
    int rank;
    int rank_count;
    Real slab_lower;
    Real slab_upper;
    bool periodic;
    std::uint64_t particle_count;

    CheckpointMetadata()
        : magic(checkpoint_magic),
          version(checkpoint_version),
          step(0),
          dt(Real(0)),
          rank(0),
          rank_count(1),
          slab_lower(Real(0)),
          slab_upper(Real(0)),
          periodic(false),
          particle_count(0) {}
};

namespace checkpoint_detail {

inline const char* magic_bytes() {
    static const char magic[8] = {'S', 'P', 'H', 'C', 'K', 'P', 'T', '\0'};
    return magic;
}

inline std::size_t particle_record_size() {
    // position(3) + velocity(3) + acceleration(3) + mass + density + pressure
    return 12 * sizeof(Real) + sizeof(Index);
}

inline void write_bytes(std::ostream& out, const void* data, std::size_t size) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!out) throw std::runtime_error("checkpoint: write failed");
}

template <class T>
void write_value(std::ostream& out, const T& value) {
    write_bytes(out, &value, sizeof(T));
}

inline void read_bytes(std::istream& in, void* data, std::size_t size,
                       const char* what) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
    if (!in || static_cast<std::size_t>(in.gcount()) != size) {
        throw std::runtime_error(std::string("checkpoint: truncated or unreadable ") + what);
    }
}

template <class T>
void read_value(std::istream& in, T& value, const char* what) {
    read_bytes(in, &value, sizeof(T), what);
}

inline void write_vec3(std::ostream& out, const Vec3& value) {
    write_value(out, value.x);
    write_value(out, value.y);
    write_value(out, value.z);
}

inline Vec3 read_vec3(std::istream& in, const char* what) {
    Vec3 value;
    read_value(in, value.x, what);
    read_value(in, value.y, what);
    read_value(in, value.z, what);
    return value;
}

inline void write_header(std::ostream& out, const CheckpointMetadata& metadata,
                         std::uint64_t particle_count) {
    write_bytes(out, magic_bytes(), 8);
    write_value(out, checkpoint_version);
    write_value(out, metadata.step);
    write_value(out, metadata.dt);
    write_value(out, metadata.rank);
    write_value(out, metadata.rank_count);
    write_value(out, metadata.slab_lower);
    write_value(out, metadata.slab_upper);
    const std::uint8_t periodic = metadata.periodic ? 1u : 0u;
    write_value(out, periodic);
    write_value(out, particle_count);
}

inline void read_header(std::istream& in, CheckpointMetadata& metadata,
                        std::uint64_t& particle_count) {
    char magic[8] = {};
    read_bytes(in, magic, 8, "magic");
    if (std::memcmp(magic, magic_bytes(), 8) != 0) {
        throw std::runtime_error("checkpoint: bad magic (not a SPH checkpoint)");
    }

    std::uint32_t version = 0;
    read_value(in, version, "version");
    if (version != checkpoint_version) {
        throw std::runtime_error("checkpoint: unsupported version");
    }

    metadata.magic = checkpoint_magic;
    metadata.version = version;
    read_value(in, metadata.step, "step");
    read_value(in, metadata.dt, "dt");
    read_value(in, metadata.rank, "rank");
    read_value(in, metadata.rank_count, "rank_count");
    read_value(in, metadata.slab_lower, "slab_lower");
    read_value(in, metadata.slab_upper, "slab_upper");

    std::uint8_t periodic = 0;
    read_value(in, periodic, "periodic flag");
    if (periodic > 1u) throw std::runtime_error("checkpoint: invalid periodic flag");
    metadata.periodic = periodic != 0u;

    read_value(in, particle_count, "particle_count");
    if (metadata.rank_count < 1 || metadata.rank < 0 ||
        metadata.rank >= metadata.rank_count) {
        throw std::runtime_error("checkpoint: invalid rank metadata");
    }
    metadata.particle_count = particle_count;
}

// The payload must be exactly particle_count records: anything shorter is
// truncated, anything longer is corrupt.
inline void validate_payload_size(std::istream& in, std::uint64_t particle_count) {
    const std::streamoff payload_start = static_cast<std::streamoff>(in.tellg());
    if (payload_start < 0) throw std::runtime_error("checkpoint: cannot determine payload offset");
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = static_cast<std::streamoff>(in.tellg());
    if (file_end < payload_start) throw std::runtime_error("checkpoint: truncated file");
    in.seekg(payload_start);

    const std::uint64_t available = static_cast<std::uint64_t>(file_end - payload_start);
    const std::uint64_t record = static_cast<std::uint64_t>(particle_record_size());
    if (record == 0 || particle_count > available / record ||
        particle_count * record != available) {
        throw std::runtime_error("checkpoint: particle payload size does not match header");
    }
}

} // namespace checkpoint_detail

// Write the owned prefix (particles.local_count) of a particle set.  Ghost
// entries in [local_count, count) are never persisted.
template <class Backend>
void write_checkpoint(const std::string& path, const ParticleSet<Backend>& particles,
                      const CheckpointMetadata& metadata) {
    if (particles.local_count > particles.count) {
        throw std::runtime_error("checkpoint: local_count exceeds count");
    }

    std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("checkpoint: cannot open file for writing: " + path);

    const std::uint64_t owned = static_cast<std::uint64_t>(particles.local_count);
    checkpoint_detail::write_header(out, metadata, owned);

    typename ParticleSet<Backend>::Vec3View position = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity = particles.velocity;
    typename ParticleSet<Backend>::Vec3View acceleration = particles.acceleration;
    typename ParticleSet<Backend>::RealView mass = particles.mass;
    typename ParticleSet<Backend>::RealView density = particles.density;
    typename ParticleSet<Backend>::RealView pressure = particles.pressure;
    typename ParticleSet<Backend>::IndexView material = particles.material;

    backend::HostBuffer<Backend, Vec3> h_position(position, false);
    backend::HostBuffer<Backend, Vec3> h_velocity(velocity, false);
    backend::HostBuffer<Backend, Vec3> h_acceleration(acceleration, false);
    backend::HostBuffer<Backend, Real> h_mass(mass, false);
    backend::HostBuffer<Backend, Real> h_density(density, false);
    backend::HostBuffer<Backend, Real> h_pressure(pressure, false);
    backend::HostBuffer<Backend, Index> h_material(material, false);

    for (std::uint64_t i = 0; i < owned; ++i) {
        const Size index = static_cast<Size>(i);
        checkpoint_detail::write_vec3(out, h_position[index]);
        checkpoint_detail::write_vec3(out, h_velocity[index]);
        checkpoint_detail::write_vec3(out, h_acceleration[index]);
        checkpoint_detail::write_value(out, h_mass[index]);
        checkpoint_detail::write_value(out, h_density[index]);
        checkpoint_detail::write_value(out, h_pressure[index]);
        checkpoint_detail::write_value(out, h_material[index]);
    }

    out.flush();
    if (!out) throw std::runtime_error("checkpoint: failed while writing: " + path);
}

template <class Backend>
ParticleSet<Backend> read_checkpoint(const std::string& path, CheckpointMetadata& metadata) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) throw std::runtime_error("checkpoint: cannot open file for reading: " + path);

    std::uint64_t particle_count = 0;
    checkpoint_detail::read_header(in, metadata, particle_count);
    checkpoint_detail::validate_payload_size(in, particle_count);

    ParticleSet<Backend> particles;
    particles.resize(static_cast<Size>(particle_count));

    {
        backend::HostBuffer<Backend, Vec3> h_position(particles.position, true, false);
        backend::HostBuffer<Backend, Vec3> h_velocity(particles.velocity, true, false);
        backend::HostBuffer<Backend, Vec3> h_acceleration(particles.acceleration, true, false);
        backend::HostBuffer<Backend, Real> h_mass(particles.mass, true, false);
        backend::HostBuffer<Backend, Real> h_density(particles.density, true, false);
        backend::HostBuffer<Backend, Real> h_pressure(particles.pressure, true, false);
        backend::HostBuffer<Backend, Index> h_material(particles.material, true, false);

        for (std::uint64_t i = 0; i < particle_count; ++i) {
            const Size index = static_cast<Size>(i);
            h_position[index] = checkpoint_detail::read_vec3(in, "position");
            h_velocity[index] = checkpoint_detail::read_vec3(in, "velocity");
            h_acceleration[index] = checkpoint_detail::read_vec3(in, "acceleration");
            checkpoint_detail::read_value(in, h_mass[index], "mass");
            checkpoint_detail::read_value(in, h_density[index], "density");
            checkpoint_detail::read_value(in, h_pressure[index], "pressure");
            checkpoint_detail::read_value(in, h_material[index], "material");
        }
    }

    return particles;
}

} // namespace io
} // namespace sph
