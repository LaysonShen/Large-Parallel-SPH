#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace preprocess {

// Build a complete ParticleSet from host-side fluid and boundary positions.
// Fluid particles are written first, followed by boundary particles.  The
// solver receives only the resulting views and never performs scene setup.
template <class Backend>
ParticleSet<Backend> build_particles(const std::vector<Vec3>& fluid_positions,
                                    const std::vector<Vec3>& boundary_positions,
                                    Real spacing, Real rho0, int dimension) {
    const Size fluid_count = fluid_positions.size();
    const Size boundary_count = boundary_positions.size();
    const Size count = fluid_count + boundary_count;

    ParticleSet<Backend> particles;
    particles.resize(count);

    backend::HostVector<Backend, Vec3> position(count);
    backend::HostVector<Backend, Vec3> velocity(count);
    backend::HostVector<Backend, Vec3> acceleration(count);
    backend::HostVector<Backend, Real> mass(count);
    backend::HostVector<Backend, Real> density(count);
    backend::HostVector<Backend, Real> pressure(count);
    backend::HostVector<Backend, Index> material(count);

    const Real particle_mass = rho0 * std::pow(spacing, Real(dimension));
    for (Size i = 0; i < count; ++i) {
        const bool is_fluid = i < fluid_count;
        position[i] = is_fluid ? fluid_positions[i]
                              : boundary_positions[i - fluid_count];
        velocity[i] = Vec3();
        acceleration[i] = Vec3();
        mass[i] = particle_mass;
        density[i] = rho0;
        pressure[i] = Real(0);
        material[i] = is_fluid ? material_fluid : material_boundary;
    }

    backend::upload(particles.position, position);
    backend::upload(particles.velocity, velocity);
    backend::upload(particles.acceleration, acceleration);
    backend::upload(particles.mass, mass);
    backend::upload(particles.density, density);
    backend::upload(particles.pressure, pressure);
    backend::upload(particles.material, material);
    return particles;
}

// Build a ParticleSet from particles whose masses and smoothing lengths vary
// with their local lattice spacing.  This is used by graded/adaptive flow
// scenes while preserving the uniform-mass path above.
template <class Backend>
ParticleSet<Backend> build_graded_particles(
        const std::vector<Vec3>& fluid_positions,
        const std::vector<Real>& fluid_masses,
        const std::vector<Real>& fluid_h,
        const std::vector<Vec3>& boundary_positions,
        const std::vector<Real>& boundary_masses,
        const std::vector<Real>& boundary_h,
        Real rho0, std::vector<Real>* smoothing_lengths_out = nullptr) {
    if (fluid_positions.size() != fluid_masses.size() ||
        fluid_positions.size() != fluid_h.size() ||
        boundary_positions.size() != boundary_masses.size() ||
        boundary_positions.size() != boundary_h.size()) {
        throw std::runtime_error("graded particle arrays have inconsistent sizes");
    }
    const Size fluid_count = fluid_positions.size();
    const Size boundary_count = boundary_positions.size();
    const Size count = fluid_count + boundary_count;
    ParticleSet<Backend> particles;
    particles.resize(count);

    backend::HostVector<Backend, Vec3> position(count);
    backend::HostVector<Backend, Vec3> velocity(count);
    backend::HostVector<Backend, Vec3> acceleration(count);
    backend::HostVector<Backend, Real> mass(count);
    backend::HostVector<Backend, Real> density(count);
    backend::HostVector<Backend, Real> pressure(count);
    backend::HostVector<Backend, Index> material(count);
    std::vector<Real> smoothing;
    if (smoothing_lengths_out) smoothing.reserve(count);

    for (Size i = 0; i < count; ++i) {
        const bool is_fluid = i < fluid_count;
        const Size k = is_fluid ? i : i - fluid_count;
        position[i] = is_fluid ? fluid_positions[k] : boundary_positions[k];
        velocity[i] = Vec3();
        acceleration[i] = Vec3();
        mass[i] = is_fluid ? fluid_masses[k] : boundary_masses[k];
        density[i] = rho0;
        pressure[i] = Real(0);
        material[i] = is_fluid ? material_fluid : material_boundary;
        if (smoothing_lengths_out) {
            smoothing.push_back(is_fluid ? fluid_h[k] : boundary_h[k]);
        }
    }
    backend::upload(particles.position, position);
    backend::upload(particles.velocity, velocity);
    backend::upload(particles.acceleration, acceleration);
    backend::upload(particles.mass, mass);
    backend::upload(particles.density, density);
    backend::upload(particles.pressure, pressure);
    backend::upload(particles.material, material);
    if (smoothing_lengths_out) *smoothing_lengths_out = smoothing;
    return particles;
}
} // namespace preprocess
} // namespace sph