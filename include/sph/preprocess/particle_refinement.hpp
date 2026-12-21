#pragma once

#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace preprocess {

// Splits refined particles into 2^dimension children.  The parent mass is
// divided evenly, so the refinement is mass conserving.  h and child_h are
// the smoothing lengths recorded for parents and children respectively.
// The predicate receives (position, material, index) and runs on the host.
template <class Backend, class Refine>
std::vector<Real> refine_particles(ParticleSet<Backend>& particles,
                                   Refine refine, int dimension,
                                   Real offset, Real h, Real child_h,
                                   const std::vector<Real>* existing_h = nullptr) {
    const Size n = particles.count;
    std::vector<Real> smoothing;
    if (n == 0) return smoothing;

    std::vector<Vec3> position;
    std::vector<Vec3> velocity;
    std::vector<Vec3> acceleration;
    std::vector<Real> mass;
    std::vector<Real> density;
    std::vector<Real> pressure;
    std::vector<Real> turbulence_k;
    std::vector<Real> turbulence_epsilon;
    std::vector<Real> turbulence_omega;
    std::vector<Real> turbulence_nu_tilde;
    std::vector<Index> material;
    position.reserve(n * 8);
    velocity.reserve(n * 8);
    acceleration.reserve(n * 8);
    mass.reserve(n * 8);
    density.reserve(n * 8);
    pressure.reserve(n * 8);
    turbulence_k.reserve(n * 8);
    turbulence_epsilon.reserve(n * 8);
    turbulence_omega.reserve(n * 8);
    turbulence_nu_tilde.reserve(n * 8);
    material.reserve(n * 8);
    smoothing.reserve(n * 8);

    {
        backend::HostBuffer<Backend, Vec3> src_position(particles.position, false);
        backend::HostBuffer<Backend, Vec3> src_velocity(particles.velocity, false);
        backend::HostBuffer<Backend, Vec3> src_acceleration(
            particles.acceleration, false);
        backend::HostBuffer<Backend, Real> src_mass(particles.mass, false);
        backend::HostBuffer<Backend, Real> src_density(particles.density, false);
        backend::HostBuffer<Backend, Real> src_pressure(particles.pressure, false);
        backend::HostBuffer<Backend, Real> src_k(particles.turbulence_k, false);
        backend::HostBuffer<Backend, Real> src_epsilon(
            particles.turbulence_epsilon, false);
        backend::HostBuffer<Backend, Real> src_omega(
            particles.turbulence_omega, false);
        backend::HostBuffer<Backend, Real> src_nu_tilde(
            particles.turbulence_nu_tilde, false);
        backend::HostBuffer<Backend, Index> src_material(particles.material, false);

        for (Size i = 0; i < n; ++i) {
            const Vec3 p = src_position[i];
            if (!refine(p, src_material[i], i)) {
                position.push_back(p);
                velocity.push_back(src_velocity[i]);
                acceleration.push_back(src_acceleration[i]);
                mass.push_back(src_mass[i]);
                density.push_back(src_density[i]);
                pressure.push_back(src_pressure[i]);
                turbulence_k.push_back(src_k[i]);
                turbulence_epsilon.push_back(src_epsilon[i]);
                turbulence_omega.push_back(src_omega[i]);
                turbulence_nu_tilde.push_back(src_nu_tilde[i]);
                material.push_back(src_material[i]);
                smoothing.push_back(
                    existing_h && i < existing_h->size()
                        ? (*existing_h)[i]
                        : h);
                continue;
            }

            const int children = dimension == 3 ? 8 : 4;
            const Real child_mass =
                src_mass[i] / static_cast<Real>(children);
            for (int c = 0; c < children; ++c) {
                Vec3 q = p;
                q.x += (c & 1) ? offset : -offset;
                q.y += (c & 2) ? offset : -offset;
                if (dimension == 3) q.z += (c & 4) ? offset : -offset;
                position.push_back(q);
                velocity.push_back(src_velocity[i]);
                acceleration.push_back(Vec3());
                mass.push_back(child_mass);
                density.push_back(src_density[i]);
                pressure.push_back(src_pressure[i]);
                turbulence_k.push_back(src_k[i]);
                turbulence_epsilon.push_back(src_epsilon[i]);
                turbulence_omega.push_back(src_omega[i]);
                turbulence_nu_tilde.push_back(src_nu_tilde[i]);
                material.push_back(src_material[i]);
                smoothing.push_back(child_h);
            }
        }
    }

    const Size refined_count = position.size();
    particles.resize(refined_count);
    {
        backend::HostBuffer<Backend, Vec3> dst_position(particles.position, true);
        backend::HostBuffer<Backend, Vec3> dst_velocity(particles.velocity, true);
        backend::HostBuffer<Backend, Vec3> dst_acceleration(
            particles.acceleration, true);
        backend::HostBuffer<Backend, Real> dst_mass(particles.mass, true);
        backend::HostBuffer<Backend, Real> dst_density(particles.density, true);
        backend::HostBuffer<Backend, Real> dst_pressure(particles.pressure, true);
        backend::HostBuffer<Backend, Real> dst_k(particles.turbulence_k, true);
        backend::HostBuffer<Backend, Real> dst_epsilon(
            particles.turbulence_epsilon, true);
        backend::HostBuffer<Backend, Real> dst_omega(
            particles.turbulence_omega, true);
        backend::HostBuffer<Backend, Real> dst_nu_tilde(
            particles.turbulence_nu_tilde, true);
        backend::HostBuffer<Backend, Index> dst_material(particles.material, true);

        for (Size i = 0; i < refined_count; ++i) {
            dst_position[i] = position[i];
            dst_velocity[i] = velocity[i];
            dst_acceleration[i] = acceleration[i];
            dst_mass[i] = mass[i];
            dst_density[i] = density[i];
            dst_pressure[i] = pressure[i];
            dst_k[i] = turbulence_k[i];
            dst_epsilon[i] = turbulence_epsilon[i];
            dst_omega[i] = turbulence_omega[i];
            dst_nu_tilde[i] = turbulence_nu_tilde[i];
            dst_material[i] = material[i];
        }
    }
    return smoothing;
}

} // namespace preprocess
} // namespace sph