#pragma once

#include "sph/backend/host_buffer.hpp"
#include "sph/comm/comm.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/math/kernel.hpp"
#include "sph/math/viscosity.hpp"
#include "sph/neighbor/cell_list.hpp"

namespace sph {
namespace physics {

struct HydrodynamicForce {
    Vec3 force;
    Vec3 moment;

    HydrodynamicForce() : force(), moment() {}
};
// Optional spherical selector for integrating the force on one obstacle
// instead of every boundary particle in the domain.
struct BoundaryRegion {
    Vec3 center;
    Real radius;
    bool enabled;

    BoundaryRegion() : center(), radius(0), enabled(false) {}
    BoundaryRegion(const Vec3& center_, Real radius_)
        : center(center_), radius(radius_), enabled(radius_ > 0) {}
};

// Total pressure and viscous force exerted by fluid particles on boundary
// particles, plus the moment about `center`.  Only owned fluid particles
// compute a pair, so summing the result over ranks does not double count.
template <class Backend>
HydrodynamicForce boundary_hydrodynamic_force(
        const ParticleSet<Backend>& particles,
        const neighbor::CellList<Backend>& cells, const Domain& domain,
        Real h, int dimension, Real kinematic_viscosity,
        math::ViscosityScheme viscosity_scheme = math::ViscosityScheme::Standard,
        const Vec3& center = Vec3(),
        const comm::Comm* communicator = nullptr,
        const BoundaryRegion* region = nullptr,
        bool use_boundary_pressure = true) {
    HydrodynamicForce total;
    const Size n = particles.local_count;
    if (n == 0) {
        if (communicator) {
            total.force.x = communicator->allreduce_sum(total.force.x);
            total.force.y = communicator->allreduce_sum(total.force.y);
            total.force.z = communicator->allreduce_sum(total.force.z);
            total.moment.x = communicator->allreduce_sum(total.moment.x);
            total.moment.y = communicator->allreduce_sum(total.moment.y);
            total.moment.z = communicator->allreduce_sum(total.moment.z);
        }
        return total;
    }

    neighbor::HostCellList host_cells(cells);
    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::RealView mass_view = particles.mass;
    typename ParticleSet<Backend>::RealView density_view = particles.density;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    backend::HostBuffer<Backend, Vec3> position(position_view, false);
    backend::HostBuffer<Backend, Vec3> velocity(velocity_view, false);
    backend::HostBuffer<Backend, Real> mass(mass_view, false);
    backend::HostBuffer<Backend, Real> density(density_view, false);
    backend::HostBuffer<Backend, Real> pressure(pressure_view, false);
    backend::HostBuffer<Backend, Index> material(material_view, false);

    const math::CubicSpline kernel(h, dimension);
    const Real rho_floor = Real(1e-6);
    for (Size i = 0; i < n; ++i) {
        if (material[i] == material_boundary) continue;
        const Vec3 pi = position[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (material[j] != material_boundary) return;
            if (region && region->enabled) {
                const Vec3 offset =
                    domain.minimum_image(position[j] - region->center);
                if (norm2(offset) > region->radius * region->radius) return;
            }
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn <= Real(1e-12) || rn >= kernel.support_radius()) return;
            const Vec3 grad = kernel.gradient(r);
            const Real rhoi = density[i] > rho_floor ? density[i] : rho_floor;
            const Real rhoj = material[j] == material_boundary
                                  ? rhoi
                                  : (density[j] > rho_floor
                                         ? density[j]
                                         : rho_floor);
            const Real pressure_term =
                use_boundary_pressure
                    ? pressure[i] / (rhoi * rhoi) +
                          pressure[j] / (rhoj * rhoj)
                    : Real(2) * pressure[i] / (rhoi * rhoi);
            const Real pair_mass = mass[i] * mass[j];
            Vec3 force = grad * (pair_mass * pressure_term);

            if (kinematic_viscosity > Real(0)) {
                const Real mu_i = kinematic_viscosity * rhoi;
                const Real mu_j = kinematic_viscosity * rhoj;
                const Real coefficient = math::viscosity_pair_coefficient(
                    viscosity_scheme, r, grad, mass[j], rhoi, rhoj, mu_i, mu_j,
                    h);
                force -= (velocity[i] - velocity[j]) * (mass[i] * coefficient);
            }
            total.force += force;
            total.moment += cross(position[j] - center, force);
        });
    }

    if (communicator) {
        total.force.x = communicator->allreduce_sum(total.force.x);
        total.force.y = communicator->allreduce_sum(total.force.y);
        total.force.z = communicator->allreduce_sum(total.force.z);
        total.moment.x = communicator->allreduce_sum(total.moment.x);
        total.moment.y = communicator->allreduce_sum(total.moment.y);
        total.moment.z = communicator->allreduce_sum(total.moment.z);
    }
    return total;
}

template <class Backend>
void extrapolate_boundary_pressure(
        ParticleSet<Backend>& particles, const neighbor::CellList<Backend>& cells,
        const Domain& domain, Real h, int dimension,
        const BoundaryRegion* region = nullptr) {
    const Size n = particles.local_count;
    if (n == 0) return;
    neighbor::HostCellList host_cells(cells);
    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    typename ParticleSet<Backend>::RealView mass_view = particles.mass;
    typename ParticleSet<Backend>::RealView density_view = particles.density;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    backend::HostBuffer<Backend, Vec3> position(position_view, false);
    backend::HostBuffer<Backend, Real> pressure(pressure_view, true);
    backend::HostBuffer<Backend, Real> mass(mass_view, false);
    backend::HostBuffer<Backend, Real> density(density_view, false);
    backend::HostBuffer<Backend, Index> material(material_view, false);

    const math::CubicSpline kernel(h, dimension);
    const Real support = kernel.support_radius();
    const Real rho_floor = Real(1e-6);
    std::vector<Real> sum(n, Real(0));
    std::vector<Real> weight(n, Real(0));
    for (Size i = 0; i < n; ++i) {
        if (material[i] != material_boundary) continue;
        if (region && region->enabled) {
            const Vec3 offset =
                domain.minimum_image(position[i] - region->center);
            if (norm2(offset) > region->radius * region->radius) continue;
        }
        const Vec3 pi = position[i];
        host_cells.for_neighbors(i, pi, [&](Index jindex) {
            const Size j = static_cast<Size>(jindex);
            if (j >= n || material[j] != material_fluid) return;
            const Vec3 r = domain.minimum_image(pi - position[j]);
            const Real rn = norm(r);
            if (rn >= support) return;
            const Real rhoj = density[j] > rho_floor ? density[j] : rho_floor;
            const Real w = kernel.value(rn) * mass[j] / rhoj;
            sum[i] += pressure[j] * w;
            weight[i] += w;
        });
    }
    for (Size i = 0; i < n; ++i) {
        if (material[i] != material_boundary) continue;
        if (weight[i] > Real(1e-30)) pressure[i] = sum[i] / weight[i];
    }
}
SPH_HD inline Real drag_coefficient(const Vec3& force, Real density,
                                   Real speed, Real area) {
    const Real denominator = density * speed * speed * area;
    return denominator > Real(0) ? Real(2) * force.x / denominator : Real(0);
}

SPH_HD inline Real lift_coefficient(const Vec3& force, Real density,
                                   Real speed, Real area) {
    const Real denominator = density * speed * speed * area;
    return denominator > Real(0) ? Real(2) * force.y / denominator : Real(0);
}

SPH_HD inline Real moment_coefficient(const Vec3& moment, Real density,
                                     Real speed, Real area, Real chord) {
    const Real denominator = density * speed * speed * area * chord;
    return denominator > Real(0) ? Real(2) * moment.z / denominator : Real(0);
}

} // namespace physics
} // namespace sph
