#pragma once

#include <cmath>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/comm/comm.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/math/kernel.hpp"
#include "sph/neighbor/cell_list.hpp"
#include "sph/physics/eos.hpp"

namespace sph {
namespace physics {

// Weakly compressible SPH (WCSPH) with dynamic boundary particles.
//
// One step: rebuild neighbours -> density -> pressure -> acceleration ->
// symplectic Euler -> domain containment.
template <class Backend>
class SphSolver {
public:
    using RealView = typename Backend::template View<Real>;
    using Vec3View = typename Backend::template View<Vec3>;
    using IndexView = typename Backend::template View<Index>;

    struct Params {
        int dimension;
        Real h;
        Real rho0;
        Real c0;
        Real gamma;
        Real alpha;
        Real restitution;
        Real cfl;
        Vec3 gravity;

        Params()
            : dimension(2), h(Real(0.02)), rho0(Real(1000)), c0(Real(20)),
              gamma(Real(7)), alpha(Real(0.1)), restitution(Real(0.3)),
              cfl(Real(0.25)), gravity(Real(0), Real(-9.81), Real(0)) {}
    };

    SphSolver(const Domain& domain, const Params& params,
              const comm::Comm* communicator = nullptr)
        : domain_(domain), params_(params), communicator_(communicator) {}

    ParticleSet<Backend>& particles() { return particles_; }
    const ParticleSet<Backend>& particles() const { return particles_; }

    neighbor::CellList<Backend>& cells() { return cells_; }
    const neighbor::CellList<Backend>& cells() const { return cells_; }

    const Params& params() const { return params_; }
    const Domain& domain() const { return domain_; }

    void step(Real dt) {
        rebuild_cells();
        compute_density();
        compute_pressure();
        compute_acceleration();
        integrate(dt);
        enforce_domain();
    }

    Real recommended_dt(Real dt_max) const {
        const Size n = particles_.local_count;
        if (n == 0) return dt_max;

        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;

        const Real vmax = Backend::template max<Real>(
            n, SPH_DEVICE_LAMBDA(Size i) { return norm(vel(i)); });
        const Real amax = Backend::template max<Real>(
            n, SPH_DEVICE_LAMBDA(Size i) { return norm(acc(i)); });

        Real global_vmax = vmax;
        Real global_amax = amax;
        if (communicator_) {
            global_vmax = communicator_->allreduce_max(vmax);
            global_amax = communicator_->allreduce_max(amax);
        }

        const Real dt_v = params_.cfl * params_.h / (params_.c0 + global_vmax);
        const Real dt_a = global_amax > Real(0)
                              ? params_.cfl * SPH_SQRT(params_.h / global_amax)
                              : dt_max;
        Real dt = dt_v < dt_a ? dt_v : dt_a;
        return dt < dt_max ? dt : dt_max;
    }

private:
    void rebuild_cells() {
        cells_.build(particles_.position, particles_.count, domain_,
                     Real(2) * params_.h);
    }

    void compute_density() {
        const Size n = particles_.local_count;
        if (n == 0) return;

        const Vec3View pos = particles_.position;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Real h = params_.h;
        const int dimension = params_.dimension;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            const math::CubicSpline kernel(h, dimension);
            const Vec3 pi = pos(i);
            Real rho = mass(i) * kernel.value(Real(0));

            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                if (rn < kernel.support_radius()) {
                    rho += mass(jj) * kernel.value(rn);
                }
            });
            density(i) = rho;
        });
    }

    void compute_pressure() {
        const Size n = particles_.local_count;
        if (n == 0) return;

        const RealView density = particles_.density;
        const RealView pressure = particles_.pressure;
        const IndexView material = particles_.material;
        const Real rho0 = params_.rho0;
        const Real c0 = params_.c0;
        const Real gamma = params_.gamma;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            const Real rho = density(i);
            pressure(i) = material(i) == material_boundary
                              ? boundary_pressure(rho, rho0, c0)
                              : tait_pressure(rho, rho0, c0, gamma);
        });
    }

    void compute_acceleration() {
        const Size n = particles_.local_count;
        if (n == 0) return;

        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;
        const RealView mass = particles_.mass;
        const RealView density = particles_.density;
        const RealView pressure = particles_.pressure;
        const IndexView material = particles_.material;
        const neighbor::CellList<Backend> cells = cells_;
        const Domain domain = domain_;
        const Vec3 gravity = params_.gravity;
        const Real h = params_.h;
        const Real c0 = params_.c0;
        const Real alpha = params_.alpha;
        const Real rho_floor = params_.rho0 * Real(1e-6);
        const int dimension = params_.dimension;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) {
                acc(i) = Vec3();
                return;
            }

            const math::CubicSpline kernel(h, dimension);
            const Vec3 pi = pos(i);
            const Vec3 vi = vel(i);
            const Real rhoi = density(i) > rho_floor ? density(i) : rho_floor;
            const Real pi_p = pressure(i);
            Vec3 a = gravity;

            cells.for_neighbors(i, pi, [&](Index j) {
                const Size jj = Size(j);
                const Vec3 r = domain.minimum_image(pi - pos(jj));
                const Real rn = norm(r);
                if (rn <= Real(1e-12) || rn >= kernel.support_radius()) return;

                const Vec3 grad = kernel.gradient(r);
                const Real rhoj = density(jj) > rho_floor ? density(jj) : rho_floor;
                const Real pj = pressure(jj);

                Real viscosity = Real(0);
                const Vec3 vij = vi - vel(jj);
                const Real vr = dot(vij, r);
                if (vr < Real(0)) {
                    const Real mu = h * vr / (rn * rn + Real(0.01) * h * h);
                    viscosity = -alpha * c0 * mu / (Real(0.5) * (rhoi + rhoj));
                }

                const Real term = pi_p / (rhoi * rhoi) + pj / (rhoj * rhoj) + viscosity;
                a -= grad * (mass(jj) * term);
            });

            acc(i) = a;
        });
    }

    void integrate(Real dt) {
        const Size n = particles_.local_count;
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const Vec3View acc = particles_.acceleration;
        const IndexView material = particles_.material;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;
            const Vec3 v = vel(i) + acc(i) * dt;
            vel(i) = v;
            pos(i) = pos(i) + v * dt;
        });
    }

    void enforce_domain() {
        const Size n = particles_.local_count;
        const Vec3View pos = particles_.position;
        const Vec3View vel = particles_.velocity;
        const IndexView material = particles_.material;
        const Domain domain = domain_;
        const Real restitution = params_.restitution;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            if (material(i) == material_boundary) return;

            Vec3 p = domain.wrap(pos(i));
            Vec3 v = vel(i);

            if (domain.axis_active(0) && !domain.is_periodic(0)) {
                if (p.x < domain.lower.x) { p.x = domain.lower.x; if (v.x < 0) v.x = -restitution * v.x; }
                if (p.x > domain.upper.x) { p.x = domain.upper.x; if (v.x > 0) v.x = -restitution * v.x; }
            }
            if (domain.axis_active(1) && !domain.is_periodic(1)) {
                if (p.y < domain.lower.y) { p.y = domain.lower.y; if (v.y < 0) v.y = -restitution * v.y; }
                if (p.y > domain.upper.y) { p.y = domain.upper.y; if (v.y > 0) v.y = -restitution * v.y; }
            }
            if (domain.axis_active(2) && !domain.is_periodic(2)) {
                if (p.z < domain.lower.z) { p.z = domain.lower.z; if (v.z < 0) v.z = -restitution * v.z; }
                if (p.z > domain.upper.z) { p.z = domain.upper.z; if (v.z > 0) v.z = -restitution * v.z; }
            }

            pos(i) = p;
            vel(i) = v;
        });
    }

    Domain domain_;
    Params params_;
    const comm::Comm* communicator_;
    ParticleSet<Backend> particles_;
    neighbor::CellList<Backend> cells_;
};

} // namespace physics
} // namespace sph
