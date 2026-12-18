#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/config.hpp"
#include "sph/physics/sph_solver.hpp"

namespace sph {
namespace sim {

template <class Backend>
struct Scene {
    Domain domain;
    ParticleSet<Backend> particles;
    typename physics::SphSolver<Backend>::Params params;
};

namespace detail {

inline int lattice_count(Real length, Real spacing) {
    if (length <= Real(0)) return 1;
    const int n = int(length / spacing);
    return n < 1 ? 1 : n;
}

inline Real axis_position(Real lower, Real length, int i, Real spacing) {
    if (length <= Real(0)) return lower;
    return lower + (Real(i) + Real(0.5)) * spacing;
}

inline Real axis_coord(const Vec3& p, int axis) {
    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
}

inline Real axis_length(const Vec3& lo, const Vec3& hi, int axis) {
    return axis == 0 ? hi.x - lo.x : (axis == 1 ? hi.y - lo.y : hi.z - lo.z);
}

} // namespace detail

// Dam-break template: a fluid block on the left, a wall shell of dynamic
// boundary particles, gravity downwards.  Works in 1D/2D/3D; in 2D the z axis
// is inactive and all particles live on one plane.
template <class Backend>
Scene<Backend> make_dam_break(const io::Config& cfg) {
    const int dimension = cfg.integer("dimension", 2);
    const Real spacing = cfg.real("spacing", Real(0.02));
    const Real h = cfg.real("h", Real(2) * spacing);
    const Real rho0 = cfg.real("rho0", Real(1000));
    const Vec3 lo = cfg.vec3("domain_min", Vec3(Real(0), Real(0), Real(0)));
    const Vec3 hi = cfg.vec3("domain_max", Vec3(Real(1), Real(0.5), Real(0)));
    const Vec3i periodic = cfg.vec3i("periodic", Vec3i(0, 0, 0));
    const int layers = std::max(1, cfg.integer("boundary_layers", 2));
    const Real wall_thickness = Real(layers) * spacing;

    Scene<Backend> scene;
    scene.domain = Domain(lo, hi, periodic);

    const Domain domain = scene.domain;

    const Vec3 default_fluid_min =
        Vec3(lo.x + Real(layers + 1) * spacing,
             lo.y + Real(layers + 1) * spacing,
             lo.z);
    const Vec3 default_fluid_max =
        Vec3(lo.x + Real(0.4) * (hi.x - lo.x),
             lo.y + Real(0.8) * (hi.y - lo.y),
             lo.z);

    const Vec3 fluid_min = cfg.vec3("fluid_min", default_fluid_min);
    const Vec3 fluid_max = cfg.vec3("fluid_max", default_fluid_max);

    const Vec3 ext = domain.extent();
    const int nx = detail::lattice_count(ext.x, spacing);
    const int ny = detail::lattice_count(ext.y, spacing);
    const int nz = detail::lattice_count(ext.z, spacing);

    auto point = [&](int i, int j, int k) {
        return Vec3(detail::axis_position(lo.x, ext.x, i, spacing),
                    detail::axis_position(lo.y, ext.y, j, spacing),
                    detail::axis_position(lo.z, ext.z, k, spacing));
    };

    auto is_wall = [&](const Vec3& p) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            const Real c = detail::axis_coord(p, axis);
            const Real l = detail::axis_coord(lo, axis);
            const Real u = detail::axis_coord(hi, axis);
            if (c < l + wall_thickness || c > u - wall_thickness) return true;
        }
        return false;
    };

    std::vector<Vec3> wall_positions;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const Vec3 p = point(i, j, k);
                if (is_wall(p)) wall_positions.push_back(p);
            }
        }
    }

    const int fx = detail::lattice_count(fluid_max.x - fluid_min.x, spacing);
    const int fy = detail::lattice_count(fluid_max.y - fluid_min.y, spacing);
    const int fz = detail::lattice_count(fluid_max.z - fluid_min.z, spacing);

    std::vector<Vec3> fluid_positions;
    for (int k = 0; k < fz; ++k) {
        for (int j = 0; j < fy; ++j) {
            for (int i = 0; i < fx; ++i) {
                const Vec3 p(fluid_min.x + (Real(i) + Real(0.5)) * spacing,
                             fluid_min.y + (Real(j) + Real(0.5)) * spacing,
                             dimension >= 3
                                 ? fluid_min.z + (Real(k) + Real(0.5)) * spacing
                                 : lo.z);
                if (is_wall(p)) continue;
                fluid_positions.push_back(p);
            }
        }
    }

    const Size n_wall = wall_positions.size();
    const Size n_fluid = fluid_positions.size();
    const Size n = n_wall + n_fluid;

    Real cell_volume = Real(1);
    for (int d = 0; d < dimension; ++d) cell_volume *= spacing;
    const Real mass = rho0 * cell_volume;

    scene.particles.resize(n);
    backend::HostVector<Backend, Vec3> hpos(n), hvel(n), hacc(n);
    backend::HostVector<Backend, Real> hmass(n), hrho(n), hp(n);
    backend::HostVector<Backend, Index> hmat(n);

    for (Size i = 0; i < n; ++i) {
        hpos[i] = i < n_wall ? wall_positions[i] : fluid_positions[i - n_wall];
        hvel[i] = Vec3();
        hacc[i] = Vec3();
        hmass[i] = mass;
        hrho[i] = rho0;
        hp[i] = Real(0);
        hmat[i] = i < n_wall ? material_boundary : material_fluid;
    }

    backend::upload(scene.particles.position, hpos);
    backend::upload(scene.particles.velocity, hvel);
    backend::upload(scene.particles.acceleration, hacc);
    backend::upload(scene.particles.mass, hmass);
    backend::upload(scene.particles.density, hrho);
    backend::upload(scene.particles.pressure, hp);
    backend::upload(scene.particles.material, hmat);

    auto& params = scene.params;
    params.dimension = dimension;
    params.h = h;
    params.rho0 = rho0;
    params.c0 = cfg.real("c0", Real(20));
    params.gamma = cfg.real("gamma", Real(7));
    params.alpha = cfg.real("alpha", Real(0.1));
    params.restitution = cfg.real("restitution", Real(0.3));
    params.cfl = cfg.real("cfl", Real(0.25));
    params.gravity = cfg.vec3("gravity", Vec3(Real(0), Real(-9.81), Real(0)));

    return scene;
}

} // namespace sim
} // namespace sph

