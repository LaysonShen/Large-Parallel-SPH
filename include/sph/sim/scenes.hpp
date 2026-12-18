#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/config.hpp"
#include "sph/physics/sph_solver.hpp"
#include "sph/preprocess/geometry.hpp"
#include "sph/preprocess/lattice.hpp"
#include "sph/preprocess/scene_builder.hpp"

namespace sph {
namespace sim {

template <class Backend>
struct Scene {
    Domain domain;
    ParticleSet<Backend> particles;
    typename physics::SphSolver<Backend>::Params params;
};

namespace detail {

inline Real axis_coord(const Vec3& p, int axis) {
    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
}

template <class Backend>
void configure_params(Scene<Backend>& scene, const io::Config& cfg,
                      int dimension, Real h, Real rho0) {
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

    const preprocess::BoxRegion domain_box(lo, hi);
    const std::vector<Vec3> lattice =
        preprocess::generate_lattice(domain_box, spacing, dimension, lo);

    std::vector<Vec3> wall_positions;
    for (Size i = 0; i < lattice.size(); ++i) {
        if (is_wall(lattice[i])) wall_positions.push_back(lattice[i]);
    }

    const preprocess::BoxRegion fluid_box(fluid_min, fluid_max);
    const std::vector<Vec3> fluid_candidates =
        preprocess::generate_lattice(fluid_box, spacing, dimension, lo);

    std::vector<Vec3> fluid_positions;
    for (Size i = 0; i < fluid_candidates.size(); ++i) {
        if (!is_wall(fluid_candidates[i])) fluid_positions.push_back(fluid_candidates[i]);
    }

    scene.particles = preprocess::build_particles<Backend>(
        fluid_positions, wall_positions, spacing, rho0, dimension);
    detail::configure_params(scene, cfg, dimension, h, rho0);
    return scene;
}

// 3D flow around a spherical obstacle inside a box.  The sphere is made from
// dynamic boundary particles; the fluid is a lattice block that avoids both
// the box walls and the obstacle.
template <class Backend>
Scene<Backend> make_sphere_obstacle(const io::Config& cfg) {
    const int dimension = cfg.integer("dimension", 3);
    if (dimension != 3) {
        throw std::runtime_error("sphere_obstacle scene requires dimension = 3");
    }

    const Real spacing = cfg.real("spacing", Real(0.02));
    const Real h = cfg.real("h", Real(2) * spacing);
    const Real rho0 = cfg.real("rho0", Real(1000));
    const Vec3 lo = cfg.vec3("domain_min", Vec3(Real(0), Real(0), Real(0)));
    const Vec3 hi = cfg.vec3("domain_max", Vec3(Real(0.3), Real(0.2), Real(0.2)));
    const Vec3i periodic = cfg.vec3i("periodic", Vec3i(0, 0, 0));
    const int layers = std::max(1, cfg.integer("boundary_layers", 2));
    const Real wall_thickness = Real(layers) * spacing;

    Scene<Backend> scene;
    scene.domain = Domain(lo, hi, periodic);
    const Domain domain = scene.domain;

    const Vec3 ext = domain.extent();
    const Real min_extent = std::min(ext.x, std::min(ext.y, ext.z));
    const Vec3 center = cfg.vec3("obstacle_center", (lo + hi) * Real(0.5));
    const Real radius = cfg.real("obstacle_radius", Real(0.15) * min_extent);
    if (!(radius > Real(0))) {
        throw std::runtime_error("obstacle_radius must be positive");
    }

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

    const preprocess::BoxRegion domain_box(lo, hi);
    const std::vector<Vec3> lattice =
        preprocess::generate_lattice(domain_box, spacing, 3, lo);

    std::vector<Vec3> boundary_positions;
    for (Size i = 0; i < lattice.size(); ++i) {
        if (is_wall(lattice[i])) boundary_positions.push_back(lattice[i]);
    }

    const preprocess::SphereRegion sphere(center, radius);
    std::vector<Vec3> sphere_boundary;
    if (radius > wall_thickness) {
        sphere_boundary = preprocess::generate_shell_lattice(
            sphere, preprocess::SphereRegion(center, radius - wall_thickness),
            spacing, 3, lo);
    } else {
        sphere_boundary = preprocess::generate_lattice(sphere, spacing, 3, lo);
    }
    boundary_positions.insert(boundary_positions.end(),
                              sphere_boundary.begin(), sphere_boundary.end());

    const Vec3 default_fluid_min =
        Vec3(lo.x + Real(layers + 1) * spacing,
             lo.y + Real(layers + 1) * spacing,
             lo.z + Real(layers + 1) * spacing);
    const Vec3 default_fluid_max =
        Vec3(lo.x + Real(0.55) * (hi.x - lo.x),
             lo.y + Real(0.8) * (hi.y - lo.y),
             lo.z + Real(0.8) * (hi.z - lo.z));
    const Vec3 fluid_min = cfg.vec3("fluid_min", default_fluid_min);
    const Vec3 fluid_max = cfg.vec3("fluid_max", default_fluid_max);

    const preprocess::BoxRegion fluid_box(fluid_min, fluid_max);
    const std::vector<Vec3> fluid_candidates =
        preprocess::generate_lattice(fluid_box, spacing, 3, lo);

    std::vector<Vec3> fluid_positions;
    for (Size i = 0; i < fluid_candidates.size(); ++i) {
        const Vec3 p = fluid_candidates[i];
        if (is_wall(p)) continue;
        if (norm(p - center) < radius + Real(0.5) * spacing) continue;
        fluid_positions.push_back(p);
    }

    scene.particles = preprocess::build_particles<Backend>(
        fluid_positions, boundary_positions, spacing, rho0, 3);
    detail::configure_params(scene, cfg, 3, h, rho0);
    return scene;
}

template <class Backend>
Scene<Backend> make_scene(const io::Config& cfg) {
    const std::string name = cfg.string("scene", "dam_break");
    if (name == "dam_break") return make_dam_break<Backend>(cfg);
    if (name == "sphere_obstacle") return make_sphere_obstacle<Backend>(cfg);
    throw std::runtime_error("unknown scene '" + name + "'");
}

} // namespace sim
} // namespace sph
