#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/config.hpp"
#include "sph/io/particle_file.hpp"
#include "sph/physics/sph_solver.hpp"
#include "sph/preprocess/adaptive_lattice.hpp"
#include "sph/preprocess/geometry.hpp"
#include "sph/preprocess/lattice.hpp"
#include "sph/preprocess/naca0012.hpp"
#include "sph/preprocess/polyline.hpp"
#include "sph/preprocess/scene_builder.hpp"

namespace sph {
namespace sim {

template <class Backend>
struct Scene {
    Domain domain;
    ParticleSet<Backend> particles;
    typename physics::SphSolver<Backend>::Params params;
    std::vector<Real> smoothing_lengths;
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

inline Vec3 rotate_z(const Vec3& p, Real angle) {
    const Real c = std::cos(angle);
    const Real s = std::sin(angle);
    return Vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

inline bool inside_naca0012(const Vec3& p, const Vec3& leading_edge,
                            Real chord, Real angle, Real margin) {
    const Vec3 local = rotate_z(p - leading_edge, -angle);
    if (local.x < -margin || local.x > chord + margin) return false;
    const Real clamped = std::max(Real(0), std::min(chord, local.x));
    const Real thickness =
        preprocess::naca4_thickness(clamped / chord, Real(0.12)) * chord;
    return std::fabs(local.y) < thickness + margin;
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

    auto face_is_wall = [&](int axis, bool upper) {
        const char* key = axis == 0
                              ? (upper ? "boundary_x_max" : "boundary_x_min")
                              : (axis == 1
                                     ? (upper ? "boundary_y_max" : "boundary_y_min")
                                     : (upper ? "boundary_z_max" : "boundary_z_min"));
        const std::string kind = cfg.string(key, "wall");
        return kind == "wall" || kind == "slip_wall" || kind == "slip" ||
               kind == "no_slip_wall" || kind == "no-slip" ||
               kind == "noslip";
    };
    auto is_wall = [&](const Vec3& p) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            const Real c = detail::axis_coord(p, axis);
            const Real l = detail::axis_coord(lo, axis);
            const Real u = detail::axis_coord(hi, axis);
            if (c < l + wall_thickness && face_is_wall(axis, false)) return true;
            if (c > u - wall_thickness && face_is_wall(axis, true)) return true;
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

    auto face_is_wall = [&](int axis, bool upper) {
        const char* key = axis == 0
                              ? (upper ? "boundary_x_max" : "boundary_x_min")
                              : (axis == 1
                                     ? (upper ? "boundary_y_max" : "boundary_y_min")
                                     : (upper ? "boundary_z_max" : "boundary_z_min"));
        const std::string kind = cfg.string(key, "wall");
        return kind == "wall" || kind == "slip_wall" || kind == "slip" ||
               kind == "no_slip_wall" || kind == "no-slip" ||
               kind == "noslip";
    };
    auto is_wall = [&](const Vec3& p) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            const Real c = detail::axis_coord(p, axis);
            const Real l = detail::axis_coord(lo, axis);
            const Real u = detail::axis_coord(hi, axis);
            if (c < l + wall_thickness && face_is_wall(axis, false)) return true;
            if (c > u - wall_thickness && face_is_wall(axis, true)) return true;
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

// 2D flow past a circular cylinder in a long rectangular domain.  The
// cylinder is a dynamic-boundary shell and the fluid is initialized with a
// uniform inflow velocity.
template <class Backend>
Scene<Backend> make_cylinder_flow(const io::Config& cfg) {
    const int dimension = cfg.integer("dimension", 2);
    if (dimension != 2) {
        throw std::runtime_error("cylinder_flow scene requires dimension = 2");
    }

    const Real spacing = cfg.real("spacing", Real(0.02));
    const Real h = cfg.real("h", Real(2) * spacing);
    const Real rho0 = cfg.real("rho0", Real(1000));
    const Real diameter = cfg.real("obstacle_diameter", Real(0.1));
    if (!(diameter > Real(0))) {
        throw std::runtime_error("obstacle_diameter must be positive");
    }
    const Real radius = Real(0.5) * diameter;
    const Vec3 lo = cfg.vec3("domain_min",
                             Vec3(Real(0), -Real(7.5) * diameter, Real(0)));
    const Vec3 hi = cfg.vec3("domain_max",
                            Vec3(Real(20) * diameter, Real(7.5) * diameter,
                                 Real(0)));
    const Vec3i periodic = cfg.vec3i("periodic", Vec3i(0, 0, 0));
    const int layers = std::max(1, cfg.integer("boundary_layers", 2));
    const Real wall_thickness = Real(layers) * spacing;
    const Vec3 center = cfg.vec3("obstacle_center",
                                Vec3(Real(5) * diameter, Real(0), Real(0)));
    const Vec3 inflow = cfg.vec3("inflow_velocity", Vec3(Real(1), Real(0), Real(0)));

    Scene<Backend> scene;
    scene.domain = Domain(lo, hi, periodic);
    const Domain domain = scene.domain;

    auto face_is_wall = [&](int axis, bool upper) {
        const char* key = axis == 0
                              ? (upper ? "boundary_x_max" : "boundary_x_min")
                              : (axis == 1
                                     ? (upper ? "boundary_y_max" : "boundary_y_min")
                                     : (upper ? "boundary_z_max" : "boundary_z_min"));
        const std::string kind = cfg.string(key, "wall");
        return kind == "wall" || kind == "slip_wall" || kind == "slip" ||
               kind == "no_slip_wall" || kind == "no-slip" ||
               kind == "noslip";
    };
    auto is_wall = [&](const Vec3& p) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!domain.axis_active(axis) || domain.is_periodic(axis)) continue;
            const Real c = detail::axis_coord(p, axis);
            const Real l = detail::axis_coord(lo, axis);
            const Real u = detail::axis_coord(hi, axis);
            if (c < l + wall_thickness && face_is_wall(axis, false)) return true;
            if (c > u - wall_thickness && face_is_wall(axis, true)) return true;
        }
        return false;
    };

    const preprocess::BoxRegion domain_box(lo, hi);
    const std::vector<Vec3> lattice =
        preprocess::generate_lattice(domain_box, spacing, 2, lo);

    std::vector<Vec3> boundary_positions;
    for (Size i = 0; i < lattice.size(); ++i) {
        if (is_wall(lattice[i])) boundary_positions.push_back(lattice[i]);
    }

    const preprocess::CylinderRegion outer(
        center, radius, spacing, 2);
    const preprocess::CylinderRegion inner(
        center, std::max(Real(0), radius - wall_thickness), spacing, 2);
    const std::vector<Vec3> cylinder_boundary =
        radius > wall_thickness
            ? preprocess::generate_shell_lattice(outer, inner, spacing, 2, lo)
            : preprocess::generate_lattice(outer, spacing, 2, lo);
    boundary_positions.insert(boundary_positions.end(),
                              cylinder_boundary.begin(),
                              cylinder_boundary.end());

    std::vector<Vec3> fluid_positions;
    for (Size i = 0; i < lattice.size(); ++i) {
        const Vec3 p = lattice[i];
        if (is_wall(p)) continue;
        const Vec3 d = p - center;
        if (d.x * d.x + d.y * d.y <
            (radius + Real(0.5) * spacing) * (radius + Real(0.5) * spacing)) {
            continue;
        }
        fluid_positions.push_back(p);
    }

    scene.particles = preprocess::build_particles<Backend>(
        fluid_positions, boundary_positions, spacing, rho0, 2);
    {
        const Real perturbation = cfg.real("perturbation", Real(0));
        const Real sigma = std::max(Real(0.5) * diameter, spacing);
        backend::HostBuffer<Backend, Vec3> velocity(scene.particles.velocity, true);
        for (Size i = 0; i < fluid_positions.size(); ++i) {
            velocity[i] = inflow;
            if (perturbation != Real(0)) {
                const Vec3 d = fluid_positions[i] - center;
                const Real r2 = d.x * d.x + d.y * d.y;
                const Real g = std::exp(-r2 / (Real(2) * sigma * sigma));
                velocity[i].x += -perturbation * (d.y / sigma) * g;
                velocity[i].y += perturbation * (d.x / sigma) * g;
            }
        }
    }
    detail::configure_params(scene, cfg, 2, h, rho0);
    if (!cfg.has("gravity")) scene.params.gravity = Vec3();
    return scene;
}
// 2D flow past a NACA0012 airfoil.  The profile is a dynamic-boundary shell
// inside a rectangular far field, with uniform inflow initialization.
template <class Backend>
Scene<Backend> make_naca0012_flow(const io::Config& cfg) {
    const int dimension = cfg.integer("dimension", 2);
    if (dimension != 2) {
        throw std::runtime_error("naca0012_flow scene requires dimension = 2");
    }
    const Real spacing = cfg.real("spacing", Real(0.02));
    const Real h = cfg.real("h", Real(2) * spacing);
    const Real rho0 = cfg.real("rho0", Real(1000));
    const Real chord = cfg.real("chord", Real(0.5));
    if (!(chord > Real(0))) {
        throw std::runtime_error("chord must be positive");
    }
    const Real pi = Real(3.14159265358979323846);
    const Real angle = cfg.real("angle_of_attack", Real(5)) * pi / Real(180);
    const Real rotation = -angle;
    const Vec3 leading_edge =
        cfg.vec3("airfoil_leading_edge", Vec3(Real(0.5), Real(0), Real(0)));
    const Vec3 center = leading_edge + Vec3(Real(0.5) * chord, Real(0), Real(0));
    const bool graded = cfg.boolean("graded_lattice", false);
    const Vec3i periodic = cfg.vec3i("periodic", Vec3i(0, 0, 0));
    const Vec3 inflow =
        cfg.vec3("inflow_velocity", Vec3(Real(1), Real(0), Real(0)));

    Vec3 lo(Real(-0.5), Real(-0.5), Real(0));
    Vec3 hi(Real(2), Real(0.5), Real(0));
    if (cfg.has("domain_min") && cfg.has("domain_max")) {
        lo = cfg.vec3("domain_min", lo);
        hi = cfg.vec3("domain_max", hi);
    } else if (graded || cfg.has("far_field_radius")) {
        const Real radius = cfg.real("far_field_radius", Real(10)) * chord;
        if (!(radius > Real(0))) {
            throw std::runtime_error("far_field_radius must be positive");
        }
        lo = center - Vec3(radius, radius, Real(0));
        hi = center + Vec3(radius, radius, Real(0));
    }

    Scene<Backend> scene;
    scene.domain = Domain(lo, hi, periodic);

    std::vector<Vec3> profile = preprocess::naca0012_surface(
        std::max(8, cfg.integer("surface_points", 80)), chord);
    for (Size i = 0; i < profile.size(); ++i) {
        profile[i] = detail::rotate_z(profile[i], rotation) + leading_edge;
    }
    profile.push_back(profile.front());
    const Real boundary_spacing = cfg.real("surface_spacing", spacing);
    const std::vector<Vec3> boundary_positions =
        preprocess::resample_polyline_by_arclength(profile, boundary_spacing);

    if (graded) {
        const Real far_spacing = std::max(
            spacing, cfg.real("far_spacing",
                              std::max(Real(8) * spacing, chord)));
        const Real wake_spacing = std::max(
            spacing, std::min(far_spacing,
                              cfg.real("wake_spacing", Real(2) * spacing)));
        const Real refine_radius = cfg.real("refinement_radius", Real(2) * chord);
        const Real boundary_layer_thickness =
            cfg.real("boundary_layer_thickness", Real(0.1) * chord);
        const Real boundary_layer_growth =
            std::max(Real(1.01), cfg.real("boundary_layer_growth", Real(1.2)));
        const Real wall_spacing = std::max(
            Real(1e-9), cfg.real("wall_spacing", Real(1e-5)));
        const Real wall_tangential_spacing = std::max(
            Real(1e-9), cfg.real("wall_tangential_spacing",
                                 std::max(spacing, Real(1e-3))));
        const Size max_particles = static_cast<Size>(
            std::max(0, cfg.integer("max_particles", 200000)));
        const Real wake_length = cfg.real("wake_length", Real(4) * chord);
        const Real wake_half_width =
            cfg.real("wake_half_width", Real(0.6) * chord);

        auto surface_distance = [&](const Vec3& p) {
            const Vec3 local = detail::rotate_z(p - leading_edge, -rotation);
            if (local.x < Real(0)) {
                return std::sqrt(local.x * local.x + local.y * local.y);
            }
            if (local.x > chord) {
                const Real dx = local.x - chord;
                return std::sqrt(dx * dx + local.y * local.y);
            }
            const Real yt = preprocess::naca4_thickness(
                                local.x / chord, Real(0.12)) * chord;
            return std::fabs(std::fabs(local.y) - yt);
        };
        auto exclude = [&](const Vec3& p) {
            return detail::inside_naca0012(
                       p, leading_edge, chord, rotation, Real(0)) ||
                   surface_distance(p) < boundary_layer_thickness;
        };
        auto target_spacing = [&](const Vec3& p) {
            Real target = far_spacing;
            const Real d = surface_distance(p);
            if (d <= refine_radius) {
                target = preprocess::graded_spacing(
                    d, wall_spacing, boundary_layer_thickness,
                    boundary_layer_growth, far_spacing);
            }
            const Vec3 local = detail::rotate_z(p - leading_edge, -rotation);
            if (local.x > chord && local.x < chord + wake_length &&
                std::fabs(local.y) < wake_half_width) {
                target = std::min(target, wake_spacing);
            }
            return std::max(target, spacing);
        };
        auto near_solid = [&](const Vec3& p) {
            return surface_distance(p) <
                   std::max(refine_radius, boundary_layer_thickness + spacing);
        };
        const std::vector<preprocess::BoundaryLayerParticle2D> bl =
            preprocess::generate_boundary_layer_2d(
                profile, wall_spacing, boundary_layer_growth,
                far_spacing, boundary_layer_thickness,
                wall_tangential_spacing, max_particles);
        const Size remaining = max_particles > bl.size()
                                  ? max_particles - bl.size()
                                  : Size(0);
        const std::vector<preprocess::AdaptiveCell2D> cells =
            preprocess::generate_adaptive_lattice_2d(
                scene.domain, far_spacing, std::max(spacing, wall_spacing),
                target_spacing, exclude, near_solid, remaining);

        std::vector<Vec3> fluid_positions;
        std::vector<Real> fluid_masses;
        std::vector<Real> fluid_h;
        fluid_positions.reserve(bl.size() + cells.size());
        fluid_masses.reserve(bl.size() + cells.size());
        fluid_h.reserve(bl.size() + cells.size());
        for (Size i = 0; i < bl.size(); ++i) {
            fluid_positions.push_back(bl[i].center);
            fluid_masses.push_back(
                rho0 * bl[i].normal_spacing * bl[i].tangential_spacing);
            fluid_h.push_back(Real(2) * std::max(bl[i].normal_spacing,
                                               bl[i].tangential_spacing));
        }
        for (Size i = 0; i < cells.size(); ++i) {
            fluid_positions.push_back(cells[i].center);
            fluid_masses.push_back(rho0 * cells[i].dx * cells[i].dy);
            fluid_h.push_back(Real(2) * std::max(cells[i].dx, cells[i].dy));
        }
        std::vector<Real> boundary_masses(
            boundary_positions.size(),
            rho0 * boundary_spacing * boundary_spacing);
        std::vector<Real> boundary_h(
            boundary_positions.size(), Real(2) * boundary_spacing);
        scene.particles = preprocess::build_graded_particles<Backend>(
            fluid_positions, fluid_masses, fluid_h,
            boundary_positions, boundary_masses, boundary_h,
            rho0, &scene.smoothing_lengths);
        {
            backend::HostBuffer<Backend, Vec3> velocity(
                scene.particles.velocity, true);
            for (Size i = 0; i < fluid_positions.size(); ++i) {
                velocity[i] = inflow;
            }
        }
        detail::configure_params(scene, cfg, 2, Real(2) * far_spacing, rho0);
    } else {
        const preprocess::BoxRegion domain_box(lo, hi);
        const std::vector<Vec3> lattice =
            preprocess::generate_lattice(domain_box, spacing, 2, lo);
        std::vector<Vec3> fluid_positions;
        for (Size i = 0; i < lattice.size(); ++i) {
            const Vec3 p = lattice[i];
            if (detail::inside_naca0012(p, leading_edge, chord, rotation,
                                        Real(0.75) * spacing)) {
                continue;
            }
            fluid_positions.push_back(p);
        }
        scene.particles = preprocess::build_particles<Backend>(
            fluid_positions, boundary_positions, spacing, rho0, 2);
        {
            backend::HostBuffer<Backend, Vec3> velocity(
                scene.particles.velocity, true);
            for (Size i = 0; i < fluid_positions.size(); ++i) {
                velocity[i] = inflow;
            }
        }
        detail::configure_params(scene, cfg, 2, h, rho0);
    }
    if (!cfg.has("gravity")) scene.params.gravity = Vec3();
    return scene;
}
template <class Backend>
Scene<Backend> make_particle_file(const io::Config& cfg) {
    const std::string path =
        cfg.resolve_path(cfg.string("particle_file", std::string()));
    if (path.empty()) {
        throw std::runtime_error("particle_file scene requires particle_file");
    }
    const io::ParticleFileData data = io::read_particle_file(path);
    std::vector<Vec3> fluid_positions;
    std::vector<Vec3> fluid_velocities;
    std::vector<Real> fluid_masses;
    std::vector<Real> fluid_h;
    std::vector<Vec3> boundary_positions;
    std::vector<Vec3> boundary_velocities;
    std::vector<Real> boundary_masses;
    std::vector<Real> boundary_h;
    Vec3 lo = data.position.front();
    Vec3 hi = data.position.front();
    Real max_h = Real(0);
    for (Size i = 0; i < data.position.size(); ++i) {
        const Vec3 p = data.position[i];
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
        const Real h = data.smoothing_length[i];
        max_h = std::max(max_h, h);
        if (data.material[i] == material_boundary) {
            boundary_positions.push_back(p);
            boundary_velocities.push_back(i < data.velocity.size() ? data.velocity[i] : Vec3());
            boundary_masses.push_back(data.mass[i]);
            boundary_h.push_back(h);
        } else {
            fluid_positions.push_back(p);
            fluid_velocities.push_back(i < data.velocity.size() ? data.velocity[i] : Vec3());
            fluid_masses.push_back(data.mass[i]);
            fluid_h.push_back(h);
        }
    }
    Scene<Backend> scene;
    const Vec3 configured_lo = cfg.vec3("domain_min", lo);
    const Vec3 configured_hi = cfg.vec3("domain_max", hi);
    scene.domain = Domain(configured_lo, configured_hi,
                          cfg.vec3i("periodic", Vec3i(0, 0, 0)));
    const Real rho0 = cfg.real("rho0", Real(1.225));
    scene.particles = preprocess::build_graded_particles<Backend>(
        fluid_positions, fluid_masses, fluid_h,
        boundary_positions, boundary_masses, boundary_h,
        rho0, &scene.smoothing_lengths);
    {
        backend::HostBuffer<Backend, Vec3> velocity(
            scene.particles.velocity, true);
        for (Size i = 0; i < fluid_velocities.size(); ++i) {
            velocity[i] = fluid_velocities[i];
        }
        for (Size i = 0; i < boundary_velocities.size(); ++i) {
            velocity[fluid_velocities.size() + i] = boundary_velocities[i];
        }
    }
    const Real extent_z = hi.z - lo.z;
    const Real extent_xy = std::max(hi.x - lo.x, hi.y - lo.y);
    const int inferred_dimension =
        extent_z <= Real(1e-10) * std::max(Real(1), extent_xy) ? 2 : 3;
    const int dimension = cfg.integer("dimension", inferred_dimension);
    detail::configure_params(scene, cfg, dimension,
                             max_h > Real(0) ? max_h : Real(1e-3), rho0);
    if (!cfg.has("gravity")) scene.params.gravity = Vec3();
    return scene;
}
template <class Backend>
Scene<Backend> make_scene(const io::Config& cfg) {
    const std::string name = cfg.string("scene", "dam_break");
    if (name == "dam_break") return make_dam_break<Backend>(cfg);
    if (name == "sphere_obstacle") return make_sphere_obstacle<Backend>(cfg);
    if (name == "cylinder_flow") return make_cylinder_flow<Backend>(cfg);
    if (name == "naca0012_flow") return make_naca0012_flow<Backend>(cfg);
    if (name == "particle_file") return make_particle_file<Backend>(cfg);
    throw std::runtime_error("unknown scene '" + name + "'");
}

} // namespace sim
} // namespace sph
