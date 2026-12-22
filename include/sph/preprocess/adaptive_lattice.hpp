#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace preprocess {

struct AdaptiveCell2D {
    Vec3 center;
    Real dx;
    Real dy;
};

// Geometric wall-normal grading: keep the first-layer spacing inside the
// reference boundary-layer thickness, then grow by `growth` per shell until
// the far-field spacing is reached.
inline Real graded_spacing(Real distance, Real first_spacing,
                           Real reference_thickness, Real growth,
                           Real far_spacing) {
    if (!(first_spacing > Real(0))) return far_spacing;
    if (!(growth > Real(1))) growth = Real(2);
    if (!(reference_thickness > first_spacing)) {
        reference_thickness = first_spacing;
    }
    Real target = first_spacing;
    Real ratio = distance / reference_thickness;
    while (ratio > Real(1) && target < far_spacing) {
        target = std::min(far_spacing, target * growth);
        ratio /= growth;
    }
    return std::max(target, first_spacing);
}
struct BoundaryLayerParticle2D {
    Vec3 center;
    Real normal_spacing;
    Real tangential_spacing;
};

// Generate a body-fitted boundary-layer strip from a closed 2D polyline.
// The wall-normal spacing starts at first_normal_spacing and grows by
// `growth` until max_normal_spacing; the tangential spacing starts at
// tangential_spacing and never becomes finer than the local normal spacing.
// This keeps the first layer very close to the wall without creating an
// isotropic 1e-7 lattice (which would explode the particle count).
inline std::vector<BoundaryLayerParticle2D> generate_boundary_layer_2d(
        const std::vector<Vec3>& surface,
        Real first_normal_spacing, Real growth, Real max_normal_spacing,
        Real max_thickness, Real tangential_spacing,
        Size max_particles = 0) {
    std::vector<BoundaryLayerParticle2D> result;
    if (surface.size() < 2 || !(first_normal_spacing > Real(0)) ||
        !(max_thickness > Real(0)) || !(tangential_spacing > Real(0))) {
        return result;
    }
    if (!(growth > Real(1))) growth = Real(1.2);
    if (!(max_normal_spacing > first_normal_spacing)) {
        max_normal_spacing = first_normal_spacing;
    }

    Real signed_area = Real(0);
    const Size count = surface.size();
    for (Size i = 0; i < count; ++i) {
        const Vec3& a = surface[i];
        const Vec3& b = surface[(i + 1) % count];
        signed_area += a.x * b.y - b.x * a.y;
    }
    const Real normal_sign = signed_area > Real(0) ? Real(-1) : Real(1);

    Real normal_step = first_normal_spacing;
    Real distance = first_normal_spacing;
    while (distance <= max_thickness + Real(1e-15)) {
        const Real tangent_step = std::max(tangential_spacing, normal_step);
        Real carry = Real(0);
        for (Size i = 0; i < count; ++i) {
            const Vec3& a = surface[i];
            const Vec3& b = surface[(i + 1) % count];
            const Vec3 delta = b - a;
            const Real length = norm(delta);
            if (!(length > Real(1e-15))) continue;
            const Vec3 tangent = delta * (Real(1) / length);
            const Vec3 left_normal(-tangent.y, tangent.x, Real(0));
            const Vec3 outward = left_normal * normal_sign;
            Real along = tangent_step - carry;
            while (along < length) {
                if (max_particles > 0 && result.size() >= max_particles) {
                    return result;
                }
                BoundaryLayerParticle2D particle;
                particle.center = a + tangent * along + outward * distance;
                particle.normal_spacing = normal_step;
                particle.tangential_spacing = tangent_step;
                result.push_back(particle);
                along += tangent_step;
            }
            carry = length - (along - tangent_step);
            if (carry < Real(0)) carry = Real(0);
        }
        normal_step = std::min(max_normal_spacing, normal_step * growth);
        distance += normal_step;
    }
    return result;
}
template <class TargetSpacing, class Exclude, class NearSolid>
void adaptive_lattice_2d_recursive(
        Real x0, Real y0, Real dx, Real dy, Real z, int depth,
        int max_depth, Real min_spacing,
        const TargetSpacing& target_spacing, const Exclude& exclude,
        const NearSolid& near_solid, Size max_cells,
        std::vector<AdaptiveCell2D>& cells) {
    if (max_cells > 0 && cells.size() >= max_cells) return;
    const Vec3 center(x0 + Real(0.5) * dx, y0 + Real(0.5) * dy, z);
    const Real cell_size = std::max(dx, dy);
    const bool solid = exclude(center);
    Real desired = target_spacing(center);
    if (!(desired > min_spacing)) desired = min_spacing;

    bool split = cell_size > desired * Real(1.01);
    if (solid && near_solid(center)) {
        split = cell_size > min_spacing * Real(1.01);
    }
    if (depth < max_depth && split && (!solid || near_solid(center))) {
        const Real hx = Real(0.5) * dx;
        const Real hy = Real(0.5) * dy;
        adaptive_lattice_2d_recursive(
            x0, y0, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, max_cells, cells);
        adaptive_lattice_2d_recursive(
            x0 + hx, y0, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, max_cells, cells);
        adaptive_lattice_2d_recursive(
            x0, y0 + hy, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, max_cells, cells);
        adaptive_lattice_2d_recursive(
            x0 + hx, y0 + hy, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, max_cells, cells);
        return;
    }
    if (!solid) cells.push_back(AdaptiveCell2D{center, dx, dy});
}

// Build a 2D graded Cartesian lattice.  Each leaf cell contributes one
// particle at its centre, with mass proportional to its cell area.  The
// target_spacing predicate returns the desired local spacing; exclude() marks
// solid regions and near_solid() marks cells that must be refined before they
// are discarded so the solid surface is resolved to min_spacing.
template <class TargetSpacing, class Exclude, class NearSolid>
std::vector<AdaptiveCell2D> generate_adaptive_lattice_2d(
        const Domain& domain, Real coarse_spacing, Real min_spacing,
        const TargetSpacing& target_spacing, const Exclude& exclude,
        const NearSolid& near_solid, Size max_cells = 0) {
    std::vector<AdaptiveCell2D> cells;
    if (!(coarse_spacing > Real(0)) || !(min_spacing > Real(0))) {
        return cells;
    }
    const Vec3 lower = domain.lower;
    const Vec3 upper = domain.upper;
    const Real extent_x = upper.x - lower.x;
    const Real extent_y = upper.y - lower.y;
    if (!(extent_x > Real(0)) || !(extent_y > Real(0))) return cells;
    const int nx = std::max(1, static_cast<int>(std::ceil(extent_x / coarse_spacing)));
    const int ny = std::max(1, static_cast<int>(std::ceil(extent_y / coarse_spacing)));
    const Real dx = extent_x / static_cast<Real>(nx);
    const Real dy = extent_y / static_cast<Real>(ny);
    const int max_depth = 20;
    const Size cap = max_cells > 0
                          ? max_cells
                          : std::numeric_limits<Size>::max();
    const Size initial = static_cast<Size>(nx) * static_cast<Size>(ny);
    cells.reserve(cap < initial ? cap : initial);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            adaptive_lattice_2d_recursive(
                lower.x + static_cast<Real>(i) * dx,
                lower.y + static_cast<Real>(j) * dy,
                dx, dy, lower.z, 0, max_depth, min_spacing,
                target_spacing, exclude, near_solid, cap, cells);
        }
    }
    return cells;
}

} // namespace preprocess
} // namespace sph