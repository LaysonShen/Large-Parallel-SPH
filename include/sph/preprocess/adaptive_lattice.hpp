#pragma once

#include <algorithm>
#include <cmath>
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

template <class TargetSpacing, class Exclude, class NearSolid>
void adaptive_lattice_2d_recursive(
        Real x0, Real y0, Real dx, Real dy, Real z, int depth,
        int max_depth, Real min_spacing,
        const TargetSpacing& target_spacing, const Exclude& exclude,
        const NearSolid& near_solid, std::vector<AdaptiveCell2D>& cells) {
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
            target_spacing, exclude, near_solid, cells);
        adaptive_lattice_2d_recursive(
            x0 + hx, y0, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, cells);
        adaptive_lattice_2d_recursive(
            x0, y0 + hy, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, cells);
        adaptive_lattice_2d_recursive(
            x0 + hx, y0 + hy, hx, hy, z, depth + 1, max_depth, min_spacing,
            target_spacing, exclude, near_solid, cells);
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
        const NearSolid& near_solid) {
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
    cells.reserve(static_cast<Size>(nx) * static_cast<Size>(ny));
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            adaptive_lattice_2d_recursive(
                lower.x + static_cast<Real>(i) * dx,
                lower.y + static_cast<Real>(j) * dy,
                dx, dy, lower.z, 0, max_depth, min_spacing,
                target_spacing, exclude, near_solid, cells);
        }
    }
    return cells;
}

} // namespace preprocess
} // namespace sph