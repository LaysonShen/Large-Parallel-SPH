#pragma once

#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/preprocess/geometry.hpp"

namespace sph {
namespace preprocess {

namespace lattice_detail {

inline int clamp_dimension(int dimension) {
    return dimension < 1 ? 1 : (dimension > 3 ? 3 : dimension);
}

inline int axis_count(Real length, Real spacing) {
    if (length <= Real(0)) return 1;
    const int n = int(length / spacing);
    return n < 1 ? 1 : n;
}

inline Real axis_position(Real lower, Real length, int i, int count, Real spacing) {
    if (length <= Real(0)) return lower;
    if (count <= 1) return lower + Real(0.5) * length;
    return lower + (Real(i) + Real(0.5)) * spacing;
}

inline BoxRegion bounds_of(const BoxRegion& region) { return region; }

template <class Region>
inline auto bounds_of(const Region& region) -> decltype(region.bounds()) {
    return region.bounds();
}

} // namespace lattice_detail

// Sample a regular, cell-centered lattice inside region.
//
// Region is a duck-typed host interface:
//   bool contains(const Vec3&) const;
//   BoxRegion bounds() const;
//
// The first `dimension` axes are sampled; inactive axes are held at
// fixed_coordinate.  Points rejected by contains() are omitted.
template <class Region>
std::vector<Vec3> generate_lattice(const Region& region, Real spacing, int dimension,
                                  const Vec3& fixed_coordinate) {
    std::vector<Vec3> points;
    if (!(spacing > Real(0))) return points;

    const int dim = lattice_detail::clamp_dimension(dimension);
    const BoxRegion bounds = lattice_detail::bounds_of(region);
    const Vec3 extent = bounds.extent();

    const int nx = dim >= 1 ? lattice_detail::axis_count(extent.x, spacing) : 1;
    const int ny = dim >= 2 ? lattice_detail::axis_count(extent.y, spacing) : 1;
    const int nz = dim >= 3 ? lattice_detail::axis_count(extent.z, spacing) : 1;
    points.reserve(Size(nx) * Size(ny) * Size(nz));

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                Vec3 p = fixed_coordinate;
                if (dim >= 1) {
                    p.x = lattice_detail::axis_position(
                        bounds.lower.x, extent.x, i, nx, spacing);
                }
                if (dim >= 2) {
                    p.y = lattice_detail::axis_position(
                        bounds.lower.y, extent.y, j, ny, spacing);
                }
                if (dim >= 3) {
                    p.z = lattice_detail::axis_position(
                        bounds.lower.z, extent.z, k, nz, spacing);
                }
                if (region.contains(p)) points.push_back(p);
            }
        }
    }
    return points;
}

template <class Region>
std::vector<Vec3> generate_lattice(const Region& region, Real spacing, int dimension) {
    return generate_lattice(region, spacing, dimension, Vec3());
}

// Solid sampling is the ordinary lattice; the name makes intent explicit when
// paired with shell sampling below.
template <class Region>
std::vector<Vec3> generate_solid_lattice(const Region& region, Real spacing, int dimension,
                                        const Vec3& fixed_coordinate = Vec3()) {
    return generate_lattice(region, spacing, dimension, fixed_coordinate);
}

// Keep lattice points that are inside outer but outside inner.  This is useful
// for boundary layers around a fluid region.
template <class OuterRegion, class InnerRegion>
std::vector<Vec3> generate_shell_lattice(const OuterRegion& outer,
                                        const InnerRegion& inner,
                                        Real spacing, int dimension,
                                        const Vec3& fixed_coordinate = Vec3()) {
    const std::vector<Vec3> solid =
        generate_lattice(outer, spacing, dimension, fixed_coordinate);
    std::vector<Vec3> shell;
    shell.reserve(solid.size());
    for (Size i = 0; i < solid.size(); ++i) {
        if (!inner.contains(solid[i])) shell.push_back(solid[i]);
    }
    return shell;
}

// Convenience shell for an axis-aligned box: the outer box minus a box inset by
// thickness on every side.
inline std::vector<Vec3> generate_box_shell_lattice(
    const BoxRegion& outer, Real thickness, Real spacing, int dimension,
    const Vec3& fixed_coordinate = Vec3()) {
    const Real t = thickness < Real(0) ? -thickness : thickness;
    const Vec3 inset(t);
    const Vec3 inner_lower = outer.lower + inset;
    const Vec3 inner_upper = outer.upper - inset;

    if (inner_lower.x >= inner_upper.x || inner_lower.y >= inner_upper.y ||
        inner_lower.z >= inner_upper.z) {
        return generate_lattice(outer, spacing, dimension, fixed_coordinate);
    }

    return generate_shell_lattice(
        outer, BoxRegion(inner_lower, inner_upper), spacing, dimension,
        fixed_coordinate);
}

} // namespace preprocess
} // namespace sph