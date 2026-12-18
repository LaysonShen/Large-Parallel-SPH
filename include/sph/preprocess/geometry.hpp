#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace preprocess {

namespace geometry_detail {

SPH_HD inline Real min_real(Real a, Real b) { return a < b ? a : b; }
SPH_HD inline Real max_real(Real a, Real b) { return a > b ? a : b; }
SPH_HD inline Real abs_real(Real x) { return x < Real(0) ? -x : x; }

SPH_HD inline Vec3 abs_vec(const Vec3& v) {
    return Vec3(abs_real(v.x), abs_real(v.y), abs_real(v.z));
}

SPH_HD inline Vec3 max_vec(const Vec3& v, Real s) {
    return Vec3(max_real(v.x, s), max_real(v.y, s), max_real(v.z, s));
}

SPH_HD inline Real max_component(const Vec3& v) {
    return max_real(v.x, max_real(v.y, v.z));
}

} // namespace geometry_detail

// Axis-aligned box.  The constructor normalizes the two corners so lower is
// always component-wise smaller than upper.
struct BoxRegion {
    Vec3 lower;
    Vec3 upper;

    SPH_HD BoxRegion() : lower(), upper() {}

    SPH_HD BoxRegion(const Vec3& lower_, const Vec3& upper_)
        : lower(geometry_detail::min_real(lower_.x, upper_.x),
                geometry_detail::min_real(lower_.y, upper_.y),
                geometry_detail::min_real(lower_.z, upper_.z)),
          upper(geometry_detail::max_real(lower_.x, upper_.x),
                geometry_detail::max_real(lower_.y, upper_.y),
                geometry_detail::max_real(lower_.z, upper_.z)) {}

    SPH_HD Vec3 extent() const { return upper - lower; }
    SPH_HD Vec3 center() const { return (lower + upper) * Real(0.5); }

    SPH_HD bool contains(const Vec3& p) const {
        return p.x >= lower.x && p.x <= upper.x &&
               p.y >= lower.y && p.y <= upper.y &&
               p.z >= lower.z && p.z <= upper.z;
    }

    SPH_HD Real signed_distance(const Vec3& p) const {
        const Vec3 half = extent() * Real(0.5);
        const Vec3 q = geometry_detail::abs_vec(p - center()) - half;
        const Vec3 outside = geometry_detail::max_vec(q, Real(0));
        const Real inside = geometry_detail::min_real(
            geometry_detail::max_component(q), Real(0));
        return norm(outside) + inside;
    }

    SPH_HD Real sdf(const Vec3& p) const { return signed_distance(p); }
    SPH_HD BoxRegion bounds() const { return *this; }
};

// Sphere with a non-negative radius.
struct SphereRegion {
    Vec3 center;
    Real radius;

    SPH_HD SphereRegion() : center(), radius(Real(1)) {}

    SPH_HD explicit SphereRegion(Real radius_)
        : center(), radius(geometry_detail::abs_real(radius_)) {}

    SPH_HD SphereRegion(const Vec3& center_, Real radius_)
        : center(center_), radius(geometry_detail::abs_real(radius_)) {}

    SPH_HD bool contains(const Vec3& p) const {
        return norm2(p - center) <= radius * radius;
    }

    SPH_HD Real signed_distance(const Vec3& p) const {
        return norm(p - center) - radius;
    }

    SPH_HD Real sdf(const Vec3& p) const { return signed_distance(p); }

    SPH_HD BoxRegion bounds() const {
        const Vec3 r(radius);
        return BoxRegion(center - r, center + r);
    }
};

// Finite, axis-aligned cylinder.  axis is 0 (x), 1 (y) or 2 (z); center is the
// center of the cylinder and half_height is measured along axis.
struct CylinderRegion {
    Vec3 center;
    Real radius;
    Real half_height;
    int axis;

    SPH_HD CylinderRegion()
        : center(), radius(Real(1)), half_height(Real(1)), axis(2) {}

    SPH_HD CylinderRegion(const Vec3& center_, Real radius_, Real half_height_,
                          int axis_ = 2)
        : center(center_),
          radius(geometry_detail::abs_real(radius_)),
          half_height(geometry_detail::abs_real(half_height_)),
          axis(normalized_axis(axis_)) {}

    SPH_HD CylinderRegion(int axis_, const Vec3& center_, Real radius_,
                          Real half_height_)
        : center(center_),
          radius(geometry_detail::abs_real(radius_)),
          half_height(geometry_detail::abs_real(half_height_)),
          axis(normalized_axis(axis_)) {}

    SPH_HD static int normalized_axis(int axis_) {
        return axis_ == 0 ? 0 : (axis_ == 1 ? 1 : 2);
    }

    SPH_HD bool contains(const Vec3& p) const {
        const Vec3 d = p - center;
        Real axial = d.z;
        Real radial2 = d.x * d.x + d.y * d.y;
        if (axis == 0) {
            axial = d.x;
            radial2 = d.y * d.y + d.z * d.z;
        } else if (axis == 1) {
            axial = d.y;
            radial2 = d.x * d.x + d.z * d.z;
        }
        return axial * axial <= half_height * half_height &&
               radial2 <= radius * radius;
    }

    SPH_HD Real signed_distance(const Vec3& p) const {
        const Vec3 d = p - center;
        Real axial = d.z;
        Real radial2 = d.x * d.x + d.y * d.y;
        if (axis == 0) {
            axial = d.x;
            radial2 = d.y * d.y + d.z * d.z;
        } else if (axis == 1) {
            axial = d.y;
            radial2 = d.x * d.x + d.z * d.z;
        }

        const Real radial = SPH_SQRT(radial2);
        const Real dr = radial - radius;
        const Real da = geometry_detail::abs_real(axial) - half_height;
        const Real outside_r = geometry_detail::max_real(dr, Real(0));
        const Real outside_a = geometry_detail::max_real(da, Real(0));
        const Real outside = SPH_SQRT(outside_r * outside_r + outside_a * outside_a);
        return geometry_detail::min_real(
                   geometry_detail::max_real(dr, da), Real(0)) + outside;
    }

    SPH_HD Real sdf(const Vec3& p) const { return signed_distance(p); }

    SPH_HD BoxRegion bounds() const {
        Vec3 h(radius);
        if (axis == 0) h.x = half_height;
        else if (axis == 1) h.y = half_height;
        else h.z = half_height;
        return BoxRegion(center - h, center + h);
    }
};

} // namespace preprocess
} // namespace sph