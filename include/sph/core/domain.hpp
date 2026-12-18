#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/vec3.hpp"

namespace sph {

// Axis-aligned computational domain.  An axis with zero extent is ignored
// (this is how 2D simulations run inside the 3D data layout).
struct Domain {
    Vec3 lower;
    Vec3 upper;
    Vec3i periodic; // 1 = periodic, 0 = wall

    SPH_HD Domain() : lower(), upper(), periodic() {}
    SPH_HD Domain(const Vec3& lo, const Vec3& hi, const Vec3i& per)
        : lower(lo), upper(hi), periodic(per) {}

    SPH_HD Vec3 extent() const { return upper - lower; }

    SPH_HD bool axis_active(int axis) const {
        const Vec3 e = extent();
        const Real len = axis == 0 ? e.x : (axis == 1 ? e.y : e.z);
        return len > Real(0);
    }

    SPH_HD bool is_periodic(int axis) const {
        const int p = axis == 0 ? periodic.x : (axis == 1 ? periodic.y : periodic.z);
        return p != 0 && axis_active(axis);
    }

    SPH_HD Vec3 wrap(const Vec3& p) const {
        Vec3 q = p;
        const Vec3 e = extent();
        if (is_periodic(0)) q.x = lower.x + wrap_coordinate(q.x - lower.x, e.x);
        if (is_periodic(1)) q.y = lower.y + wrap_coordinate(q.y - lower.y, e.y);
        if (is_periodic(2)) q.z = lower.z + wrap_coordinate(q.z - lower.z, e.z);
        return q;
    }

    SPH_HD Vec3 minimum_image(const Vec3& r) const {
        Vec3 q = r;
        const Vec3 e = extent();
        if (is_periodic(0)) q.x = minimum_image_coordinate(q.x, e.x);
        if (is_periodic(1)) q.y = minimum_image_coordinate(q.y, e.y);
        if (is_periodic(2)) q.z = minimum_image_coordinate(q.z, e.z);
        return q;
    }

private:
    SPH_HD static Real wrap_coordinate(Real x, Real len) {
        if (len <= Real(0)) return x;
        while (x < Real(0)) x += len;
        while (x >= len) x -= len;
        return x;
    }

    SPH_HD static Real minimum_image_coordinate(Real x, Real len) {
        if (len <= Real(0)) return x;
        const Real half = Real(0.5) * len;
        while (x > half) x -= len;
        while (x < -half) x += len;
        return x;
    }
};

} // namespace sph
