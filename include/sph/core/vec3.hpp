#pragma once

#include <cmath>

#include "sph/core/macros.hpp"

namespace sph {

struct Vec3i;

// Small value type used for positions, velocities and displacements.
struct Vec3 {
    Real x, y, z;

    SPH_HD Vec3() : x(0), y(0), z(0) {}
    SPH_HD Vec3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}
    SPH_HD explicit Vec3(Real s) : x(s), y(s), z(s) {}

    SPH_HD Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    SPH_HD Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    SPH_HD Vec3& operator*=(Real s)      { x *= s;   y *= s;   z *= s;   return *this; }
    SPH_HD Vec3& operator/=(Real s)      { x /= s;   y /= s;   z /= s;   return *this; }
};

SPH_HD inline Vec3 operator+(Vec3 a, const Vec3& b) { return a += b; }
SPH_HD inline Vec3 operator-(Vec3 a, const Vec3& b) { return a -= b; }
SPH_HD inline Vec3 operator-(const Vec3& a)          { return Vec3(-a.x, -a.y, -a.z); }
SPH_HD inline Vec3 operator*(Vec3 a, Real s)         { return a *= s; }
SPH_HD inline Vec3 operator*(Real s, Vec3 a)         { return a *= s; }
SPH_HD inline Vec3 operator/(Vec3 a, Real s)         { return a /= s; }

SPH_HD inline Real dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

SPH_HD inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3(a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x);
}

SPH_HD inline Real norm2(const Vec3& a) { return dot(a, a); }
SPH_HD inline Real norm(const Vec3& a)  { return SPH_SQRT(norm2(a)); }

SPH_HD inline Vec3 hadamard(const Vec3& a, const Vec3& b) {
    return Vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}

// Integer triple used for grid coordinates and periodicity flags.
struct Vec3i {
    int x, y, z;

    SPH_HD Vec3i() : x(0), y(0), z(0) {}
    SPH_HD Vec3i(int x_, int y_, int z_) : x(x_), y(y_), z(z_) {}
};

} // namespace sph


