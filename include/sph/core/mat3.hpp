#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {

struct Mat3 {
    Real m[3][3];

    SPH_HD Mat3() : m{{Real(0), Real(0), Real(0)},
                      {Real(0), Real(0), Real(0)},
                      {Real(0), Real(0), Real(0)}} {}

    SPH_HD static Mat3 identity() {
        Mat3 result;
        result.m[0][0] = Real(1);
        result.m[1][1] = Real(1);
        result.m[2][2] = Real(1);
        return result;
    }

    SPH_HD Real& operator()(int i, int j) { return m[i][j]; }
    SPH_HD Real operator()(int i, int j) const { return m[i][j]; }

    SPH_HD Mat3 operator*(const Mat3& other) const {
        Mat3 result;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    result.m[i][j] += m[i][k] * other.m[k][j];
                }
            }
        }
        return result;
    }

    SPH_HD Vec3 operator*(const Vec3& v) const {
        return Vec3(m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
                    m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                    m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z);
    }

    SPH_HD Mat3 operator*(Real scale) const {
        Mat3 result;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) result.m[i][j] = m[i][j] * scale;
        }
        return result;
    }

    SPH_HD Mat3& operator+=(const Mat3& other) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m[i][j] += other.m[i][j];
        }
        return *this;
    }

    SPH_HD Real determinant() const {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }

    SPH_HD Mat3 inverse(Real epsilon = Real(1e-12)) const {
        const Real det = determinant();
        if (det > -epsilon && det < epsilon) return identity();
        Mat3 result;
        result.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
        result.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
        result.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
        result.m[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
        result.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
        result.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
        result.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
        result.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
        result.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
        return result;
    }

    SPH_HD static Mat3 outer(const Vec3& a, const Vec3& b) {
        Mat3 result;
        result.m[0][0] = a.x * b.x;
        result.m[0][1] = a.x * b.y;
        result.m[0][2] = a.x * b.z;
        result.m[1][0] = a.y * b.x;
        result.m[1][1] = a.y * b.y;
        result.m[1][2] = a.y * b.z;
        result.m[2][0] = a.z * b.x;
        result.m[2][1] = a.z * b.y;
        result.m[2][2] = a.z * b.z;
        return result;
    }
};

} // namespace sph
