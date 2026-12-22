#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace validation {

// Lumped-vortex panel strengths for a closed 2D contour with an arbitrary
// onset velocity sampled at the panel midpoints.
inline std::vector<Real> vortex_panel_strengths(
        const std::vector<Vec3>& contour, const std::vector<Vec3>& onset,
        Real chord) {
    const Size count = contour.size();
    if (count < 8 || onset.size() != count || !(chord > Real(0))) {
        throw std::runtime_error("vortex panel method needs a closed contour");
    }
    const Real pi = Real(3.14159265358979323846);
    std::vector<Vec3> midpoint(count);
    std::vector<Vec3> normal(count);
    Size trailing = 0;
    for (Size i = 0; i < count; ++i) {
        const Vec3 a = contour[i];
        const Vec3 b = contour[(i + 1) % count];
        midpoint[i] = (a + b) * Real(0.5);
        Vec3 t = b - a;
        const Real length = norm(t);
        if (length > Real(1e-14)) t = t / length;
        normal[i] = Vec3(-t.y, t.x, 0);
        if (contour[i].x > contour[trailing].x) trailing = i;
    }
    Vec3 body_center;
    for (Size i = 0; i < count; ++i) body_center += contour[i];
    body_center = body_center / static_cast<Real>(count);
    for (Size i = 0; i < count; ++i) {
        if (dot(normal[i], midpoint[i] - body_center) < Real(0)) {
            normal[i] = normal[i] * Real(-1);
        }
    }
    std::vector<std::vector<Real>> matrix(
        count, std::vector<Real>(count + 1, Real(0)));
    Size row = 0;
    const Size te_before = (trailing + count - 1) % count;
    const Size te_after = trailing;
    for (Size i = 0; i < count; ++i) {
        if (i == te_after) continue;
        for (Size j = 0; j < count; ++j) {
            const Vec3 r = midpoint[i] - midpoint[j];
            const Real r2 = dot(r, r) + Real(1e-20);
            const Real un = r.y / (Real(2) * pi * r2);
            const Real vn = -r.x / (Real(2) * pi * r2);
            matrix[row][j] = un * normal[i].x + vn * normal[i].y;
        }
        matrix[row][count] = -dot(onset[i], normal[i]);
        ++row;
    }
    matrix[row][te_before] = Real(1);
    matrix[row][te_after] = Real(1);
    matrix[row][count] = Real(0);
    for (Size col = 0; col < count; ++col) {
        Size pivot = col;
        for (Size r = col + 1; r < count; ++r) {
            if (std::fabs(matrix[r][col]) > std::fabs(matrix[pivot][col])) {
                pivot = r;
            }
        }
        if (std::fabs(matrix[pivot][col]) < Real(1e-14)) {
            throw std::runtime_error("singular vortex panel system");
        }
        std::swap(matrix[pivot], matrix[col]);
        const Real scale = matrix[col][col];
        for (Size c = col; c <= count; ++c) matrix[col][c] /= scale;
        for (Size r = 0; r < count; ++r) {
            if (r == col) continue;
            const Real factor = matrix[r][col];
            if (factor == Real(0)) continue;
            for (Size c = col; c <= count; ++c) {
                matrix[r][c] -= factor * matrix[col][c];
            }
        }
    }
    std::vector<Real> strengths(count);
    for (Size i = 0; i < count; ++i) strengths[i] = matrix[i][count];
    return strengths;
}
// Lumped-vortex panel method for a closed 2D airfoil contour.  Panels are
// represented by a point vortex at their midpoint; the normal-velocity
// condition is enforced at the panel midpoints and a sharp trailing-edge Kutta
// condition closes the system.  The result is the inviscid lift coefficient.
inline Real vortex_panel_lift(const std::vector<Vec3>& contour, Real angle,
                              Real chord, Real speed = Real(1),
                              Real* residual = nullptr) {
    const Size count = contour.size();
    if (count < 8 || !(chord > Real(0)) || !(speed > Real(0))) {
        throw std::runtime_error("vortex panel method needs a closed contour");
    }
    const Real pi = Real(3.14159265358979323846);
    const Vec3 freestream(speed * std::cos(angle), speed * std::sin(angle), 0);

    std::vector<Vec3> midpoint(count);
    std::vector<Vec3> tangent(count);
    std::vector<Vec3> normal(count);
    std::vector<Real> length(count);
    Size trailing = 0;
    for (Size i = 0; i < count; ++i) {
        const Vec3 a = contour[i];
        const Vec3 b = contour[(i + 1) % count];
        midpoint[i] = (a + b) * Real(0.5);
        Vec3 t = b - a;
        length[i] = norm(t);
        if (length[i] > Real(1e-14)) t = t / length[i];
        tangent[i] = t;
        normal[i] = Vec3(-t.y, t.x, 0);
        if (contour[i].x > contour[trailing].x) trailing = i;
    }

    // The contour is ordered consistently around the body.  Orient every
    // normal away from the body centre so the zero-normal condition has a
    // uniform sign convention.
    Vec3 body_center;
    for (Size i = 0; i < count; ++i) body_center += contour[i];
    body_center = body_center / static_cast<Real>(count);
    for (Size i = 0; i < count; ++i) {
        if (dot(normal[i], midpoint[i] - body_center) < Real(0)) {
            normal[i] = normal[i] * Real(-1);
        }
    }

    const Size unknowns = count;
    std::vector<std::vector<Real>> matrix(
        unknowns, std::vector<Real>(unknowns + 1, Real(0)));
    Size row = 0;
    const Size te_before = (trailing + count - 1) % count;
    const Size te_after = trailing;
    for (Size i = 0; i < count; ++i) {
        if (i == te_after) continue;
        for (Size j = 0; j < count; ++j) {
            const Vec3 r = midpoint[i] - midpoint[j];
            const Real r2 = dot(r, r) + Real(1e-20);
            const Real un = r.y / (Real(2) * pi * r2);
            const Real vn = -r.x / (Real(2) * pi * r2);
            matrix[row][j] = un * normal[i].x + vn * normal[i].y;
        }
        matrix[row][unknowns] = -dot(freestream, normal[i]);
        ++row;
    }
    matrix[row][te_before] = Real(1);
    matrix[row][te_after] = Real(1);
    matrix[row][unknowns] = Real(0);

    // Dense Gaussian elimination with partial pivoting.
    for (Size col = 0; col < unknowns; ++col) {
        Size pivot = col;
        for (Size r = col + 1; r < unknowns; ++r) {
            if (std::fabs(matrix[r][col]) > std::fabs(matrix[pivot][col])) {
                pivot = r;
            }
        }
        if (std::fabs(matrix[pivot][col]) < Real(1e-14)) {
            throw std::runtime_error("singular vortex panel system");
        }
        std::swap(matrix[pivot], matrix[col]);
        const Real scale = matrix[col][col];
        for (Size c = col; c <= unknowns; ++c) matrix[col][c] /= scale;
        for (Size r = 0; r < unknowns; ++r) {
            if (r == col) continue;
            const Real factor = matrix[r][col];
            if (factor == Real(0)) continue;
            for (Size c = col; c <= unknowns; ++c) {
                matrix[r][c] -= factor * matrix[col][c];
            }
        }
    }
    Real circulation = Real(0);
    for (Size i = 0; i < unknowns; ++i) circulation += matrix[i][unknowns];
    if (residual) {
        *residual = Real(0);
        for (Size i = 0; i < unknowns; ++i) {
            if (i == te_after) continue;
            Real lhs = dot(freestream, normal[i]);
            for (Size j = 0; j < unknowns; ++j) {
                const Vec3 r = midpoint[i] - midpoint[j];
                const Real r2 = dot(r, r) + Real(1e-20);
                const Real un = r.y / (Real(2) * pi * r2);
                const Real vn = -r.x / (Real(2) * pi * r2);
                lhs += matrix[j][unknowns] * (un * normal[i].x + vn * normal[i].y);
            }
            *residual = std::max(*residual, std::fabs(lhs));
        }
        *residual = std::max(*residual,
            std::fabs(matrix[te_before][unknowns] + matrix[te_after][unknowns]));
    }
    return Real(2) * circulation / (speed * chord);
}

} // namespace validation
} // namespace sph