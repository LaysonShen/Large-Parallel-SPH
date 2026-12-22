#pragma once

#include <cmath>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace preprocess {

// Resample a polyline at (at most) the requested spacing.  Every input segment
// is split uniformly, so corners and both endpoints are preserved.
inline std::vector<Vec3> sample_polyline(const std::vector<Vec3>& polyline,
                                        Real spacing) {
    std::vector<Vec3> result;
    if (polyline.empty() || !(spacing > Real(0))) return result;
    result.push_back(polyline.front());
    for (Size i = 1; i < polyline.size(); ++i) {
        const Vec3 a = polyline[i - 1];
        const Vec3 b = polyline[i];
        const Real length = norm(b - a);
        if (length <= Real(1e-15)) continue;
        const int pieces = static_cast<int>(std::ceil(length / spacing));
        for (int k = 1; k <= pieces; ++k) {
            result.push_back(a + (b - a) * (static_cast<Real>(k) /
                                           static_cast<Real>(pieces)));
        }
    }
    return result;
}

// Resample an open or closed polyline at approximately uniform arc-length
// spacing.  Unlike sample_polyline, this also decimates densely sampled input
// vertices so the output spacing is never much smaller than requested.
inline std::vector<Vec3> resample_polyline_by_arclength(
        const std::vector<Vec3>& polyline, Real spacing) {
    std::vector<Vec3> result;
    if (polyline.empty() || !(spacing > Real(0))) return result;
    if (polyline.size() == 1) {
        result.push_back(polyline.front());
        return result;
    }
    std::vector<Real> cumulative(polyline.size(), Real(0));
    for (Size i = 1; i < polyline.size(); ++i) {
        cumulative[i] = cumulative[i - 1] + norm(polyline[i] - polyline[i - 1]);
    }
    const Real total = cumulative.back();
    if (!(total > Real(1e-15))) {
        result.push_back(polyline.front());
        return result;
    }
    const int segments = std::max(1, static_cast<int>(std::ceil(total / spacing)));
    result.reserve(static_cast<Size>(segments) + 1);
    Size segment = 0;
    for (int k = 0; k <= segments; ++k) {
        const Real target = total * static_cast<Real>(k) /
                            static_cast<Real>(segments);
        while (segment + 1 < cumulative.size() &&
               cumulative[segment + 1] < target) {
            ++segment;
        }
        if (segment + 1 >= cumulative.size()) {
            result.push_back(polyline.back());
            continue;
        }
        const Real length = cumulative[segment + 1] - cumulative[segment];
        const Real t = length > Real(1e-15)
                           ? (target - cumulative[segment]) / length
                           : Real(0);
        result.push_back(polyline[segment] +
                         (polyline[segment + 1] - polyline[segment]) * t);
    }
    return result;
}
} // namespace preprocess
} // namespace sph
