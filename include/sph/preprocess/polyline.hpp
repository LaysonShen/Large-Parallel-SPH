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

} // namespace preprocess
} // namespace sph
