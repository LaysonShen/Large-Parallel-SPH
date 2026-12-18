#pragma once

#include <cmath>
#include <vector>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace preprocess {

SPH_HD inline Real naca4_thickness(Real x, Real thickness) {
    if (x < Real(0)) x = Real(0);
    if (x > Real(1)) x = Real(1);
    return Real(5) * thickness *
           (Real(0.2969) * SPH_SQRT(x) - Real(0.1260) * x -
            Real(0.3516) * x * x + Real(0.2843) * x * x * x -
            Real(0.1036) * x * x * x * x);
}

SPH_HD inline Real naca4_camber(Real x, Real camber, Real position) {
    if (camber == Real(0)) return Real(0);
    if (x < position) {
        return camber / (position * position) *
               (Real(2) * position * x - x * x);
    }
    return camber / ((Real(1) - position) * (Real(1) - position)) *
           ((Real(1) - Real(2) * position) + Real(2) * position * x - x * x);
}

// Upper and lower surface of a NACA 4-digit airfoil, chord along x.
inline std::vector<Vec3> naca4_surface(int points, Real chord,
                                      Real camber = Real(0),
                                      Real camber_position = Real(0.4),
                                      Real thickness = Real(0.12)) {
    if (points < 2) points = 2;
    const Real pi = Real(3.14159265358979323846);
    std::vector<Vec3> upper;
    std::vector<Vec3> lower;
    upper.reserve(static_cast<Size>(points));
    lower.reserve(static_cast<Size>(points));
    for (int i = 0; i < points; ++i) {
        const Real theta = pi * static_cast<Real>(i) /
                           static_cast<Real>(points - 1);
        const Real x = Real(0.5) * (Real(1) - std::cos(theta));
        const Real yt = naca4_thickness(x, thickness);
        const Real yc = naca4_camber(x, camber, camber_position);
        upper.push_back(Vec3(chord * x, chord * (yc + yt), Real(0)));
        lower.push_back(Vec3(chord * x, chord * (yc - yt), Real(0)));
    }
    std::vector<Vec3> result = upper;
    for (int i = points - 2; i >= 1; --i) result.push_back(lower[static_cast<Size>(i)]);
    return result;
}

inline std::vector<Vec3> naca0012_surface(int points, Real chord = Real(1)) {
    return naca4_surface(points, chord, Real(0), Real(0.4), Real(0.12));
}

} // namespace preprocess
} // namespace sph
