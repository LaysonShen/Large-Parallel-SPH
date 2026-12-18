#pragma once

#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace validation {

struct SurfaceSample {
    Vec3 position;
    Real pressure;

    SurfaceSample() : position(), pressure(0) {}
    SurfaceSample(const Vec3& p, Real pressure_) : position(p), pressure(pressure_) {}
};

struct ForceCoefficients {
    Real drag;
    Real lift;
    Real moment;

    ForceCoefficients() : drag(0), lift(0), moment(0) {}
};

inline Real pressure_coefficient(Real pressure, Real pressure_infinity,
                                 Real density, Real speed) {
    const Real dynamic = Real(0.5) * density * speed * speed;
    if (!(dynamic > Real(0))) return Real(0);
    return (pressure - pressure_infinity) / dynamic;
}

// Integrate surface pressure over a closed 2D polyline.  The polyline should
// be counter-clockwise in the xy plane so (dy, -dx, 0) is its outward normal.
// The resulting force is that of the fluid on the body, F = -integral p n ds.
inline ForceCoefficients pressure_force_coefficients(
        const std::vector<SurfaceSample>& surface, Real density, Real speed,
        Real pressure_infinity, Real reference_length,
        const Vec3& flow_direction = Vec3(1, 0, 0),
        const Vec3& lift_direction = Vec3(0, 1, 0),
        const Vec3& moment_center = Vec3()) {
    ForceCoefficients result;
    if (surface.size() < 2) return result;
    const Real dynamic = Real(0.5) * density * speed * speed;
    if (!(dynamic > Real(0)) || !(reference_length > Real(0))) return result;

    Vec3 force;
    Real moment_z = Real(0);
    for (Size i = 0; i < surface.size(); ++i) {
        const SurfaceSample& a = surface[i];
        const SurfaceSample& b = surface[(i + 1) % surface.size()];
        const Vec3 edge = b.position - a.position;
        const Vec3 outward(edge.y, -edge.x, 0);
        const Real pressure = Real(0.5) * (a.pressure + b.pressure);
        const Vec3 segment_force = outward * (-pressure);
        force += segment_force;
        const Vec3 arm = (a.position + b.position) * Real(0.5) - moment_center;
        moment_z += cross(arm, segment_force).z;
    }
    result.drag = dot(force, flow_direction) / (dynamic * reference_length);
    result.lift = dot(force, lift_direction) / (dynamic * reference_length);
    result.moment = moment_z /
                    (dynamic * reference_length * reference_length);
    return result;
}

} // namespace validation
} // namespace sph
