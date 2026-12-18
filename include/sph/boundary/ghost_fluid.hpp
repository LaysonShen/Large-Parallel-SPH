#pragma once

#include "sph/core/domain.hpp"
#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace boundary {

enum class GhostVelocityModel { FreeSlip, NoSlip };

// State of the mirror particle used by a ghost-fluid wall treatment.
struct GhostState {
    Vec3 position;
    Vec3 velocity;
    Real density;
    Real pressure;
    Real mass;
};

SPH_HD inline Real component(const Vec3& value, int axis) {
    return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

SPH_HD inline void set_component(Vec3& value, int axis, Real x) {
    if (axis == 0) {
        value.x = x;
    } else if (axis == 1) {
        value.y = x;
    } else {
        value.z = x;
    }
}

// Mirror a fluid state across one axis-aligned wall.  `upper` selects the
// maximum face; otherwise the minimum face is used.  The mirrored position is
// outside the domain, the normal velocity is reversed (or the whole velocity
// for no-slip), and density/pressure/mass are copied.
SPH_HD inline GhostState mirror_state(const Vec3& position,
                                     const Vec3& velocity,
                                     Real density, Real pressure,
                                     Real mass, const Domain& domain,
                                     int axis, bool upper,
                                     GhostVelocityModel model) {
    const Real wall = component(upper ? domain.upper : domain.lower, axis);
    const Real inward = upper ? Real(-1) : Real(1);
    const Real distance =
        (component(position, axis) - wall) * inward;

    GhostState ghost;
    ghost.position = position;
    set_component(ghost.position, axis, wall - inward * distance);

    Vec3 normal;
    set_component(normal, axis, inward);
    if (model == GhostVelocityModel::FreeSlip) {
        ghost.velocity = velocity - normal * (Real(2) * dot(velocity, normal));
    } else {
        ghost.velocity = -velocity;
    }
    ghost.density = density;
    ghost.pressure = pressure;
    ghost.mass = mass;
    return ghost;
}

} // namespace boundary
} // namespace sph
