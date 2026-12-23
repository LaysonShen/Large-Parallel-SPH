#pragma once

#include "sph/core/domain.hpp"
#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace boundary {

enum class BoundaryKind {
    Wall,
    SlipWall,
    NoSlipWall,
    Inlet,
    Outlet,
    FarField,
    Open
};

struct FaceBoundary {
    BoundaryKind kind;
    Vec3 velocity;
    Real restitution;

    FaceBoundary()
        : kind(BoundaryKind::Wall), velocity(), restitution(Real(0.3)) {}

    FaceBoundary(BoundaryKind kind_, const Vec3& velocity_,
                 Real restitution_ = Real(0.3))
        : kind(kind_), velocity(velocity_), restitution(restitution_) {}

    static FaceBoundary wall(Real restitution = Real(0.3)) {
        return FaceBoundary(BoundaryKind::Wall, Vec3(), restitution);
    }

    static FaceBoundary slip_wall() {
        return FaceBoundary(BoundaryKind::SlipWall, Vec3());
    }

    static FaceBoundary no_slip_wall(const Vec3& wall_velocity = Vec3()) {
        return FaceBoundary(BoundaryKind::NoSlipWall, wall_velocity);
    }

    static FaceBoundary inlet(const Vec3& velocity) {
        return FaceBoundary(BoundaryKind::Inlet, velocity);
    }

    static FaceBoundary outlet(const Vec3& velocity = Vec3()) {
        return FaceBoundary(BoundaryKind::Outlet, velocity);
    }

    static FaceBoundary far_field(const Vec3& velocity) {
        return FaceBoundary(BoundaryKind::FarField, velocity);
    }

    static FaceBoundary open() {
        return FaceBoundary(BoundaryKind::Open, Vec3());
    }
};

struct BoundaryConditions {
    FaceBoundary x_min;
    FaceBoundary x_max;
    FaceBoundary y_min;
    FaceBoundary y_max;
    FaceBoundary z_min;
    FaceBoundary z_max;

    BoundaryConditions()
        : x_min(FaceBoundary::wall()),
          x_max(FaceBoundary::wall()),
          y_min(FaceBoundary::wall()),
          y_max(FaceBoundary::wall()),
          z_min(FaceBoundary::wall()),
          z_max(FaceBoundary::wall()) {}

    static BoundaryConditions reflecting_box(const Domain& domain,
                                             Real restitution = Real(0.3)) {
        BoundaryConditions result;
        result.x_min = FaceBoundary::wall(restitution);
        result.x_max = FaceBoundary::wall(restitution);
        result.y_min = FaceBoundary::wall(restitution);
        result.y_max = FaceBoundary::wall(restitution);
        result.z_min = FaceBoundary::wall(restitution);
        result.z_max = FaceBoundary::wall(restitution);
        (void)domain;
        return result;
    }

    FaceBoundary& face(int axis, bool upper) {
        if (axis == 0) return upper ? x_max : x_min;
        if (axis == 1) return upper ? y_max : y_min;
        return upper ? z_max : z_min;
    }

    const FaceBoundary& face(int axis, bool upper) const {
        if (axis == 0) return upper ? x_max : x_min;
        if (axis == 1) return upper ? y_max : y_min;
        return upper ? z_max : z_min;
    }
};

// Clamp one coordinate to a domain face and apply that face's velocity rule.
// outward_sign is -1 for the lower face and +1 for the upper face.
SPH_HD inline void apply_face_boundary(Real& coordinate, Vec3& velocity,
                                      int axis, Real bound,
                                      Real outward_sign,
                                      const FaceBoundary& face) {
    const bool outside = outward_sign < Real(0)
                             ? coordinate < bound
                             : coordinate > bound;
    if (!outside) return;
    coordinate = bound;

    Real& normal = axis == 0 ? velocity.x : (axis == 1 ? velocity.y : velocity.z);
    switch (face.kind) {
    case BoundaryKind::Wall:
        if (normal * outward_sign > Real(0)) {
            normal = -face.restitution * normal;
        }
        break;
    case BoundaryKind::SlipWall:
        if (normal * outward_sign > Real(0)) normal = -normal;
        break;
    case BoundaryKind::NoSlipWall:
        velocity = face.velocity;
        break;
    case BoundaryKind::Inlet:
        velocity = face.velocity;
        break;
    case BoundaryKind::Outlet:
        // Zero-gradient outlet: keep the outgoing velocity and only clamp the
        // position for now.
        break;
    case BoundaryKind::FarField:
        // Inflow is prescribed; outflow keeps its zero-gradient state.
        if (normal * outward_sign < Real(0)) velocity = face.velocity;
        break;
    case BoundaryKind::Open:
        if (normal * outward_sign > Real(0)) normal = Real(0);
        break;
    }
}

} // namespace boundary
} // namespace sph
