#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace physics {

// Tait equation of state for the fluid:
//   p = B ((rho/rho0)^gamma - 1),  B = rho0 c0^2 / gamma,  p >= 0
SPH_HD inline Real tait_pressure(Real rho, Real rho0, Real c0, Real gamma) {
    const Real ratio = rho / rho0;
    const Real B = rho0 * c0 * c0 / gamma;
    const Real p = B * (SPH_POW(ratio, gamma) - Real(1));
    return p > Real(0) ? p : Real(0);
}

// Stiffer, linear pressure used by dynamic boundary particles.  It only
// pushes (never pulls), so walls repel fluid that overlaps them.
SPH_HD inline Real boundary_pressure(Real rho, Real rho0, Real c0) {
    const Real ratio = rho / rho0;
    const Real p = rho0 * c0 * c0 * (ratio - Real(1));
    return p > Real(0) ? p : Real(0);
}

} // namespace physics
} // namespace sph

