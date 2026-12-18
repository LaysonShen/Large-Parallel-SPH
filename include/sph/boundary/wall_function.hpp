#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace boundary {

// Standard equilibrium wall function with a viscous sublayer and a
// logarithmic overlap layer.
struct WallFunction {
    Real kappa;
    Real intercept;
    Real y_plus_laminar;

    SPH_HD WallFunction()
        : kappa(Real(0.41)), intercept(Real(5.2)),
          y_plus_laminar(Real(11.6)) {}

    SPH_HD Real friction_velocity(Real wall_shear, Real density) const {
        if (wall_shear <= Real(0) || density <= Real(0)) return Real(0);
        return SPH_SQRT(wall_shear / density);
    }

    SPH_HD Real y_plus(Real distance, Real u_tau, Real nu) const {
        if (distance <= Real(0) || u_tau <= Real(0) || nu <= Real(0)) {
            return Real(0);
        }
        return distance * u_tau / nu;
    }

    SPH_HD Real velocity(Real distance, Real u_tau, Real nu) const {
        const Real yp = y_plus(distance, u_tau, nu);
        if (yp <= Real(0)) return Real(0);
        if (yp < y_plus_laminar) return u_tau * yp;
        return u_tau * (SPH_LOG(yp) / kappa + intercept);
    }

    SPH_HD Real eddy_viscosity(Real distance, Real u_tau, Real nu) const {
        const Real yp = y_plus(distance, u_tau, nu);
        if (yp <= y_plus_laminar) return Real(0);
        return kappa * u_tau * distance;
    }
};

} // namespace boundary
} // namespace sph
