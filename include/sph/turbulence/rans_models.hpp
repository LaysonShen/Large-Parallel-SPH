#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace turbulence {

// k-epsilon eddy-viscosity and source-term slice.
struct KepsilonModel {
    Real c_mu;
    Real c1;
    Real c2;
    Real sigma_k;
    Real sigma_epsilon;

    SPH_HD KepsilonModel()
        : c_mu(Real(0.09)), c1(Real(1.44)), c2(Real(1.92)),
          sigma_k(Real(1.0)), sigma_epsilon(Real(1.3)) {}

    SPH_HD Real eddy_viscosity(Real k, Real epsilon) const {
        if (k <= Real(0) || epsilon <= Real(0)) return Real(0);
        return c_mu * k * k / epsilon;
    }

    SPH_HD Real production(Real k, Real epsilon, Real strain2) const {
        return eddy_viscosity(k, epsilon) * Real(2) * strain2;
    }

    SPH_HD Real epsilon_source(Real k, Real epsilon, Real production) const {
        if (k <= Real(0) || epsilon <= Real(0)) return Real(0);
        return c1 * production * epsilon / k -
               c2 * epsilon * epsilon / k;
    }

    SPH_HD Real diffusion_k(Real k, Real epsilon) const {
        return eddy_viscosity(k, epsilon) / sigma_k;
    }

    SPH_HD Real diffusion_epsilon(Real k, Real epsilon) const {
        return eddy_viscosity(k, epsilon) / sigma_epsilon;
    }
};

// k-omega SST eddy-viscosity and blended source-term slice.
struct KomegaSstModel {
    Real beta_star;
    Real a1;
    Real kappa;
    Real beta1;
    Real beta2;
    Real sigma_k1;
    Real sigma_k2;
    Real sigma_w1;
    Real sigma_w2;
    Real alpha1;
    Real alpha2;

    SPH_HD KomegaSstModel()
        : beta_star(Real(0.09)), a1(Real(0.31)), kappa(Real(0.41)),
          beta1(Real(0.075)), beta2(Real(0.0828)),
          sigma_k1(Real(0.85)), sigma_k2(Real(1.0)),
          sigma_w1(Real(0.5)), sigma_w2(Real(0.856)),
          alpha1(Real(5.0 / 9.0)), alpha2(Real(0.44)) {}

    SPH_HD Real f1(Real k, Real omega, Real wall_distance,
                   Real cross_diffusion, Real molecular_viscosity) const {
        if (wall_distance <= Real(0) || k <= Real(0) || omega <= Real(0)) {
            return Real(0);
        }
        const Real sqrt_k = SPH_SQRT(k);
        Real arg1 = sqrt_k / (beta_star * omega * wall_distance);
        const Real arg1_viscous =
            Real(500) * molecular_viscosity /
            (wall_distance * wall_distance * omega);
        if (arg1_viscous > arg1) arg1 = arg1_viscous;
        const Real arg1_diffusion =
            Real(4) * k /
            (sigma_w2 * wall_distance * wall_distance *
             (cross_diffusion > Real(1e-10) ? cross_diffusion : Real(1e-10)));
        if (arg1_diffusion > arg1) arg1 = arg1_diffusion;
        const Real arg1_4 = arg1 * arg1 * arg1 * arg1;
        return SPH_TANH(arg1_4);
    }

    SPH_HD Real f2(Real k, Real omega, Real wall_distance,
                   Real molecular_viscosity) const {
        if (wall_distance <= Real(0) || k <= Real(0) || omega <= Real(0)) {
            return Real(1);
        }
        Real arg2 = Real(2) * SPH_SQRT(k) /
                    (beta_star * omega * wall_distance);
        const Real viscous =
            Real(500) * molecular_viscosity /
            (wall_distance * wall_distance * omega);
        if (viscous > arg2) arg2 = viscous;
        return SPH_TANH(arg2 * arg2);
    }

    SPH_HD Real eddy_viscosity(Real k, Real omega, Real strain,
                               Real f2_value) const {
        if (k <= Real(0) || omega <= Real(0)) return Real(0);
        const Real denominator = a1 * omega > f2_value * strain
                                     ? a1 * omega
                                     : f2_value * strain;
        return a1 * k / (denominator + Real(1e-30));
    }

    SPH_HD Real production(Real k, Real omega, Real strain2,
                           Real f2_value) const {
        const Real nut = eddy_viscosity(k, omega, SPH_SQRT(strain2),
                                       f2_value);
        Real production = nut * Real(2) * strain2;
        const Real cap = Real(10) * beta_star * k * omega;
        if (production > cap) production = cap;
        return production;
    }

    SPH_HD Real k_destruction(Real k, Real omega) const {
        return beta_star * k * omega;
    }

    SPH_HD Real omega_source(Real k, Real omega, Real production,
                             Real f1_value) const {
        if (k <= Real(0) || omega <= Real(0)) return Real(0);
        const Real alpha = f1_value * alpha1 + (Real(1) - f1_value) * alpha2;
        const Real beta = f1_value * beta1 + (Real(1) - f1_value) * beta2;
        return alpha * production / k -
               beta * omega * omega;
    }
};

} // namespace turbulence
} // namespace sph
