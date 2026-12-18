#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace turbulence {

// Smagorinsky sub-particle-scale model.
//
// nu_t = (Cs * Delta)^2 * |S|,  |S| = sqrt(2 S_ab S_ab)
// S_ab = 0.5 (du_a/dx_b + du_b/dx_a)
struct SmagorinskyModel {
    Real coefficient;
    Real filter_width;

    SPH_HD SmagorinskyModel()
        : coefficient(Real(0.1)), filter_width(Real(1)) {}

    SPH_HD SmagorinskyModel(Real coefficient_, Real filter_width_)
        : coefficient(coefficient_), filter_width(filter_width_) {}

    SPH_HD Real strain_rate_magnitude(const Real gradient[3][3]) const {
        Real tensor_norm = Real(0);
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                const Real s = Real(0.5) * (gradient[a][b] + gradient[b][a]);
                tensor_norm += s * s;
            }
        }
        return SPH_SQRT(Real(2) * tensor_norm);
    }

    SPH_HD Real turbulent_viscosity(const Real gradient[3][3]) const {
        const Real length = coefficient * filter_width;
        return length * length * strain_rate_magnitude(gradient);
    }
};

} // namespace turbulence
} // namespace sph
