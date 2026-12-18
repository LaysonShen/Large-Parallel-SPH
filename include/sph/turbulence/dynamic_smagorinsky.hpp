#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace turbulence {

// Dynamic Smagorinsky coefficient from the Germano identity.  The caller
// supplies the resolved Leonard stress L_ij and the resolved/test-filtered
// velocity gradients; the returned value is C_s^2.
struct DynamicSmagorinskyModel {
    Real filter_width;
    Real minimum;
    Real maximum;

    SPH_HD DynamicSmagorinskyModel()
        : filter_width(Real(1)), minimum(Real(0)), maximum(Real(0.2)) {}

    SPH_HD Real coefficient(const Real L[3][3],
                            const Real gradient[3][3],
                            const Real filtered_gradient[3][3]) const {
        Real strain[3][3];
        Real filtered_strain[3][3];
        Real strain2 = Real(0);
        Real filtered_strain2 = Real(0);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                strain[i][j] =
                    Real(0.5) * (gradient[i][j] + gradient[j][i]);
                filtered_strain[i][j] =
                    Real(0.5) * (filtered_gradient[i][j] +
                                 filtered_gradient[j][i]);
                strain2 += strain[i][j] * strain[i][j];
                filtered_strain2 +=
                    filtered_strain[i][j] * filtered_strain[i][j];
            }
        }
        const Real magnitude = SPH_SQRT(Real(2) * strain2);
        const Real filtered_magnitude = SPH_SQRT(Real(2) * filtered_strain2);
        const Real delta2 = filter_width * filter_width;

        Real numerator = Real(0);
        Real denominator = Real(0);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const Real mij =
                    Real(2) * delta2 *
                    (magnitude * strain[i][j] -
                     Real(4) * filtered_magnitude * filtered_strain[i][j]);
                numerator += L[i][j] * mij;
                denominator += mij * mij;
            }
        }
        if (denominator <= Real(1e-30)) return Real(0);
        Real result = numerator / denominator;
        if (result < minimum) result = minimum;
        if (result > maximum) result = maximum;
        return result;
    }

    SPH_HD Real turbulent_viscosity(const Real gradient[3][3],
                                    Real coefficient_value) const {
        Real strain2 = Real(0);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const Real sij =
                    Real(0.5) * (gradient[i][j] + gradient[j][i]);
                strain2 += sij * sij;
            }
        }
        return coefficient_value * filter_width * filter_width *
               SPH_SQRT(Real(2) * strain2);
    }
};

} // namespace turbulence
} // namespace sph
