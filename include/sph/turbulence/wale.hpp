#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace turbulence {

// WALE (Wall-Adapting Local Eddy-viscosity) LES model.
struct WaleModel {
    Real coefficient;
    Real filter_width;

    SPH_HD WaleModel()
        : coefficient(Real(0.325)), filter_width(Real(1)) {}

    SPH_HD Real turbulent_viscosity(const Real gradient[3][3]) const {
        Real strain2 = Real(0);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const Real sij = Real(0.5) * (gradient[i][j] + gradient[j][i]);
                strain2 += sij * sij;
            }
        }

        Real g2[3][3] = {};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    g2[i][j] += gradient[i][k] * gradient[k][j];
                }
            }
        }
        const Real trace = g2[0][0] + g2[1][1] + g2[2][2];
        Real sd2 = Real(0);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                Real sd = Real(0.5) * (g2[i][j] + g2[j][i]);
                if (i == j) sd -= trace / Real(3);
                sd2 += sd * sd;
            }
        }
        if (sd2 <= Real(0)) return Real(0);

        const Real numerator = SPH_POW(sd2, Real(1.5));
        const Real denominator = SPH_POW(strain2, Real(2.5)) +
                                 SPH_POW(sd2, Real(1.25)) + Real(1e-30);
        const Real scale = coefficient * filter_width;
        return scale * scale * numerator / denominator;
    }
};

} // namespace turbulence
} // namespace sph
