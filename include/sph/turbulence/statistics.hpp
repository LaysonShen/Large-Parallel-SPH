#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace turbulence {

SPH_HD inline Vec3 vorticity(const Real gradient[3][3]) {
    return Vec3(gradient[2][1] - gradient[1][2],
                gradient[0][2] - gradient[2][0],
                gradient[1][0] - gradient[0][1]);
}

SPH_HD inline Real q_criterion(const Real gradient[3][3]) {
    Real strain2 = Real(0);
    Real rotation2 = Real(0);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const Real s = Real(0.5) * (gradient[i][j] + gradient[j][i]);
            const Real o = Real(0.5) * (gradient[i][j] - gradient[j][i]);
            strain2 += s * s;
            rotation2 += o * o;
        }
    }
    return Real(0.5) * (rotation2 - strain2);
}

SPH_HD inline void symmetric_eigenvalues(Real a[3][3], Real values[3]) {
    for (int sweep = 0; sweep < 24; ++sweep) {
        int p = 0;
        int q = 1;
        Real largest = a[0][1] < 0 ? -a[0][1] : a[0][1];
        const Real a02 = a[0][2] < 0 ? -a[0][2] : a[0][2];
        const Real a12 = a[1][2] < 0 ? -a[1][2] : a[1][2];
        if (a02 > largest) { largest = a02; p = 0; q = 2; }
        if (a12 > largest) { largest = a12; p = 1; q = 2; }
        if (largest < Real(1e-14)) break;

        const Real tau = (a[q][q] - a[p][p]) / (Real(2) * a[p][q]);
        const Real abs_tau = tau < 0 ? -tau : tau;
        const Real t = tau >= Real(0)
                           ? Real(1) / (tau + SPH_SQRT(Real(1) + tau * tau))
                           : -Real(1) / (abs_tau + SPH_SQRT(Real(1) + tau * tau));
        const Real c = Real(1) / SPH_SQRT(Real(1) + t * t);
        const Real s = t * c;
        const Real app = a[p][p];
        const Real aqq = a[q][q];
        const Real apq = a[p][q];
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const Real akp = a[k][p];
            const Real akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[p][k] = a[k][p];
            a[k][q] = s * akp + c * akq;
            a[q][k] = a[k][q];
        }
        a[p][p] = c * c * app - Real(2) * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + Real(2) * s * c * apq + c * c * aqq;
        a[p][q] = Real(0);
        a[q][p] = Real(0);
    }
    values[0] = a[0][0];
    values[1] = a[1][1];
    values[2] = a[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2 - i; ++j) {
            if (values[j] > values[j + 1]) {
                const Real tmp = values[j];
                values[j] = values[j + 1];
                values[j + 1] = tmp;
            }
        }
    }
}

SPH_HD inline Real lambda2(const Real gradient[3][3]) {
    Real strain[3][3];
    Real rotation[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            strain[i][j] = Real(0.5) * (gradient[i][j] + gradient[j][i]);
            rotation[i][j] = Real(0.5) * (gradient[i][j] - gradient[j][i]);
        }
    }
    Real tensor[3][3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                tensor[i][j] += strain[i][k] * strain[k][j] +
                                rotation[i][k] * rotation[k][j];
            }
        }
    }
    Real values[3];
    symmetric_eigenvalues(tensor, values);
    return values[1];
}

} // namespace turbulence
} // namespace sph
