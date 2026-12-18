#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace math {

struct Weno5Smoothness {
    Real beta0;
    Real beta1;
    Real beta2;
};

// Jiang-Shu smoothness indicators for the three WENO5 substencils.
SPH_HD inline Weno5Smoothness weno5_smoothness(const Real v[5]) {
    Weno5Smoothness result;
    result.beta0 =
        Real(13.0 / 12.0) * (v[0] - Real(2) * v[1] + v[2]) *
            (v[0] - Real(2) * v[1] + v[2]) +
        Real(0.25) * (v[0] - Real(4) * v[1] + Real(3) * v[2]) *
            (v[0] - Real(4) * v[1] + Real(3) * v[2]);
    result.beta1 =
        Real(13.0 / 12.0) * (v[1] - Real(2) * v[2] + v[3]) *
            (v[1] - Real(2) * v[2] + v[3]) +
        Real(0.25) * (v[1] - v[3]) * (v[1] - v[3]);
    result.beta2 =
        Real(13.0 / 12.0) * (v[2] - Real(2) * v[3] + v[4]) *
            (v[2] - Real(2) * v[3] + v[4]) +
        Real(0.25) * (Real(3) * v[2] - Real(4) * v[3] + v[4]) *
            (Real(3) * v[2] - Real(4) * v[3] + v[4]);
    return result;
}

SPH_HD inline Real weno5_reconstruct(const Real v[5], Real w0, Real w1,
                                    Real w2) {
    return w0 * (Real(1.0 / 3.0) * v[0] - Real(7.0 / 6.0) * v[1] +
                 Real(11.0 / 6.0) * v[2]) +
           w1 * (-Real(1.0 / 6.0) * v[1] + Real(5.0 / 6.0) * v[2] +
                 Real(1.0 / 3.0) * v[3]) +
           w2 * (Real(1.0 / 3.0) * v[2] + Real(5.0 / 6.0) * v[3] -
                 Real(1.0 / 6.0) * v[4]);
}

// Fifth-order WENO-JS reconstruction at the right interface of the central
// cell.  v[0..4] are cell averages from left to right; the returned value is
// the left-side state at the interface between v[2] and v[3].
SPH_HD inline Real weno5_left(const Real v[5], Real epsilon = Real(1e-6)) {
    const Weno5Smoothness smoothness = weno5_smoothness(v);
    const Real d0 = Real(0.1);
    const Real d1 = Real(0.6);
    const Real d2 = Real(0.3);
    const Real a0 =
        d0 / ((epsilon + smoothness.beta0) * (epsilon + smoothness.beta0));
    const Real a1 =
        d1 / ((epsilon + smoothness.beta1) * (epsilon + smoothness.beta1));
    const Real a2 =
        d2 / ((epsilon + smoothness.beta2) * (epsilon + smoothness.beta2));
    const Real inv = Real(1) / (a0 + a1 + a2);
    return weno5_reconstruct(v, a0 * inv, a1 * inv, a2 * inv);
}

// WENO-Z uses a global smoothness indicator to reduce dissipation near
// smooth extrema while retaining the WENO-JS stencil selection at shocks.
SPH_HD inline Real weno5_z_left(const Real v[5], Real epsilon = Real(1e-6)) {
    const Weno5Smoothness smoothness = weno5_smoothness(v);
    const Real difference = smoothness.beta0 - smoothness.beta2;
    const Real tau = difference < Real(0) ? -difference : difference;
    const Real d0 = Real(0.1);
    const Real d1 = Real(0.6);
    const Real d2 = Real(0.3);
    const Real a0 = d0 * (Real(1) + tau / (epsilon + smoothness.beta0));
    const Real a1 = d1 * (Real(1) + tau / (epsilon + smoothness.beta1));
    const Real a2 = d2 * (Real(1) + tau / (epsilon + smoothness.beta2));
    const Real inv = Real(1) / (a0 + a1 + a2);
    return weno5_reconstruct(v, a0 * inv, a1 * inv, a2 * inv);
}

// Right-biased WENO5 reconstruction at the left interface of v[2].
// v[0..4] are cell averages from left to right; the returned value is the
// right-side state at the interface between v[1] and v[2].
SPH_HD inline Real weno5_right(const Real v[5], Real epsilon = Real(1e-6)) {
    const Real reversed[5] = {v[4], v[3], v[2], v[1], v[0]};
    return weno5_left(reversed, epsilon);
}

SPH_HD inline Real weno5_z_right(const Real v[5], Real epsilon = Real(1e-6)) {
    const Real reversed[5] = {v[4], v[3], v[2], v[1], v[0]};
    return weno5_z_left(reversed, epsilon);
}

} // namespace math
} // namespace sph
