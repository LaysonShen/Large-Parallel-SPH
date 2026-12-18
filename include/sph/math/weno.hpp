#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace math {

// Fifth-order WENO reconstruction at the right interface of the central
// cell.  v[0..4] are cell averages from left to right; the returned value is
// the left-side state at the interface between v[2] and v[3].
SPH_HD inline Real weno5_left(const Real v[5], Real epsilon = Real(1e-6)) {
    const Real beta0 = Real(13.0 / 12.0) * (v[0] - Real(2) * v[1] + v[2]) *
                           (v[0] - Real(2) * v[1] + v[2]) +
                       Real(0.25) * (v[0] - Real(4) * v[1] + Real(3) * v[2]) *
                           (v[0] - Real(4) * v[1] + Real(3) * v[2]);
    const Real beta1 = Real(13.0 / 12.0) * (v[1] - Real(2) * v[2] + v[3]) *
                           (v[1] - Real(2) * v[2] + v[3]) +
                       Real(0.25) * (v[1] - v[3]) * (v[1] - v[3]);
    const Real beta2 = Real(13.0 / 12.0) * (v[2] - Real(2) * v[3] + v[4]) *
                           (v[2] - Real(2) * v[3] + v[4]) +
                       Real(0.25) * (Real(3) * v[2] - Real(4) * v[3] + v[4]) *
                           (Real(3) * v[2] - Real(4) * v[3] + v[4]);

    const Real d0 = Real(0.1);
    const Real d1 = Real(0.6);
    const Real d2 = Real(0.3);

    const Real a0 = d0 / ((epsilon + beta0) * (epsilon + beta0));
    const Real a1 = d1 / ((epsilon + beta1) * (epsilon + beta1));
    const Real a2 = d2 / ((epsilon + beta2) * (epsilon + beta2));
    const Real inv = Real(1) / (a0 + a1 + a2);
    const Real w0 = a0 * inv;
    const Real w1 = a1 * inv;
    const Real w2 = a2 * inv;

    return w0 * (Real(1.0 / 3.0) * v[0] - Real(7.0 / 6.0) * v[1] +
                 Real(11.0 / 6.0) * v[2]) +
           w1 * (-Real(1.0 / 6.0) * v[1] + Real(5.0 / 6.0) * v[2] +
                 Real(1.0 / 3.0) * v[3]) +
           w2 * (Real(1.0 / 3.0) * v[2] + Real(5.0 / 6.0) * v[3] -
                 Real(1.0 / 6.0) * v[4]);
}

// Right-biased WENO5 reconstruction at the left interface of v[2].
// v[0..4] are cell averages from left to right; the returned value is the
// right-side state at the interface between v[1] and v[2].
SPH_HD inline Real weno5_right(const Real v[5], Real epsilon = Real(1e-6)) {
    const Real reversed[5] = {v[4], v[3], v[2], v[1], v[0]};
    return weno5_left(reversed, epsilon);
}

} // namespace math
} // namespace sph
