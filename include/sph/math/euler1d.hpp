#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace math {

struct EulerState {
    Real density;
    Real momentum;
    Real energy;
};

struct PrimitiveState {
    Real density;
    Real velocity;
    Real pressure;
};

SPH_HD inline Real euler_sound_speed(const PrimitiveState& state, Real gamma) {
    const Real p = state.pressure > Real(0) ? state.pressure : Real(0);
    const Real rho = state.density > Real(1e-30) ? state.density : Real(1e-30);
    return SPH_SQRT(gamma * p / rho);
}

SPH_HD inline PrimitiveState euler_primitive(const EulerState& state,
                                            Real gamma) {
    PrimitiveState result;
    result.density = state.density > Real(1e-30) ? state.density : Real(1e-30);
    result.velocity = state.momentum / result.density;
    const Real kinetic = Real(0.5) * result.density *
                         result.velocity * result.velocity;
    result.pressure = (gamma - Real(1)) * (state.energy - kinetic);
    if (result.pressure < Real(0)) result.pressure = Real(0);
    return result;
}

SPH_HD inline EulerState euler_conserved(const PrimitiveState& state,
                                        Real gamma) {
    EulerState result;
    result.density = state.density;
    result.momentum = state.density * state.velocity;
    result.energy = state.pressure / (gamma - Real(1)) +
                    Real(0.5) * state.density * state.velocity * state.velocity;
    return result;
}

SPH_HD inline EulerState euler_physical_flux(const EulerState& state,
                                            Real gamma) {
    const PrimitiveState p = euler_primitive(state, gamma);
    EulerState flux;
    flux.density = state.momentum;
    flux.momentum = state.momentum * p.velocity + p.pressure;
    flux.energy = p.velocity * (state.energy + p.pressure);
    return flux;
}

struct EulerWaveSpeeds {
    Real left;
    Real right;
};

SPH_HD inline EulerWaveSpeeds euler_wave_speeds(const EulerState& left,
                                               const EulerState& right,
                                               Real gamma) {
    const PrimitiveState pl = euler_primitive(left, gamma);
    const PrimitiveState pr = euler_primitive(right, gamma);
    const Real al = euler_sound_speed(pl, gamma);
    const Real ar = euler_sound_speed(pr, gamma);
    const Real hl = (left.energy + pl.pressure) / pl.density;
    const Real hr = (right.energy + pr.pressure) / pr.density;
    const Real sqrt_l = SPH_SQRT(pl.density);
    const Real sqrt_r = SPH_SQRT(pr.density);
    const Real inv_sum = Real(1) / (sqrt_l + sqrt_r);
    const Real u_tilde = (sqrt_l * pl.velocity + sqrt_r * pr.velocity) * inv_sum;
    const Real h_tilde = (sqrt_l * hl + sqrt_r * hr) * inv_sum;
    Real a_tilde2 = (gamma - Real(1)) *
                    (h_tilde - Real(0.5) * u_tilde * u_tilde);
    if (a_tilde2 < Real(0)) a_tilde2 = Real(0);
    const Real a_tilde = SPH_SQRT(a_tilde2);

    EulerWaveSpeeds result;
    result.left = pl.velocity - al;
    const Real left_est = u_tilde - a_tilde;
    if (left_est < result.left) result.left = left_est;
    result.right = pr.velocity + ar;
    const Real right_est = u_tilde + a_tilde;
    if (right_est > result.right) result.right = right_est;
    return result;
}

SPH_HD inline EulerState rusanov_flux(const EulerState& left,
                                     const EulerState& right,
                                     Real gamma) {
    const PrimitiveState pl = euler_primitive(left, gamma);
    const PrimitiveState pr = euler_primitive(right, gamma);
    const Real al = euler_sound_speed(pl, gamma);
    const Real ar = euler_sound_speed(pr, gamma);
    Real speed = (pl.velocity < Real(0) ? -pl.velocity : pl.velocity) + al;
    const Real right_speed =
        (pr.velocity < Real(0) ? -pr.velocity : pr.velocity) + ar;
    if (right_speed > speed) speed = right_speed;

    const EulerState fl = euler_physical_flux(left, gamma);
    const EulerState fr = euler_physical_flux(right, gamma);
    EulerState result;
    result.density = Real(0.5) * (fl.density + fr.density) -
                     Real(0.5) * speed * (right.density - left.density);
    result.momentum = Real(0.5) * (fl.momentum + fr.momentum) -
                      Real(0.5) * speed * (right.momentum - left.momentum);
    result.energy = Real(0.5) * (fl.energy + fr.energy) -
                    Real(0.5) * speed * (right.energy - left.energy);
    return result;
}

SPH_HD inline EulerState hll_flux(const EulerState& left,
                                 const EulerState& right,
                                 Real gamma) {
    const EulerWaveSpeeds speeds = euler_wave_speeds(left, right, gamma);
    const EulerState fl = euler_physical_flux(left, gamma);
    const EulerState fr = euler_physical_flux(right, gamma);
    if (speeds.left >= Real(0)) return fl;
    if (speeds.right <= Real(0)) return fr;

    const Real denominator = speeds.right - speeds.left;
    const Real factor = speeds.left * speeds.right;
    EulerState result;
    result.density =
        (speeds.right * fl.density - speeds.left * fr.density +
         factor * (right.density - left.density)) / denominator;
    result.momentum =
        (speeds.right * fl.momentum - speeds.left * fr.momentum +
         factor * (right.momentum - left.momentum)) / denominator;
    result.energy =
        (speeds.right * fl.energy - speeds.left * fr.energy +
         factor * (right.energy - left.energy)) / denominator;
    return result;
}

// Harten-Hyman entropy fix: smooth |lambda| when an acoustic wave spans
// zero between the left and right states, avoiding a nonphysical expansion
// shock at a sonic point.
SPH_HD inline Real entropy_fixed_abs(Real lambda, Real lambda_left,
                                   Real lambda_right) {
    Real delta = lambda - lambda_left;
    const Real right_gap = lambda_right - lambda;
    if (right_gap > delta) delta = right_gap;
    if (delta < Real(0)) delta = Real(0);
    const Real absolute = lambda < Real(0) ? -lambda : lambda;
    if (absolute >= delta) return absolute;
    return Real(0.5) *
           (lambda * lambda / (delta + Real(1e-30)) + delta);
}
SPH_HD inline EulerState roe_flux(const EulerState& left,
                                 const EulerState& right,
                                 Real gamma) {
    const PrimitiveState pl = euler_primitive(left, gamma);
    const PrimitiveState pr = euler_primitive(right, gamma);
    const Real hl = (left.energy + pl.pressure) / pl.density;
    const Real hr = (right.energy + pr.pressure) / pr.density;
    const Real sqrt_l = SPH_SQRT(pl.density);
    const Real sqrt_r = SPH_SQRT(pr.density);
    const Real inv_sum = Real(1) / (sqrt_l + sqrt_r);
    const Real u_tilde = (sqrt_l * pl.velocity + sqrt_r * pr.velocity) * inv_sum;
    const Real h_tilde = (sqrt_l * hl + sqrt_r * hr) * inv_sum;
    const Real rho_tilde = sqrt_l * sqrt_r;
    Real a_tilde2 = (gamma - Real(1)) *
                    (h_tilde - Real(0.5) * u_tilde * u_tilde);
    if (a_tilde2 < Real(1e-24)) a_tilde2 = Real(1e-24);
    const Real a_tilde = SPH_SQRT(a_tilde2);

    const Real drho = right.density - left.density;
    const Real du = pr.velocity - pl.velocity;
    const Real dp = pr.pressure - pl.pressure;
    const Real alpha1 = (dp - rho_tilde * a_tilde * du) /
                        (Real(2) * a_tilde2);
    const Real alpha2 = drho - dp / a_tilde2;
    const Real alpha3 = (dp + rho_tilde * a_tilde * du) /
                        (Real(2) * a_tilde2);

    const Real lambda1 = u_tilde - a_tilde;
    const Real lambda2 = u_tilde;
    const Real lambda3 = u_tilde + a_tilde;
    const Real sound_left = euler_sound_speed(pl, gamma);
    const Real sound_right = euler_sound_speed(pr, gamma);
    const Real abs1 = entropy_fixed_abs(
        lambda1, pl.velocity - sound_left, pr.velocity - sound_right);
    const Real abs2 = lambda2 < Real(0) ? -lambda2 : lambda2;
    const Real abs3 = entropy_fixed_abs(
        lambda3, pl.velocity + sound_left, pr.velocity + sound_right);
    const Real d1 = abs1 * alpha1;
    const Real d2 = abs2 * alpha2;
    const Real d3 = abs3 * alpha3;

    const EulerState fl = euler_physical_flux(left, gamma);
    const EulerState fr = euler_physical_flux(right, gamma);
    EulerState result;
    result.density = Real(0.5) * (fl.density + fr.density) -
                     Real(0.5) * (d1 + d2 + d3);
    result.momentum =
        Real(0.5) * (fl.momentum + fr.momentum) -
        Real(0.5) * (d1 * (u_tilde - a_tilde) + d2 * u_tilde +
                     d3 * (u_tilde + a_tilde));
    result.energy =
        Real(0.5) * (fl.energy + fr.energy) -
        Real(0.5) * (d1 * (h_tilde - u_tilde * a_tilde) +
                     d2 * Real(0.5) * u_tilde * u_tilde +
                     d3 * (h_tilde + u_tilde * a_tilde));
    return result;
}

// Pressure-based (PVRS) wave-speed estimates for HLLC.  The Einfeldt
// min/max bounds used by the HLL flux are too diffusive for the contact
// wave, so HLLC uses the standard pressure estimate instead.
SPH_HD inline EulerWaveSpeeds hllc_wave_speeds(const EulerState& left,
                                              const EulerState& right,
                                              Real gamma) {
    const PrimitiveState pl = euler_primitive(left, gamma);
    const PrimitiveState pr = euler_primitive(right, gamma);
    const Real al = euler_sound_speed(pl, gamma);
    const Real ar = euler_sound_speed(pr, gamma);
    const Real rho_bar = Real(0.5) * (pl.density + pr.density);
    const Real a_bar = Real(0.5) * (al + ar);
    Real p_star = Real(0.5) * (pl.pressure + pr.pressure) -
                  Real(0.5) * (pr.velocity - pl.velocity) * rho_bar * a_bar;
    if (p_star < Real(0)) p_star = Real(0);

    const Real factor = (gamma + Real(1)) / (Real(2) * gamma);
    Real ql = Real(1) + factor * (p_star / (pl.pressure + Real(1e-30)) - Real(1));
    Real qr = Real(1) + factor * (p_star / (pr.pressure + Real(1e-30)) - Real(1));
    ql = ql > Real(0) ? SPH_SQRT(ql) : Real(0);
    qr = qr > Real(0) ? SPH_SQRT(qr) : Real(0);

    EulerWaveSpeeds result;
    result.left = pl.velocity - al * ql;
    result.right = pr.velocity + ar * qr;
    return result;
}
// HLLC approximate Riemann solver for the 1D Euler equations.
SPH_HD inline EulerState hllc_flux(const EulerState& left,
                                  const EulerState& right,
                                  Real gamma) {
    const PrimitiveState pl = euler_primitive(left, gamma);
    const PrimitiveState pr = euler_primitive(right, gamma);
    const EulerWaveSpeeds speeds = hllc_wave_speeds(left, right, gamma);
    const Real s_left = speeds.left;
    const Real s_right = speeds.right;

    const Real denominator =
        pl.density * (s_left - pl.velocity) -
        pr.density * (s_right - pr.velocity);
    const Real contact =
        (pr.pressure - pl.pressure +
         pl.density * pl.velocity * (s_left - pl.velocity) -
         pr.density * pr.velocity * (s_right - pr.velocity)) /
        (denominator + Real(1e-30));

    const EulerState flux_left = euler_physical_flux(left, gamma);
    const EulerState flux_right = euler_physical_flux(right, gamma);

    Real scale = s_left < Real(0) ? -s_left : s_left;
    const Real right_scale = s_right < Real(0) ? -s_right : s_right;
    if (right_scale > scale) scale = right_scale;
    if (scale < Real(1)) scale = Real(1);
    const Real gap_left = s_left - contact;
    const Real gap_right = s_right - contact;
    if (!(s_left < contact) || !(contact < s_right) ||
        !(gap_left > Real(1e-12) * scale) ||
        !(gap_right > Real(1e-12) * scale)) {
        const Real left_speed =
            (pl.velocity < Real(0) ? -pl.velocity : pl.velocity) +
            euler_sound_speed(pl, gamma);
        const Real right_speed =
            (pr.velocity < Real(0) ? -pr.velocity : pr.velocity) +
            euler_sound_speed(pr, gamma);
        const Real alpha = left_speed > right_speed ? left_speed : right_speed;
        EulerState result;
        result.density = Real(0.5) * (flux_left.density + flux_right.density) -
                         Real(0.5) * alpha * (right.density - left.density);
        result.momentum = Real(0.5) * (flux_left.momentum + flux_right.momentum) -
                          Real(0.5) * alpha * (right.momentum - left.momentum);
        result.energy = Real(0.5) * (flux_left.energy + flux_right.energy) -
                        Real(0.5) * alpha * (right.energy - left.energy);
        return result;
    }
    if (s_left >= Real(0)) return flux_left;
    if (contact >= Real(0)) {
        const Real factor =
            pl.density * (s_left - pl.velocity) / (s_left - contact);
        EulerState star_left;
        star_left.density = factor;
        star_left.momentum = factor * contact;
        star_left.energy =
            factor * (left.energy / pl.density +
                      (contact - pl.velocity) *
                          (contact + pl.pressure /
                               (pl.density * (s_left - pl.velocity))));
        EulerState result;
        result.density = flux_left.density +
                         s_left * (star_left.density - left.density);
        result.momentum = flux_left.momentum +
                          s_left * (star_left.momentum - left.momentum);
        result.energy = flux_left.energy +
                        s_left * (star_left.energy - left.energy);
        return result;
    }
    if (s_right >= Real(0)) {
        const Real factor =
            pr.density * (s_right - pr.velocity) / (s_right - contact);
        EulerState star_right;
        star_right.density = factor;
        star_right.momentum = factor * contact;
        star_right.energy =
            factor * (right.energy / pr.density +
                      (contact - pr.velocity) *
                          (contact + pr.pressure /
                               (pr.density * (s_right - pr.velocity))));
        EulerState result;
        result.density = flux_right.density +
                         s_right * (star_right.density - right.density);
        result.momentum = flux_right.momentum +
                          s_right * (star_right.momentum - right.momentum);
        result.energy = flux_right.energy +
                        s_right * (star_right.energy - right.energy);
        return result;
    }
    return flux_right;
}

} // namespace math
} // namespace sph
