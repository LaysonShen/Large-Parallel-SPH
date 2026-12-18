#pragma once

#include <stdexcept>
#include <string>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace math {

enum class DensityScheme {
    Summation,
    Continuity,
    Mixed
};

enum class PressureGradientScheme {
    Symmetric,
    Monaghan,
    Riemann
};

inline const char* density_scheme_name(DensityScheme scheme) {
    switch (scheme) {
    case DensityScheme::Summation: return "summation";
    case DensityScheme::Continuity: return "continuity";
    case DensityScheme::Mixed: return "mixed";
    }
    return "summation";
}

inline DensityScheme parse_density_scheme(const std::string& value) {
    if (value == "summation") return DensityScheme::Summation;
    if (value == "continuity") return DensityScheme::Continuity;
    if (value == "mixed") return DensityScheme::Mixed;
    throw std::invalid_argument("unknown density scheme: " + value);
}

inline const char* pressure_gradient_scheme_name(PressureGradientScheme scheme) {
    switch (scheme) {
    case PressureGradientScheme::Symmetric: return "symmetric";
    case PressureGradientScheme::Monaghan: return "monaghan";
    case PressureGradientScheme::Riemann: return "riemann";
    }
    return "symmetric";
}

// Pair contribution to the delta-SPH density diffusion:
//   d rho_i/dt += delta h c0 V_j (rho_i - rho_j) (r_ij . grad_i W_ij) /
//                 (r_ij^2 + 0.01 h^2)
// The sign is diffusive: a denser neighbour raises rho_i.
SPH_HD inline Real density_diffusion_pair(
        Real rho_i, Real rho_j, Real mass_j, const Vec3& r,
        const Vec3& grad_w, Real h, Real c0, Real delta) {
    if (delta <= Real(0)) return Real(0);
    const Real r2 = dot(r, r);
    if (r2 <= Real(0)) return Real(0);
    const Real rho_safe = rho_j > Real(1e-12) ? rho_j : Real(1e-12);
    return delta * h * c0 * (mass_j / rho_safe) * (rho_i - rho_j) *
           dot(r, grad_w) / (r2 + Real(0.01) * h * h);
}
inline PressureGradientScheme parse_pressure_gradient_scheme(
        const std::string& value) {
    if (value == "symmetric") return PressureGradientScheme::Symmetric;
    if (value == "monaghan") return PressureGradientScheme::Monaghan;
    if (value == "riemann") return PressureGradientScheme::Riemann;
    throw std::invalid_argument("unknown pressure gradient scheme: " + value);
}

} // namespace math
} // namespace sph
