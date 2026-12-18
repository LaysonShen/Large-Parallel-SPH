#pragma once

#include <stdexcept>
#include <string>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace math {

enum class ViscosityScheme {
    Standard,
    Brookshaw,
    Morris
};

inline const char* viscosity_scheme_name(ViscosityScheme scheme) {
    switch (scheme) {
    case ViscosityScheme::Standard: return "standard";
    case ViscosityScheme::Brookshaw: return "brookshaw";
    case ViscosityScheme::Morris: return "morris";
    }
    return "standard";
}

inline ViscosityScheme parse_viscosity_scheme(const std::string& value) {
    if (value == "standard") return ViscosityScheme::Standard;
    if (value == "brookshaw") return ViscosityScheme::Brookshaw;
    if (value == "morris") return ViscosityScheme::Morris;
    throw std::invalid_argument("unknown viscosity scheme: " + value);
}

// Pair coefficient for the viscous acceleration
//   a_i += (v_i - v_j) * coefficient.
// mu_i and mu_j are dynamic viscosities; rho_i and rho_j are densities.
SPH_HD inline Real viscosity_pair_coefficient(
        ViscosityScheme scheme, const Vec3& r, const Vec3& grad_w,
        Real mass_j, Real rho_i, Real rho_j, Real mu_i, Real mu_j,
        Real h) {
    const Real r2 = dot(r, r);
    const Real denominator = r2 + Real(0.01) * h * h;
    const Real kernel_dot = dot(r, grad_w);
    if (denominator <= Real(0)) return Real(0);
    const Real volume = mass_j / rho_j;
    if (scheme == ViscosityScheme::Morris) {
        return mass_j * (mu_i + mu_j) / (rho_i * rho_j) *
               kernel_dot / denominator;
    }
    const Real base = (mu_i / rho_i) * volume *
                      kernel_dot / denominator;
    return scheme == ViscosityScheme::Brookshaw ? Real(2) * base : base;
}

} // namespace math
} // namespace sph
