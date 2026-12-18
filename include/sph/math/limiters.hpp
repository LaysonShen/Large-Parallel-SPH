#pragma once

#include <stdexcept>
#include <string>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace math {

enum class FluxLimiter {
    Minmod,
    Superbee,
    VanLeer,
    Mc,
    Osher,
    Koren,
    VanAlbada
};

inline const char* flux_limiter_name(FluxLimiter limiter) {
    switch (limiter) {
    case FluxLimiter::Minmod: return "minmod";
    case FluxLimiter::Superbee: return "superbee";
    case FluxLimiter::VanLeer: return "vanleer";
    case FluxLimiter::Mc: return "mc";
    case FluxLimiter::Osher: return "osher";
    case FluxLimiter::Koren: return "koren";
    case FluxLimiter::VanAlbada: return "van-albada";
    }
    return "minmod";
}

inline FluxLimiter parse_flux_limiter(const std::string& value) {
    if (value == "minmod") return FluxLimiter::Minmod;
    if (value == "superbee") return FluxLimiter::Superbee;
    if (value == "vanleer" || value == "van-leer") return FluxLimiter::VanLeer;
    if (value == "mc" || value == "monotonized-central") return FluxLimiter::Mc;
    if (value == "osher") return FluxLimiter::Osher;
    if (value == "koren") return FluxLimiter::Koren;
    if (value == "van-albada" || value == "vanalbada") {
        return FluxLimiter::VanAlbada;
    }
    throw std::invalid_argument("unknown flux limiter: " + value);
}

SPH_HD inline Real limiter_value(FluxLimiter limiter, Real r) {
    if (r <= Real(0)) return Real(0);
    switch (limiter) {
    case FluxLimiter::Minmod:
        return r < Real(1) ? r : Real(1);
    case FluxLimiter::Superbee: {
        const Real a = Real(2) * r < Real(1) ? Real(2) * r : Real(1);
        const Real b = r < Real(2) ? r : Real(2);
        return a > b ? a : b;
    }
    case FluxLimiter::VanLeer:
        return Real(2) * r / (Real(1) + r);
    case FluxLimiter::Mc: {
        const Real a = Real(2) * r;
        const Real b = Real(0.5) * (Real(1) + r);
        Real value = a < b ? a : b;
        if (Real(2) < value) value = Real(2);
        return value;
    }
    case FluxLimiter::Osher:
        return r < Real(2) ? r : Real(2);
    case FluxLimiter::Koren: {
        const Real a = Real(2) * r;
        const Real b = (Real(1) + Real(2) * r) / Real(3);
        Real value = a < b ? a : b;
        if (Real(2) < value) value = Real(2);
        return value;
    }
    case FluxLimiter::VanAlbada:
        return (r * r + r) / (r * r + Real(1));
    }
    return Real(0);
}

struct LinearReconstruction {
    Real left_face;
    Real right_face;
};

// MUSCL-style limited linear reconstruction for a uniform 1D stencil.
SPH_HD inline LinearReconstruction limit_linear(
        Real u_left, Real u_center, Real u_right,
        FluxLimiter limiter, Real epsilon = Real(1e-30)) {
    const Real delta_minus = u_center - u_left;
    const Real delta_plus = u_right - u_center;
    if (delta_minus * delta_plus <= Real(0)) {
        return LinearReconstruction{u_center, u_center};
    }
    const Real denominator = delta_plus + (delta_plus >= Real(0)
                                               ? epsilon
                                               : -epsilon);
    const Real r = delta_minus / denominator;
    const Real phi = limiter_value(limiter, r);
    const Real slope = phi * delta_plus;
    LinearReconstruction result;
    result.left_face = u_center - Real(0.5) * slope;
    result.right_face = u_center + Real(0.5) * slope;
    return result;
}

} // namespace math
} // namespace sph
