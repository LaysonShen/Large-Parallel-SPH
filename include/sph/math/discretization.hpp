#pragma once

#include <stdexcept>
#include <string>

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

inline PressureGradientScheme parse_pressure_gradient_scheme(
        const std::string& value) {
    if (value == "symmetric") return PressureGradientScheme::Symmetric;
    if (value == "monaghan") return PressureGradientScheme::Monaghan;
    if (value == "riemann") return PressureGradientScheme::Riemann;
    throw std::invalid_argument("unknown pressure gradient scheme: " + value);
}

} // namespace math
} // namespace sph
