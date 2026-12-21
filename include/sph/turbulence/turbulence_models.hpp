#pragma once

#include <stdexcept>
#include <string>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/turbulence/smagorinsky.hpp"

namespace sph {
namespace turbulence {

enum class TurbulenceModel {
    Inviscid,
    Smagorinsky,
    DynamicSmagorinsky,
    Wale,
    SpalartAllmaras,
    Ddes,
    KEpsilon,
    KOmegaSst
};

inline const char* turbulence_model_name(TurbulenceModel model) {
    switch (model) {
    case TurbulenceModel::Inviscid: return "inviscid";
    case TurbulenceModel::Smagorinsky: return "smagorinsky";
    case TurbulenceModel::DynamicSmagorinsky: return "dynamic-smagorinsky";
    case TurbulenceModel::Wale: return "wale";
    case TurbulenceModel::SpalartAllmaras: return "spalart-allmaras";
    case TurbulenceModel::Ddes: return "ddes";
    case TurbulenceModel::KEpsilon: return "k-epsilon";
    case TurbulenceModel::KOmegaSst: return "k-omega-sst";
    }
    return "inviscid";
}

inline TurbulenceModel parse_turbulence_model(const std::string& value) {
    if (value == "inviscid" || value == "none") return TurbulenceModel::Inviscid;
    if (value == "smagorinsky" || value == "les") return TurbulenceModel::Smagorinsky;
    if (value == "dynamic-smagorinsky" || value == "dynamic_smagorinsky" ||
        value == "dsmag") {
        return TurbulenceModel::DynamicSmagorinsky;
    }
    if (value == "wale") return TurbulenceModel::Wale;
    if (value == "sa" || value == "spalart-allmaras" ||
        value == "spalart_allmaras") {
        return TurbulenceModel::SpalartAllmaras;
    }
    if (value == "ddes") return TurbulenceModel::Ddes;
    if (value == "k-epsilon" || value == "k_epsilon" || value == "ke")
        return TurbulenceModel::KEpsilon;
    if (value == "k-omega" || value == "k_omega" || value == "sst" ||
        value == "k-omega-sst" || value == "k_omega_sst")
        return TurbulenceModel::KOmegaSst;
    throw std::invalid_argument("unknown turbulence model: " + value);
}

inline bool is_rans_model(TurbulenceModel model) {
    return model == TurbulenceModel::SpalartAllmaras ||
           model == TurbulenceModel::KEpsilon ||
           model == TurbulenceModel::KOmegaSst;
}

inline bool is_les_model(TurbulenceModel model) {
    return model == TurbulenceModel::Smagorinsky ||
           model == TurbulenceModel::DynamicSmagorinsky ||
           model == TurbulenceModel::Wale;
}

inline bool is_hybrid_model(TurbulenceModel model) {
    return model == TurbulenceModel::Ddes;
}

// Steady runs use RANS; unsteady runs use the DDES hybrid (URANS/LES limit
// depending on the local resolution).
inline TurbulenceModel default_turbulence_model(bool unsteady) {
    return unsteady ? TurbulenceModel::Ddes
                    : TurbulenceModel::KOmegaSst;
}

// Spalart-Allmaras one-equation model.  This slice provides the eddy-viscosity
// and source-term pieces; the transported nu_tilde field will be attached to
// ParticleSet in a later step.
struct SpalartAllmarasModel {
    Real cb1;
    Real cb2;
    Real sigma;
    Real kappa;
    Real cw1;
    Real cw2;
    Real cw3;
    Real cv1;
    Real molecular_viscosity;

    SPH_HD SpalartAllmarasModel()
        : cb1(Real(0.1355)), cb2(Real(0.622)), sigma(Real(2.0 / 3.0)),
          kappa(Real(0.41)), cw2(Real(0.3)), cw3(Real(2.0)),
          cv1(Real(7.1)), molecular_viscosity(Real(1e-5)) {
        cw1 = cb1 / (kappa * kappa) +
              (Real(1) + cb2) / sigma;
    }

    SPH_HD Real fv1(Real nu_tilde) const {
        const Real nu = molecular_viscosity > Real(0)
                            ? molecular_viscosity
                            : Real(1e-30);
        const Real chi = nu_tilde / nu;
        const Real chi3 = chi * chi * chi;
        const Real cv13 = cv1 * cv1 * cv1;
        return chi3 / (chi3 + cv13);
    }

    SPH_HD Real eddy_viscosity(Real nu_tilde) const {
        if (nu_tilde <= Real(0)) return Real(0);
        return nu_tilde * fv1(nu_tilde);
    }

    SPH_HD Real production(Real nu_tilde, Real strain_rate) const {
        if (nu_tilde <= Real(0) || strain_rate <= Real(0)) return Real(0);
        return cb1 * strain_rate * nu_tilde;
    }

    SPH_HD Real destruction(Real nu_tilde, Real wall_distance) const {
        if (nu_tilde <= Real(0) || wall_distance <= Real(0)) return Real(0);
        const Real r = nu_tilde / (wall_distance * wall_distance);
        Real r_clamped = r;
        if (r_clamped > Real(10)) r_clamped = Real(10);
        const Real r6 = SPH_POW(r_clamped, Real(6));
        const Real g = r_clamped + cw2 * (r6 - r_clamped);
        const Real g6 = SPH_POW(g, Real(6));
        const Real cw36 = SPH_POW(cw3, Real(6));
        const Real fw = g * SPH_POW((Real(1) + cw36) / (g6 + cw36),
                                   Real(1.0 / 6.0));
        const Real ratio = nu_tilde / wall_distance;
        return cw1 * fw * ratio * ratio;
    }

    SPH_HD Real diffusion_coefficient(Real nu_tilde) const {
        return molecular_viscosity + nu_tilde / sigma;
    }
};

// Delayed detached-eddy simulation shielding built around the SA length
// scale.  Near a wall f_d -> 0 and the RANS length d is kept; away from the
// wall f_d -> 1 and the LES length C_DES * Delta takes over.
struct DdesModel {
    SpalartAllmarasModel sa;
    Real c_des;
    Real filter_width;

    SPH_HD DdesModel()
        : sa(), c_des(Real(0.65)), filter_width(Real(1)) {}

    SPH_HD Real shielding(Real eddy_viscosity, Real strain_rate,
                          Real wall_distance) const {
        if (wall_distance <= Real(0) || strain_rate <= Real(0)) return Real(1);
        const Real numerator = sa.molecular_viscosity + eddy_viscosity;
        const Real denominator =
            sa.kappa * wall_distance * wall_distance * strain_rate;
        Real r_d = numerator / (denominator + Real(1e-30));
        if (r_d > Real(10)) r_d = Real(10);
        const Real arg = Real(8) * r_d;
        return Real(1) - SPH_TANH(arg * arg * arg);
    }

    SPH_HD Real length_scale(Real eddy_viscosity, Real strain_rate,
                             Real wall_distance) const {
        const Real f_d = shielding(eddy_viscosity, strain_rate, wall_distance);
        const Real les_length = c_des * filter_width;
        const Real blended = wall_distance - f_d * (wall_distance - les_length);
        return blended;
    }

    SPH_HD Real eddy_viscosity(Real nu_tilde, Real strain_rate,
                               Real wall_distance) const {
        const Real nu_t = sa.eddy_viscosity(nu_tilde);
        if (nu_t <= Real(0)) return Real(0);
        const Real length = length_scale(nu_t, strain_rate, wall_distance);
        const Real rans_length = wall_distance > Real(0)
                                     ? wall_distance
                                     : length;
        return nu_t * (length / rans_length) * (length / rans_length);
    }
};

} // namespace turbulence
} // namespace sph
