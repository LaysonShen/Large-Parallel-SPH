#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/math/euler1d.hpp"
#include "sph/math/limiters.hpp"
#include "sph/math/weno.hpp"

namespace sph {
namespace math {

enum class EulerFlux { Hllc, Hll, Rusanov, Roe };
enum class EulerBoundary { Periodic, Transmissive };
enum class EulerReconstruction { FirstOrder, Muscl, Weno5, WenoZ };

// One-dimensional finite-volume Euler solver with WENO5 reconstruction and
// HLLC interface fluxes.  Periodic boundaries; the first-order path is kept
// for comparison and as a positivity fallback.
class Euler1dSolver {
public:
    Euler1dSolver(int cells, Real length, Real gamma = Real(1.4),
                  EulerFlux flux = EulerFlux::Hllc,
                  EulerBoundary boundary = EulerBoundary::Periodic,
                  EulerReconstruction reconstruction = EulerReconstruction::Weno5,
                  FluxLimiter limiter = FluxLimiter::Minmod)
        : cells_(cells), dx_(length / static_cast<Real>(cells)), gamma_(gamma),
          flux_(flux), boundary_(boundary), reconstruction_(reconstruction),
          limiter_(limiter),
          state_(static_cast<std::size_t>(cells)),
          stage_(static_cast<std::size_t>(cells)),
          next_(static_cast<std::size_t>(cells)),
          candidate_(static_cast<std::size_t>(cells)) {
        if (cells < 8) throw std::invalid_argument("Euler1dSolver needs at least 8 cells");
        if (!(length > Real(0))) throw std::invalid_argument("Euler1dSolver length must be positive");
        if (!(gamma > Real(1))) throw std::invalid_argument("Euler1dSolver gamma must exceed one");
    }

    int size() const { return cells_; }
    Real dx() const { return dx_; }
    Real gamma() const { return gamma_; }
    EulerFlux flux() const { return flux_; }
    void set_flux(EulerFlux value) { flux_ = value; }
    EulerBoundary boundary() const { return boundary_; }
    void set_boundary(EulerBoundary value) { boundary_ = value; }
    EulerReconstruction reconstruction() const { return reconstruction_; }
    void set_reconstruction(EulerReconstruction value) { reconstruction_ = value; }
    FluxLimiter limiter() const { return limiter_; }
    void set_limiter(FluxLimiter value) { limiter_ = value; }

    EulerState& state(int cell) { return state_[static_cast<std::size_t>(cell)]; }
    const EulerState& state(int cell) const {
        return state_[static_cast<std::size_t>(cell)];
    }

    PrimitiveState primitive(int cell) const {
        return euler_primitive(state(cell), gamma_);
    }

    void set_primitive(int cell, const PrimitiveState& value) {
        state(cell) = euler_conserved(value, gamma_);
    }

    void step(Real dt, bool high_order = true) {
        if (!(dt > Real(0))) throw std::invalid_argument("Euler1dSolver dt must be positive");
        right_hand_side(state_, stage_, high_order);
        advance_limited(state_, stage_, dt, next_);
        right_hand_side(next_, stage_, high_order);
        combine(state_, next_, stage_, dt, candidate_);
        for (int i = 0; i < cells_; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            if (admissible(candidate_[k])) continue;
            ++fallback_count_;
            Real theta = Real(0.5);
            bool accepted = false;
            for (int attempt = 0; attempt < 50; ++attempt) {
                EulerState blended;
                blended.density = (Real(1) - theta) * state_[k].density +
                                  theta * candidate_[k].density;
                blended.momentum = (Real(1) - theta) * state_[k].momentum +
                                   theta * candidate_[k].momentum;
                blended.energy = (Real(1) - theta) * state_[k].energy +
                                 theta * candidate_[k].energy;
                if (admissible(blended)) {
                    candidate_[k] = blended;
                    accepted = true;
                    break;
                }
                theta *= Real(0.5);
            }
            if (!accepted) candidate_[k] = state_[k];
        }
        for (int i = 0; i < cells_; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            state_[k] = candidate_[k];
            repair(state_[k]);
        }
    }
    bool admissible(const EulerState& value) const {
        if (!(value.density > Real(1e-12))) return false;
        const PrimitiveState primitive = euler_primitive(value, gamma_);
        return std::isfinite(primitive.density) &&
               std::isfinite(primitive.velocity) &&
               std::isfinite(primitive.pressure) &&
               primitive.pressure > Real(1e-12);
    }

    int fallback_count() const { return fallback_count_; }
    void reset_fallback_count() { fallback_count_ = 0; }

private:
    int sample_index(int index) const {
        if (boundary_ == EulerBoundary::Transmissive) {
            if (index < 0) return 0;
            if (index >= cells_) return cells_ - 1;
            return index;
        }
        int result = index % cells_;
        return result < 0 ? result + cells_ : result;
    }

    PrimitiveState reconstructed(int cell, bool left_biased) const {
        if (reconstruction_ == EulerReconstruction::Muscl) {
            const PrimitiveState left = primitive(sample_index(cell - 1));
            const PrimitiveState center = primitive(sample_index(cell));
            const PrimitiveState right = primitive(sample_index(cell + 1));
            const LinearReconstruction rho = limit_linear(
                left.density, center.density, right.density, limiter_);
            const LinearReconstruction velocity = limit_linear(
                left.velocity, center.velocity, right.velocity, limiter_);
            const LinearReconstruction pressure = limit_linear(
                left.pressure, center.pressure, right.pressure, limiter_);
            PrimitiveState result;
            result.density = left_biased ? rho.right_face : rho.left_face;
            result.velocity =
                left_biased ? velocity.right_face : velocity.left_face;
            result.pressure =
                left_biased ? pressure.right_face : pressure.left_face;
            if (result.density < Real(1e-12)) result.density = Real(1e-12);
            if (result.pressure < Real(1e-12)) result.pressure = Real(1e-12);
            return result;
        }
        Real rho[5];
        Real velocity[5];
        Real pressure[5];
        for (int m = 0; m < 5; ++m) {
            const int index = sample_index(cell + m - 2);
            const PrimitiveState p = primitive(index);
            rho[m] = p.density;
            velocity[m] = p.velocity;
            pressure[m] = p.pressure;
        }
        PrimitiveState result;
        if (reconstruction_ == EulerReconstruction::WenoZ) {
            result.density = left_biased ? weno5_z_left(rho) : weno5_z_right(rho);
            result.velocity =
                left_biased ? weno5_z_left(velocity) : weno5_z_right(velocity);
            result.pressure =
                left_biased ? weno5_z_left(pressure) : weno5_z_right(pressure);
        } else {
            result.density = left_biased ? weno5_left(rho) : weno5_right(rho);
            result.velocity =
                left_biased ? weno5_left(velocity) : weno5_right(velocity);
            result.pressure =
                left_biased ? weno5_left(pressure) : weno5_right(pressure);
        }
        if (result.density < Real(1e-12)) result.density = Real(1e-12);
        if (result.pressure < Real(1e-12)) result.pressure = Real(1e-12);
        return result;
    }

    void right_hand_side(const std::vector<EulerState>& values,
                         std::vector<EulerState>& result,
                         bool high_order) const {
        std::vector<EulerState> flux(static_cast<std::size_t>(cells_ + 1));
        for (int face = 0; face <= cells_; ++face) {
            EulerState left;
            EulerState right;
            if (high_order && reconstruction_ != EulerReconstruction::FirstOrder) {
                left = euler_conserved(reconstructed(face - 1, true), gamma_);
                right = euler_conserved(reconstructed(face, false), gamma_);
            } else {
                left = values[static_cast<std::size_t>(sample_index(face - 1))];
                right = values[static_cast<std::size_t>(sample_index(face))];
            }
            flux[static_cast<std::size_t>(face)] =
                numerical_flux(left, right);
        }
        for (int i = 0; i < cells_; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            const EulerState& left_flux = flux[k];
            const EulerState& right_flux = flux[k + 1];
            result[k].density = (left_flux.density - right_flux.density) / dx_;
            result[k].momentum = (left_flux.momentum - right_flux.momentum) / dx_;
            result[k].energy = (left_flux.energy - right_flux.energy) / dx_;
        }
    }

    void advance_limited(const std::vector<EulerState>& base,
                         const std::vector<EulerState>& rhs, Real dt,
                         std::vector<EulerState>& out) {
        for (std::size_t k = 0; k < base.size(); ++k) {
            out[k].density = base[k].density + dt * rhs[k].density;
            out[k].momentum = base[k].momentum + dt * rhs[k].momentum;
            out[k].energy = base[k].energy + dt * rhs[k].energy;
            if (admissible(out[k])) continue;
            ++fallback_count_;
            Real theta = Real(0.5);
            bool accepted = false;
            for (int attempt = 0; attempt < 50; ++attempt) {
                EulerState trial;
                trial.density = base[k].density + theta * dt * rhs[k].density;
                trial.momentum = base[k].momentum + theta * dt * rhs[k].momentum;
                trial.energy = base[k].energy + theta * dt * rhs[k].energy;
                if (admissible(trial)) {
                    out[k] = trial;
                    accepted = true;
                    break;
                }
                theta *= Real(0.5);
            }
            if (!accepted) out[k] = base[k];
        }
    }

    void combine(const std::vector<EulerState>& base,
                 const std::vector<EulerState>& stage,
                 const std::vector<EulerState>& rhs, Real dt,
                 std::vector<EulerState>& out) const {
        for (std::size_t k = 0; k < base.size(); ++k) {
            out[k].density = Real(0.5) * (base[k].density + stage[k].density +
                                         dt * rhs[k].density);
            out[k].momentum = Real(0.5) * (base[k].momentum + stage[k].momentum +
                                          dt * rhs[k].momentum);
            out[k].energy = Real(0.5) * (base[k].energy + stage[k].energy +
                                        dt * rhs[k].energy);
        }
    }

    bool all_admissible(const std::vector<EulerState>& values) const {
        for (std::size_t k = 0; k < values.size(); ++k) {
            if (!admissible(values[k])) return false;
        }
        return true;
    }
    EulerState numerical_flux(const EulerState& left,
                              const EulerState& right) const {
        switch (flux_) {
        case EulerFlux::Hll: return hll_flux(left, right, gamma_);
        case EulerFlux::Rusanov: return rusanov_flux(left, right, gamma_);
        case EulerFlux::Roe: return roe_flux(left, right, gamma_);
        case EulerFlux::Hllc: break;
        }
        return hllc_flux(left, right, gamma_);
    }

    void repair(EulerState& value) const {
        if (value.density < Real(1e-12)) value.density = Real(1e-12);
        const PrimitiveState primitive = euler_primitive(value, gamma_);
        if (primitive.pressure < Real(1e-12)) {
            value.energy = Real(1e-12) / (gamma_ - Real(1)) +
                           Real(0.5) * value.momentum * value.momentum /
                               value.density;
        }
    }

    int cells_;
    Real dx_;
    Real gamma_;
    EulerFlux flux_;
    EulerBoundary boundary_;
    EulerReconstruction reconstruction_;
    FluxLimiter limiter_;
    std::vector<EulerState> state_;
    std::vector<EulerState> stage_;
    std::vector<EulerState> next_;
    std::vector<EulerState> candidate_;
    int fallback_count_ = 0;
};

} // namespace math
} // namespace sph
