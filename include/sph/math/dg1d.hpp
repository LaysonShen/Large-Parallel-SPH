#pragma once

#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/math/limiters.hpp"

namespace sph {
namespace math {

// Minimal 1D discontinuous Galerkin solver for scalar periodic advection:
//   u_t + a u_x = 0
// Order 0 is piecewise constant; order 1 uses the Legendre basis
// {1, xi} on xi in [-1, 1].  This is a foundation for the Eulerian high-order
// path and is deliberately independent of the SPH particle machinery.
class Dg1DAdvection {
public:
    Dg1DAdvection(int cells, Real length, Real velocity, int order)
        : cells_(cells), length_(length), velocity_(velocity), order_(order),
          dx_(length / static_cast<Real>(cells)),
          coefficients_(static_cast<Size>(cells) *
                        static_cast<Size>(order + 1), Real(0)) {
        if (cells <= 0 || !(length > Real(0))) {
            throw std::invalid_argument("DG needs a positive cell count and length");
        }
        if (order < 0 || order > 1) {
            throw std::invalid_argument("DG currently supports order 0 or 1");
        }
    }

    int order() const { return order_; }
    int cells() const { return cells_; }
    Real dx() const { return dx_; }

    Real stable_dt(Real cfl = Real(0.2)) const {
        const Real speed = std::fabs(velocity_);
        if (!(speed > Real(0))) return Real(1);
        return cfl * dx_ / (speed * static_cast<Real>(2 * order_ + 1));
    }

    void initialize(const std::function<Real(Real)>& function) {
        const Real gauss_points[3] = {-std::sqrt(Real(0.6)), Real(0), std::sqrt(Real(0.6))};
        const Real gauss_weights[3] = {Real(5.0 / 9.0), Real(8.0 / 9.0), Real(5.0 / 9.0)};
        for (int cell = 0; cell < cells_; ++cell) {
            const Real center = (static_cast<Real>(cell) + Real(0.5)) * dx_;
            Real integral0 = Real(0);
            Real integral1 = Real(0);
            for (int q = 0; q < 3; ++q) {
                const Real xi = gauss_points[q];
                const Real x = center + Real(0.5) * dx_ * xi;
                const Real value = function(x);
                integral0 += gauss_weights[q] * value;
                integral1 += gauss_weights[q] * value * xi;
            }
            integral0 *= Real(0.5) * dx_;
            integral1 *= Real(0.5) * dx_;
            coefficients_[index(cell, 0)] = integral0 / dx_;
            if (order_ == 1) {
                coefficients_[index(cell, 1)] = integral1 / (dx_ / Real(3));
            }
        }
    }

    void step(Real dt) {
        std::vector<Real> k1(coefficients_.size());
        std::vector<Real> u1(coefficients_.size());
        std::vector<Real> k2(coefficients_.size());
        std::vector<Real> u2(coefficients_.size());

        rhs(coefficients_, k1);
        for (Size i = 0; i < coefficients_.size(); ++i) u1[i] = coefficients_[i] + dt * k1[i];
        rhs(u1, k2);
        for (Size i = 0; i < coefficients_.size(); ++i) u2[i] = u1[i] + dt * k2[i];
        for (Size i = 0; i < coefficients_.size(); ++i) {
            coefficients_[i] = Real(0.5) * (coefficients_[i] + u2[i]);
        }
    }

    // TVD slope limiting for the p=1 mode.  The cell mean is kept and the
    // slope is restricted by the neighbouring cell means.
    void limit(FluxLimiter limiter) {
        if (order_ == 0) return;
        for (int cell = 0; cell < cells_; ++cell) {
            const int left = (cell + cells_ - 1) % cells_;
            const int right = (cell + 1) % cells_;
            const Real u0 = coefficients_[index(cell, 0)];
            const Real u1 = coefficients_[index(cell, 1)];
            const Real u_left = coefficients_[index(left, 0)];
            const Real u_right = coefficients_[index(right, 0)];
            const LinearReconstruction rec =
                limit_linear(u_left, u0, u_right, limiter);
            Real limited = rec.right_face - u0;
            if (u1 * limited <= Real(0)) limited = Real(0);
            if (std::fabs(limited) > std::fabs(u1)) limited = u1;
            coefficients_[index(cell, 1)] = limited;
        }
    }

    Real cell_average(int cell) const {
        return coefficients_[index(cell, 0)];
    }

    Real total_mass() const {
        Real total = Real(0);
        for (int cell = 0; cell < cells_; ++cell) total += cell_average(cell) * dx_;
        return total;
    }

private:
    Size index(int cell, int mode) const {
        return static_cast<Size>(cell) * static_cast<Size>(order_ + 1) +
               static_cast<Size>(mode);
    }

    Real right_state(int cell, const std::vector<Real>& u) const {
        if (order_ == 0) return u[index(cell, 0)];
        return u[index(cell, 0)] + u[index(cell, 1)];
    }

    Real left_state(int cell, const std::vector<Real>& u) const {
        if (order_ == 0) return u[index(cell, 0)];
        return u[index(cell, 0)] - u[index(cell, 1)];
    }

    Real interface_flux(int left_cell, const std::vector<Real>& u) const {
        const int right_cell = (left_cell + 1) % cells_;
        if (velocity_ >= Real(0)) return velocity_ * right_state(left_cell, u);
        return velocity_ * left_state(right_cell, u);
    }

    void rhs(const std::vector<Real>& u, std::vector<Real>& du) const {
        for (int cell = 0; cell < cells_; ++cell) {
            const int left_cell = (cell + cells_ - 1) % cells_;
            const Real flux_left = interface_flux(left_cell, u);
            const Real flux_right = interface_flux(cell, u);
            du[index(cell, 0)] = -(flux_right - flux_left) / dx_;
            if (order_ == 1) {
                du[index(cell, 1)] =
                    (Real(3) / dx_) *
                    (Real(2) * velocity_ * u[index(cell, 0)] -
                     (flux_right + flux_left));
            }
        }
    }

    int cells_;
    Real length_;
    Real velocity_;
    int order_;
    Real dx_;
    std::vector<Real> coefficients_;
};

} // namespace math
} // namespace sph
