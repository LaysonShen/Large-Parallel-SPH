#pragma once

#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/math/limiters.hpp"

namespace sph {
namespace math {

// Tensor-product discontinuous Galerkin advection on a 2D Cartesian grid.
// The polynomial order is 0 or 1, with periodic boundaries and SSP-RK2 time
// integration.  It is a compact high-order discretization prototype that can
// later share limiters and fluxes with the SPH/grid backend.
class Dg2DAdvection {
public:
    Dg2DAdvection(int nx, int ny, Real dx, Real dy,
                  const Vec3& velocity, int order = 1)
        : nx_(nx), ny_(ny), dx_(dx), dy_(dy), velocity_(velocity),
          order_(order), stride_((order + 1) * (order + 1)),
          coefficients_(static_cast<Size>(nx) * static_cast<Size>(ny) *
                            static_cast<Size>(stride_),
                        Real(0)) {
        if (nx_ < 1 || ny_ < 1 || !(dx_ > Real(0)) || !(dy_ > Real(0))) {
            throw std::invalid_argument("DG2D needs a positive grid and spacing");
        }
        if (order_ < 0 || order_ > 1) {
            throw std::invalid_argument("DG2D currently supports order 0 or 1");
        }
    }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int order() const { return order_; }
    Real dx() const { return dx_; }
    Real dy() const { return dy_; }
    int components() const { return stride_; }

    Real& coefficient(int i, int j, int k) {
        return coefficients_[index(i, j, k)];
    }

    Real coefficient(int i, int j, int k) const {
        return coefficients_[index(i, j, k)];
    }

    Real cell_average(int i, int j) const { return coefficient(i, j, 0); }

    Real evaluate(int i, int j, Real xi, Real eta) const {
        return value(coefficients_, i, j, xi, eta);
    }

    // TVD slope limiting for the p=1 modes.  The cell average is preserved,
    // the x/y slopes are limited against neighbour averages, and the cross
    // term is dropped to avoid a non-monotone corner overshoot.
    void limit(FluxLimiter limiter) {
        if (order_ < 1) return;
        std::vector<Real> averages(static_cast<Size>(nx_) * static_cast<Size>(ny_));
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                averages[static_cast<Size>(j) * static_cast<Size>(nx_) +
                         static_cast<Size>(i)] = cell_average(i, j);
            }
        }
        auto average = [&](int i, int j) {
            return averages[static_cast<Size>(wrap(j, ny_)) *
                                static_cast<Size>(nx_) +
                            static_cast<Size>(wrap(i, nx_))];
        };
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Real center = average(i, j);
                const LinearReconstruction x = limit_linear(
                    average(i - 1, j), center, average(i + 1, j), limiter);
                const LinearReconstruction y = limit_linear(
                    average(i, j - 1), center, average(i, j + 1), limiter);
                coefficient(i, j, 1) = x.right_face - center;
                coefficient(i, j, 2) = y.right_face - center;
                coefficient(i, j, 3) = Real(0);
            }
        }
    }

    void project(const std::function<Real(Real, Real)>& function) {
        const Real gauss = Real(1) / SPH_SQRT(Real(3));
        const Real points[2] = {-gauss, gauss};
        const int p = order_ + 1;
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                for (int k = 0; k < stride_; ++k) {
                    Real integral = Real(0);
                    for (int b = 0; b < p; ++b) {
                        for (int a = 0; a < p; ++a) {
                            const Real xi = points[a];
                            const Real eta = points[b];
                            const Real x = physical_x(i, xi);
                            const Real y = physical_y(j, eta);
                            integral += function(x, y) * basis(k, xi, eta);
                        }
                    }
                    coefficient(i, j, k) = integral / mass(k);
                }
            }
        }
    }

    void step(Real dt) {
        if (!(dt > Real(0))) return;
        const std::vector<Real> initial = coefficients_;
        const std::vector<Real> k1 = rhs(initial);
        std::vector<Real> stage(initial.size());
        for (Size n = 0; n < stage.size(); ++n) {
            stage[n] = initial[n] + dt * k1[n];
        }
        const std::vector<Real> k2 = rhs(stage);
        for (Size n = 0; n < coefficients_.size(); ++n) {
            coefficients_[n] =
                Real(0.5) * initial[n] + Real(0.5) * (stage[n] + dt * k2[n]);
        }
    }

private:
    int wrap(int value, int count) const {
        const int result = value % count;
        return result < 0 ? result + count : result;
    }

    Size index(int i, int j, int k) const {
        return (static_cast<Size>(wrap(j, ny_)) * static_cast<Size>(nx_) +
                static_cast<Size>(wrap(i, nx_))) *
                   static_cast<Size>(stride_) +
               static_cast<Size>(k);
    }

    Real physical_x(int i, Real xi) const {
        return (static_cast<Real>(i) + Real(0.5)) * dx_ +
               Real(0.5) * dx_ * xi;
    }

    Real physical_y(int j, Real eta) const {
        return (static_cast<Real>(j) + Real(0.5)) * dy_ +
               Real(0.5) * dy_ * eta;
    }

    static Real basis(int k, Real xi, Real eta) {
        if (k == 0) return Real(1);
        if (k == 1) return xi;
        if (k == 2) return eta;
        return xi * eta;
    }

    static Real mass(int k) {
        if (k == 0) return Real(4);
        if (k == 3) return Real(4) / Real(9);
        return Real(4) / Real(3);
    }

    Real value(const std::vector<Real>& q, int i, int j, Real xi,
               Real eta) const {
        Real result = Real(0);
        for (int k = 0; k < stride_; ++k) {
            result += q[index(i, j, k)] * basis(k, xi, eta);
        }
        return result;
    }

    std::vector<Real> rhs(const std::vector<Real>& q) const {
        std::vector<Real> result(q.size(), Real(0));
        const Real gauss = Real(1) / SPH_SQRT(Real(3));
        const Real points[2] = {-gauss, gauss};
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                Real q1 = Real(0);
                Real q2 = Real(0);
                Real q3 = Real(0);
                if (order_ >= 1) {
                    const Real q0 = q[index(i, j, 0)];
                    q1 = q[index(i, j, 1)];
                    q2 = q[index(i, j, 2)];
                    q3 = q[index(i, j, 3)];
                    result[index(i, j, 1)] +=
                        velocity_.x * (Real(2) / dx_) * Real(4) * q0 / mass(1);
                    result[index(i, j, 2)] +=
                        velocity_.y * (Real(2) / dy_) * Real(4) * q0 / mass(2);
                    result[index(i, j, 3)] +=
                        (velocity_.x * (Real(2) / dx_) *
                             (Real(4) / Real(3)) * q2 +
                         velocity_.y * (Real(2) / dy_) *
                             (Real(4) / Real(3)) * q1) /
                        mass(3);
                }

                for (int edge = 0; edge < 4; ++edge) {
                    const bool vertical = edge < 2;
                    const Real normal_velocity =
                        vertical ? (edge == 0 ? -velocity_.x : velocity_.x)
                                 : (edge == 2 ? -velocity_.y : velocity_.y);
                    for (int a = 0; a < 2; ++a) {
                        const Real s = points[a];
                        const Real xi = vertical ? (edge == 0 ? Real(-1) : Real(1)) : s;
                        const Real eta = vertical ? s : (edge == 2 ? Real(-1) : Real(1));
                        const Real q_inside = value(q, i, j, xi, eta);
                        int ni = i;
                        int nj = j;
                        if (edge == 0) ni = i - 1;
                        else if (edge == 1) ni = i + 1;
                        else if (edge == 2) nj = j - 1;
                        else nj = j + 1;
                        const Real neighbor_xi = vertical ? -xi : xi;
                        const Real neighbor_eta = vertical ? eta : -eta;
                        const Real q_neighbor =
                            value(q, ni, nj, neighbor_xi, neighbor_eta);
                        const Real upwind =
                            normal_velocity > Real(0) ? q_inside : q_neighbor;
                        const Real flux = normal_velocity * upwind;
                        const Real scale = vertical ? Real(2) / dx_ : Real(2) / dy_;
                        for (int k = 0; k < stride_; ++k) {
                            result[index(i, j, k)] -=
                                scale * flux * basis(k, xi, eta) / mass(k);
                        }
                    }
                }
            }
        }
        return result;
    }

    int nx_;
    int ny_;
    Real dx_;
    Real dy_;
    Vec3 velocity_;
    int order_;
    int stride_;
    std::vector<Real> coefficients_;
};

} // namespace math
} // namespace sph
