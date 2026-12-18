#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace math {

// Cubic spline kernel (Monaghan & Lattanzio), compact support 2h.
//
//   q = r/h
//   W(q) = sigma * (1 - 1.5 q^2 + 0.75 q^3)       0 <= q < 1
//   W(q) = sigma * 0.25 * (2 - q)^3              1 <= q < 2
//
// sigma = 2/(3h), 10/(7 pi h^2), 1/(pi h^3) for 1D, 2D and 3D.
struct CubicSpline {
    Real h;
    Real sigma;

    SPH_HD CubicSpline() : h(Real(1)), sigma(Real(1)) {}
    SPH_HD CubicSpline(Real h_, int dimension) : h(h_), sigma(normalization(h_, dimension)) {}

    SPH_HD static Real pi() { return Real(3.14159265358979323846264338327950288); }

    SPH_HD static Real normalization(Real h, int dimension) {
        const Real p = pi();
        if (dimension == 1) return Real(2) / (Real(3) * h);
        if (dimension == 2) return Real(10) / (Real(7) * p * h * h);
        return Real(1) / (p * h * h * h);
    }

    SPH_HD Real support_radius() const { return Real(2) * h; }

    SPH_HD Real value(Real r) const {
        if (r < Real(0)) r = -r;
        const Real q = r / h;
        if (q >= Real(2)) return Real(0);
        if (q < Real(1)) {
            return sigma * (Real(1) - Real(1.5) * q * q + Real(0.75) * q * q * q);
        }
        const Real t = Real(2) - q;
        return sigma * Real(0.25) * t * t * t;
    }

    // dW/dr
    SPH_HD Real derivative(Real r) const {
        if (r <= Real(1e-15)) return Real(0);
        const Real q = r / h;
        if (q >= Real(2)) return Real(0);
        if (q < Real(1)) {
            return sigma * (-Real(3) * q + Real(2.25) * q * q) / h;
        }
        const Real t = Real(2) - q;
        return sigma * (-Real(0.75) * t * t) / h;
    }

    // grad_j W(x_i - x_j) = dW/dr * (x_i - x_j)/r
    SPH_HD Vec3 gradient(const Vec3& r) const {
        const Real rn = norm(r);
        if (rn <= Real(1e-15)) return Vec3();
        return r * (derivative(rn) / rn);
    }
};

// Quintic spline kernel, compact support 3h.
struct QuinticSpline {
    Real h;
    Real sigma;

    SPH_HD QuinticSpline() : h(Real(1)), sigma(Real(1)) {}
    SPH_HD QuinticSpline(Real h_, int dimension)
        : h(h_), sigma(normalization(h_, dimension)) {}

    SPH_HD static Real pi() { return Real(3.14159265358979323846264338327950288); }

    SPH_HD static Real normalization(Real h, int dimension) {
        const Real p = pi();
        if (dimension == 1) return Real(1) / (Real(120) * h);
        if (dimension == 2) return Real(7) / (Real(478) * p * h * h);
        return Real(1) / (Real(120) * p * h * h * h);
    }

    SPH_HD Real support_radius() const { return Real(3) * h; }

    SPH_HD Real value(Real r) const {
        if (r < Real(0)) r = -r;
        const Real q = r / h;
        if (q >= Real(3)) return Real(0);
        const Real t1 = Real(3) - q;
        Real polynomial = t1 * t1 * t1 * t1 * t1;
        if (q < Real(2)) {
            const Real t2 = Real(2) - q;
            polynomial -= Real(6) * t2 * t2 * t2 * t2 * t2;
        }
        if (q < Real(1)) {
            const Real t3 = Real(1) - q;
            polynomial += Real(15) * t3 * t3 * t3 * t3 * t3;
        }
        return sigma * polynomial;
    }

    SPH_HD Real derivative(Real r) const {
        if (r <= Real(1e-15)) return Real(0);
        const Real q = r / h;
        if (q >= Real(3)) return Real(0);
        const Real t1 = Real(3) - q;
        Real polynomial = -Real(5) * t1 * t1 * t1 * t1;
        if (q < Real(2)) {
            const Real t2 = Real(2) - q;
            polynomial += Real(30) * t2 * t2 * t2 * t2;
        }
        if (q < Real(1)) {
            const Real t3 = Real(1) - q;
            polynomial -= Real(75) * t3 * t3 * t3 * t3;
        }
        return sigma * polynomial / h;
    }

    SPH_HD Vec3 gradient(const Vec3& r) const {
        const Real rn = norm(r);
        if (rn <= Real(1e-15)) return Vec3();
        return r * (derivative(rn) / rn);
    }
};

// Truncated Gaussian kernel, support 4h (the omitted tail is below 1e-5).
struct Gaussian {
    Real h;
    Real sigma;

    SPH_HD Gaussian() : h(Real(1)), sigma(Real(1)) {}
    SPH_HD Gaussian(Real h_, int dimension)
        : h(h_), sigma(normalization(h_, dimension)) {}

    SPH_HD static Real pi() { return Real(3.14159265358979323846264338327950288); }

    SPH_HD static Real normalization(Real h, int dimension) {
        const Real p = pi();
        if (dimension == 1) return Real(1) / (SPH_SQRT(p) * h);
        if (dimension == 2) return Real(1) / (p * h * h);
        return Real(1) / (p * SPH_SQRT(p) * h * h * h);
    }

    SPH_HD Real support_radius() const { return Real(4) * h; }

    SPH_HD Real value(Real r) const {
        if (r < Real(0)) r = -r;
        const Real q = r / h;
        if (q >= Real(4)) return Real(0);
        return sigma * SPH_EXP(-q * q);
    }

    SPH_HD Real derivative(Real r) const {
        if (r <= Real(1e-15)) return Real(0);
        const Real q = r / h;
        if (q >= Real(4)) return Real(0);
        return -Real(2) * sigma * q * SPH_EXP(-q * q) / h;
    }

    SPH_HD Vec3 gradient(const Vec3& r) const {
        const Real rn = norm(r);
        if (rn <= Real(1e-15)) return Vec3();
        return r * (derivative(rn) / rn);
    }
};
} // namespace math
} // namespace sph
