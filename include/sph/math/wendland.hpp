#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace math {

SPH_HD inline Real wendland_polynomial(int order, Real q) {
    if (q < Real(0) || q >= Real(1)) return Real(0);
    const Real t = Real(1) - q;
    if (order == 2) {
        return t * t * t * t * (Real(4) * q + Real(1));
    }
    if (order == 4) {
        return t * t * t * t * t * t *
               (Real(35) * q * q + Real(18) * q + Real(3));
    }
    return t * t * t * t * t * t * t * t *
           (Real(32) * q * q * q + Real(25) * q * q +
            Real(8) * q + Real(1));
}

SPH_HD inline Real wendland_polynomial_derivative(int order, Real q) {
    if (q < Real(0) || q >= Real(1)) return Real(0);
    const Real t = Real(1) - q;
    if (order == 2) {
        return -Real(20) * q * t * t * t;
    }
    if (order == 4) {
        const Real p = Real(35) * q * q + Real(18) * q + Real(3);
        const Real dp = Real(70) * q + Real(18);
        return t * t * t * t * t * (-Real(6) * p + t * dp);
    }
    const Real p = Real(32) * q * q * q + Real(25) * q * q +
                   Real(8) * q + Real(1);
    const Real dp = Real(96) * q * q + Real(50) * q + Real(8);
    return t * t * t * t * t * t * t *
           (-Real(8) * p + t * dp);
}

inline Real wendland_normalization(int order, Real h, int dimension) {
    const int samples = 1000;
    const Real dq = Real(1) / static_cast<Real>(samples);
    Real integral = Real(0);
    for (int i = 0; i <= samples; ++i) {
        const Real q = static_cast<Real>(i) * dq;
        Real radial = wendland_polynomial(order, q);
        for (int d = 1; d < dimension; ++d) radial *= q;
        const Real weight = (i == 0 || i == samples)
                                ? Real(1)
                                : (i % 2 == 0 ? Real(2) : Real(4));
        integral += weight * radial;
    }
    integral *= dq / Real(3);
    const Real radius = Real(2) * h;
    Real surface = Real(2);
    if (dimension == 2) surface = Real(2) * Real(3.14159265358979323846);
    if (dimension >= 3) surface = Real(4) * Real(3.14159265358979323846);
    Real radius_power = Real(1);
    for (int d = 0; d < dimension; ++d) radius_power *= radius;
    return Real(1) / (surface * radius_power * integral);
}

template <int Order>
struct WendlandKernel {
    Real h;
    Real sigma;

    WendlandKernel() : h(Real(1)), sigma(Real(1)) {}
    WendlandKernel(Real h_, int dimension)
        : h(h_), sigma(wendland_normalization(Order, h_, dimension)) {}

    SPH_HD Real support_radius() const { return Real(2) * h; }

    SPH_HD Real value(Real r) const {
        if (r < Real(0)) r = -r;
        const Real q = r / support_radius();
        return sigma * wendland_polynomial(Order, q);
    }

    SPH_HD Real derivative(Real r) const {
        if (r <= Real(1e-15)) return Real(0);
        const Real radius = support_radius();
        const Real q = r / radius;
        return sigma / radius * wendland_polynomial_derivative(Order, q);
    }

    SPH_HD Vec3 gradient(const Vec3& r) const {
        const Real rn = norm(r);
        if (rn <= Real(1e-15)) return Vec3();
        return r * (derivative(rn) / rn);
    }
};

using WendlandC2 = WendlandKernel<2>;
using WendlandC4 = WendlandKernel<4>;
using WendlandC6 = WendlandKernel<6>;

} // namespace math
} // namespace sph
