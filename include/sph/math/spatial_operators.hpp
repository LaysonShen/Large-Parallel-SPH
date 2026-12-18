#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/mat3.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace math {

SPH_HD inline Vec3 gradient_difference(Real phi_i, Real phi_j,
                                       Real volume_j,
                                       const Vec3& grad_w) {
    return grad_w * (volume_j * (phi_j - phi_i));
}

SPH_HD inline Vec3 gradient_symmetric(Real phi_i, Real phi_j,
                                      Real volume_j,
                                      const Vec3& grad_w) {
    return grad_w * (volume_j * (phi_i + phi_j));
}

SPH_HD inline Real divergence_difference(const Vec3& v_i, const Vec3& v_j,
                                         Real volume_j,
                                         const Vec3& grad_w) {
    return volume_j * dot(v_j - v_i, grad_w);
}

SPH_HD inline Real laplacian(Real phi_i, Real phi_j, const Vec3& r,
                            const Vec3& grad_w, Real volume_j, Real h) {
    const Real r2 = dot(r, r);
    return volume_j * (phi_i - phi_j) * dot(r, grad_w) /
           (r2 + Real(0.01) * h * h);
}

SPH_HD inline Vec3 curl_difference(const Vec3& v_i, const Vec3& v_j,
                                  Real volume_j, const Vec3& grad_w) {
    return cross(v_j - v_i, grad_w) * volume_j;
}

SPH_HD inline Real density_rate(Real rho_i, const Vec3& v_i,
                                const Vec3& v_j, Real volume_j,
                                const Vec3& grad_w) {
    return rho_i * volume_j * dot(v_i - v_j, grad_w);
}

SPH_HD inline Vec3 pressure_gradient(Real p_i, Real p_j, Real rho_i,
                                    Real rho_j, Real volume_j,
                                    const Vec3& grad_w) {
    return grad_w * (volume_j *
                     (p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j)));
}

SPH_HD inline Mat3 cspm_correction(const Mat3& kernel_moment) {
    return kernel_moment.inverse();
}

} // namespace math
} // namespace sph
