#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/math/kernel.hpp"
#include "sph/neighbor/cell_list.hpp"

namespace sph {
namespace preprocess {

struct RelaxationResult {
    int iterations;
    Real residual;

    RelaxationResult() : iterations(0), residual(Real(0)) {}
};

// Colagrossi-style particle regularisation improved with XSPH damping and a
// short-range boundary force (Lei & Huang, Acta Phys. Sin. 63, 144702 (2014)).
// Particles are moved down the gradient of the kernel normalisation
// Gamma_i = sum_j V_j W_ij until the largest displacement falls below the
// requested tolerance.  Boundary particles are held fixed.
template <class Backend>
RelaxationResult relax_particle_distribution(
        ParticleSet<Backend>& particles, const Domain& domain,
        Real h, int dimension, int max_iterations = 100,
        Real tolerance = Real(1e-6), Real rate = Real(0.2),
        Real xsph = Real(0.1), Real boundary_stiffness = Real(1)) {
    RelaxationResult result;
    const Size n = particles.local_count;
    if (n == 0 || !(h > Real(0))) return result;

    neighbor::CellList<Backend> cells;
    std::vector<Vec3> displacement(n, Vec3());
    std::vector<Vec3> smoothed(n, Vec3());
    const math::CubicSpline kernel(h, dimension);
    const Real support = kernel.support_radius();
    const Real rho_floor = Real(1e-6);
    const Real wall_margin = Real(1e-6) * h;

    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        cells.build(particles.position, particles.count, domain,
                    support);

        {
            backend::HostBuffer<Backend, Vec3> position(
                particles.position, false);
            backend::HostBuffer<Backend, Real> mass(particles.mass, false);
            backend::HostBuffer<Backend, Real> density(
                particles.density, false);
            backend::HostBuffer<Backend, Index> material(
                particles.material, false);

            for (Size i = 0; i < n; ++i) {
                displacement[i] = Vec3();
                if (material[i] == material_boundary) continue;
                const Vec3 pi = position[i];
                Vec3 gradient_gamma;
                cells.for_neighbors(i, pi, [&](Index jindex) {
                    const Size j = static_cast<Size>(jindex);
                    if (j >= n) return;
                    const Vec3 r = domain.minimum_image(pi - position[j]);
                    const Real rn = norm(r);
                    if (rn <= Real(1e-12) || rn >= support) return;
                    const Real rhoj =
                        density[j] > rho_floor ? density[j] : rho_floor;
                    const Real volume = mass[j] / rhoj;
                    gradient_gamma += kernel.gradient(r) * volume;
                    if (material[j] == material_boundary &&
                        boundary_stiffness > Real(0)) {
                        const Real width = support;
                        if (rn < width) {
                            displacement[i] +=
                                r * (boundary_stiffness *
                                     (width - rn) / (rn * width));
                        }
                    }
                });
                displacement[i] -= gradient_gamma * rate;
            }

            for (Size i = 0; i < n; ++i) {
                smoothed[i] = displacement[i];
                if (material[i] == material_boundary) continue;
                const Vec3 pi = position[i];
                Vec3 value;
                cells.for_neighbors(i, pi, [&](Index jindex) {
                    const Size j = static_cast<Size>(jindex);
                    if (j == i || j >= n) return;
                    const Vec3 r = domain.minimum_image(pi - position[j]);
                    const Real rn = norm(r);
                    if (rn <= Real(1e-12) || rn >= support) return;
                    const Real rhoj =
                        density[j] > rho_floor ? density[j] : rho_floor;
                    const Real volume = mass[j] / rhoj;
                    value += (displacement[j] - displacement[i]) *
                             (volume * kernel.value(rn));
                });
                smoothed[i] += value * xsph;
            }
        }

        Real residual = Real(0);
        {
            backend::HostBuffer<Backend, Vec3> position(
                particles.position, true);
            backend::HostBuffer<Backend, Index> material(
                particles.material, false);
            for (Size i = 0; i < n; ++i) {
                if (material[i] == material_boundary) continue;
                Vec3 next = position[i] + smoothed[i];
                for (int axis = 0; axis < dimension; ++axis) {
                    if (!domain.axis_active(axis)) continue;
                    const Real lower =
                        (axis == 0 ? domain.lower.x
                                   : axis == 1 ? domain.lower.y
                                               : domain.lower.z) +
                        wall_margin;
                    const Real upper =
                        (axis == 0 ? domain.upper.x
                                   : axis == 1 ? domain.upper.y
                                               : domain.upper.z) -
                        wall_margin;
                    if (axis == 0) {
                        next.x = std::max(lower, std::min(upper, next.x));
                    } else if (axis == 1) {
                        next.y = std::max(lower, std::min(upper, next.y));
                    } else {
                        next.z = std::max(lower, std::min(upper, next.z));
                    }
                }
                const Vec3 moved = next - position[i];
                position[i] = next;
                const Real length = norm(moved);
                if (length > residual) residual = length;
            }
        }

        result.iterations = iteration + 1;
        result.residual = residual;
        if (residual < tolerance) break;
    }
    return result;
}

} // namespace preprocess
} // namespace sph