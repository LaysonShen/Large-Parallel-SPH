#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/math/dg2d.hpp"

namespace sph {
namespace math {

// Particle/DG transfer for the 2D Cartesian DG prototype.  Particle values are
// averaged into the DG cell averages (higher modes are cleared), and DG fields
// are evaluated at particle positions.
inline void deposit_particles(Dg2DAdvection& dg,
                              const std::vector<Vec3>& positions,
                              const std::vector<Real>& values) {
    if (positions.size() != values.size()) {
        throw std::invalid_argument("particle/DG deposit size mismatch");
    }
    const Size cells = static_cast<Size>(dg.nx()) * static_cast<Size>(dg.ny());
    std::vector<Real> sums(cells, Real(0));
    std::vector<int> counts(cells, 0);
    for (Size p = 0; p < positions.size(); ++p) {
        int i = static_cast<int>(std::floor(positions[p].x / dg.dx()));
        int j = static_cast<int>(std::floor(positions[p].y / dg.dy()));
        i %= dg.nx();
        if (i < 0) i += dg.nx();
        j %= dg.ny();
        if (j < 0) j += dg.ny();
        const Size index = static_cast<Size>(j) * static_cast<Size>(dg.nx()) +
                           static_cast<Size>(i);
        sums[index] += values[p];
        ++counts[index];
    }
    for (int j = 0; j < dg.ny(); ++j) {
        for (int i = 0; i < dg.nx(); ++i) {
            const Size index = static_cast<Size>(j) * static_cast<Size>(dg.nx()) +
                               static_cast<Size>(i);
            for (int k = 0; k < dg.components(); ++k) dg.coefficient(i, j, k) = Real(0);
            if (counts[index] > 0) {
                dg.coefficient(i, j, 0) =
                    sums[index] / static_cast<Real>(counts[index]);
            }
        }
    }
}

inline std::vector<Real> interpolate_particles(
        const Dg2DAdvection& dg, const std::vector<Vec3>& positions) {
    std::vector<Real> result;
    result.reserve(positions.size());
    for (Size p = 0; p < positions.size(); ++p) {
        int i = static_cast<int>(std::floor(positions[p].x / dg.dx()));
        int j = static_cast<int>(std::floor(positions[p].y / dg.dy()));
        i %= dg.nx();
        if (i < 0) i += dg.nx();
        j %= dg.ny();
        if (j < 0) j += dg.ny();
        const Real center_x = (static_cast<Real>(i) + Real(0.5)) * dg.dx();
        const Real center_y = (static_cast<Real>(j) + Real(0.5)) * dg.dy();
        const Real xi = Real(2) * (positions[p].x - center_x) / dg.dx();
        const Real eta = Real(2) * (positions[p].y - center_y) / dg.dy();
        result.push_back(dg.evaluate(i, j, xi, eta));
    }
    return result;
}

} // namespace math
} // namespace sph
