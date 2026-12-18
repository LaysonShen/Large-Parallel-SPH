#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sph/comm/comm.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace comm {
namespace slab_load_balance_detail {

inline Real clamp_value(Real value, Real lower, Real upper) {
    if (!(value >= lower)) return lower;
    if (value > upper) return upper;
    return value;
}

inline void sanitize_boundaries(std::vector<Real>& boundaries,
                                Real lower, Real upper) {
    if (boundaries.empty()) return;
    boundaries.front() = lower;
    boundaries.back() = upper;
    for (Size i = 1; i + 1 < boundaries.size(); ++i) {
        boundaries[i] = clamp_value(boundaries[i], lower, upper);
    }
    for (Size i = 1; i < boundaries.size(); ++i) {
        if (boundaries[i] < boundaries[i - 1]) {
            boundaries[i] = boundaries[i - 1];
        }
    }
    for (Size i = boundaries.size() - 1; i > 1; --i) {
        if (boundaries[i - 1] > boundaries[i]) {
            boundaries[i - 1] = boundaries[i];
        }
    }
}

inline std::vector<Real> original_boundaries(const SlabDecomposition& slabs,
                                             Real lower, Real upper) {
    const int count = slabs.size();
    if (count <= 0) return std::vector<Real>(1, lower);

    std::vector<Real> boundaries(static_cast<Size>(count) + 1, lower);
    for (int i = 0; i < count; ++i) {
        boundaries[static_cast<Size>(i)] = slabs.bounds(i).lower;
    }
    boundaries[static_cast<Size>(count)] = slabs.bounds(count - 1).upper;
    sanitize_boundaries(boundaries, lower, upper);
    return boundaries;
}

inline std::vector<Real> quantile_boundaries(const std::vector<Real>& histogram,
                                             Real lower, Real upper,
                                             int count, Real total) {
    const Size bins = histogram.size();
    std::vector<Real> cumulative(bins + 1, Real(0));
    for (Size i = 0; i < bins; ++i) {
        cumulative[i + 1] = cumulative[i] + histogram[i];
    }

    const Real width = upper - lower;
    std::vector<Real> boundaries(static_cast<Size>(count) + 1, lower);
    boundaries[static_cast<Size>(count)] = upper;

    for (int rank = 1; rank < count; ++rank) {
        const Real target = total * static_cast<Real>(rank) /
                            static_cast<Real>(count);
        const std::vector<Real>::const_iterator found =
            std::lower_bound(cumulative.begin(), cumulative.end(), target);
        const Size position = static_cast<Size>(found - cumulative.begin());
        if (position == 0) {
            boundaries[static_cast<Size>(rank)] = lower;
            continue;
        }
        if (position >= cumulative.size()) {
            boundaries[static_cast<Size>(rank)] = upper;
            continue;
        }

        const Size bin = position - 1;
        const Real before = cumulative[bin];
        const Real in_bin = histogram[bin];
        Real fraction = in_bin > Real(0)
                            ? (target - before) / in_bin
                            : Real(0);
        fraction = clamp_value(fraction, Real(0), Real(1));
        boundaries[static_cast<Size>(rank)] =
            lower + width * (static_cast<Real>(bin) + fraction) /
                        static_cast<Real>(bins);
    }
    return boundaries;
}

inline void enforce_min_slab_width(std::vector<Real>& boundaries,
                                   Real lower, Real upper,
                                   Real total_particles, int count) {
    if (count <= 1 || total_particles < static_cast<Real>(count)) return;

    const Real width = upper - lower;
    if (!(width > Real(0))) return;

    // A millionth of the domain is small enough not to perturb a meaningful
    // quantile, but large enough to keep slabs distinguishable in practice.
    const Real min_width = width * Real(1e-6);
    if (!(min_width > Real(0)) ||
        width < min_width * static_cast<Real>(count)) {
        return;
    }

    boundaries.front() = lower;
    boundaries.back() = upper;

    // Forward pass establishes the minimum gap; the backward pass pulls the
    // result back inside the domain while preserving every gap.
    for (int i = 1; i < count; ++i) {
        const Size index = static_cast<Size>(i);
        const Real minimum = boundaries[index - 1] + min_width;
        if (boundaries[index] < minimum) boundaries[index] = minimum;
    }
    for (int i = count - 1; i >= 1; --i) {
        const Size index = static_cast<Size>(i);
        const Real maximum = boundaries[index + 1] - min_width;
        if (boundaries[index] > maximum) boundaries[index] = maximum;
    }
}

} // namespace slab_load_balance_detail

// Computes slab boundaries at equal particle-count quantiles. The histogram
// is reduced on every rank, so every rank returns the same boundary vector.
inline std::vector<Real> compute_balanced_slab_boundaries(
    const Domain& domain,
    const SlabDecomposition& slabs,
    const Comm& comm,
    const std::vector<Vec3>& local_positions,
    Size bins = 256) {
    const Real lower = domain.lower.x;
    const Real upper = domain.upper.x;
    const int count = slabs.size();

    if (count <= 1 || bins == 0 || !(upper > lower)) {
        return slab_load_balance_detail::original_boundaries(
            slabs, lower, upper);
    }

    std::vector<Real> histogram(bins, Real(0));
    const Real width = upper - lower;
    for (Size i = 0; i < local_positions.size(); ++i) {
        const Real x = local_positions[i].x;
        if (!std::isfinite(x)) continue;

        Size bin = 0;
        if (x >= upper) {
            bin = bins - 1;
        } else if (x > lower) {
            const Real fraction = (x - lower) / width;
            bin = static_cast<Size>(fraction * static_cast<Real>(bins));
            if (bin >= bins) bin = bins - 1;
        }
        histogram[bin] += Real(1);
    }

    Real total = Real(0);
    for (Size i = 0; i < bins; ++i) {
        histogram[i] = comm.allreduce_sum(histogram[i]);
        total += histogram[i];
    }

    if (!(total > Real(0))) {
        return slab_load_balance_detail::original_boundaries(
            slabs, lower, upper);
    }

    std::vector<Real> boundaries =
        slab_load_balance_detail::quantile_boundaries(
            histogram, lower, upper, count, total);
    slab_load_balance_detail::enforce_min_slab_width(
        boundaries, lower, upper, total, count);
    slab_load_balance_detail::sanitize_boundaries(
        boundaries, lower, upper);
    return boundaries;
}

} // namespace comm
} // namespace sph
