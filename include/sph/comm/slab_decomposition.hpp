#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"

namespace sph {
namespace comm {

// Host-only description of a one-dimensional slab decomposition along x.
// Ranks are ordered from the lower x boundary to the upper x boundary.
struct SlabBounds {
    Real lower;
    Real upper;
};

inline int owner_rank(Real x, Real domain_lo, Real domain_hi, int size) {
    if (size <= 0) return -1;
    if (!(domain_hi > domain_lo)) return 0;

    // Clamp out-of-domain and non-finite coordinates into the valid range.
    if (!(x >= domain_lo)) x = domain_lo;
    if (x >= domain_hi) return size - 1;

    const Real fraction = (x - domain_lo) / (domain_hi - domain_lo);
    int rank = static_cast<int>(fraction * static_cast<Real>(size));
    if (rank < 0) rank = 0;
    if (rank >= size) rank = size - 1;
    return rank;
}

inline int owner_rank(Real x, Real domain_lo, Real domain_hi, int size, bool periodic) {
    if (!periodic || !(domain_hi > domain_lo)) {
        return owner_rank(x, domain_lo, domain_hi, size);
    }

    const Real width = domain_hi - domain_lo;
    Real wrapped = std::fmod(x - domain_lo, width);
    if (wrapped < Real(0)) wrapped += width;
    return owner_rank(domain_lo + wrapped, domain_lo, domain_hi, size);
}

inline SlabBounds slab_bounds(int rank, Real domain_lo, Real domain_hi, int size) {
    if (size <= 0 || rank < 0 || rank >= size) {
        return SlabBounds{domain_lo, domain_lo};
    }

    const Real width = (domain_hi - domain_lo) / static_cast<Real>(size);
    const Real lower = domain_lo + width * static_cast<Real>(rank);
    const Real upper = rank + 1 == size
                           ? domain_hi
                           : domain_lo + width * static_cast<Real>(rank + 1);
    return SlabBounds{lower, upper};
}

inline void slab_bounds(int rank, Real domain_lo, Real domain_hi, int size,
                        Real& lower, Real& upper) {
    const SlabBounds bounds = slab_bounds(rank, domain_lo, domain_hi, size);
    lower = bounds.lower;
    upper = bounds.upper;
}

// -1 is the MPI_PROC_NULL-style "no neighbor" value.
inline int lower_neighbor(int rank, int size, bool periodic = false) {
    if (size <= 0 || rank < 0 || rank >= size) return -1;
    if (rank > 0) return rank - 1;
    return periodic ? size - 1 : -1;
}

inline int upper_neighbor(int rank, int size, bool periodic = false) {
    if (size <= 0 || rank < 0 || rank >= size) return -1;
    if (rank + 1 < size) return rank + 1;
    return periodic ? 0 : -1;
}

// Small value object for callers that prefer to keep the decomposition
// parameters together.  The free functions above remain the primitive API.
class SlabDecomposition {
public:
    SlabDecomposition(Real domain_lo, Real domain_hi, int size, bool periodic = false)
        : domain_lo_(domain_lo), domain_hi_(domain_hi), size_(size),
          periodic_(periodic), boundaries_() {}

    // Arbitrary (usually load-balanced) slab boundaries.  boundaries.size()
    // must be size + 1 and strictly increasing.
    explicit SlabDecomposition(const std::vector<Real>& boundaries,
                               bool periodic = false)
        : domain_lo_(boundaries.empty() ? Real(0) : boundaries.front()),
          domain_hi_(boundaries.empty() ? Real(0) : boundaries.back()),
          size_(boundaries.empty() ? 0 : static_cast<int>(boundaries.size()) - 1),
          periodic_(periodic),
          boundaries_(boundaries) {
        for (Size i = 1; i < boundaries_.size(); ++i) {
            if (!(boundaries_[i] > boundaries_[i - 1])) {
                throw std::invalid_argument(
                    "slab boundaries must be strictly increasing");
            }
        }
    }

    int owner_rank(Real x) const {
        if (boundaries_.empty()) {
            return comm::owner_rank(x, domain_lo_, domain_hi_, size_, periodic_);
        }
        if (size_ <= 0) return -1;

        Real q = x;
        if (periodic_ && domain_hi_ > domain_lo_) {
            const Real width = domain_hi_ - domain_lo_;
            q = std::fmod(q - domain_lo_, width);
            if (q < Real(0)) q += width;
            q += domain_lo_;
        }
        if (!(q >= domain_lo_)) q = domain_lo_;
        if (q >= domain_hi_) return size_ - 1;

        const std::vector<Real>::const_iterator it =
            std::upper_bound(boundaries_.begin(), boundaries_.end(), q);
        int rank = static_cast<int>(it - boundaries_.begin()) - 1;
        if (rank < 0) rank = 0;
        if (rank >= size_) rank = size_ - 1;
        return rank;
    }

    SlabBounds bounds(int rank) const {
        if (boundaries_.empty()) {
            return slab_bounds(rank, domain_lo_, domain_hi_, size_);
        }
        if (rank < 0 || rank >= size_) {
            return SlabBounds{domain_lo_, domain_lo_};
        }
        return SlabBounds{boundaries_[static_cast<Size>(rank)],
                          boundaries_[static_cast<Size>(rank) + 1]};
    }

    void bounds(int rank, Real& lower, Real& upper) const {
        const SlabBounds b = bounds(rank);
        lower = b.lower;
        upper = b.upper;
    }

    int lower_neighbor(int rank) const {
        return comm::lower_neighbor(rank, size_, periodic_);
    }

    int upper_neighbor(int rank) const {
        return comm::upper_neighbor(rank, size_, periodic_);
    }

    Real domain_lo() const { return domain_lo_; }
    Real domain_hi() const { return domain_hi_; }
    int size() const { return size_; }
    bool periodic() const { return periodic_; }

    std::vector<Real> boundaries() const {
        if (!boundaries_.empty()) return boundaries_;
        std::vector<Real> result(static_cast<Size>(size_) + 1);
        for (int rank = 0; rank <= size_; ++rank) {
            result[static_cast<Size>(rank)] = bounds(rank).lower;
        }
        if (!result.empty()) result.back() = domain_hi_;
        return result;
    }

private:
    Real domain_lo_;
    Real domain_hi_;
    int size_;
    bool periodic_;
    std::vector<Real> boundaries_;
};
} // namespace comm
} // namespace sph
