#pragma once

#include <cmath>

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
        : domain_lo_(domain_lo), domain_hi_(domain_hi), size_(size), periodic_(periodic) {}

    int owner_rank(Real x) const {
        return comm::owner_rank(x, domain_lo_, domain_hi_, size_, periodic_);
    }

    SlabBounds bounds(int rank) const {
        return slab_bounds(rank, domain_lo_, domain_hi_, size_);
    }

    void bounds(int rank, Real& lower, Real& upper) const {
        slab_bounds(rank, domain_lo_, domain_hi_, size_, lower, upper);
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

private:
    Real domain_lo_;
    Real domain_hi_;
    int size_;
    bool periodic_;
};

} // namespace comm
} // namespace sph
