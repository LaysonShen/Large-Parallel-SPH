#pragma once

#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"

namespace sph {
namespace turbulence {

// LES filter width for SPH: never narrower than the kernel support, because
// the interpolation stencil itself already averages over that radius.  A
// non-positive request falls back to the support radius.
SPH_HD inline Real les_filter_width(Real requested, Real support_radius) {
    if (!(requested > Real(0))) return support_radius;
    return requested > support_radius ? requested : support_radius;
}

} // namespace turbulence
} // namespace sph
