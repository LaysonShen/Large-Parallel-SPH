#pragma once

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {

// Structure-of-arrays particle state.  Views are backend handles: copying a
// ParticleSet copies handles, not the underlying storage.
template <class Backend>
struct ParticleSet {
    using RealView = typename Backend::template View<Real>;
    using Vec3View = typename Backend::template View<Vec3>;
    using IndexView = typename Backend::template View<Index>;

    Vec3View position;
    Vec3View velocity;
    Vec3View acceleration;

    RealView mass;
    RealView density;
    RealView pressure;
    RealView turbulence_k;
    RealView turbulence_epsilon;
    RealView turbulence_omega;
    RealView turbulence_nu_tilde;

    IndexView material; // material_fluid / material_boundary

    // count is the total number of entries (owned + ghost); local_count is the
    // prefix that this rank owns. Ghost entries participate in neighbour
    // search and forces but are never integrated or written by their host.
    Size count = 0;
    Size local_count = 0;

    void resize(Size n) {
        Backend::resize(position, n);
        Backend::resize(velocity, n);
        Backend::resize(acceleration, n);
        Backend::resize(mass, n);
        Backend::resize(density, n);
        Backend::resize(pressure, n);
        Backend::resize(turbulence_k, n);
        Backend::resize(turbulence_epsilon, n);
        Backend::resize(turbulence_omega, n);
        Backend::resize(turbulence_nu_tilde, n);
        Backend::resize(material, n);
        Backend::fill(turbulence_k, Real(1e-6));
        Backend::fill(turbulence_epsilon, Real(1e-6));
        Backend::fill(turbulence_omega, Real(1));
        Backend::fill(turbulence_nu_tilde, Real(0));
        count = n;
        local_count = n;
    }

    Size size() const { return count; }
    Size local_size() const { return local_count; }
    bool is_ghost(Size i) const { return i >= local_count; }

    void set_local_count(Size n) { local_count = n < count ? n : count; }
};

} // namespace sph
