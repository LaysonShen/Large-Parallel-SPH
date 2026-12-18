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

    IndexView material; // material_fluid / material_boundary

    Size count = 0;

    void resize(Size n) {
        Backend::resize(position, n);
        Backend::resize(velocity, n);
        Backend::resize(acceleration, n);
        Backend::resize(mass, n);
        Backend::resize(density, n);
        Backend::resize(pressure, n);
        Backend::resize(material, n);
        count = n;
    }

    Size size() const { return count; }
};

} // namespace sph
