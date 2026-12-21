#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace preprocess {

enum class RefinementVariable {
    Pressure,
    Mach,
    Density
};

struct RefinementCriterion {
    bool enabled;
    RefinementVariable variable;
    Real threshold;

    RefinementCriterion()
        : enabled(false), variable(RefinementVariable::Pressure),
          threshold(Real(0)) {}
};

inline const char* refinement_variable_name(RefinementVariable variable) {
    switch (variable) {
    case RefinementVariable::Pressure: return "pressure";
    case RefinementVariable::Mach: return "mach";
    case RefinementVariable::Density: return "density";
    }
    return "pressure";
}

inline RefinementVariable parse_refinement_variable(
        const std::string& value) {
    if (value == "mach") return RefinementVariable::Mach;
    if (value == "density") return RefinementVariable::Density;
    return RefinementVariable::Pressure;
}

// Marks fluid particles whose monitored quantity deviates from the local mean
// by more than criterion.threshold.  Pressure and density use the relative
// deviation from their fluid mean; Mach uses |u|/sound_speed.
template <class Backend>
std::vector<bool> refinement_flags(ParticleSet<Backend>& particles,
                                   const RefinementCriterion& criterion,
                                   Real sound_speed) {
    std::vector<bool> flags(particles.local_count, false);
    if (!criterion.enabled || !(criterion.threshold > Real(0))) return flags;

    backend::HostBuffer<Backend, Vec3> velocity(particles.velocity, false);
    backend::HostBuffer<Backend, Real> pressure(particles.pressure, false);
    backend::HostBuffer<Backend, Real> density(particles.density, false);
    backend::HostBuffer<Backend, Index> material(particles.material, false);

    Real pressure_sum = Real(0);
    Real density_sum = Real(0);
    Size fluid_count = 0;
    for (Size i = 0; i < particles.local_count; ++i) {
        if (material[i] == material_boundary) continue;
        pressure_sum += pressure[i];
        density_sum += density[i];
        ++fluid_count;
    }
    const Real pressure_mean =
        fluid_count > 0 ? pressure_sum / static_cast<Real>(fluid_count) : Real(0);
    const Real density_mean =
        fluid_count > 0 ? density_sum / static_cast<Real>(fluid_count) : Real(0);
    const Real speed_floor = std::max(sound_speed, Real(1e-12));

    for (Size i = 0; i < particles.local_count; ++i) {
        if (material[i] == material_boundary) continue;
        Real value = Real(0);
        switch (criterion.variable) {
        case RefinementVariable::Pressure:
            value = std::fabs(pressure[i] - pressure_mean) /
                    std::max(std::fabs(pressure_mean), Real(1e-12));
            break;
        case RefinementVariable::Density:
            value = std::fabs(density[i] - density_mean) /
                    std::max(std::fabs(density_mean), Real(1e-12));
            break;
        case RefinementVariable::Mach:
            value = norm(velocity[i]) / speed_floor;
            break;
        }
        flags[i] = value > criterion.threshold;
    }
    return flags;
}

} // namespace preprocess
} // namespace sph