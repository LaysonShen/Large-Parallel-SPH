#pragma once

#include <cmath>
#include <string>

#include "sph/core/types.hpp"

namespace sph {

enum class UnitSystem {
    SI,
    Imperial
};

inline UnitSystem parse_unit_system(const std::string& value) {
    return value == "imperial" || value == "english" || value == "us"
               ? UnitSystem::Imperial
               : UnitSystem::SI;
}

inline const char* unit_system_name(UnitSystem units) {
    return units == UnitSystem::Imperial ? "imperial" : "si";
}

inline Real to_si_length(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial ? value * Real(0.3048) : value;
}

inline Real to_si_velocity(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial ? value * Real(0.3048) : value;
}

inline Real to_si_acceleration(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial ? value * Real(0.3048) : value;
}

inline Real to_si_density(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value * Real(515.3788183931963)
               : value;
}

// Imperial pressure is in pound-force per square foot (psf).
inline Real to_si_pressure(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value * Real(47.88025898033584)
               : value;
}

// Imperial kinematic viscosity is ft^2/s.
inline Real to_si_kinematic_viscosity(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value * Real(0.09290304)
               : value;
}

inline Real from_si_length(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial ? value / Real(0.3048) : value;
}

inline Real from_si_velocity(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial ? value / Real(0.3048) : value;
}

inline Real from_si_acceleration(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial ? value / Real(0.3048) : value;
}

inline Real from_si_density(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value / Real(515.3788183931963)
               : value;
}

inline Real from_si_pressure(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value / Real(47.88025898033584)
               : value;
}

inline Real from_si_kinematic_viscosity(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value / Real(0.09290304)
               : value;
}

// SI force is in newtons; imperial force is in pound-force.
inline Real from_si_force(Real value, UnitSystem units) {
    return units == UnitSystem::Imperial
               ? value / Real(4.4482216152605)
               : value;
}
// Reference values used to make a problem non-dimensional before solving and
// to restore the original dimensions when writing results.
struct ReferenceScales {
    Real length;
    Real velocity;
    Real density;

    ReferenceScales()
        : length(Real(1)), velocity(Real(1)), density(Real(1)) {}
    ReferenceScales(Real length_, Real velocity_, Real density_)
        : length(length_), velocity(velocity_), density(density_) {}

    Real time() const { return length / velocity; }
    Real pressure() const { return density * velocity * velocity; }
    Real kinematic_viscosity() const { return length * velocity; }
    Real acceleration() const { return velocity * velocity / length; }
    Real force(int dimension) const {
        Real scale = density * velocity * velocity;
        for (int axis = 1; axis < dimension; ++axis) scale *= length;
        return scale;
    }

    Real nondimensional_length(Real value) const { return value / length; }
    Real dimensional_length(Real value) const { return value * length; }
    Real nondimensional_velocity(Real value) const { return value / velocity; }
    Real dimensional_velocity(Real value) const { return value * velocity; }
    Real nondimensional_density(Real value) const { return value / density; }
    Real dimensional_density(Real value) const { return value * density; }
    Real nondimensional_time(Real value) const { return value / time(); }
    Real dimensional_time(Real value) const { return value * time(); }
    Real nondimensional_pressure(Real value) const {
        return value / pressure();
    }
    Real dimensional_pressure(Real value) const {
        return value * pressure();
    }
    Real nondimensional_kinematic_viscosity(Real value) const {
        return value / kinematic_viscosity();
    }
    Real dimensional_kinematic_viscosity(Real value) const {
        return value * kinematic_viscosity();
    }
    Real nondimensional_acceleration(Real value) const {
        return value / acceleration();
    }
    Real dimensional_acceleration(Real value) const {
        return value * acceleration();
    }
    Real nondimensional_force(Real value, int dimension) const {
        return value / force(dimension);
    }
    Real dimensional_force(Real value, int dimension) const {
        return value * force(dimension);
    }
};

} // namespace sph