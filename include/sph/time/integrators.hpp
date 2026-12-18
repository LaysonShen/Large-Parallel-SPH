#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#include "sph/core/types.hpp"

namespace sph {
namespace time {

enum class TimeIntegrator { SymplecticEuler, VelocityVerlet };

inline const char* time_integrator_name(TimeIntegrator integrator) {
    switch (integrator) {
    case TimeIntegrator::SymplecticEuler: return "symplectic-euler";
    case TimeIntegrator::VelocityVerlet: return "velocity-verlet";
    }
    return "symplectic-euler";
}

inline TimeIntegrator parse_time_integrator(const std::string& value) {
    if (value == "euler" || value == "symplectic-euler" ||
        value == "symplectic_euler") {
        return TimeIntegrator::SymplecticEuler;
    }
    if (value == "verlet" || value == "velocity-verlet" ||
        value == "velocity_verlet") {
        return TimeIntegrator::VelocityVerlet;
    }
    throw std::invalid_argument("unknown time integrator: " + value);
}

template <class State>
State axpy(Real a, const State& x, const State& y) {
    State result = x;
    for (std::size_t i = 0; i < x.size(); ++i) result[i] = a * x[i] + y[i];
    return result;
}

// SSP-RK2 / Heun for y' = f(t, y).
template <class State, class Function>
State rk2_step(const State& y, Real t, Real dt, Function f) {
    const State k1 = f(t, y);
    const State y1 = axpy(dt, k1, y);
    const State k2 = f(t + dt, y1);
    State result = y;
    for (std::size_t i = 0; i < y.size(); ++i) {
        result[i] = Real(0.5) * (y[i] + y1[i] + dt * k2[i]);
    }
    return result;
}

// Classical RK4 for y' = f(t, y).
template <class State, class Function>
State rk4_step(const State& y, Real t, Real dt, Function f) {
    const State k1 = f(t, y);
    const State k2 = f(t + Real(0.5) * dt, axpy(Real(0.5) * dt, k1, y));
    const State k3 = f(t + Real(0.5) * dt, axpy(Real(0.5) * dt, k2, y));
    const State k4 = f(t + dt, axpy(dt, k3, y));
    State result = y;
    for (std::size_t i = 0; i < y.size(); ++i) {
        result[i] = y[i] + dt / Real(6) *
                                (k1[i] + Real(2) * k2[i] +
                                 Real(2) * k3[i] + k4[i]);
    }
    return result;
}

// Velocity-Verlet for x'' = a(x).
template <class State, class Acceleration>
void verlet_step(State& x, State& v, Real dt, Acceleration acceleration) {
    const State a0 = acceleration(x);
    for (std::size_t i = 0; i < x.size(); ++i) {
        v[i] += Real(0.5) * dt * a0[i];
        x[i] += dt * v[i];
    }
    const State a1 = acceleration(x);
    for (std::size_t i = 0; i < x.size(); ++i) {
        v[i] += Real(0.5) * dt * a1[i];
    }
}

} // namespace time
} // namespace sph
