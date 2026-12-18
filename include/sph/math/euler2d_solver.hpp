#pragma once

#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/math/euler1d_solver.hpp"

namespace sph {
namespace math {

enum class Splitting { Lie, Strang };

struct PrimitiveState2D {
    Real density;
    Real velocity_x;
    Real velocity_y;
    Real pressure;
};

// Two-dimensional Euler prototype using directional splitting: each x-row and
// y-column is advanced with the validated one-dimensional WENO/HLLC solver.
// The transverse velocity is passive during a sweep.
class Euler2dSolver {
public:
    Euler2dSolver(int nx, int ny, Real length_x, Real length_y,
                  Real gamma = Real(1.4), EulerFlux flux = EulerFlux::Hllc,
                  EulerBoundary boundary = EulerBoundary::Transmissive,
                  Splitting splitting = Splitting::Lie,
                  EulerReconstruction reconstruction = EulerReconstruction::Weno5,
                  FluxLimiter limiter = FluxLimiter::Minmod)
        : nx_(nx), ny_(ny), lx_(length_x), ly_(length_y), gamma_(gamma),
          flux_(flux), boundary_(boundary), splitting_(splitting),
          reconstruction_(reconstruction), limiter_(limiter),
          cells_(static_cast<std::size_t>(nx * ny)) {
        if (nx < 8 || ny < 8)
            throw std::invalid_argument("Euler2dSolver needs at least 8 cells per axis");
        if (!(length_x > Real(0)) || !(length_y > Real(0)))
            throw std::invalid_argument("Euler2dSolver lengths must be positive");
        if (!(gamma > Real(1)))
            throw std::invalid_argument("Euler2dSolver gamma must exceed one");
    }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    Real dx() const { return lx_ / static_cast<Real>(nx_); }
    Real dy() const { return ly_ / static_cast<Real>(ny_); }
    Splitting splitting() const { return splitting_; }
    void set_splitting(Splitting value) { splitting_ = value; }
    EulerReconstruction reconstruction() const { return reconstruction_; }
    void set_reconstruction(EulerReconstruction value) { reconstruction_ = value; }
    FluxLimiter limiter() const { return limiter_; }
    void set_limiter(FluxLimiter value) { limiter_ = value; }

    PrimitiveState2D primitive(int i, int j) const {
        return cells_[index(i, j)];
    }

    void set_primitive(int i, int j, const PrimitiveState2D& value) {
        cells_[index(i, j)] = value;
    }

    void step(Real dt, bool high_order = true) {
        if (!(dt > Real(0)))
            throw std::invalid_argument("Euler2dSolver dt must be positive");
        if (splitting_ == Splitting::Strang) {
            sweep_x(Real(0.5) * dt, high_order);
            sweep_y(dt, high_order);
            sweep_x(Real(0.5) * dt, high_order);
        } else {
            sweep_x(dt, high_order);
            sweep_y(dt, high_order);
        }
    }

private:
    std::size_t index(int i, int j) const {
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_) +
               static_cast<std::size_t>(i);
    }

    void sweep_x(Real dt, bool high_order) {
        for (int j = 0; j < ny_; ++j) {
            Euler1dSolver line(nx_, lx_, gamma_, flux_, boundary_,
                              reconstruction_, limiter_);
            for (int i = 0; i < nx_; ++i) {
                const PrimitiveState2D& cell = cells_[index(i, j)];
                PrimitiveState state;
                state.density = cell.density;
                state.velocity = cell.velocity_x;
                state.pressure =
                    cell.pressure + Real(0.5) * (gamma_ - Real(1)) *
                                        cell.density * cell.velocity_y *
                                        cell.velocity_y;
                line.set_primitive(i, state);
            }
            line.step(dt, high_order);
            for (int i = 0; i < nx_; ++i) {
                PrimitiveState2D& cell = cells_[index(i, j)];
                const PrimitiveState state = line.primitive(i);
                cell.density = state.density;
                cell.velocity_x = state.velocity;
                cell.pressure =
                    state.pressure - Real(0.5) * (gamma_ - Real(1)) *
                                        state.density * cell.velocity_y *
                                        cell.velocity_y;
                if (cell.pressure < Real(1e-12)) cell.pressure = Real(1e-12);
            }
        }
    }

    void sweep_y(Real dt, bool high_order) {
        for (int i = 0; i < nx_; ++i) {
            Euler1dSolver line(ny_, ly_, gamma_, flux_, boundary_,
                              reconstruction_, limiter_);
            for (int j = 0; j < ny_; ++j) {
                const PrimitiveState2D& cell = cells_[index(i, j)];
                PrimitiveState state;
                state.density = cell.density;
                state.velocity = cell.velocity_y;
                state.pressure =
                    cell.pressure + Real(0.5) * (gamma_ - Real(1)) *
                                        cell.density * cell.velocity_x *
                                        cell.velocity_x;
                line.set_primitive(j, state);
            }
            line.step(dt, high_order);
            for (int j = 0; j < ny_; ++j) {
                PrimitiveState2D& cell = cells_[index(i, j)];
                const PrimitiveState state = line.primitive(j);
                cell.density = state.density;
                cell.velocity_y = state.velocity;
                cell.pressure =
                    state.pressure - Real(0.5) * (gamma_ - Real(1)) *
                                        state.density * cell.velocity_x *
                                        cell.velocity_x;
                if (cell.pressure < Real(1e-12)) cell.pressure = Real(1e-12);
            }
        }
    }

    int nx_;
    int ny_;
    Real lx_;
    Real ly_;
    Real gamma_;
    EulerFlux flux_;
    EulerBoundary boundary_;
    Splitting splitting_;
    EulerReconstruction reconstruction_;
    FluxLimiter limiter_;
    std::vector<PrimitiveState2D> cells_;
};

} // namespace math
} // namespace sph
