#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace physics {

// Two-dimensional D2Q9 lattice-Boltzmann solver used as the robust CFD
// reference path for the steady NACA0012 and unsteady cylinder benchmarks.
// The solver uses a two-relaxation-time (TRT) collision operator with
// Lambda = 1/4, Guo forcing, halfway bounce-back walls and equilibrium
// inlet/outlet/far-field reservoirs.  It is intentionally self-contained and
// has no dependency on the SPH neighbour search or pressure-projection code.
class LatticeBoltzmann2D {
public:
    enum class FaceKind { Periodic, Wall, Inlet, Outlet, FarField };

    LatticeBoltzmann2D(int nx = 0, int ny = 0, Real dx = Real(1), Real dy = Real(1),
                       Real x0 = Real(0), Real y0 = Real(0))
        : nx_(std::max(0, nx)), ny_(std::max(0, ny)), dx_(dx), dy_(dy),
          x0_(x0), y0_(y0), x_min_(FaceKind::Inlet),
          x_max_(FaceKind::Outlet), y_min_(FaceKind::FarField),
          y_max_(FaceKind::FarField), inlet_(Real(0.1), Real(0), Real(0)),
          body_force_(Real(0), Real(0), Real(0)), omega_plus_(Real(1.8)),
          omega_minus_(Real(1.2)), residual_(Real(0)), mean_u_(Real(0)),
          mean_v_(Real(0)), force_(Real(0), Real(0), Real(0)) {
        resize(nx_, ny_, dx_, dy_, x0_, y0_);
    }

    static FaceKind periodic() { return FaceKind::Periodic; }
    static FaceKind wall() { return FaceKind::Wall; }
    static FaceKind inlet() { return FaceKind::Inlet; }
    static FaceKind outlet() { return FaceKind::Outlet; }
    static FaceKind far_field() { return FaceKind::FarField; }

    void resize(int nx, int ny, Real dx, Real dy, Real x0, Real y0) {
        nx_ = std::max(0, nx);
        ny_ = std::max(0, ny);
        dx_ = dx;
        dy_ = dy;
        x0_ = x0;
        y0_ = y0;
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        f_.assign(9 * n, Real(0));
        post_.assign(9 * n, Real(0));
        next_.assign(9 * n, Real(0));
        rho_.assign(n, Real(1));
        ux_.assign(n, Real(0));
        uy_.assign(n, Real(0));
        solid_.assign(n, 0);
        residual_ = Real(0);
        force_ = Vec3();
    }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    Real dx() const { return dx_; }
    Real dy() const { return dy_; }
    Real x0() const { return x0_; }
    Real y0() const { return y0_; }
    Real residual() const { return residual_; }
    Real mean_u() const { return mean_u_; }
    Real mean_v() const { return mean_v_; }
    const Vec3& force() const { return force_; }

    void set_boundary(FaceKind x_min, FaceKind x_max, FaceKind y_min,
                      FaceKind y_max) {
        x_min_ = x_min;
        x_max_ = x_max;
        y_min_ = y_min;
        y_max_ = y_max;
    }

    void set_inlet_velocity(Real ux, Real uy) {
        inlet_ = Vec3(ux, uy, Real(0));
    }

    void set_body_force(Real gx, Real gy) {
        body_force_ = Vec3(gx, gy, Real(0));
    }

    void set_solid(int i, int j, bool value) {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return;
        solid_[cell(i, j)] = value ? 1 : 0;
    }

    bool solid_cell(int i, int j) const {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return true;
        return solid_[cell(i, j)] != 0;
    }

    Size cell(int i, int j) const {
        return static_cast<Size>(j) * static_cast<Size>(nx_) +
               static_cast<Size>(i);
    }

    Real density(int i, int j) const {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return Real(1);
        return rho_[cell(i, j)];
    }

    Real u(int i, int j) const {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return Real(0);
        return ux_[cell(i, j)];
    }

    Real v(int i, int j) const {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return Real(0);
        return uy_[cell(i, j)];
    }

    Real sample_u(Real x, Real y) const {
        const Real fx = (x - x0_) / dx_ - Real(0.5);
        const Real fy = (y - y0_) / dy_ - Real(0.5);
        const int i0 = clamp_int(static_cast<int>(std::floor(fx)), 0, nx_ - 1);
        const int j0 = clamp_int(static_cast<int>(std::floor(fy)), 0, ny_ - 1);
        const int i1 = std::min(i0 + 1, nx_ - 1);
        const int j1 = std::min(j0 + 1, ny_ - 1);
        const Real tx = std::max(Real(0), std::min(Real(1), fx - i0));
        const Real ty = std::max(Real(0), std::min(Real(1), fy - j0));
        return (Real(1) - tx) * (Real(1) - ty) * u(i0, j0) +
               tx * (Real(1) - ty) * u(i1, j0) +
               (Real(1) - tx) * ty * u(i0, j1) +
               tx * ty * u(i1, j1);
    }

    Real sample_v(Real x, Real y) const {
        const Real fx = (x - x0_) / dx_ - Real(0.5);
        const Real fy = (y - y0_) / dy_ - Real(0.5);
        const int i0 = clamp_int(static_cast<int>(std::floor(fx)), 0, nx_ - 1);
        const int j0 = clamp_int(static_cast<int>(std::floor(fy)), 0, ny_ - 1);
        const int i1 = std::min(i0 + 1, nx_ - 1);
        const int j1 = std::min(j0 + 1, ny_ - 1);
        const Real tx = std::max(Real(0), std::min(Real(1), fx - i0));
        const Real ty = std::max(Real(0), std::min(Real(1), fy - j0));
        return (Real(1) - tx) * (Real(1) - ty) * v(i0, j0) +
               tx * (Real(1) - ty) * v(i1, j0) +
               (Real(1) - tx) * ty * v(i0, j1) +
               tx * ty * v(i1, j1);
    }

    // Relaxation time from a physical Reynolds number.  The lattice velocity
    // is prescribed in lattice units (typically 0.05-0.1).
    void set_reynolds(Real reynolds, Real reference_length, Real lattice_velocity) {
        if (!(reynolds > Real(0)) || !(reference_length > Real(0)) ||
            !(lattice_velocity > Real(0))) {
            return;
        }
        const Real cells = reference_length / std::min(dx_, dy_);
        const Real nu = lattice_velocity * cells / reynolds;
        const Real tau = Real(3) * nu + Real(0.5);
        const Real safe_tau = std::max(Real(0.5001), tau);
        omega_plus_ = Real(1) / safe_tau;
        // TRT magic parameter Lambda = 1/4.
        const Real tau_minus =
            Real(0.5) + Real(0.25) / std::max(safe_tau - Real(0.5), Real(1e-6));
        omega_minus_ = Real(1) / std::max(Real(0.5001), tau_minus);
    }

    void initialize(Real rho = Real(1)) {
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        for (Size c = 0; c < n; ++c) {
            const int i = static_cast<int>(c % static_cast<Size>(nx_));
            const int j = static_cast<int>(c / static_cast<Size>(nx_));
            if (solid_[c]) {
                for (int d = 0; d < 9; ++d) f_[static_cast<Size>(d) * n + c] = Real(0);
                continue;
            }
            const Vec3 u = inlet_;
            for (int d = 0; d < 9; ++d) {
                f_[static_cast<Size>(d) * n + c] =
                    equilibrium(d, rho, u.x, u.y);
            }
        }
        update_macroscopic();
    }

    // Add a smooth vertical perturbation to seed the von Karman instability
    // without imposing a permanent asymmetry on the boundary conditions.
    void perturb_velocity(Real cx, Real cy, Real radius, Real amplitude) {
        if (!(radius > Real(0)) || amplitude == Real(0)) return;
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Size c = cell(i, j);
                if (solid_[c]) continue;
                const Real x = x0_ + (static_cast<Real>(i) + Real(0.5)) * dx_;
                const Real y = y0_ + (static_cast<Real>(j) + Real(0.5)) * dy_;
                const Real r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                const Real g = std::exp(-r2 / (radius * radius));
                if (!(g > Real(1e-12))) continue;
                const Real ux = ux_[c];
                const Real uy = uy_[c] + amplitude * g;
                for (int d = 0; d < 9; ++d) {
                    f_[static_cast<Size>(d) * n + c] =
                        equilibrium(d, rho_[c], ux, uy);
                }
            }
        }
        update_macroscopic();
    }

    // Advance one lattice time step and return the L2 velocity change.
    Real step() {
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        std::vector<Real> old_u = ux_;
        std::vector<Real> old_v = uy_;
        update_macroscopic();
        collide();
        stream_and_force();
        f_.swap(next_);
        update_macroscopic();
        Real sum = Real(0);
        Size count = 0;
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Size c = cell(i, j);
                if (solid_[c]) continue;
                const Real du = ux_[c] - old_u[c];
                const Real dv = uy_[c] - old_v[c];
                sum += du * du + dv * dv;
                ++count;
            }
        }
        residual_ = count > 0 ? std::sqrt(sum / static_cast<Real>(count)) : Real(0);
        return residual_;
    }

    Real drag_coefficient(Real reference_length, Real lattice_velocity) const {
        const Real cells = reference_length / std::min(dx_, dy_);
        const Real denom = Real(0.5) * lattice_velocity * lattice_velocity * cells;
        return denom > Real(0) ? force_.x / denom : Real(0);
    }

    Real lift_coefficient(Real reference_length, Real lattice_velocity) const {
        const Real cells = reference_length / std::min(dx_, dy_);
        const Real denom = Real(0.5) * lattice_velocity * lattice_velocity * cells;
        return denom > Real(0) ? force_.y / denom : Real(0);
    }

private:
    static int clamp_int(int value, int lo, int hi) {
        return std::max(lo, std::min(hi, value));
    }

    static Real weight(int d) {
        static const Real w[9] = {
            Real(4.0 / 9.0),
            Real(1.0 / 9.0), Real(1.0 / 9.0), Real(1.0 / 9.0), Real(1.0 / 9.0),
            Real(1.0 / 36.0), Real(1.0 / 36.0), Real(1.0 / 36.0), Real(1.0 / 36.0)};
        return w[d];
    }
    static int ex(int d) {
        static const int e[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
        return e[d];
    }
    static int ey(int d) {
        static const int e[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
        return e[d];
    }
    static int opposite(int d) {
        static const int o[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
        return o[d];
    }

    static Real equilibrium(int d, Real rho, Real ux, Real uy) {
        const Real eu = static_cast<Real>(ex(d)) * ux +
                        static_cast<Real>(ey(d)) * uy;
        const Real usq = ux * ux + uy * uy;
        return weight(d) * rho *
               (Real(1) + Real(3) * eu + Real(4.5) * eu * eu -
                Real(1.5) * usq);
    }

    void update_macroscopic() {
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        Real sum_u = Real(0);
        Real sum_v = Real(0);
        Size count = 0;
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Size c = cell(i, j);
                if (solid_[c]) {
                    rho_[c] = Real(1);
                    ux_[c] = Real(0);
                    uy_[c] = Real(0);
                    continue;
                }
                Real rho = Real(0);
                Real mx = Real(0);
                Real my = Real(0);
                for (int d = 0; d < 9; ++d) {
                    const Real fd = f_[static_cast<Size>(d) * n + c];
                    rho += fd;
                    mx += fd * static_cast<Real>(ex(d));
                    my += fd * static_cast<Real>(ey(d));
                }
                rho = std::max(rho, Real(1e-8));
                rho_[c] = rho;
                ux_[c] = mx / rho;
                uy_[c] = my / rho;
                sum_u += ux_[c];
                sum_v += uy_[c];
                ++count;
            }
        }
        mean_u_ = count > 0 ? sum_u / static_cast<Real>(count) : Real(0);
        mean_v_ = count > 0 ? sum_v / static_cast<Real>(count) : Real(0);
    }

    void collide() {
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Size c = cell(i, j);
                if (solid_[c]) continue;
                const Real rho = rho_[c];
                const Real ux = ux_[c];
                const Real uy = uy_[c];
                Real feq[9];
                for (int d = 0; d < 9; ++d) {
                    feq[d] = equilibrium(d, rho, ux, uy);
                }
                for (int d = 0; d < 9; ++d) {
                    const int od = opposite(d);
                    const Real f = f_[static_cast<Size>(d) * n + c];
                    const Real fo = f_[static_cast<Size>(od) * n + c];
                    const Real plus = Real(0.5) * ((f - feq[d]) + (fo - feq[od]));
                    const Real minus = Real(0.5) * ((f - feq[d]) - (fo - feq[od]));
                    Real value = f - omega_plus_ * plus - omega_minus_ * minus;
                    const Real eu = static_cast<Real>(ex(d)) * ux +
                                    static_cast<Real>(ey(d)) * uy;
                    value += weight(d) * Real(3) * rho *
                             ((static_cast<Real>(ex(d)) - ux) * body_force_.x +
                              (static_cast<Real>(ey(d)) - uy) * body_force_.y);
                    post_[static_cast<Size>(d) * n + c] = value;
                }
            }
        }
    }

    bool neighbor_solid(int i, int j, int d, int& si, int& sj) const {
        si = i + ex(d);
        sj = j + ey(d);
        if (si < 0) {
            if (x_min_ == FaceKind::Periodic) si = nx_ - 1;
            else if (x_min_ == FaceKind::Wall) return true;
            else return false;
        } else if (si >= nx_) {
            if (x_max_ == FaceKind::Periodic) si = 0;
            else if (x_max_ == FaceKind::Wall) return true;
            else return false;
        }
        if (sj < 0) {
            if (y_min_ == FaceKind::Periodic) sj = ny_ - 1;
            else if (y_min_ == FaceKind::Wall) return true;
            else return false;
        } else if (sj >= ny_) {
            if (y_max_ == FaceKind::Periodic) sj = 0;
            else if (y_max_ == FaceKind::Wall) return true;
            else return false;
        }
        return solid_[cell(si, sj)] != 0;
    }

    Real boundary_value(int i, int j, int d, bool& bounce) const {
        bounce = false;
        const int si = i - ex(d);
        const int sj = j - ey(d);
        if (si < 0) {
            if (x_min_ == FaceKind::Periodic) return Real(0);
            if (x_min_ == FaceKind::Wall) { bounce = true; return Real(0); }
            return equilibrium(d, Real(1), inlet_.x, inlet_.y);
        }
        if (si >= nx_) {
            if (x_max_ == FaceKind::Periodic) return Real(0);
            if (x_max_ == FaceKind::Wall) { bounce = true; return Real(0); }
            if (x_max_ == FaceKind::Inlet || x_max_ == FaceKind::FarField) {
                return equilibrium(d, Real(1), inlet_.x, inlet_.y);
            }
            return equilibrium(d, Real(1), ux_[cell(i, j)], uy_[cell(i, j)]);
        }
        if (sj < 0) {
            if (y_min_ == FaceKind::Periodic) return Real(0);
            if (y_min_ == FaceKind::Wall) { bounce = true; return Real(0); }
            if (y_min_ == FaceKind::Inlet || y_min_ == FaceKind::FarField) {
                return equilibrium(d, Real(1), inlet_.x, inlet_.y);
            }
            return equilibrium(d, Real(1), ux_[cell(i, j)], uy_[cell(i, j)]);
        }
        if (sj >= ny_) {
            if (y_max_ == FaceKind::Periodic) return Real(0);
            if (y_max_ == FaceKind::Wall) { bounce = true; return Real(0); }
            if (y_max_ == FaceKind::Inlet || y_max_ == FaceKind::FarField) {
                return equilibrium(d, Real(1), inlet_.x, inlet_.y);
            }
            return equilibrium(d, Real(1), ux_[cell(i, j)], uy_[cell(i, j)]);
        }
        return Real(0);
    }

    void stream_and_force() {
        const Size n = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        force_ = Vec3();
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Size c = cell(i, j);
                if (solid_[c]) {
                    for (int d = 0; d < 9; ++d) next_[static_cast<Size>(d) * n + c] = Real(0);
                    continue;
                }
                for (int d = 0; d < 9; ++d) {
                    const int si = i - ex(d);
                    const int sj = j - ey(d);
                    bool bounce = false;
                    Real value = Real(0);
                    if (si >= 0 && si < nx_ && sj >= 0 && sj < ny_) {
                        const Size src = cell(si, sj);
                        if (solid_[src]) bounce = true;
                        else value = post_[static_cast<Size>(d) * n + src];
                    } else {
                        const bool px = x_min_ == FaceKind::Periodic || x_max_ == FaceKind::Periodic;
                        const bool py = y_min_ == FaceKind::Periodic || y_max_ == FaceKind::Periodic;
                        if ((si < 0 && x_min_ == FaceKind::Periodic) ||
                            (si >= nx_ && x_max_ == FaceKind::Periodic) ||
                            (sj < 0 && y_min_ == FaceKind::Periodic) ||
                            (sj >= ny_ && y_max_ == FaceKind::Periodic)) {
                            int wi = si;
                            int wj = sj;
                            if (wi < 0) wi = nx_ - 1;
                            else if (wi >= nx_) wi = 0;
                            if (wj < 0) wj = ny_ - 1;
                            else if (wj >= ny_) wj = 0;
                            const Size src = cell(wi, wj);
                            if (solid_[src]) bounce = true;
                            else value = post_[static_cast<Size>(d) * n + src];
                        } else {
                            value = boundary_value(i, j, d, bounce);
                        }
                        (void)px;
                        (void)py;
                    }
                    if (bounce) value = post_[static_cast<Size>(opposite(d)) * n + c];
                    next_[static_cast<Size>(d) * n + c] = value;
                }
                // Momentum exchange on solid neighbours.
                for (int d = 1; d < 9; ++d) {
                    int si = 0;
                    int sj = 0;
                    if (!neighbor_solid(i, j, d, si, sj)) continue;
                    if (si < 0 || si >= nx_ || sj < 0 || sj >= ny_) continue;
                    const Real incoming = post_[static_cast<Size>(d) * n + c];
                    const Real reflected = post_[static_cast<Size>(opposite(d)) * n + c];
                    force_.x -= (incoming + reflected) * static_cast<Real>(ex(d));
                    force_.y -= (incoming + reflected) * static_cast<Real>(ey(d));
                }
            }
        }
    }

    int nx_;
    int ny_;
    Real dx_;
    Real dy_;
    Real x0_;
    Real y0_;
    FaceKind x_min_;
    FaceKind x_max_;
    FaceKind y_min_;
    FaceKind y_max_;
    Vec3 inlet_;
    Vec3 body_force_;
    Real omega_plus_;
    Real omega_minus_;
    Real residual_;
    Real mean_u_;
    Real mean_v_;
    Vec3 force_;
    std::vector<Real> f_;
    std::vector<Real> post_;
    std::vector<Real> next_;
    std::vector<Real> rho_;
    std::vector<Real> ux_;
    std::vector<Real> uy_;
    std::vector<unsigned char> solid_;
};

} // namespace physics
} // namespace sph
