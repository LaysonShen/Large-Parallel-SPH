#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/linalg/iterative_solver.hpp"
#include "sph/linalg/sparse_matrix.hpp"

namespace sph {
namespace physics {

// Compact 2D incompressible MAC solver used by the flow benchmarks.  Velocity
// lives on faces, pressure at cell centres.  Advection is semi-Lagrangian and
// viscosity is explicit, so the class is stable for benchmark-sized cells while
// keeping the projection identical to the particle-mesh path.
class GridFluid2D {
public:
    enum class FaceKind { Wall, Inlet, Outlet, FarField, Periodic };

    GridFluid2D(int nx = 0, int ny = 0, Real dx = Real(1), Real dy = Real(1),
                Real x0 = Real(0), Real y0 = Real(0))
        : nx_(nx), ny_(ny), dx_(dx), dy_(dy), x0_(x0), y0_(y0) {
        resize(nx, ny, dx, dy, x0, y0);
    }

    void resize(int nx, int ny, Real dx, Real dy, Real x0, Real y0) {
        nx_ = std::max(0, nx);
        ny_ = std::max(0, ny);
        dx_ = dx;
        dy_ = dy;
        x0_ = x0;
        y0_ = y0;
        u_.assign(static_cast<Size>(nx_ + 1) * static_cast<Size>(ny_), Real(0));
        v_.assign(static_cast<Size>(nx_) * static_cast<Size>(ny_ + 1), Real(0));
        p_.assign(static_cast<Size>(nx_) * static_cast<Size>(ny_), Real(0));
        solid_.assign(static_cast<Size>(nx_) * static_cast<Size>(ny_), 0);
        force_ = Vec3();
        moment_ = Vec3();
        max_divergence_ = Real(0);
    }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    Real dx() const { return dx_; }
    Real dy() const { return dy_; }
    Real x0() const { return x0_; }
    Real y0() const { return y0_; }
    Real max_divergence() const { return max_divergence_; }
    const Vec3& force() const { return force_; }
    const Vec3& moment() const { return moment_; }
    const std::vector<Real>& pressure() const { return p_; }
    const std::vector<unsigned char>& solid_mask() const { return solid_; }

    static FaceKind wall() { return FaceKind::Wall; }
    static FaceKind inlet() { return FaceKind::Inlet; }
    static FaceKind outlet() { return FaceKind::Outlet; }
    static FaceKind far_field() { return FaceKind::FarField; }
    static FaceKind periodic() { return FaceKind::Periodic; }

    void set_boundary(FaceKind x_min, FaceKind x_max, FaceKind y_min,
                      FaceKind y_max, const Vec3& inflow = Vec3(1, 0, 0)) {
        x_min_ = x_min;
        x_max_ = x_max;
        y_min_ = y_min;
        y_max_ = y_max;
        inflow_ = inflow;
    }

    Size cell(int i, int j) const {
        return static_cast<Size>(j) * static_cast<Size>(nx_) +
               static_cast<Size>(i);
    }
    Size uface(int i, int j) const {
        return static_cast<Size>(j) * static_cast<Size>(nx_ + 1) +
               static_cast<Size>(i);
    }
    Size vface(int i, int j) const {
        return static_cast<Size>(j) * static_cast<Size>(nx_) +
               static_cast<Size>(i);
    }

    bool solid_cell(int i, int j) const {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return true;
        return solid_[cell(i, j)] != 0;
    }
    void set_solid(int i, int j, bool value) {
        if (i < 0 || i >= nx_ || j < 0 || j >= ny_) return;
        solid_[cell(i, j)] = value ? 1 : 0;
    }

    Real& u(int i, int j) { return u_[uface(i, j)]; }
    Real u(int i, int j) const { return u_[uface(i, j)]; }
    Real& v(int i, int j) { return v_[vface(i, j)]; }
    Real v(int i, int j) const { return v_[vface(i, j)]; }
    Real& p(int i, int j) { return p_[cell(i, j)]; }
    Real p(int i, int j) const { return p_[cell(i, j)]; }

    void set_uniform_velocity(Real ux, Real uy) {
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i <= nx_; ++i) u(i, j) = ux;
        }
        for (int j = 0; j <= ny_; ++j) {
            for (int i = 0; i < nx_; ++i) v(i, j) = uy;
        }
        apply_velocity_boundaries();
    }

    void set_cubic_sampling(bool value) { cubic_sampling_ = value; }
    bool cubic_sampling() const { return cubic_sampling_; }
    Real sample_u(Real x, Real y) const {
        Real fx = (x - x0_) / dx_;
        Real fy = (y - y0_) / dy_ - Real(0.5);
        if (x_min_ == FaceKind::Periodic) {
            fx = wrap(fx, static_cast<Real>(nx_));
        } else {
            fx = clampv(fx, Real(0), static_cast<Real>(nx_));
        }
        fy = clampv(fy, Real(0), static_cast<Real>(ny_ - 1));
        const int i0 = static_cast<int>(std::floor(fx));
        const int j0 = static_cast<int>(std::floor(fy));
        const Real tx = fx - static_cast<Real>(i0);
        const Real ty = fy - static_cast<Real>(j0);
        int i1 = i0 + 1;
        int j1 = j0 + 1;
        int ii0 = i0;
        int ii1 = i1;
        if (x_min_ == FaceKind::Periodic) {
            ii0 = ((i0 % nx_) + nx_) % nx_;
            ii1 = ((i1 % nx_) + nx_) % nx_;
        } else {
            ii0 = std::min(std::max(i0, 0), nx_);
            ii1 = std::min(std::max(i1, 0), nx_);
        }
        const int jj0 = std::min(std::max(j0, 0), ny_ - 1);
        const int jj1 = std::min(std::max(j1, 0), ny_ - 1);
        return (Real(1) - tx) * (Real(1) - ty) * u(ii0, jj0) +
               tx * (Real(1) - ty) * u(ii1, jj0) +
               (Real(1) - tx) * ty * u(ii0, jj1) +
               tx * ty * u(ii1, jj1);
    }

    Real sample_v(Real x, Real y) const {
        Real fx = (x - x0_) / dx_ - Real(0.5);
        Real fy = (y - y0_) / dy_;
        if (x_min_ == FaceKind::Periodic) {
            fx = wrap(fx, static_cast<Real>(nx_));
        } else {
            fx = clampv(fx, Real(0), static_cast<Real>(nx_ - 1));
        }
        fy = clampv(fy, Real(0), static_cast<Real>(ny_));
        const int i0 = static_cast<int>(std::floor(fx));
        const int j0 = static_cast<int>(std::floor(fy));
        const Real tx = fx - static_cast<Real>(i0);
        const Real ty = fy - static_cast<Real>(j0);
        int i1 = i0 + 1;
        int j1 = j0 + 1;
        int ii0 = i0;
        int ii1 = i1;
        if (x_min_ == FaceKind::Periodic) {
            ii0 = ((i0 % nx_) + nx_) % nx_;
            ii1 = ((i1 % nx_) + nx_) % nx_;
        } else {
            ii0 = std::min(std::max(i0, 0), nx_ - 1);
            ii1 = std::min(std::max(i1, 0), nx_ - 1);
        }
        const int jj0 = std::min(std::max(j0, 0), ny_);
        const int jj1 = std::min(std::max(j1, 0), ny_);
        return (Real(1) - tx) * (Real(1) - ty) * v(ii0, jj0) +
               tx * (Real(1) - ty) * v(ii1, jj0) +
               (Real(1) - tx) * ty * v(ii0, jj1) +
               tx * ty * v(ii1, jj1);
    }

    Real sample_p(Real x, Real y) const {
        Real fx = (x - x0_) / dx_ - Real(0.5);
        Real fy = (y - y0_) / dy_ - Real(0.5);
        if (x_periodic()) {
            fx = wrap(fx, static_cast<Real>(nx_));
        } else {
            fx = clampv(fx, Real(0), static_cast<Real>(nx_ - 1));
        }
        fy = clampv(fy, Real(0), static_cast<Real>(ny_ - 1));
        const int i0 = static_cast<int>(std::floor(fx));
        const int j0 = static_cast<int>(std::floor(fy));
        const Real tx = fx - static_cast<Real>(i0);
        const Real ty = fy - static_cast<Real>(j0);
        int i1 = i0 + 1;
        int ii0 = i0;
        int ii1 = i1;
        if (x_periodic()) {
            ii0 = ((i0 % nx_) + nx_) % nx_;
            ii1 = ((i1 % nx_) + nx_) % nx_;
        } else {
            ii0 = std::min(std::max(i0, 0), nx_ - 1);
            ii1 = std::min(std::max(i1, 0), nx_ - 1);
        }
        const int jj0 = std::min(std::max(j0, 0), ny_ - 1);
        const int jj1 = std::min(std::max(j0 + 1, 0), ny_ - 1);
        return (Real(1) - tx) * (Real(1) - ty) * p(ii0, jj0) +
               tx * (Real(1) - ty) * p(ii1, jj0) +
               (Real(1) - tx) * ty * p(ii0, jj1) +
               tx * ty * p(ii1, jj1);
    }
    void step(Real dt, Real kinematic_viscosity, const Vec3& gravity,
              const Vec3& force_center = Vec3(),
              const linalg::SolverOptions& options = linalg::SolverOptions()) {
        if (nx_ <= 0 || ny_ <= 0) return;
        advect(dt);
        add_body_force(dt, gravity);
        diffuse(dt, kinematic_viscosity);
        apply_velocity_boundaries();
        project(dt, options);
        apply_velocity_boundaries();
        compute_force(force_center, kinematic_viscosity);
    }

    Real circulation(const Vec3& center, Real radius, int segments = 64) const {
        if (!(radius > Real(0)) || segments < 4) return Real(0);
        const Real step = Real(2) * radius / static_cast<Real>(segments);
        Real total = Real(0);
        for (int k = 0; k < segments; ++k) {
            const Real offset = (static_cast<Real>(k) + Real(0.5)) * step;
            total += sample_u(center.x - radius + offset,
                              center.y - radius) * step;
        }
        for (int k = 0; k < segments; ++k) {
            const Real offset = (static_cast<Real>(k) + Real(0.5)) * step;
            total += sample_v(center.x + radius,
                              center.y - radius + offset) * step;
        }
        for (int k = 0; k < segments; ++k) {
            const Real offset = (static_cast<Real>(k) + Real(0.5)) * step;
            total -= sample_u(center.x + radius - offset,
                              center.y + radius) * step;
        }
        for (int k = 0; k < segments; ++k) {
            const Real offset = (static_cast<Real>(k) + Real(0.5)) * step;
            total -= sample_v(center.x - radius,
                              center.y + radius - offset) * step;
        }
        return total;
    }
    Real divergence(int i, int j) const {
        return (u(i + 1, j) - u(i, j)) / dx_ +
               (v(i, j + 1) - v(i, j)) / dy_;
    }

private:
    static Real clampv(Real value, Real lo, Real hi) {
        return std::max(lo, std::min(hi, value));
    }
    static Real wrap(Real value, Real length) {
        if (!(length > Real(0))) return Real(0);
        value = std::fmod(value, length);
        return value < Real(0) ? value + length : value;
    }
    bool x_periodic() const { return x_min_ == FaceKind::Periodic; }
    bool y_periodic() const { return y_min_ == FaceKind::Periodic; }
    static bool dirichlet(FaceKind kind) {
        return kind == FaceKind::Outlet || kind == FaceKind::FarField;
    }
    FaceKind face_kind(int axis, bool upper) const {
        if (axis == 0) return upper ? x_max_ : x_min_;
        return upper ? y_max_ : y_min_;
    }

    static Real cubic_interp(Real a, Real b, Real c, Real d, Real t) {
        return b + Real(0.5) * t *
            (c - a + t * (Real(2) * a - Real(5) * b + Real(4) * c - d +
                          t * (Real(3) * (b - c) + d - a)));
    }

    int sample_index(int value, int count, bool periodic) const {
        if (periodic) return ((value % count) + count) % count;
        return std::min(std::max(value, 0), count - 1);
    }

    Real sample_u_cubic(Real x, Real y) const {
        const bool px = x_periodic();
        Real fx = (x - x0_) / dx_;
        Real fy = (y - y0_) / dy_ - Real(0.5);
        if (px) {
            fx = wrap(fx, static_cast<Real>(nx_));
        } else {
            fx = clampv(fx, Real(0), static_cast<Real>(nx_));
        }
        fy = clampv(fy, Real(0), static_cast<Real>(ny_ - 1));
        const int i0 = static_cast<int>(std::floor(fx));
        const int j0 = static_cast<int>(std::floor(fy));
        const Real tx = fx - static_cast<Real>(i0);
        const Real ty = fy - static_cast<Real>(j0);
        Real rows[4];
        for (int dj = 0; dj < 4; ++dj) {
            const int j = std::min(std::max(j0 - 1 + dj, 0), ny_ - 1);
            Real values[4];
            for (int di = 0; di < 4; ++di) {
                const int i = sample_index(i0 - 1 + di, nx_, px);
                values[di] = u(i, j);
            }
            rows[dj] = cubic_interp(values[0], values[1], values[2],
                                    values[3], tx);
        }
        return cubic_interp(rows[0], rows[1], rows[2], rows[3], ty);
    }

    Real sample_v_cubic(Real x, Real y) const {
        const bool px = x_periodic();
        Real fx = (x - x0_) / dx_ - Real(0.5);
        Real fy = (y - y0_) / dy_;
        if (px) {
            fx = wrap(fx, static_cast<Real>(nx_));
        } else {
            fx = clampv(fx, Real(0), static_cast<Real>(nx_ - 1));
        }
        fy = clampv(fy, Real(0), static_cast<Real>(ny_));
        const int i0 = static_cast<int>(std::floor(fx));
        const int j0 = static_cast<int>(std::floor(fy));
        const Real tx = fx - static_cast<Real>(i0);
        const Real ty = fy - static_cast<Real>(j0);
        Real rows[4];
        for (int dj = 0; dj < 4; ++dj) {
            const int j = std::min(std::max(j0 - 1 + dj, 0), ny_);
            Real values[4];
            for (int di = 0; di < 4; ++di) {
                const int i = std::min(std::max(i0 - 1 + di, 0), nx_ - 1);
                values[di] = v(i, j);
            }
            rows[dj] = cubic_interp(values[0], values[1], values[2],
                                    values[3], tx);
        }
        return cubic_interp(rows[0], rows[1], rows[2], rows[3], ty);
    }
    void advect(Real dt) {
        std::vector<Real> un = u_;
        std::vector<Real> vn = v_;
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i <= nx_; ++i) {
                if (velocity_blocked(i, j, true)) {
                    un[uface(i, j)] = Real(0);
                    continue;
                }
                const Real x = x0_ + static_cast<Real>(i) * dx_;
                const Real y = y0_ + (static_cast<Real>(j) + Real(0.5)) * dy_;
                const Real u0 = u(i, j);
                const Real v0 = sample_v(x, y);
                const Real mx = x - Real(0.5) * dt * u0;
                const Real my = y - Real(0.5) * dt * v0;
                const Real um = sample_u(mx, my);
                const Real vm = sample_v(mx, my);
                const Real xb = x - dt * um;
                const Real yb = y - dt * vm;
                const Real ub = sample_u(xb, yb);
                const Real vb = sample_v(xb, yb);
                const Real uf = sample_u(xb + dt * ub, yb + dt * vb);
                un[uface(i, j)] = ub + Real(0.5) * (u0 - uf);
            }
        }
        for (int j = 0; j <= ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                if (velocity_blocked(i, j, false)) {
                    vn[vface(i, j)] = Real(0);
                    continue;
                }
                const Real x = x0_ + (static_cast<Real>(i) + Real(0.5)) * dx_;
                const Real y = y0_ + static_cast<Real>(j) * dy_;
                const Real u0 = sample_u(x, y);
                const Real v0 = v(i, j);
                const Real mx = x - Real(0.5) * dt * u0;
                const Real my = y - Real(0.5) * dt * v0;
                const Real um = sample_u(mx, my);
                const Real vm = sample_v(mx, my);
                const Real xb = x - dt * um;
                const Real yb = y - dt * vm;
                const Real ub = sample_u(xb, yb);
                const Real vb = sample_v(xb, yb);
                const Real vf = sample_v(xb + dt * ub, yb + dt * vb);
                vn[vface(i, j)] = vb + Real(0.5) * (v0 - vf);
            }
        }
        u_.swap(un);
        v_.swap(vn);
    }

    bool velocity_blocked(int i, int j, bool u_component) const {
        if (u_component) {
            const bool left = i > 0 && solid_cell(i - 1, j);
            const bool right = i < nx_ && solid_cell(i, j);
            return left || right;
        }
        const bool lower = j > 0 && solid_cell(i, j - 1);
        const bool upper = j < ny_ && solid_cell(i, j);
        return lower || upper;
    }

    void add_body_force(Real dt, const Vec3& gravity) {
        for (int j = 0; j < ny_; ++j) {
            for (int i = 1; i < nx_; ++i) {
                if (!velocity_blocked(i, j, true)) u(i, j) += dt * gravity.x;
            }
        }
        for (int j = 1; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                if (!velocity_blocked(i, j, false)) v(i, j) += dt * gravity.y;
            }
        }
    }

    void diffuse(Real dt, Real nu) {
        if (!(nu > Real(0)) || !(dt > Real(0))) return;
        std::vector<Real> un = u_;
        std::vector<Real> vn = v_;
        for (int j = 0; j < ny_; ++j) {
            for (int i = 1; i < nx_; ++i) {
                if (velocity_blocked(i, j, true)) continue;
                const Real lap =
                    (neighbor_u(i + 1, j) - Real(2) * u(i, j) +
                     neighbor_u(i - 1, j)) /
                        (dx_ * dx_) +
                    (neighbor_u(i, j + 1) - Real(2) * u(i, j) +
                     neighbor_u(i, j - 1)) /
                        (dy_ * dy_);
                un[uface(i, j)] = u(i, j) + nu * dt * lap;
            }
        }
        for (int j = 1; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                if (velocity_blocked(i, j, false)) continue;
                const Real lap =
                    (neighbor_v(i + 1, j) - Real(2) * v(i, j) +
                     neighbor_v(i - 1, j)) /
                        (dx_ * dx_) +
                    (neighbor_v(i, j + 1) - Real(2) * v(i, j) +
                     neighbor_v(i, j - 1)) /
                        (dy_ * dy_);
                vn[vface(i, j)] = v(i, j) + nu * dt * lap;
            }
        }
        u_.swap(un);
        v_.swap(vn);
    }

    Real neighbor_u(int i, int j) const {
        if (x_periodic()) i = ((i % nx_) + nx_) % nx_;
        if (j < 0 || j >= ny_ || i < 0 || i > nx_) return Real(0);
        if (velocity_blocked(i, j, true)) return Real(0);
        return u(i, j);
    }
    Real neighbor_v(int i, int j) const {
        if (x_periodic()) i = ((i % nx_) + nx_) % nx_;
        if (j < 0 || j > ny_ || i < 0 || i >= nx_) return Real(0);
        if (velocity_blocked(i, j, false)) return Real(0);
        return v(i, j);
    }

    void apply_velocity_boundaries() {
        for (int j = 0; j < ny_; ++j) {
            if (!x_periodic()) {
                apply_u_face(0, j, false);
                apply_u_face(nx_, j, true);
            }
            for (int i = 0; i <= nx_; ++i) {
                if (velocity_blocked(i, j, true)) u(i, j) = Real(0);
            }
        }
        for (int i = 0; i < nx_; ++i) {
            if (!y_periodic()) {
                apply_v_face(i, 0, false);
                apply_v_face(i, ny_, true);
            }
            for (int j = 0; j <= ny_; ++j) {
                if (velocity_blocked(i, j, false)) v(i, j) = Real(0);
            }
        }
    }

    void apply_u_face(int i, int j, bool upper) {
        const FaceKind kind = face_kind(0, upper);
        if (kind == FaceKind::Inlet) {
            u(i, j) = inflow_.x;
        } else if (kind == FaceKind::Wall) {
            u(i, j) = Real(0);
        } else if (kind == FaceKind::Outlet || kind == FaceKind::FarField) {
            const int inner = upper ? nx_ - 1 : 0;
            u(i, j) = u(inner, j);
        }
    }
    void apply_v_face(int i, int j, bool upper) {
        const FaceKind kind = face_kind(1, upper);
        if (kind == FaceKind::Wall) {
            v(i, j) = Real(0);
        } else if (kind == FaceKind::Inlet || kind == FaceKind::FarField) {
            v(i, j) = inflow_.y;
        } else if (kind == FaceKind::Outlet) {
            const int inner = upper ? ny_ - 1 : 0;
            v(i, j) = v(i, inner);
        }
    }

    void project(Real dt, const linalg::SolverOptions& options) {
        const Size cell_count = static_cast<Size>(nx_) * static_cast<Size>(ny_);
        std::vector<Real> divergence(cell_count, Real(0));
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                if (!solid_cell(i, j)) divergence[cell(i, j)] = this->divergence(i, j);
            }
        }
        linalg::SparseMatrixBuilder builder(static_cast<Index>(cell_count),
                                            static_cast<Index>(cell_count));
        std::vector<Real> rhs(cell_count, Real(0));
        std::vector<bool> active(cell_count, false);
        bool has_dirichlet = false;
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const Size c = cell(i, j);
                if (solid_cell(i, j)) {
                    builder.add(static_cast<Index>(c), static_cast<Index>(c), Real(1));
                    continue;
                }
                Real diagonal = Real(0);
                const int di[4] = {-1, 1, 0, 0};
                const int dj[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    int ni = i + di[d];
                    int nj = j + dj[d];
                    const int axis = d < 2 ? 0 : 1;
                    const Real spacing = axis == 0 ? dx_ : dy_;
                    const bool periodic_neighbor =
                        (axis == 0 && x_periodic()) || (axis == 1 && y_periodic());
                    if (periodic_neighbor) {
                        if (axis == 0) ni = (ni + nx_) % nx_;
                        if (axis == 1) nj = (nj + ny_) % ny_;
                    }
                    const bool inside = ni >= 0 && ni < nx_ && nj >= 0 && nj < ny_;
                    if (inside) {
                        if (solid_cell(ni, nj)) continue;
                        builder.add(static_cast<Index>(c), static_cast<Index>(cell(ni, nj)),
                                    -Real(1) / (spacing * spacing));
                        diagonal += Real(1) / (spacing * spacing);
                    } else {
                        const bool upper = axis == 0 ? ni >= nx_ : nj >= ny_;
                        if (dirichlet(face_kind(axis, upper))) {
                            diagonal += Real(2) / (spacing * spacing);
                            has_dirichlet = true;
                        }
                    }
                }
                if (!(diagonal > Real(0))) {
                    builder.add(static_cast<Index>(c), static_cast<Index>(c), Real(1));
                    continue;
                }
                builder.add(static_cast<Index>(c), static_cast<Index>(c), diagonal);
                rhs[c] = -divergence[c] / dt;
                active[c] = true;
            }
        }
        Size active_count = 0;
        Real rhs_mean = Real(0);
        for (Size c = 0; c < cell_count; ++c) {
            if (!active[c]) continue;
            ++active_count;
            rhs_mean += rhs[c];
        }
        if (!has_dirichlet && active_count > 0) {
            rhs_mean /= static_cast<Real>(active_count);
            for (Size c = 0; c < cell_count; ++c) {
                if (active[c]) rhs[c] -= rhs_mean;
            }
        }
        const Eigen::SparseMatrix<Real> matrix = builder.compressed();
        linalg::solve_sparse(matrix, rhs, p_, linalg::SolverKind::BiCGSTAB,
                             linalg::PreconditionerKind::Jacobi, options);
        if (!has_dirichlet && active_count > 0) {
            Real pressure_mean = Real(0);
            for (Size c = 0; c < cell_count; ++c) {
                if (active[c]) pressure_mean += p_[c];
            }
            pressure_mean /= static_cast<Real>(active_count);
            for (Size c = 0; c < cell_count; ++c) {
                if (active[c]) p_[c] -= pressure_mean;
            }
        }
        for (int j = 0; j < ny_; ++j) {
            for (int i = 1; i < nx_; ++i) {
                if (velocity_blocked(i, j, true)) {
                    u(i, j) = Real(0);
                    continue;
                }
                u(i, j) -= dt * (p(i, j) - p(i - 1, j)) / dx_;
            }
        }
        for (int j = 1; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                if (velocity_blocked(i, j, false)) {
                    v(i, j) = Real(0);
                    continue;
                }
                v(i, j) -= dt * (p(i, j) - p(i, j - 1)) / dy_;
            }
        }
        max_divergence_ = Real(0);
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                if (!solid_cell(i, j)) {
                    max_divergence_ = std::max(
                        max_divergence_, std::fabs(this->divergence(i, j)));
                }
            }
        }
    }

    void compute_force(const Vec3& center, Real kinematic_viscosity) {
        force_ = Vec3();
        moment_ = Vec3();
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i <= nx_; ++i) {
                const bool left = i > 0 && solid_cell(i - 1, j);
                const bool right = i < nx_ && solid_cell(i, j);
                if (left == right) continue;
                const int fluid_i = left ? i : i - 1;
                const Vec3 face(x0_ + static_cast<Real>(i) * dx_,
                                y0_ + (static_cast<Real>(j) + Real(0.5)) * dy_,
                                Real(0));
                const Real sign = left ? Real(-1) : Real(1);
                Vec3 f(sign * p(fluid_i, j) * dy_, Real(0), Real(0));
                if (kinematic_viscosity > Real(0)) {
                    const Real tangential =
                        Real(0.5) * (v(fluid_i, j) + v(fluid_i, j + 1));
                    f.y += kinematic_viscosity * tangential /
                           (Real(0.5) * dx_) * dy_;
                }
                force_ += f;
                moment_ += cross(face - center, f);
            }
        }
        for (int j = 0; j <= ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const bool lower = j > 0 && solid_cell(i, j - 1);
                const bool upper = j < ny_ && solid_cell(i, j);
                if (lower == upper) continue;
                const int fluid_j = lower ? j : j - 1;
                const Vec3 face(x0_ + (static_cast<Real>(i) + Real(0.5)) * dx_,
                                y0_ + static_cast<Real>(j) * dy_, Real(0));
                const Real sign = lower ? Real(-1) : Real(1);
                Vec3 f(Real(0), sign * p(i, fluid_j) * dx_, Real(0));
                if (kinematic_viscosity > Real(0)) {
                    const Real tangential =
                        Real(0.5) * (u(i, fluid_j) + u(i + 1, fluid_j));
                    f.x += kinematic_viscosity * tangential /
                           (Real(0.5) * dy_) * dx_;
                }
                force_ += f;
                moment_ += cross(face - center, f);
            }
        }
    }

    int nx_;
    int ny_;
    Real dx_;
    Real dy_;
    Real x0_;
    Real y0_;
    FaceKind x_min_ = FaceKind::Periodic;
    FaceKind x_max_ = FaceKind::Periodic;
    FaceKind y_min_ = FaceKind::Wall;
    FaceKind y_max_ = FaceKind::Wall;
    Vec3 inflow_ = Vec3(1, 0, 0);
    std::vector<Real> u_;
    std::vector<Real> v_;
    std::vector<Real> p_;
    std::vector<unsigned char> solid_;
    Vec3 force_;
    Vec3 moment_;
    Real max_divergence_ = Real(0);
    bool cubic_sampling_ = false;
};

} // namespace physics
} // namespace sph