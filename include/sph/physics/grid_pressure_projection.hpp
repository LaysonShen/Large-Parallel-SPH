#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/boundary/boundary_conditions.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/linalg/iterative_solver.hpp"
#include "sph/linalg/sparse_matrix.hpp"
#include "sph/physics/pressure_projection.hpp"

namespace sph {
namespace physics {

namespace grid_projection_detail {

inline int clamp_index(int value, int upper) {
    if (value < 0) return 0;
    if (value >= upper) return upper - 1;
    return value;
}

inline bool pressure_dirichlet(boundary::BoundaryKind kind) {
    return kind == boundary::BoundaryKind::Outlet ||
           kind == boundary::BoundaryKind::FarField ||
           kind == boundary::BoundaryKind::Open;
}

inline Real component(const Vec3& value, int axis) {
    return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

} // namespace grid_projection_detail

// Cartesian particle-mesh projection for 2D low-speed incompressible flow.
// Fluid velocities are deposited on cell centres, transferred to a MAC grid,
// projected with a finite-volume pressure Poisson solve, and interpolated
// back.  Solid boundary particles are rasterized as no-penetration cells.
template <class Backend>
PressureProjectionResult grid_incompressible_pressure_projection(
        ParticleSet<Backend>& particles, const Domain& domain, Real h,
        int dimension, Real rho0, Real dt,
        const boundary::BoundaryConditions& boundaries, Real grid_spacing,
        bool correct_positions = false,
        linalg::SolverKind solver_kind = linalg::SolverKind::BiCGSTAB,
        linalg::PreconditionerKind preconditioner =
            linalg::PreconditionerKind::IluZero,
        const linalg::SolverOptions& options = linalg::SolverOptions(),
        Real relaxation = Real(1), const Vec3& force_center = Vec3(),
        Real force_radius = Real(0)) {
    PressureProjectionResult result;
    const Size particle_count = particles.local_count;
    if (dimension != 2 || particle_count == 0 || !(dt > Real(0)) ||
        !(rho0 > Real(0))) {
        return result;
    }
    if (!(grid_spacing > Real(0))) grid_spacing = h;
    if (!(relaxation > Real(0))) relaxation = Real(1);
    if (relaxation > Real(1)) relaxation = Real(1);

    const Real lx = domain.upper.x - domain.lower.x;
    const Real ly = domain.upper.y - domain.lower.y;
    if (!(lx > Real(0)) || !(ly > Real(0))) return result;

    int nx = static_cast<int>(std::ceil(lx / grid_spacing));
    int ny = static_cast<int>(std::ceil(ly / grid_spacing));
    nx = std::max(4, nx);
    ny = std::max(4, ny);
    const Real dx = lx / static_cast<Real>(nx);
    const Real dy = ly / static_cast<Real>(ny);
    const bool periodic_x = domain.is_periodic(0);
    const bool periodic_y = domain.is_periodic(1);
    const Size cell_count = static_cast<Size>(nx * ny);

    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    backend::HostBuffer<Backend, Vec3> position(position_view,
                                                correct_positions);
    backend::HostBuffer<Backend, Vec3> velocity(velocity_view, true);
    backend::HostBuffer<Backend, Index> material(material_view, false);
    backend::HostBuffer<Backend, Real> particle_pressure(pressure_view, true);

    std::vector<Real> uc(cell_count, Real(0));
    std::vector<Real> vc(cell_count, Real(0));
    std::vector<Real> weight(cell_count, Real(0));
    std::vector<unsigned char> solid(cell_count, 0);

    auto cell_index = [&](int i, int j) {
        return static_cast<Size>(j * nx + i);
    };
    auto uface_index = [&](int i, int j) {
        return static_cast<Size>(j * (nx + 1) + i);
    };
    auto vface_index = [&](int i, int j) {
        return static_cast<Size>(j * nx + i);
    };

    for (Size p = 0; p < particle_count; ++p) {
        const Vec3 x = position[p];
        const Real gx = (x.x - domain.lower.x) / dx - Real(0.5);
        const Real gy = (x.y - domain.lower.y) / dy - Real(0.5);
        const int i0 = static_cast<int>(std::floor(gx));
        const int j0 = static_cast<int>(std::floor(gy));
        const Real tx = gx - static_cast<Real>(i0);
        const Real ty = gy - static_cast<Real>(j0);
        const int ii[2] = {i0, i0 + 1};
        const int jj[2] = {j0, j0 + 1};
        const Real wx[2] = {Real(1) - tx, tx};
        const Real wy[2] = {Real(1) - ty, ty};

        if (material[p] == material_boundary) {
            const int ic = grid_projection_detail::clamp_index(
                static_cast<int>(std::floor((x.x - domain.lower.x) / dx)), nx);
            const int jc = grid_projection_detail::clamp_index(
                static_cast<int>(std::floor((x.y - domain.lower.y) / dy)), ny);
            solid[cell_index(ic, jc)] = 1;
            const Real solid_radius = Real(0.75) * std::min(dx, dy);
            for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                    const int ci = ic + di;
                    const int cj = jc + dj;
                    if (ci < 0 || ci >= nx || cj < 0 || cj >= ny) continue;
                    const Vec3 center(domain.lower.x +
                                          (static_cast<Real>(ci) + Real(0.5)) * dx,
                                      domain.lower.y +
                                          (static_cast<Real>(cj) + Real(0.5)) * dy,
                                      Real(0));
                    if (norm(center - x) <= solid_radius) {
                        solid[cell_index(ci, cj)] = 1;
                    }
                }
            }
            continue;
        }

        for (int b = 0; b < 2; ++b) {
            for (int a = 0; a < 2; ++a) {
                if (ii[a] < 0 || ii[a] >= nx || jj[b] < 0 || jj[b] >= ny) {
                    continue;
                }
                const Real w = wx[a] * wy[b];
                const Size c = cell_index(ii[a], jj[b]);
                uc[c] += w * velocity[p].x;
                vc[c] += w * velocity[p].y;
                weight[c] += w;
            }
        }
    }

    for (Size c = 0; c < cell_count; ++c) {
        if (solid[c]) {
            uc[c] = vc[c] = Real(0);
            weight[c] = Real(1);
        } else if (weight[c] > Real(1e-14)) {
            uc[c] /= weight[c];
            vc[c] /= weight[c];
        }
    }
    // Fill empty cells from neighbours so the MAC velocity does not develop
    // artificial shear layers at the particle cloud edge.
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<Real> next_u = uc;
        std::vector<Real> next_v = vc;
        std::vector<Real> next_w = weight;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const Size c = cell_index(i, j);
                if (solid[c] || weight[c] > Real(1e-14)) continue;
                Real su = Real(0);
                Real sv = Real(0);
                Real sw = Real(0);
                for (int dj = -1; dj <= 1; ++dj) {
                    for (int di = -1; di <= 1; ++di) {
                        if (di == 0 && dj == 0) continue;
                        const int ni = i + di;
                        const int nj = j + dj;
                        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny) continue;
                        const Size ncell = cell_index(ni, nj);
                        if (weight[ncell] <= Real(1e-14)) continue;
                        su += uc[ncell];
                        sv += vc[ncell];
                        sw += Real(1);
                    }
                }
                if (sw > Real(0)) {
                    next_u[c] = su / sw;
                    next_v[c] = sv / sw;
                    next_w[c] = Real(1);
                }
            }
        }
        uc.swap(next_u);
        vc.swap(next_v);
        weight.swap(next_w);
    }

    const Size uface_count = static_cast<Size>((nx + 1) * ny);
    const Size vface_count = static_cast<Size>(nx * (ny + 1));
    std::vector<Real> uf(uface_count, Real(0));
    std::vector<Real> vf(vface_count, Real(0));

    auto face_kind = [&](int axis, bool upper) {
        return boundaries.face(axis, upper).kind;
    };
    auto face_velocity = [&](int axis, bool upper) {
        return boundaries.face(axis, upper).velocity;
    };

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            Real value = Real(0);
            if (periodic_x && (i == 0 || i == nx)) {
                const Size left = cell_index(nx - 1, j);
                const Size right = cell_index(0, j);
                value = (solid[left] || solid[right])
                            ? Real(0)
                            : Real(0.5) * (uc[left] + uc[right]);
            } else {
                const bool left_inside = i > 0;
                const bool right_inside = i < nx;
                const bool left_solid =
                    left_inside && solid[cell_index(i - 1, j)];
                const bool right_solid =
                    right_inside && solid[cell_index(i, j)];
                if (left_solid || right_solid) {
                    value = Real(0);
                } else if (left_inside && right_inside) {
                    value = Real(0.5) * (uc[cell_index(i - 1, j)] +
                                        uc[cell_index(i, j)]);
                } else if (left_inside) {
                    const boundary::BoundaryKind kind = face_kind(0, true);
                    value = grid_projection_detail::pressure_dirichlet(kind)
                                ? uc[cell_index(i - 1, j)]
                                : grid_projection_detail::component(
                                      face_velocity(0, true), 0);
                } else {
                    const boundary::BoundaryKind kind = face_kind(0, false);
                    value = grid_projection_detail::pressure_dirichlet(kind)
                                ? uc[cell_index(0, j)]
                                : grid_projection_detail::component(
                                      face_velocity(0, false), 0);
                }
            }
            uf[uface_index(i, j)] = value;
        }
    }
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            Real value = Real(0);
            if (periodic_y && (j == 0 || j == ny)) {
                const Size lower = cell_index(i, ny - 1);
                const Size upper = cell_index(i, 0);
                value = (solid[lower] || solid[upper])
                            ? Real(0)
                            : Real(0.5) * (vc[lower] + vc[upper]);
            } else {
                const bool lower_inside = j > 0;
                const bool upper_inside = j < ny;
                const bool lower_solid =
                    lower_inside && solid[cell_index(i, j - 1)];
                const bool upper_solid =
                    upper_inside && solid[cell_index(i, j)];
                if (lower_solid || upper_solid) {
                    value = Real(0);
                } else if (lower_inside && upper_inside) {
                    value = Real(0.5) * (vc[cell_index(i, j - 1)] +
                                        vc[cell_index(i, j)]);
                } else if (lower_inside) {
                    const boundary::BoundaryKind kind = face_kind(1, true);
                    value = grid_projection_detail::pressure_dirichlet(kind)
                                ? vc[cell_index(i, j - 1)]
                                : grid_projection_detail::component(
                                      face_velocity(1, true), 1);
                } else {
                    const boundary::BoundaryKind kind = face_kind(1, false);
                    value = grid_projection_detail::pressure_dirichlet(kind)
                                ? vc[cell_index(i, 0)]
                                : grid_projection_detail::component(
                                      face_velocity(1, false), 1);
                }
            }
            vf[vface_index(i, j)] = value;
        }
    }

    std::vector<Real> divergence(cell_count, Real(0));
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const Size c = cell_index(i, j);
            if (solid[c]) continue;
            const Real du =
                (uf[uface_index(i + 1, j)] - uf[uface_index(i, j)]) / dx;
            const Real dv =
                (vf[vface_index(i, j + 1)] - vf[vface_index(i, j)]) / dy;
            divergence[c] = du + dv;
            result.max_divergence_before = std::max(
                result.max_divergence_before, std::fabs(divergence[c]));
        }
    }

    linalg::SparseMatrixBuilder builder(static_cast<Index>(cell_count),
                                       static_cast<Index>(cell_count));
    std::vector<Real> rhs(cell_count, Real(0));
    std::vector<bool> active(cell_count, false);
    bool has_dirichlet = false;

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const Size c = cell_index(i, j);
            if (solid[c]) {
                builder.add(static_cast<Index>(c), static_cast<Index>(c),
                            Real(1));
                continue;
            }
            Real diagonal = Real(0);
            const int di[4] = {-1, 1, 0, 0};
            const int dj[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int ni = i + di[d];
                int nj = j + dj[d];
                const int axis = d < 2 ? 0 : 1;
                const Real spacing = axis == 0 ? dx : dy;
                const bool periodic_neighbor =
                    (axis == 0 && periodic_x) || (axis == 1 && periodic_y);
                if (periodic_neighbor) {
                    if (axis == 0) ni = (ni + nx) % nx;
                    if (axis == 1) nj = (nj + ny) % ny;
                }
                const bool inside = ni >= 0 && ni < nx && nj >= 0 && nj < ny;
                if (inside) {
                    const Size nc = cell_index(ni, nj);
                    if (solid[nc]) continue;
                    builder.add(static_cast<Index>(c), static_cast<Index>(nc),
                                -Real(1) / (spacing * spacing));
                    diagonal += Real(1) / (spacing * spacing);
                } else {
                    const bool upper = axis == 0 ? ni >= nx : nj >= ny;
                    const boundary::BoundaryKind kind = face_kind(axis, upper);
                    if (grid_projection_detail::pressure_dirichlet(kind)) {
                        diagonal += Real(2) / (spacing * spacing);
                        has_dirichlet = true;
                    }
                }
            }
            if (!(diagonal > Real(0))) {
                builder.add(static_cast<Index>(c), static_cast<Index>(c),
                            Real(1));
                continue;
            }
            builder.add(static_cast<Index>(c), static_cast<Index>(c),
                        diagonal);
            rhs[c] = -(rho0 / dt) * divergence[c];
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
    std::vector<Real> pressure;
    const linalg::SolverResult solved = linalg::solve_sparse(
        matrix, rhs, pressure, solver_kind, preconditioner, options);
    result.iterations = solved.iterations;
    result.residual_norm = solved.residual_norm;
    result.converged = solved.converged;

    if (!has_dirichlet && active_count > 0) {
        Real pressure_mean = Real(0);
        for (Size c = 0; c < cell_count; ++c) {
            if (active[c]) pressure_mean += pressure[c];
        }
        pressure_mean /= static_cast<Real>(active_count);
        for (Size c = 0; c < cell_count; ++c) {
            if (active[c]) pressure[c] -= pressure_mean;
        }
    }

    result.pressure_min = Real(0);
    result.pressure_max = Real(0);
    bool first_pressure = true;
    for (Size c = 0; c < cell_count; ++c) {
        if (!active[c]) continue;
        if (first_pressure) {
            result.pressure_min = pressure[c];
            result.pressure_max = pressure[c];
            first_pressure = false;
        } else {
            result.pressure_min = std::min(result.pressure_min, pressure[c]);
            result.pressure_max = std::max(result.pressure_max, pressure[c]);
        }
    }

    if (force_radius > Real(0)) {
        const Real radius2 = force_radius * force_radius;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const bool left_inside = i > 0;
                const bool right_inside = i < nx;
                const bool left_solid =
                    left_inside && solid[cell_index(i - 1, j)];
                const bool right_solid =
                    right_inside && solid[cell_index(i, j)];
                if (left_solid == right_solid) continue;
                const Size fluid_cell = left_solid ? cell_index(i, j)
                                                  : cell_index(i - 1, j);
                const Vec3 face_center(
                    domain.lower.x + static_cast<Real>(i) * dx,
                    domain.lower.y +
                        (static_cast<Real>(j) + Real(0.5)) * dy,
                    Real(0));
                if (norm2(face_center - force_center) > radius2) continue;
                const Real sign = left_solid ? Real(-1) : Real(1);
                const Vec3 force(sign * pressure[fluid_cell] * dy,
                                 Real(0), Real(0));
                result.body_force += force;
                result.body_moment +=
                    cross(face_center - force_center, force);
            }
        }
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const bool lower_inside = j > 0;
                const bool upper_inside = j < ny;
                const bool lower_solid =
                    lower_inside && solid[cell_index(i, j - 1)];
                const bool upper_solid =
                    upper_inside && solid[cell_index(i, j)];
                if (lower_solid == upper_solid) continue;
                const Size fluid_cell = lower_solid ? cell_index(i, j)
                                                   : cell_index(i, j - 1);
                const Vec3 face_center(
                    domain.lower.x +
                        (static_cast<Real>(i) + Real(0.5)) * dx,
                    domain.lower.y + static_cast<Real>(j) * dy,
                    Real(0));
                if (norm2(face_center - force_center) > radius2) continue;
                const Real sign = lower_solid ? Real(-1) : Real(1);
                const Vec3 force(Real(0),
                                 sign * pressure[fluid_cell] * dx,
                                 Real(0));
                result.body_force += force;
                result.body_moment +=
                    cross(face_center - force_center, force);
            }
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            Real gradient = Real(0);
            if (periodic_x && (i == 0 || i == nx)) {
                const Size left = cell_index(nx - 1, j);
                const Size right = cell_index(0, j);
                if (solid[left] || solid[right]) continue;
                gradient = (pressure[right] - pressure[left]) / dx;
            } else {
                const bool left_inside = i > 0;
                const bool right_inside = i < nx;
                const bool left_solid =
                    left_inside && solid[cell_index(i - 1, j)];
                const bool right_solid =
                    right_inside && solid[cell_index(i, j)];
                if (left_solid || right_solid) continue;
                if (left_inside && right_inside) {
                    gradient = (pressure[cell_index(i, j)] -
                                pressure[cell_index(i - 1, j)]) / dx;
                } else if (left_inside) {
                    const boundary::BoundaryKind kind = face_kind(0, true);
                    if (!grid_projection_detail::pressure_dirichlet(kind)) {
                        continue;
                    }
                    gradient = (Real(0) - pressure[cell_index(i - 1, j)]) / dx;
                } else {
                    const boundary::BoundaryKind kind = face_kind(0, false);
                    if (!grid_projection_detail::pressure_dirichlet(kind)) {
                        continue;
                    }
                    gradient = (pressure[cell_index(0, j)] - Real(0)) / dx;
                }
            }
            uf[uface_index(i, j)] -= relaxation * (dt / rho0) * gradient;
        }
    }
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            Real gradient = Real(0);
            if (periodic_y && (j == 0 || j == ny)) {
                const Size lower = cell_index(i, ny - 1);
                const Size upper = cell_index(i, 0);
                if (solid[lower] || solid[upper]) continue;
                gradient = (pressure[upper] - pressure[lower]) / dy;
            } else {
                const bool lower_inside = j > 0;
                const bool upper_inside = j < ny;
                const bool lower_solid =
                    lower_inside && solid[cell_index(i, j - 1)];
                const bool upper_solid =
                    upper_inside && solid[cell_index(i, j)];
                if (lower_solid || upper_solid) continue;
                if (lower_inside && upper_inside) {
                    gradient = (pressure[cell_index(i, j)] -
                                pressure[cell_index(i, j - 1)]) / dy;
                } else if (lower_inside) {
                    const boundary::BoundaryKind kind = face_kind(1, true);
                    if (!grid_projection_detail::pressure_dirichlet(kind)) {
                        continue;
                    }
                    gradient = (Real(0) - pressure[cell_index(i, j - 1)]) / dy;
                } else {
                    const boundary::BoundaryKind kind = face_kind(1, false);
                    if (!grid_projection_detail::pressure_dirichlet(kind)) {
                        continue;
                    }
                    gradient = (pressure[cell_index(i, 0)] - Real(0)) / dy;
                }
            }
            vf[vface_index(i, j)] -= relaxation * (dt / rho0) * gradient;
        }
    }

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const Size c = cell_index(i, j);
            if (solid[c]) continue;
            uc[c] = Real(0.5) * (uf[uface_index(i, j)] +
                                 uf[uface_index(i + 1, j)]);
            vc[c] = Real(0.5) * (vf[vface_index(i, j)] +
                                 vf[vface_index(i, j + 1)]);
        }
    }

    for (Size p = 0; p < particle_count; ++p) {
        if (material[p] == material_boundary) {
            particle_pressure[p] = Real(0);
            continue;
        }
        const Vec3 x = position[p];
        const Real gx = (x.x - domain.lower.x) / dx - Real(0.5);
        const Real gy = (x.y - domain.lower.y) / dy - Real(0.5);
        const int i0 = static_cast<int>(std::floor(gx));
        const int j0 = static_cast<int>(std::floor(gy));
        const Real tx = gx - static_cast<Real>(i0);
        const Real ty = gy - static_cast<Real>(j0);
        const int ii[2] = {i0, i0 + 1};
        const int jj[2] = {j0, j0 + 1};
        const Real wx[2] = {Real(1) - tx, tx};
        const Real wy[2] = {Real(1) - ty, ty};
        Real su = Real(0);
        Real sv = Real(0);
        Real sp = Real(0);
        Real sp_weight = Real(0);
        Real sw = Real(0);
        for (int b = 0; b < 2; ++b) {
            for (int a = 0; a < 2; ++a) {
                const int ci = grid_projection_detail::clamp_index(ii[a], nx);
                const int cj = grid_projection_detail::clamp_index(jj[b], ny);
                const Real w = wx[a] * wy[b];
                const Size c = cell_index(ci, cj);
                su += w * uc[c];
                sv += w * vc[c];
                if (!solid[c]) {
                    sp += w * pressure[c];
                    sp_weight += w;
                }
                sw += w;
            }
        }
        const Vec3 old_velocity = velocity[p];
        const Vec3 new_velocity =
            sw > Real(0) ? Vec3(su / sw, sv / sw, Real(0)) : old_velocity;
        if (correct_positions) {
            position[p] += (new_velocity - old_velocity) * dt;
        }
        velocity[p] = new_velocity;
        particle_pressure[p] =
            sp_weight > Real(0) ? sp / sp_weight : Real(0);
    }

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const Size c = cell_index(i, j);
            if (solid[c]) continue;
            const Real du =
                (uf[uface_index(i + 1, j)] - uf[uface_index(i, j)]) / dx;
            const Real dv =
                (vf[vface_index(i, j + 1)] - vf[vface_index(i, j)]) / dy;
            result.max_divergence_after = std::max(
                result.max_divergence_after, std::fabs(du + dv));
        }
    }
    return result;
}

} // namespace physics
} // namespace sph