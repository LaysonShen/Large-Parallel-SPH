#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "sph/sph.hpp"
#include "sph/validation/vortex_panel.hpp"

#if defined(SPH_HAS_KOKKOS)
using Backend = sph::backend::KokkosBackend;

struct KokkosGuard {
    KokkosGuard(int& argc, char** argv) { Kokkos::initialize(argc, argv); }
    ~KokkosGuard() { Kokkos::finalize(); }
};
#else
using Backend = sph::backend::SerialBackend;

struct KokkosGuard {
    KokkosGuard(int&, char**) {}
};
#endif

namespace {

sph::Real env_real(const char* name, sph::Real fallback) {
    const char* value = std::getenv(name);
    return value ? static_cast<sph::Real>(std::atof(value)) : fallback;
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}

std::string env_text(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string(fallback);
}

int run_grid_benchmark() {
    const char* scene_env = std::getenv("SPH_SCENE");
    const std::string scene_name = scene_env ? scene_env : "cylinder";
    const bool naca = scene_name == "naca0012";
    const sph::Real spacing = env_real("SPH_GRID", env_real("SPH_SPACING", 0.025));
    const sph::Real dt = env_real("SPH_DT", 0.01);
    const int steps = env_int("SPH_STEPS", 300);
    const int warmup = env_int("SPH_WARMUP", 100);
    const sph::Real viscosity = env_real("SPH_VISCOSITY", 0.001);
    const sph::Real half_height = env_real("SPH_HALF_HEIGHT", 0.5);
    const sph::Real chord = env_real("SPH_CHORD", 0.5);
    const sph::Real angle = env_real("SPH_ANGLE", 5) * 3.14159265358979323846 / 180.0;
    const sph::Real perturbation = env_real("SPH_PERTURB", 0.01);
    const int print_interval = env_int("SPH_PRINT_INTERVAL", 0);
    const bool gate = env_int("SPH_GATE", 0) != 0;
    const sph::Real gravity_x = env_real(
        "SPH_GRAVITY", naca ? sph::Real(0.02) : sph::Real(0.15));
    const sph::Real domain_max_x = env_real(
        "SPH_DOMAIN_MAX_X", naca ? sph::Real(2.0) : sph::Real(3.2));
    const sph::Real cd_reference = env_real(
        "SPH_CD_REF", naca ? sph::Real(0) : sph::Real(1.33));
    const sph::Real cl_reference = env_real("SPH_CL_REF", 0);
    const sph::Real st_reference = env_real(
        "SPH_ST_REF", naca ? sph::Real(0) : sph::Real(0.165));
    const sph::Real rho0 = 1;
    const sph::Real reference_length = naca ? chord : sph::Real(0.1);
    const sph::Vec3 center(naca ? sph::Real(0.75) : sph::Real(0.4), 0, 0);
    const sph::Real x_min = naca ? sph::Real(-0.5) : sph::Real(0);
    const int nx = std::max(8, static_cast<int>(
        std::round((domain_max_x - x_min) / spacing)));
    const int ny = std::max(8, static_cast<int>(
        std::round((2 * half_height) / spacing)));
    const sph::Real dx = (domain_max_x - x_min) / nx;
    const sph::Real dy = (2 * half_height) / ny;

    sph::physics::GridFluid2D grid(nx, ny, dx, dy, x_min, -half_height);
    if (naca) {
        grid.set_boundary(sph::physics::GridFluid2D::inlet(),
                          sph::physics::GridFluid2D::outlet(),
                          sph::physics::GridFluid2D::far_field(),
                          sph::physics::GridFluid2D::far_field(),
                          sph::Vec3(1, 0, 0));
    } else {
        grid.set_boundary(sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::periodic(),
                          sph::physics::GridFluid2D::wall(),
                          sph::physics::GridFluid2D::wall());
    }

    auto rotate = [](const sph::Vec3& p, sph::Real a) {
        const sph::Real c = std::cos(a);
        const sph::Real s = std::sin(a);
        return sph::Vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
    };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const sph::Real x = x_min + (static_cast<sph::Real>(i) + 0.5) * dx;
            const sph::Real y = -half_height + (static_cast<sph::Real>(j) + 0.5) * dy;
            bool solid = false;
            if (naca) {
                const sph::Vec3 local = rotate(
                    sph::Vec3(x, y, 0) - sph::Vec3(0.5, 0, 0), angle);
                if (local.x >= 0 && local.x <= chord) {
                    const sph::Real thickness =
                        sph::preprocess::naca4_thickness(local.x / chord, 0.12) * chord;
                    solid = std::fabs(local.y) < thickness + 0.75 * dy;
                }
            } else {
                const sph::Real ddx = x - center.x;
                const sph::Real ddy = y - center.y;
                solid = ddx * ddx + ddy * ddy < 0.05 * 0.05;
            }
            grid.set_solid(i, j, solid);
        }
    }
    std::vector<sph::Vec3> surface;
    if (naca) {
        surface = sph::preprocess::naca0012_surface(80, chord);
        for (sph::Size i = 0; i < surface.size(); ++i) {
            surface[i] = rotate(surface[i], -angle) + sph::Vec3(0.5, 0, 0);
        }
    } else {
        for (int k = 0; k < 64; ++k) {
            const sph::Real theta =
                sph::Real(6.283185307179586) * static_cast<sph::Real>(k) /
                sph::Real(64);
            surface.push_back(center + sph::Vec3(
                sph::Real(0.05) * std::cos(theta),
                sph::Real(0.05) * std::sin(theta), 0));
        }
    }
    auto surface_force = [&](const sph::physics::GridFluid2D& g) {
        sph::physics::HydrodynamicForce total;
        for (sph::Size i = 0; i < surface.size(); ++i) {
            const sph::Vec3 a = surface[i];
            const sph::Vec3 b = surface[(i + 1) % surface.size()];
            sph::Vec3 tangent = b - a;
            const sph::Real ds = sph::norm(tangent);
            if (!(ds > sph::Real(1e-14))) continue;
            tangent = tangent / ds;
            sph::Vec3 normal(-tangent.y, tangent.x, 0);
            const sph::Vec3 mid = (a + b) * sph::Real(0.5);
            if (sph::dot(normal, mid - center) < 0) normal = normal * -1;
            const int ci = std::min(std::max(
                static_cast<int>(std::floor((mid.x - g.x0()) / g.dx())), 0),
                g.nx() - 1);
            const int cj = std::min(std::max(
                static_cast<int>(std::floor((mid.y - g.y0()) / g.dy())), 0),
                g.ny() - 1);
            sph::Real pressure = 0;
            sph::Real best_distance = sph::Real(1e30);
            for (int dj = -2; dj <= 2; ++dj) {
                for (int di = -2; di <= 2; ++di) {
                    const int ni = ci + di;
                    const int nj = cj + dj;
                    if (ni < 0 || ni >= g.nx() || nj < 0 || nj >= g.ny()) {
                        continue;
                    }
                    if (g.solid_cell(ni, nj)) continue;
                    const sph::Real cx = g.x0() + (static_cast<sph::Real>(ni) +
                                                   sph::Real(0.5)) * g.dx();
                    const sph::Real cy = g.y0() + (static_cast<sph::Real>(nj) +
                                                   sph::Real(0.5)) * g.dy();
                    const sph::Real distance =
                        (cx - mid.x) * (cx - mid.x) +
                        (cy - mid.y) * (cy - mid.y);
                    if (distance < best_distance) {
                        best_distance = distance;
                        pressure = g.p(ni, nj);
                    }
                }
            }
            const sph::Vec3 f = normal * (-pressure * ds);
            total.force += f;
            total.moment += sph::cross(mid - center, f);
        }
        return total;
    };
    grid.set_uniform_velocity(1, 0);
    if (std::getenv("SPH_CUBIC")) grid.set_cubic_sampling(true);
    const sph::Real initial_circulation = env_real("SPH_CIRCULATION", 0);
    if (initial_circulation != 0) {
        const sph::Real two_pi = sph::Real(6.283185307179586);
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                if (grid.solid_cell(i - 1, j) || grid.solid_cell(i, j)) continue;
                const sph::Real x = x_min + static_cast<sph::Real>(i) * dx;
                const sph::Real y = -half_height +
                    (static_cast<sph::Real>(j) + sph::Real(0.5)) * dy;
                const sph::Real rx = x - center.x;
                const sph::Real ry = y - center.y;
                const sph::Real r2 = rx * rx + ry * ry + sph::Real(1e-12);
                grid.u(i, j) += -initial_circulation * ry / (two_pi * r2);
            }
        }
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (grid.solid_cell(i, j - 1) || grid.solid_cell(i, j)) continue;
                const sph::Real x = x_min +
                    (static_cast<sph::Real>(i) + sph::Real(0.5)) * dx;
                const sph::Real y = -half_height + static_cast<sph::Real>(j) * dy;
                const sph::Real rx = x - center.x;
                const sph::Real ry = y - center.y;
                const sph::Real r2 = rx * rx + ry * ry + sph::Real(1e-12);
                grid.v(i, j) += initial_circulation * rx / (two_pi * r2);
            }
        }
    }

    if (perturbation != 0) {
        for (int j = 1; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const sph::Real x = x_min + (static_cast<sph::Real>(i) + 0.5) * dx;
                const sph::Real y = -half_height + static_cast<sph::Real>(j) * dy;
                const sph::Real rx = x - center.x;
                const sph::Real ry = y - center.y;
                const sph::Real gaussian =
                    std::exp(-(rx * rx + ry * ry) / 0.02);
                grid.u(i, j) += -perturbation * ry * gaussian;
                grid.v(i, j) += perturbation * rx * gaussian;
            }
        }
    }

    const sph::Vec3 circulation_center = center;
    const sph::Real circulation_radius = naca ? sph::Real(0.3) : sph::Real(0.12);
    sph::Real circulation_start = 0;
    sph::Real circulation_end = 0;
    sph::Real circulation_sum = 0;
    sph::Real circulation_surface = 0;
    sph::Real circulation_vorticity = 0;
    std::vector<sph::Real> cl_history;
    sph::Real cd_sum = 0;
    sph::Real cl_sum = 0;
    sph::Real cl2_sum = 0;
    sph::Real cm_sum = 0;
    sph::Real cd_mask_sum = 0;
    sph::Real cl_mask_sum = 0;
    sph::Real cm_mask_sum = 0;
    sph::Real speed_sum = 0;
    sph::Real vy2_sum = 0;
    int vy_samples = 0;
    int samples = 0;
    for (int step = 0; step < steps; ++step) {
        grid.step(dt, viscosity, sph::Vec3(gravity_x, 0, 0), center);
        sph::Real local_u = 0;
        int fluid_count = 0;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (grid.solid_cell(i, j)) continue;
                local_u += 0.5 * (grid.u(i, j) + grid.u(i + 1, j));
                ++fluid_count;
            }
        }
        const sph::Real u_mean =
            fluid_count > 0 ? local_u / static_cast<sph::Real>(fluid_count) : 0;
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                vy2_sum += grid.v(i, j) * grid.v(i, j);
                vy_samples += 1;
            }
        }
        if (step + 1 <= warmup) continue;
        const sph::Real circulation =
            grid.circulation(circulation_center, circulation_radius);
        if (samples == 0) circulation_start = circulation;
        circulation_end = circulation;
        circulation_sum += circulation;


        const sph::Real speed = std::max(u_mean, sph::Real(1e-6));
        const sph::physics::HydrodynamicForce force = surface_force(grid);
        const sph::Real cd = sph::physics::drag_coefficient(
            force.force, rho0, speed, reference_length);
        const sph::Real cl = sph::physics::lift_coefficient(
            force.force, rho0, speed, reference_length);
        const sph::Real cm = sph::physics::moment_coefficient(
            force.moment, rho0, speed, reference_length, reference_length);
        const sph::Real cd_mask = sph::physics::drag_coefficient(
            grid.force(), rho0, speed, reference_length);
        const sph::Real cl_mask = sph::physics::lift_coefficient(
            grid.force(), rho0, speed, reference_length);
        const sph::Real cm_mask = sph::physics::moment_coefficient(
            grid.moment(), rho0, speed, reference_length, reference_length);
        cd_sum += cd;
        cl_sum += cl;
        cl2_sum += cl * cl;
        cm_sum += cm;
        cd_mask_sum += cd_mask;
        cl_mask_sum += cl_mask;
        cm_mask_sum += cm_mask;
        speed_sum += u_mean;
        cl_history.push_back(cl);
        ++samples;
        if (std::getenv("SPH_CSV")) {
            std::cerr << (step + 1) * dt << "," << cl << "\n";
        }
        if (print_interval > 0 && (step + 1) % print_interval == 0) {
            std::cerr << "step " << (step + 1)
                      << " cd=" << (cd_sum / static_cast<sph::Real>(samples))
                      << " cl=" << (cl_sum / static_cast<sph::Real>(samples))
                      << " u=" << (speed_sum / static_cast<sph::Real>(samples))
                      << std::endl;
        }
    }
    const sph::Real cd_mean = samples > 0 ? cd_sum / samples : 0;
    const sph::Real cl_mean = samples > 0 ? cl_sum / samples : 0;
    const sph::Real cl_rms = samples > 0 ? std::sqrt(cl2_sum / samples) : 0;
    const sph::Real cm_mean = samples > 0 ? cm_sum / samples : 0;
    const sph::Real cd_mask_mean = samples > 0 ? cd_mask_sum / samples : 0;
    const sph::Real cl_mask_mean = samples > 0 ? cl_mask_sum / samples : 0;
    const sph::Real cm_mask_mean = samples > 0 ? cm_mask_sum / samples : 0;
    const sph::Real u_mean = samples > 0 ? speed_sum / samples : 0;
    const sph::Real vy_rms =
        vy_samples > 0 ? std::sqrt(vy2_sum / vy_samples) : 0;
    sph::Real st_fft = 0;
    if (cl_rms > 1e-6 && cl_history.size() > 8) {
        const sph::Size n = cl_history.size();
        int best_k = 0;
        sph::Real best_power = 0;
        for (sph::Size k = 1; k < n / 2; ++k) {
            sph::Real re = 0;
            sph::Real im = 0;
            for (sph::Size i = 0; i < n; ++i) {
                const sph::Real window = 0.5 - 0.5 * std::cos(
                    6.283185307179586 * static_cast<sph::Real>(i) /
                    static_cast<sph::Real>(n - 1));
                const sph::Real value = (cl_history[i] - cl_mean) * window;
                const sph::Real phase = 6.283185307179586 *
                    static_cast<sph::Real>(k * i) / static_cast<sph::Real>(n);
                re += value * std::cos(phase);
                im -= value * std::sin(phase);
            }
            const sph::Real power = re * re + im * im;
            if (power > best_power) {
                best_power = power;
                best_k = static_cast<int>(k);
            }
        }
        if (best_k > 0 && u_mean > 1e-6) {
            const sph::Real frequency =
                static_cast<sph::Real>(best_k) /
                (static_cast<sph::Real>(n) * dt);
            if (frequency > 0) st_fft = reference_length / (u_mean * frequency);
        }
    }
    sph::Real st = 0;
    if (cl_rms > 1e-6 && cl_history.size() > 8 && u_mean > 1e-6) {
        std::vector<sph::Real> crossings;
        for (sph::Size i = 1; i < cl_history.size(); ++i) {
            const sph::Real a = cl_history[i - 1] - cl_mean;
            const sph::Real b = cl_history[i] - cl_mean;
            if (a < 0 && b >= 0) {
                const sph::Real fraction = -a / (b - a);
                crossings.push_back(
                    (static_cast<sph::Real>(i - 1) + fraction) * dt);
            }
        }
        std::vector<sph::Real> periods;
        for (sph::Size i = 1; i < crossings.size(); ++i) {
            periods.push_back(crossings[i] - crossings[i - 1]);
        }
        if (!periods.empty()) {
            const sph::Size start = (periods.size() * 3) / 4;
            std::vector<sph::Real> tail(periods.begin() + start, periods.end());
            std::sort(tail.begin(), tail.end());
            const sph::Real period = tail[tail.size() / 2];
            if (period > 1e-9) st = reference_length / (u_mean * period);
        }
    }
    auto relative_error = [](sph::Real value, sph::Real reference) {
        return std::fabs(reference) > 1e-14
                   ? std::fabs(value - reference) / std::fabs(reference)
                   : sph::Real(0);
    };
    const sph::Real cd_error = relative_error(cd_mean, cd_reference);
    const sph::Real cl_error = relative_error(cl_mean, cl_reference);
    const sph::Real st_error = relative_error(st, st_reference);
    const bool gate_pass =
        !gate || ((cd_reference == 0 || cd_error <= 0.03) &&
                  (cl_reference == 0 || cl_error <= 0.03) &&
                  (st_reference == 0 || st_error <= 0.03));
    std::cout << "{\"solver\":\"grid\",\"cd_mean\":" << cd_mean
              << ",\"cl_mean\":" << cl_mean
              << ",\"cl_rms\":" << cl_rms
              << ",\"cm_mean\":" << cm_mean
              << ",\"cd_mask\":" << cd_mask_mean
              << ",\"cl_mask\":" << cl_mask_mean
              << ",\"cm_mask\":" << cm_mask_mean
              << ",\"circulation_start\":" << circulation_start
              << ",\"circulation_end\":" << circulation_end
              << ",\"circulation_mean\":" << (samples > 0 ? circulation_sum / static_cast<sph::Real>(samples) : sph::Real(0))
              << ",\"circulation_surface\":" << circulation_surface
              << ",\"circulation_vorticity\":" << circulation_vorticity
              << ",\"st\":" << st
              << ",\"st_fft\":" << st_fft
              << ",\"u_mean\":" << u_mean
              << ",\"re\":" << (u_mean * reference_length /
                                std::max(viscosity, sph::Real(1e-12)))
              << ",\"vy_rms\":" << vy_rms
              << ",\"samples\":" << samples
              << ",\"cd_error\":" << cd_error
              << ",\"cl_error\":" << cl_error
              << ",\"st_error\":" << st_error
              << ",\"gate_pass\":" << (gate_pass ? "true" : "false")
              << "}\n";
    return gate && !gate_pass ? 2 : 0;
}

template <class Backend>
void apply_kutta_vortex_sheet(sph::ParticleSet<Backend>& particles,
                              const std::vector<sph::Vec3>& contour,
                              sph::Real h, sph::Real relaxation) {
    if (contour.size() < 8 || !(relaxation > sph::Real(0))) return;
    sph::backend::HostBuffer<Backend, sph::Vec3> position(
        particles.position, false);
    sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
        particles.velocity, true);
    sph::backend::HostBuffer<Backend, sph::Index> material(
        particles.material, false);
    const sph::Size n = particles.local_count;
    const sph::Size count = contour.size();
    const sph::Real support2 = sph::Real(4) * h * h;
    std::vector<sph::Vec3> onset(count);
    for (sph::Size i = 0; i < count; ++i) {
        const sph::Vec3 midpoint =
            (contour[i] + contour[(i + 1) % count]) * sph::Real(0.5);
        sph::Vec3 sum;
        sph::Real weight_sum = sph::Real(0);
        for (sph::Size k = 0; k < n; ++k) {
            if (material[k] != sph::material_fluid) continue;
            const sph::Vec3 r = position[k] - midpoint;
            const sph::Real r2 = sph::dot(r, r);
            if (r2 >= support2) continue;
            const sph::Real q = sph::Real(1) - r2 / support2;
            const sph::Real weight = q * q * q * q;
            sum += velocity[k] * weight;
            weight_sum += weight;
        }
        onset[i] = weight_sum > sph::Real(1e-20)
                       ? sum / weight_sum
                       : sph::Vec3(1, 0, 0);
    }
    sph::Real chord_min = contour[0].x;
    sph::Real chord_max = contour[0].x;
    for (const sph::Vec3& p : contour) {
        chord_min = std::min(chord_min, p.x);
        chord_max = std::max(chord_max, p.x);
    }
    const sph::Real chord = chord_max - chord_min;
    if (!(chord > sph::Real(1e-12))) return;
    std::vector<sph::Real> strengths;
    try {
        strengths = sph::validation::vortex_panel_strengths(
            contour, onset, chord);
    } catch (const std::exception&) {
        return;
    }
    const sph::Real two_pi = sph::Real(6.283185307179586);
    std::vector<sph::Vec3> vortices(count);
    for (sph::Size i = 0; i < count; ++i) {
        vortices[i] =
            (contour[i] + contour[(i + 1) % count]) * sph::Real(0.5);
    }
    for (sph::Size k = 0; k < n; ++k) {
        if (material[k] != sph::material_fluid) continue;
        sph::Vec3 correction;
        for (sph::Size j = 0; j < count; ++j) {
            const sph::Real rx = position[k].x - vortices[j].x;
            const sph::Real ry = position[k].y - vortices[j].y;
            const sph::Real core = sph::Real(0.25) * h;
            const sph::Real r2 = rx * rx + ry * ry + core * core;
            correction.x -= strengths[j] * ry / (two_pi * r2);
            correction.y += strengths[j] * rx / (two_pi * r2);
        }
        const sph::Real local_speed = sph::norm(velocity[k]);
        const sph::Real limit =
            sph::Real(0.5) * std::max(local_speed, sph::Real(1));
        const sph::Real correction_norm = sph::norm(correction);
        if (correction_norm > limit) {
            correction = correction * (limit / correction_norm);
        }
        velocity[k] += correction * relaxation;
    }
}
template <class Backend>
sph::Real measure_circulation(sph::ParticleSet<Backend>& particles,
                              const sph::Vec3& center, sph::Real radius,
                              sph::Real h, int samples = 64) {
    sph::backend::HostBuffer<Backend, sph::Vec3> position(
        particles.position, false);
    sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
        particles.velocity, false);
    sph::backend::HostBuffer<Backend, sph::Index> material(
        particles.material, false);
    const sph::Size n = particles.local_count;
    const sph::Real support2 = sph::Real(4) * h * h;
    const sph::Real dtheta =
        sph::Real(6.283185307179586) / static_cast<sph::Real>(samples);
    sph::Real circulation = sph::Real(0);
    for (int k = 0; k < samples; ++k) {
        const sph::Real theta = dtheta * static_cast<sph::Real>(k);
        const sph::Real ct = std::cos(theta);
        const sph::Real st = std::sin(theta);
        const sph::Vec3 point =
            center + sph::Vec3(radius * ct, radius * st, 0);
        sph::Vec3 sum;
        sph::Real weight_sum = sph::Real(0);
        for (sph::Size i = 0; i < n; ++i) {
            if (material[i] == sph::material_boundary) continue;
            const sph::Vec3 r = position[i] - point;
            const sph::Real r2 = sph::dot(r, r);
            if (r2 >= support2) continue;
            const sph::Real q = sph::Real(1) - r2 / support2;
            const sph::Real weight = q * q * q * q;
            sum += velocity[i] * weight;
            weight_sum += weight;
        }
        if (weight_sum <= sph::Real(1e-20)) continue;
        const sph::Vec3 u = sum / weight_sum;
        const sph::Vec3 dl =
            sph::Vec3(-st, ct, 0) * (radius * dtheta);
        circulation += sph::dot(u, dl);
    }
    return circulation;
}
template <class Backend>
sph::Real measure_surface_circulation(
        sph::ParticleSet<Backend>& particles,
        const std::vector<sph::Vec3>& surface, sph::Real offset,
        sph::Real h) {
    const sph::Size count = surface.size();
    if (count < 8) return sph::Real(0);
    sph::Vec3 centroid;
    for (sph::Size i = 0; i < count; ++i) centroid += surface[i];
    centroid = centroid * (sph::Real(1) / static_cast<sph::Real>(count));

    std::vector<sph::Vec3> contour(count);
    for (sph::Size i = 0; i < count; ++i) {
        const sph::Vec3 tangent =
            surface[(i + 1) % count] - surface[(i + count - 1) % count];
        sph::Vec3 normal(tangent.y, -tangent.x, 0);
        const sph::Real length = sph::norm(normal);
        if (!(length > sph::Real(1e-12))) {
            contour[i] = surface[i];
            continue;
        }
        normal = normal * (sph::Real(1) / length);
        if (sph::dot(normal, surface[i] - centroid) < sph::Real(0)) {
            normal = normal * sph::Real(-1);
        }
        contour[i] = surface[i] + normal * offset;
    }

    sph::backend::HostBuffer<Backend, sph::Vec3> position(
        particles.position, false);
    sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
        particles.velocity, false);
    sph::backend::HostBuffer<Backend, sph::Index> material(
        particles.material, false);
    const sph::Size n = particles.local_count;
    const sph::Real support2 = sph::Real(4) * h * h;
    sph::Real circulation = sph::Real(0);
    for (sph::Size i = 0; i < count; ++i) {
        const sph::Vec3 a = contour[i];
        const sph::Vec3 b = contour[(i + 1) % count];
        const sph::Vec3 midpoint = (a + b) * sph::Real(0.5);
        sph::Vec3 sum;
        sph::Real weight_sum = sph::Real(0);
        for (sph::Size k = 0; k < n; ++k) {
            if (material[k] == sph::material_boundary) continue;
            const sph::Vec3 r = position[k] - midpoint;
            const sph::Real r2 = sph::dot(r, r);
            if (r2 >= support2) continue;
            const sph::Real q = sph::Real(1) - r2 / support2;
            const sph::Real weight = q * q * q * q;
            sum += velocity[k] * weight;
            weight_sum += weight;
        }
        if (weight_sum <= sph::Real(1e-20)) continue;
        circulation += sph::dot(sum / weight_sum, b - a);
    }
    return circulation;
}
template <class Backend>
sph::Real measure_bound_vorticity(
        sph::ParticleSet<Backend>& particles,
        const sph::neighbor::CellList<Backend>& cells,
        const std::vector<sph::Vec3>& surface, sph::Real offset,
        sph::Real h, sph::Real downstream_margin) {
    if (surface.size() < 8) return sph::Real(0);
    sph::neighbor::HostCellList host_cells(cells);
    sph::backend::HostBuffer<Backend, sph::Vec3> position(
        particles.position, false);
    sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
        particles.velocity, false);
    sph::backend::HostBuffer<Backend, sph::Real> mass(
        particles.mass, false);
    sph::backend::HostBuffer<Backend, sph::Real> density(
        particles.density, false);
    sph::backend::HostBuffer<Backend, sph::Index> material(
        particles.material, false);
    const sph::math::CubicSpline kernel(h, 2);
    const sph::Real support = kernel.support_radius();
    const sph::Real rho_floor = sph::Real(1e-6);
    const sph::Real offset2 = offset * offset;
    sph::Real surface_max_x = surface[0].x;
    for (sph::Size k = 1; k < surface.size(); ++k) {
        if (surface[k].x > surface_max_x) surface_max_x = surface[k].x;
    }
    const sph::Size n = particles.local_count;
    sph::Real total = sph::Real(0);
    for (sph::Size i = 0; i < n; ++i) {
        if (material[i] == sph::material_boundary) continue;
        const sph::Vec3 pi = position[i];
        sph::Real distance2 = sph::Real(1e30);
        for (sph::Size k = 0; k < surface.size(); ++k) {
            const sph::Real d2 = sph::norm2(pi - surface[k]);
            if (d2 < distance2) distance2 = d2;
        }
        if (distance2 > offset2) continue;
        if (downstream_margin > sph::Real(0) &&
            pi.x > surface_max_x - downstream_margin) {
            continue;
        }
        const sph::Vec3 vi = velocity[i];
        sph::Real vorticity = sph::Real(0);
        host_cells.for_neighbors(i, pi, [&](sph::Index jindex) {
            const sph::Size j = static_cast<sph::Size>(jindex);
            if (j == i || j >= n) return;
            const sph::Vec3 r = pi - position[j];
            const sph::Real rn = sph::norm(r);
            if (rn <= sph::Real(1e-12) || rn >= support) return;
            const sph::Vec3 grad = kernel.gradient(r);
            const sph::Vec3 dv = velocity[j] - vi;
            const sph::Real rhoj =
                density[j] > rho_floor ? density[j] : rho_floor;
            vorticity += (mass[j] / rhoj) *
                         (dv.x * grad.y - dv.y * grad.x);
        });
        const sph::Real rhoi =
            density[i] > rho_floor ? density[i] : rho_floor;
        total += vorticity * (mass[i] / rhoi);
    }
    return total;
}
} // namespace

int main(int argc, char** argv) {
    KokkosGuard kokkos(argc, argv);
    const char* solver_env = std::getenv("SPH_SOLVER");
    if (solver_env && std::string(solver_env) == "grid") {
        return run_grid_benchmark();
    }

    const char* scene_env = std::getenv("SPH_SCENE");
    const std::string scene_name = scene_env ? scene_env : "cylinder";
    const bool naca = scene_name == "naca0012";
    const sph::UnitSystem units =
        sph::parse_unit_system(env_text("SPH_UNITS", "si"));
    const sph::ReferenceScales scales(sph::Real(1), sph::Real(1), sph::Real(1));
    auto input_length = [&](const char* name, sph::Real fallback) {
        return scales.nondimensional_length(
            sph::to_si_length(env_real(name, fallback), units));
    };
    auto input_viscosity = [&](const char* name, sph::Real fallback) {
        return scales.nondimensional_kinematic_viscosity(
            sph::to_si_kinematic_viscosity(env_real(name, fallback), units));
    };
    auto input_acceleration = [&](const char* name, sph::Real fallback) {
        return scales.nondimensional_acceleration(
            sph::to_si_acceleration(env_real(name, fallback), units));
    };
    const sph::Real unit_length =
        scales.nondimensional_length(sph::to_si_length(sph::Real(1), units));
    const sph::Real freestream =
        scales.nondimensional_velocity(sph::to_si_velocity(sph::Real(1), units));
    const sph::Real spacing = input_length("SPH_SPACING", sph::Real(0.025));
    const sph::Real h = env_real("SPH_H_FACTOR", sph::Real(2)) * spacing;
    const sph::Real grid_spacing = scales.nondimensional_length(
        sph::to_si_length(
            env_real("SPH_GRID", env_real("SPH_SPACING", sph::Real(0.025))),
            units));
    const sph::Real dt = env_real("SPH_DT", sph::Real(1e-2));
    const int steps = env_int("SPH_STEPS", 300);
    const int warmup = env_int("SPH_WARMUP", 100);
    const sph::Real xsph = env_real("SPH_XSPH", sph::Real(0.05));
    const sph::Real alpha = env_real("SPH_ALPHA", sph::Real(0.05));
    const sph::Real viscosity =
        input_viscosity("SPH_VISCOSITY", sph::Real(0.001));
    const bool kutta_sph = env_int("SPH_KUTTA_SPH", 0) != 0;
    const bool kutta_pressure =
        env_int("SPH_KUTTA_PRESSURE", 0) != 0;
    const bool refine = env_int("SPH_REFINE", 0) != 0;
    const bool adapt = env_int("SPH_ADAPT", 0) != 0;
    const std::string adapt_variable =
        env_text("SPH_ADAPT_VAR", "mach");
    const sph::Real adapt_threshold =
        env_real("SPH_ADAPT_THRESHOLD", sph::Real(0.05));
    const int adapt_step = env_int("SPH_ADAPT_STEP", 50);
    const bool boundary_pressure =
        env_int("SPH_BOUNDARY_PRESSURE", 0) != 0;
    const int adapt_levels = std::max(1, env_int("SPH_ADAPT_LEVELS", 1));
    const sph::Real kutta_relax =
        env_real("SPH_KUTTA_RELAX", sph::Real(0.05));
    const sph::Real kutta_penalty =
        env_real("SPH_KUTTA_PENALTY", sph::Real(0));
    const sph::Real gravity_x = input_acceleration(
        "SPH_GRAVITY", naca ? sph::Real(0.02) : sph::Real(0.05));
    const sph::Real perturbation = env_real("SPH_PERTURB", sph::Real(0.01));
    const int print_interval = env_int("SPH_PRINT_INTERVAL", 0);
    const bool gate = env_int("SPH_GATE", 0) != 0;
    const sph::Real cd_reference =
        env_real("SPH_CD_REF", naca ? sph::Real(0) : sph::Real(1.33));
    const sph::Real cl_reference =
        env_real("SPH_CL_REF", naca ? sph::Real(0) : sph::Real(0));
    const sph::Real st_reference =
        env_real("SPH_ST_REF", naca ? sph::Real(0) : sph::Real(0.165));
    const sph::Real half_height =
        input_length("SPH_HALF_HEIGHT", sph::Real(0.5));
    const sph::Real domain_max_x = input_length(
        "SPH_DOMAIN_MAX_X", naca ? sph::Real(2.0) : sph::Real(1.6));
    const sph::Real chord = input_length("SPH_CHORD", sph::Real(0.5));
    const sph::Real angle_degrees = env_real("SPH_ANGLE", sph::Real(5));
    const sph::Real angle = angle_degrees * 3.14159265358979323846 / 180.0;
    const sph::Real reference_length =
        naca ? chord : sph::Real(0.1) * unit_length;
    const sph::Real region_radius =
        (naca ? sph::Real(0.4) : sph::Real(0.12)) * unit_length;
    const sph::Vec3 center(
        (naca ? sph::Real(0.75) : sph::Real(0.4)) * unit_length,
        sph::Real(0), sph::Real(0));

    std::vector<sph::Vec3> kutta_surface;
    if (naca) {
        kutta_surface = sph::preprocess::naca0012_surface(80, chord);
        const sph::Real c = std::cos(-angle);
        const sph::Real s = std::sin(-angle);
        for (sph::Vec3& p : kutta_surface) {
            p = sph::Vec3(c * p.x - s * p.y, s * p.x + c * p.y, 0) +
                sph::Vec3(0.5, 0, 0);
        }
    }
    std::ostringstream config_text;
    config_text << "scene = " << (naca ? "naca0012_flow" : "cylinder_flow")
                << "\n"
                << "dimension = 2\n"
                << "spacing = " << spacing << "\n"
                << "h = " << h << "\n"
                << "rho0 = 1000\n"
                << "c0 = " << (sph::Real(10) * freestream) << "\n"
                << "alpha = " << alpha << "\n"
                << "inflow_velocity = 1 0 0\n"
                << "boundary_layers = 2\n"
                << "periodic = 1 0 0\n"
                << "gravity = " << gravity_x << " 0 0\n";
    if (naca) {
        config_text << "domain_min = " << (sph::Real(-0.5) * unit_length)
                    << " " << (-half_height) << " 0\n"
                    << "domain_max = " << domain_max_x << " " << half_height
                    << " 0\n"
                    << "chord = " << chord << "\n"
                    << "angle_of_attack = " << angle_degrees << "\n"
                    << "airfoil_leading_edge = "
                    << (sph::Real(0.5) * unit_length) << " 0 0\n"
                    << "surface_points = 80\n"
                    << "boundary_x_min = inlet\n"
                    << "boundary_x_max = outlet\n"
                    << "boundary_y_min = far_field\n"
                    << "boundary_y_max = far_field\n";
    } else {
        config_text << "domain_min = 0 " << (-half_height) << " 0\n"
                    << "domain_max = " << domain_max_x << " " << half_height
                    << " 0\n"
                    << "obstacle_diameter = " << reference_length << "\n"
                    << "obstacle_center = "
                    << (sph::Real(0.4) * unit_length) << " 0 0\n"
                    << "boundary_x_min = wall\n"
                    << "boundary_x_max = wall\n"
                    << "boundary_y_min = no_slip_wall\n"
                    << "boundary_y_max = no_slip_wall\n";
    }

    std::istringstream input(config_text.str());
    const sph::io::Config cfg = sph::io::Config::parse(input);
    auto scene = sph::sim::make_scene<Backend>(cfg);
    if (std::fabs(freestream - sph::Real(1)) > sph::Real(1e-14)) {
        sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
            scene.particles.velocity, true);
        for (sph::Size i = 0; i < scene.particles.local_count; ++i) {
            velocity[i] = velocity[i] * freestream;
        }
    }
    std::vector<sph::Real> refinement_smoothing;
    if (naca && refine && !kutta_surface.empty()) {
        const sph::Real radius =
            input_length("SPH_REFINE_RADIUS", sph::Real(0.12));
        const sph::Real child_offset = sph::Real(0.25) * spacing;
        refinement_smoothing = sph::preprocess::refine_particles(
            scene.particles,
            [&](const sph::Vec3& p, sph::Index material, sph::Size) {
                if (material != sph::material_fluid &&
                    material != sph::material_boundary) {
                    return false;
                }
                sph::Real nearest = sph::Real(1e30);
                for (const sph::Vec3& q : kutta_surface) {
                    const sph::Real d = sph::norm(p - q);
                    if (d < nearest) nearest = d;
                }
                return nearest < radius;
            },
            2, child_offset, h, sph::Real(0.5) * h);
    }

    if (naca && kutta_pressure && kutta_surface.size() >= 8) {
        sph::Size trailing = 0;
        for (sph::Size i = 1; i < kutta_surface.size(); ++i) {
            if (kutta_surface[i].x > kutta_surface[trailing].x) trailing = i;
        }
        const sph::Vec3 te = kutta_surface[trailing];
        const sph::Size surface_count = kutta_surface.size();
        sph::Vec3 surface_centroid;
        for (sph::Size i = 0; i < surface_count; ++i) {
            surface_centroid += kutta_surface[i];
        }
        surface_centroid =
            surface_centroid *
            (sph::Real(1) / static_cast<sph::Real>(surface_count));
        sph::Size leading_index = 0;
        for (sph::Size i = 1; i < surface_count; ++i) {
            if (kutta_surface[i].x < kutta_surface[leading_index].x) {
                leading_index = i;
            }
        }
        const sph::Vec3 leading = kutta_surface[leading_index];
        const sph::Vec3 chord_vector = te - leading;
        const sph::Real chord_length = sph::norm(chord_vector);
        const sph::Vec3 chord_unit =
            chord_length > sph::Real(1e-12)
                ? chord_vector * (sph::Real(1) / chord_length)
                : sph::Vec3(1, 0, 0);
        sph::backend::HostBuffer<Backend, sph::Vec3> position(
            scene.particles.position, false);
        sph::backend::HostBuffer<Backend, sph::Index> material(
            scene.particles.material, false);
        sph::Index upper = sph::Index(-1);
        sph::Index lower = sph::Index(-1);
        sph::Real upper_distance = sph::Real(1e30);
        sph::Real lower_distance = sph::Real(1e30);
        for (sph::Size i = 0; i < scene.particles.local_count; ++i) {
            if (material[i] != sph::material_fluid) continue;
            const sph::Vec3 delta = position[i] - te;
            if (std::fabs(sph::dot(delta, chord_unit)) >
                sph::Real(2) * h) {
                continue;
            }
            const sph::Real side =
                chord_vector.x * delta.y - chord_vector.y * delta.x;
            const sph::Real distance = sph::norm(delta);
            if (side > sph::Real(0) && distance < upper_distance) {
                upper_distance = distance;
                upper = static_cast<sph::Index>(i);
            }
            if (side < sph::Real(0) && distance < lower_distance) {
                lower_distance = distance;
                lower = static_cast<sph::Index>(i);
            }
        }
        if (env_int("SPH_KUTTA_DEBUG", 0) != 0) {
            std::cerr << "kutta te=(" << te.x << "," << te.y
                      << ") upper=" << upper << " y="
                      << (upper >= 0 ? position[upper].y : sph::Real(0))
                      << " d=" << upper_distance << " lower=" << lower
                      << " y="
                      << (lower >= 0 ? position[lower].y : sph::Real(0))
                      << " d=" << lower_distance << "\n";
        }
        if (upper >= 0 && lower >= 0 && upper != lower) {
            const sph::Size count = kutta_surface.size();
            std::vector<sph::Vec3> vortices(count);
            for (sph::Size i = 0; i < count; ++i) {
                vortices[i] =
                    (kutta_surface[i] + kutta_surface[(i + 1) % count]) *
                    sph::Real(0.5);
            }
            std::vector<sph::Vec3> mode(scene.particles.local_count);
            const sph::Real two_pi = sph::Real(6.283185307179586);
            for (sph::Size k = 0; k < mode.size(); ++k) {
                sph::Vec3 value;
                for (sph::Size j = 0; j < count; ++j) {
                    const sph::Real rx = position[k].x - vortices[j].x;
                    const sph::Real ry = position[k].y - vortices[j].y;
                    const sph::Real core = sph::Real(0.25) * h;
                    const sph::Real r2 =
                        rx * rx + ry * ry + core * core;
                    value.x -= ry / (two_pi * r2);
                    value.y += rx / (two_pi * r2);
                }
                mode[k] = value;
            }
            scene.params.kutta_mode_constraint = true;
            scene.params.kutta_upper = upper;
            scene.params.kutta_lower = lower;
            scene.params.kutta_mode = mode;
        }
    }

    scene.params.kutta_penalty = kutta_penalty;
    scene.params.kinematic_viscosity = viscosity;
    scene.params.incompressible_projection =
        env_int("SPH_INCOMPRESSIBLE", 1) != 0;
    scene.params.grid_projection =
        env_int("SPH_GRID_PROJECTION", 0) != 0;
    scene.params.projection_grid_spacing = grid_spacing;
    scene.params.projection_relaxation = sph::Real(1);
    scene.params.projection_force_center = center;
    scene.params.projection_force_radius = region_radius;
    scene.params.xsph_strength = xsph;
    scene.params.termination.max_iterations =
        env_int("SPH_MAX_ITERATIONS", 0);
    scene.params.termination.relative_tolerance =
        env_real("SPH_TOLERANCE", sph::Real(0));
    scene.params.termination.unsteady =
        env_int("SPH_UNSTEADY", 0) != 0;
    scene.params.turbulence_model =
        sph::turbulence::parse_turbulence_model(env_text(
            "SPH_TURBULENCE",
            scene.params.termination.unsteady ? "ddes" : "k-omega-sst"));
    scene.params.termination.sub_iterations =
        std::max(1, env_int("SPH_SUB_ITERATIONS", 1));
    scene.params.termination.sub_tolerance =
        env_real("SPH_SUB_TOLERANCE", sph::Real(0));
    scene.params.mls_correction = env_int("SPH_MLS", 0) != 0;
    scene.params.pressure_gradient_scheme =
        sph::math::parse_pressure_gradient_scheme(
            env_text("SPH_PRESSURE_SCHEME", "symmetric"));
    scene.params.ghost_fluid_boundary =
        env_int("SPH_GHOST_FLUID", 0) != 0;
    scene.params.particle_shifting =
        env_real("SPH_SHIFTING", 0);
    scene.params.density_diffusion =
        env_real("SPH_DENSITY_DIFFUSION", 0);
    scene.params.minimum_separation =
        input_length("SPH_MIN_SEP", sph::Real(0));
    scene.params.clamp_negative_pressure =
        env_int("SPH_CLAMP_NEGATIVE_PRESSURE", 0) != 0;
    scene.params.outlet_sponge =
        env_int("SPH_OUTLET_SPONGE", 0) != 0;
    scene.params.outlet_sponge_width =
        input_length("SPH_OUTLET_SPONGE_WIDTH", sph::Real(0.1));
    scene.params.outlet_sponge_strength =
        env_real("SPH_OUTLET_SPONGE_STRENGTH", sph::Real(10));
    scene.params.implicit_pressure_preconditioner =
        sph::linalg::PreconditionerKind::Jacobi;
    scene.params.implicit_pressure_options.relative_tolerance = sph::Real(1e-8);

    sph::physics::SphSolver<Backend> solver(scene.domain, scene.params);
    solver.particles() = scene.particles;
    if (!refinement_smoothing.empty()) {
        solver.set_smoothing_length(refinement_smoothing);
    } else if (!scene.smoothing_lengths.empty()) {
        solver.set_smoothing_length(scene.smoothing_lengths);
    }
    sph::boundary::BoundaryConditions boundaries;
    if (naca) {
        boundaries.x_min = sph::boundary::FaceBoundary::inlet(
            sph::Vec3(freestream, sph::Real(0), sph::Real(0)));
        boundaries.x_max = sph::boundary::FaceBoundary::outlet();
        boundaries.y_min = sph::boundary::FaceBoundary::far_field(
            sph::Vec3(freestream, sph::Real(0), sph::Real(0)));
        boundaries.y_max = sph::boundary::FaceBoundary::far_field(
            sph::Vec3(freestream, sph::Real(0), sph::Real(0)));
    } else {
        boundaries.x_min = sph::boundary::FaceBoundary::wall();
        boundaries.x_max = sph::boundary::FaceBoundary::wall();
        boundaries.y_min = sph::boundary::FaceBoundary::no_slip_wall();
        boundaries.y_max = sph::boundary::FaceBoundary::no_slip_wall();
    }
    solver.set_boundary_conditions(boundaries);
    const sph::physics::BoundaryRegion region(center, region_radius);

    if (perturbation != sph::Real(0)) {
        sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
            solver.particles().velocity, true);
        sph::backend::HostBuffer<Backend, sph::Vec3> position(
            solver.particles().position, false);
        sph::backend::HostBuffer<Backend, sph::Index> material(
            solver.particles().material, false);
        for (sph::Size i = 0; i < solver.particles().local_count; ++i) {
            if (material[i] == sph::material_boundary) continue;
            const sph::Real dx = position[i].x - center.x;
            const sph::Real dy = position[i].y - center.y;
            const sph::Real sigma = sph::Real(0.1);
            const sph::Real gaussian = std::exp(
                -(dx * dx + dy * dy) / (sph::Real(2) * sigma * sigma));
            velocity[i].x += -perturbation * (dy / sigma) * gaussian;
            velocity[i].y += perturbation * (dx / sigma) * gaussian;
        }
    }

    const sph::Vec3 circulation_center = center;
    const sph::Real circulation_radius = naca ? sph::Real(0.3) : sph::Real(0.12);
    const sph::Real circulation_offset =
        env_real("SPH_CIRCULATION_OFFSET", sph::Real(1)) * h;
    sph::Real circulation_start = 0;
    sph::Real circulation_end = 0;
    sph::Real circulation_sum = 0;
    sph::Real circulation_surface = 0;
    sph::Real circulation_vorticity = 0;
    std::vector<sph::Real> cl_history;
    std::vector<sph::Real> time_history;
    sph::Real cd_sum = sph::Real(0);
    sph::Real cl_sum = sph::Real(0);
    sph::Real cl2_sum = sph::Real(0);
    sph::Real cm_sum = sph::Real(0);
    sph::Real force_x_sum = sph::Real(0);
    sph::Real force_y_sum = sph::Real(0);
    sph::Real cd_grid_sum = sph::Real(0);
    sph::Real cl_grid_sum = sph::Real(0);
    sph::Real cm_grid_sum = sph::Real(0);
    sph::Real speed_sum = sph::Real(0);
    sph::Real vy2_sum = sph::Real(0);
    sph::Real vy_samples = sph::Real(0);
    sph::Real vmax = sph::Real(0);
    int samples = 0;
    circulation_start = measure_circulation(
        solver.particles(), circulation_center, circulation_radius, h);

    const sph::time::TerminationCriteria& termination =
        scene.params.termination;
    const int sub_iterations = std::max(1, termination.sub_iterations);
    const sph::Real sub_dt =
        termination.unsteady
            ? dt / static_cast<sph::Real>(sub_iterations)
            : dt;
    for (int step = 0; step < steps; ++step) {
        sph::Real step_error = sph::Real(0);
        for (int sub = 0; sub < sub_iterations; ++sub) {
            std::vector<sph::Vec3> previous(
                solver.particles().local_count);
            {
                sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
                    solver.particles().velocity, false);
                for (sph::Size i = 0; i < previous.size(); ++i) {
                    previous[i] = velocity[i];
                }
            }
            solver.step(sub_dt);
            if (kutta_sph) {
                apply_kutta_vortex_sheet(solver.particles(), kutta_surface,
                                          h, kutta_relax);
            }
            {
                sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
                    solver.particles().velocity, false);
                sph::backend::HostBuffer<Backend, sph::Index> material(
                    solver.particles().material, false);
                sph::Real difference2 = sph::Real(0);
                sph::Real magnitude2 = sph::Real(0);
                for (sph::Size i = 0;
                     i < solver.particles().local_count; ++i) {
                    if (material[i] == sph::material_boundary) continue;
                    const sph::Vec3 difference = velocity[i] - previous[i];
                    difference2 += sph::dot(difference, difference);
                    magnitude2 += sph::dot(velocity[i], velocity[i]);
                }
                step_error = std::sqrt(
                    difference2 / std::max(magnitude2, sph::Real(1e-30)));
            }
            if (termination.unsteady &&
                termination.sub_reached(step_error)) {
                break;
            }
        }

        if (adapt && step + 1 == adapt_step) {
            sph::preprocess::RefinementCriterion criterion;
            criterion.enabled = true;
            criterion.variable =
                sph::preprocess::parse_refinement_variable(adapt_variable);
            criterion.threshold = adapt_threshold;
            std::vector<sph::Real> hs;
            for (int level = 0; level < adapt_levels; ++level) {
                std::vector<bool> flags = sph::preprocess::refinement_flags(
                    solver.particles(), criterion, scene.params.c0);
                const sph::Real level_h =
                    h * std::pow(sph::Real(0.5), static_cast<sph::Real>(level));
                hs = sph::preprocess::refine_particles(
                    solver.particles(),
                    [&](const sph::Vec3&, sph::Index, sph::Size i) {
                        return flags[i];
                    },
                    2, sph::Real(0.25) * spacing *
                           std::pow(sph::Real(0.5), static_cast<sph::Real>(level)),
                    level_h, sph::Real(0.5) * level_h,
                    level == 0 ? nullptr : &hs);
            }
            solver.set_smoothing_length(hs);
            solver.cells().build(solver.particles().position,
                                 solver.particles().count,
                                 solver.domain(), sph::Real(2) * h);
        }

        sph::backend::HostBuffer<Backend, sph::Vec3> velocity(
            solver.particles().velocity, false);
        sph::backend::HostBuffer<Backend, sph::Index> material(
            solver.particles().material, false);
        sph::Real local_vmax = sph::Real(0);
        sph::Real local_u = sph::Real(0);
        sph::Size fluid_count = 0;
        for (sph::Size i = 0; i < solver.particles().local_count; ++i) {
            if (material[i] == sph::material_boundary) continue;
            const sph::Real speed = sph::norm(velocity[i]);
            local_vmax = std::max(local_vmax, speed);
            local_u += velocity[i].x;
            ++fluid_count;
        }
        vmax = std::max(vmax, local_vmax);
        for (sph::Size i = 0; i < solver.particles().local_count; ++i) {
            if (material[i] == sph::material_boundary) continue;
            vy2_sum += velocity[i].y * velocity[i].y;
            vy_samples += sph::Real(1);
        }
        const sph::Real u_mean = fluid_count > 0
                                     ? local_u / static_cast<sph::Real>(fluid_count)
                                     : sph::Real(0);
        if (step + 1 <= warmup) {
            if (termination.reached(step + 1, step_error)) break;
            continue;
        }


        if (boundary_pressure) {
            sph::physics::extrapolate_boundary_pressure(
                solver.particles(), solver.cells(), solver.domain(), h, 2,
                &region);
        }
        const sph::physics::HydrodynamicForce force =
            sph::physics::boundary_hydrodynamic_force<Backend>(
                solver.particles(), solver.cells(), solver.domain(), h, 2,
                viscosity, sph::math::ViscosityScheme::Standard, center,
                nullptr, &region, boundary_pressure);
        const sph::Vec3 body_force = solver.last_projection().body_force;
        const sph::Vec3 body_moment = solver.last_projection().body_moment;
        const sph::Real reference_speed = std::max(u_mean, sph::Real(1e-6));
        const sph::Real cd = sph::physics::drag_coefficient(
            force.force, scene.params.rho0, reference_speed, reference_length);
        const sph::Real cl = sph::physics::lift_coefficient(
            force.force, scene.params.rho0, reference_speed, reference_length);
        const sph::Real cm = sph::physics::moment_coefficient(
            force.moment, scene.params.rho0, reference_speed,
            reference_length, reference_length);
        const sph::Real cd_grid = sph::physics::drag_coefficient(
            body_force, scene.params.rho0, reference_speed, reference_length);
        const sph::Real cl_grid = sph::physics::lift_coefficient(
            body_force, scene.params.rho0, reference_speed, reference_length);
        const sph::Real cm_grid = sph::physics::moment_coefficient(
            body_moment, scene.params.rho0, reference_speed,
            reference_length, reference_length);
        cd_grid_sum += cd_grid;
        cl_grid_sum += cl_grid;
        cm_grid_sum += cm_grid;

        cd_sum += cd;
        cl_sum += cl;
        cl2_sum += cl * cl;
        cm_sum += cm;
        force_x_sum += force.force.x;
        force_y_sum += force.force.y;
        speed_sum += u_mean;
        cl_history.push_back(cl);
        time_history.push_back((step + 1) * dt);
        if (std::getenv("SPH_CSV")) {
            std::cerr << (step + 1) * dt << "," << cl << "\n";
        }
        ++samples;
        if (print_interval > 0 && (step + 1) % print_interval == 0) {
            std::cerr << "step " << (step + 1)
                      << " cd=" << (cd_sum / static_cast<sph::Real>(samples))
                      << " cl=" << (cl_sum / static_cast<sph::Real>(samples))
                      << " u=" << (speed_sum / static_cast<sph::Real>(samples))
                      << std::endl;
        }
        if (termination.reached(step + 1, step_error)) break;
    }

    const sph::Real force_x_mean =
        samples > 0 ? force_x_sum / static_cast<sph::Real>(samples)
                    : sph::Real(0);
    const sph::Real force_y_mean =
        samples > 0 ? force_y_sum / static_cast<sph::Real>(samples)
                    : sph::Real(0);
    const sph::Real force_x_out = sph::from_si_force(
        scales.dimensional_force(force_x_mean, 2), units);
    const sph::Real force_y_out = sph::from_si_force(
        scales.dimensional_force(force_y_mean, 2), units);

    circulation_end = measure_circulation(
        solver.particles(), circulation_center, circulation_radius, h);
    circulation_sum = circulation_end;
    if (!kutta_surface.empty()) {
        circulation_surface = measure_surface_circulation(
            solver.particles(), kutta_surface, circulation_offset, h);
    }
    if (!kutta_surface.empty()) {
        const sph::Real vorticity_offset =
            env_real("SPH_VORTICITY_OFFSET", sph::Real(4)) * h;
        circulation_vorticity = measure_bound_vorticity(
            solver.particles(), solver.cells(), kutta_surface,
            vorticity_offset, h,
            env_real("SPH_VORTICITY_XMARGIN", sph::Real(0)));
    }

    const sph::Real cd_mean = samples > 0 ? cd_sum / samples : sph::Real(0);

    const sph::Real cl_mean = samples > 0 ? cl_sum / samples : sph::Real(0);
    const sph::Real cl_rms =
        samples > 0 ? std::sqrt(cl2_sum / samples) : sph::Real(0);
    const sph::Real cm_mean = samples > 0 ? cm_sum / samples : sph::Real(0);
    const sph::Real cd_grid_mean =
        samples > 0 ? cd_grid_sum / samples : sph::Real(0);
    const sph::Real cl_grid_mean =
        samples > 0 ? cl_grid_sum / samples : sph::Real(0);
    const sph::Real cm_grid_mean =
        samples > 0 ? cm_grid_sum / samples : sph::Real(0);
    const sph::Real u_mean = samples > 0 ? speed_sum / samples : sph::Real(0);
    const sph::Real vy_rms = vy_samples > 0
                               ? std::sqrt(vy2_sum / vy_samples)
                               : sph::Real(0);

    // Low-pass Cl before crossing detection.  The projection can leave a
    // high-frequency mode on top of the vortex-shedding signal.
    const int smooth_window = std::max(1, static_cast<int>(sph::Real(0.1) / dt));
    std::vector<sph::Real> cl_smooth(cl_history.size(), sph::Real(0));
    for (sph::Size i = 0; i < cl_history.size(); ++i) {
        const sph::Size begin =
            i > static_cast<sph::Size>(smooth_window / 2)
                ? i - static_cast<sph::Size>(smooth_window / 2)
                : 0;
        const sph::Size end = std::min(
            cl_history.size(),
            i + static_cast<sph::Size>(smooth_window / 2) + 1);
        for (sph::Size j = begin; j < end; ++j) {
            cl_smooth[i] += cl_history[j] - cl_mean;
        }
        cl_smooth[i] /= static_cast<sph::Real>(end - begin);
    }
    sph::Real smooth2_sum = sph::Real(0);
    for (sph::Size i = 0; i < cl_smooth.size(); ++i) {
        smooth2_sum += cl_smooth[i] * cl_smooth[i];
    }
    const sph::Real smooth_rms =
        cl_smooth.empty()
            ? sph::Real(0)
            : std::sqrt(smooth2_sum / static_cast<sph::Real>(cl_smooth.size()));
    const sph::Real crossing_threshold = sph::Real(0.2) * smooth_rms;
    sph::Real period_sum = sph::Real(0);
    int period_count = 0;
    sph::Real last_crossing = sph::Real(-1);
    for (sph::Size i = 1; i < cl_smooth.size(); ++i) {
        if (cl_smooth[i - 1] < -crossing_threshold &&
            cl_smooth[i] >= -crossing_threshold) {
            if (last_crossing >= sph::Real(0)) {
                period_sum += time_history[i] - last_crossing;
                ++period_count;
            }
            last_crossing = time_history[i];
        }
    }
    const sph::Real period = period_count > 0
                                 ? period_sum / static_cast<sph::Real>(period_count)
                                 : sph::Real(0);
    const sph::Real st = (period > sph::Real(0) && cl_rms > sph::Real(1e-6))
                             ? reference_length / (std::max(u_mean, sph::Real(1e-6)) * period)
                             : sph::Real(0);

    sph::Real st_fft = sph::Real(0);
    if (cl_rms > sph::Real(1e-6) && cl_history.size() > 8) {
        const sph::Size n = cl_history.size();
        int best_k = 0;
        sph::Real best_power = sph::Real(0);
        for (sph::Size k = 1; k < n / 2; ++k) {
            sph::Real re = sph::Real(0);
            sph::Real im = sph::Real(0);
            for (sph::Size i = 0; i < n; ++i) {
                const sph::Real window =
                    sph::Real(0.5) -
                    sph::Real(0.5) * std::cos(
                        sph::Real(6.283185307179586) *
                        static_cast<sph::Real>(i) /
                        static_cast<sph::Real>(n - 1));
                const sph::Real value = (cl_history[i] - cl_mean) * window;
                const sph::Real phase =
                    sph::Real(6.283185307179586) *
                    static_cast<sph::Real>(k * i) / static_cast<sph::Real>(n);
                re += value * std::cos(phase);
                im -= value * std::sin(phase);
            }
            const sph::Real power = re * re + im * im;
            if (power > best_power) {
                best_power = power;
                best_k = static_cast<int>(k);
            }
        }
        if (best_k > 0 && u_mean > sph::Real(1e-6)) {
            const sph::Real frequency =
                static_cast<sph::Real>(best_k) /
                (static_cast<sph::Real>(n) * dt);
            if (frequency > sph::Real(0)) {
                st_fft = reference_length / (u_mean * frequency);
            }
        }
    }
    auto relative_error = [](sph::Real value, sph::Real reference) {
        return std::fabs(reference) > sph::Real(1e-14)
                   ? std::fabs(value - reference) / std::fabs(reference)
                   : sph::Real(0);
    };
    const sph::Real cd_error = relative_error(cd_mean, cd_reference);
    const sph::Real cl_error = relative_error(cl_mean, cl_reference);
    const sph::Real st_error = relative_error(st, st_reference);
    const bool gate_pass =
        !gate || ((cd_reference == sph::Real(0) || cd_error <= sph::Real(0.03)) &&
                  (cl_reference == sph::Real(0) || cl_error <= sph::Real(0.03)) &&
                  (st_reference == sph::Real(0) || st_error <= sph::Real(0.03)));

    std::cout << "{\"units\":\"" << sph::unit_system_name(units)
              << "\",\"freestream\":" << freestream
              << ",\"turbulence\":\""
              << sph::turbulence::turbulence_model_name(
                     scene.params.turbulence_model)
              << "\""
              << ",\"force_x\":" << force_x_out
              << ",\"force_y\":" << force_y_out
              << ",\"cd_mean\":" << cd_mean
              << ",\"cl_mean\":" << cl_mean
              << ",\"cl_rms\":" << cl_rms
              << ",\"cm_mean\":" << cm_mean
              << ",\"cd_grid\":" << cd_grid_mean
              << ",\"cl_grid\":" << cl_grid_mean
              << ",\"cm_grid\":" << cm_grid_mean
              << ",\"circulation_start\":" << circulation_start
              << ",\"circulation_end\":" << circulation_end
              << ",\"circulation_mean\":" << (samples > 0 ? circulation_sum / static_cast<sph::Real>(samples) : sph::Real(0))
              << ",\"circulation_surface\":" << circulation_surface
              << ",\"circulation_vorticity\":" << circulation_vorticity
              << ",\"st\":" << st
              << ",\"st_fft\":" << st_fft
              << ",\"u_mean\":" << u_mean
              << ",\"re\":" << (u_mean * reference_length / std::max(viscosity, sph::Real(1e-12)))
              << ",\"vy_rms\":" << vy_rms
              << ",\"vmax\":" << vmax
              << ",\"vy_rms\":" << vy_rms
              << ",\"samples\":" << samples
              << ",\"cd_error\":" << cd_error
              << ",\"cl_error\":" << cl_error
              << ",\"st_error\":" << st_error
              << ",\"gate_pass\":" << (gate_pass ? "true" : "false")
              << "}\n";
    return gate && !gate_pass ? 2 : 0;
}
