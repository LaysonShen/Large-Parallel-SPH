#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/physics/lattice_boltzmann.hpp"
#include "sph/preprocess/naca0012.hpp"

namespace {

sph::Real env_real(const char* name, sph::Real fallback) {
    const char* value = std::getenv(name);
    return value ? static_cast<sph::Real>(std::atof(value)) : fallback;
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}

std::string env_string(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string(fallback);
}

} // namespace

int main() {
    const std::string scene = env_string("SPH_SCENE", "cylinder");
    const bool naca = scene == "naca0012";
    const sph::Real dx = env_real("SPH_DX", naca ? sph::Real(0.01) : sph::Real(0.008));
    const sph::Real half_height = env_real("SPH_HALF_HEIGHT", naca ? sph::Real(0.5) : sph::Real(0.4));
    const sph::Real domain_max_x = env_real("SPH_DOMAIN_MAX_X", naca ? sph::Real(2.0) : sph::Real(2.0));
    const sph::Real x_min = naca ? sph::Real(-0.5) : sph::Real(0.0);
    const sph::Real chord = env_real("SPH_CHORD", sph::Real(0.5));
    const sph::Real diameter = env_real("SPH_DIAMETER", sph::Real(0.1));
    const sph::Real angle = env_real("SPH_ANGLE", sph::Real(0)) * sph::Real(3.14159265358979323846 / 180.0);
    const sph::Real reynolds = env_real("SPH_RE", naca ? sph::Real(500) : sph::Real(100));
    const sph::Real u_lattice = env_real("SPH_U_LATTICE", sph::Real(0.1));
    const int steps = env_int("SPH_STEPS", naca ? 20000 : 16000);
    const int warmup = env_int("SPH_WARMUP", naca ? 5000 : 3000);
    const int print_interval = env_int("SPH_PRINT_INTERVAL", 0);
    const sph::Real tolerance = env_real("SPH_TOLERANCE", sph::Real(1e-9));
    const bool csv = env_int("SPH_CSV", 0) != 0;
    const sph::Real center_x = naca ? sph::Real(0.5) : sph::Real(0.4);
    const sph::Real reference_length = naca ? chord : diameter;

    const int nx = std::max(16, static_cast<int>(std::round((domain_max_x - x_min) / dx)));
    const int ny = std::max(16, static_cast<int>(std::round((2 * half_height) / dx)));
    const sph::Real actual_dx = (domain_max_x - x_min) / static_cast<sph::Real>(nx);
    const sph::Real actual_dy = (2 * half_height) / static_cast<sph::Real>(ny);
    sph::physics::LatticeBoltzmann2D lbm(nx, ny, actual_dx, actual_dy, x_min, -half_height);
    const bool periodic_x = env_int("SPH_PERIODIC_X", naca ? 1 : 0) != 0;
    if (periodic_x) {
        lbm.set_boundary(sph::physics::LatticeBoltzmann2D::periodic(),
                         sph::physics::LatticeBoltzmann2D::periodic(),
                         sph::physics::LatticeBoltzmann2D::wall(),
                         sph::physics::LatticeBoltzmann2D::wall());
        lbm.set_body_force(env_real("SPH_GRAVITY_LATTICE", sph::Real(1e-6)), sph::Real(0));
    } else if (naca) {
        lbm.set_boundary(sph::physics::LatticeBoltzmann2D::inlet(),
                         sph::physics::LatticeBoltzmann2D::outlet(),
                         sph::physics::LatticeBoltzmann2D::far_field(),
                         sph::physics::LatticeBoltzmann2D::far_field());
    } else if (env_int("SPH_OPEN_Y", 0) != 0) {
        lbm.set_boundary(sph::physics::LatticeBoltzmann2D::inlet(),
                         sph::physics::LatticeBoltzmann2D::outlet(),
                         sph::physics::LatticeBoltzmann2D::far_field(),
                         sph::physics::LatticeBoltzmann2D::far_field());
    } else {
        lbm.set_boundary(sph::physics::LatticeBoltzmann2D::inlet(),
                         sph::physics::LatticeBoltzmann2D::outlet(),
                         sph::physics::LatticeBoltzmann2D::wall(),
                         sph::physics::LatticeBoltzmann2D::wall());
    }
    lbm.set_inlet_velocity(u_lattice, sph::Real(0));
    lbm.set_reynolds(reynolds, reference_length, u_lattice);

    auto rotate = [](const sph::Vec3& p, sph::Real a) {
        const sph::Real c = std::cos(a);
        const sph::Real s = std::sin(a);
        return sph::Vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
    };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const sph::Real x = x_min + (static_cast<sph::Real>(i) + sph::Real(0.5)) * actual_dx;
            const sph::Real y = -half_height + (static_cast<sph::Real>(j) + sph::Real(0.5)) * actual_dy;
            bool solid = false;
            if (naca) {
                const sph::Vec3 local = rotate(
                    sph::Vec3(x, y, 0) - sph::Vec3(center_x, 0, 0), angle);
                if (local.x >= 0 && local.x <= chord) {
                    const sph::Real thickness =
                        sph::preprocess::naca4_thickness(local.x / chord, 0.12) * chord;
                    solid = std::fabs(local.y) < thickness;
                }
            } else {
                const sph::Real rx = x - center_x;
                const sph::Real ry = y;
                solid = rx * rx + ry * ry < diameter * diameter * sph::Real(0.25);
            }
            lbm.set_solid(i, j, solid);
        }
    }
    lbm.initialize();
    if (!naca) {
        const sph::Real perturbation = env_real("SPH_PERTURB", sph::Real(0.015));
        lbm.perturb_velocity(center_x + sph::Real(0.12), sph::Real(0.06),
                             sph::Real(0.12), perturbation);
    }

    const sph::Real dt_physical = u_lattice * actual_dx; // U_physical = 1
    std::vector<sph::Real> cl_history;
    sph::Real cd_sum = 0;
    sph::Real cl_sum = 0;
    sph::Real cl2_sum = 0;
    sph::Real speed_sum = 0;
    int samples = 0;
    bool converged = false;
    sph::Real final_residual = 0;
    const sph::Real base_force = env_real("SPH_GRAVITY_LATTICE", sph::Real(1e-5));
    const sph::Real control_gain = env_real("SPH_FORCE_GAIN", sph::Real(2e-4));
    for (int step = 0; step < steps; ++step) {
        if (periodic_x && control_gain > sph::Real(0)) {
            const sph::Real g = base_force +
                control_gain * (u_lattice - lbm.mean_u());
            lbm.set_body_force(g, sph::Real(0));
        }
        final_residual = lbm.step();
        const sph::Real u_now = std::max(lbm.mean_u(), sph::Real(1e-6));
        const sph::Real cd = lbm.drag_coefficient(reference_length, u_now);
        const sph::Real cl = lbm.lift_coefficient(reference_length, u_now);
        if (naca) {
            if (step + 1 > warmup) {
                cd_sum += cd;
                cl_sum += cl;
                ++samples;
            }
            if (step + 1 > 1000 && final_residual < tolerance) {
                converged = true;
                break;
            }
        } else if (step + 1 > warmup) {
            cd_sum += cd;
            cl_sum += cl;
            cl2_sum += cl * cl;
            speed_sum += lbm.mean_u();
            cl_history.push_back(cl);
            ++samples;
            if (csv) std::cerr << (step + 1) * dt_physical << "," << cl << "\n";
        }
        if (print_interval > 0 && (step + 1) % print_interval == 0) {
            std::cerr << "step " << (step + 1)
                      << " residual=" << final_residual
                      << " cd=" << cd << " cl=" << cl
                      << " u=" << lbm.mean_u()
                      << " fx=" << lbm.force().x
                      << " cells=" << (nx * ny) << std::endl;
        }
    }
    const sph::Real cd_mean = samples > 0 ? cd_sum / static_cast<sph::Real>(samples) : sph::Real(0);
    const sph::Real cl_mean = samples > 0 ? cl_sum / static_cast<sph::Real>(samples) : sph::Real(0);
    const sph::Real cl_rms = samples > 0 ? std::sqrt(cl2_sum / static_cast<sph::Real>(samples)) : sph::Real(0);
    const sph::Real u_mean = samples > 0 ? speed_sum / static_cast<sph::Real>(samples) : sph::Real(0);
    sph::Real st = 0;
    sph::Real st_fft = 0;
    if (!naca && cl_history.size() > 32 && cl_rms > sph::Real(1e-7)) {
        const int window = std::max(1, static_cast<int>(sph::Real(0.04) / dt_physical));
        std::vector<sph::Real> smooth(cl_history.size(), sph::Real(0));
        for (sph::Size i = 0; i < cl_history.size(); ++i) {
            const sph::Size lo = i > static_cast<sph::Size>(window) ? i - window : 0;
            const sph::Size hi = std::min(cl_history.size(), i + static_cast<sph::Size>(window) + 1);
            sph::Real sum = 0;
            for (sph::Size k = lo; k < hi; ++k) sum += cl_history[k];
            smooth[i] = sum / static_cast<sph::Real>(hi - lo) - cl_mean;
        }
        std::vector<sph::Real> crossings;
        for (sph::Size i = 1; i < smooth.size(); ++i) {
            if (smooth[i - 1] < 0 && smooth[i] >= 0) {
                const sph::Real fraction = -smooth[i - 1] / (smooth[i] - smooth[i - 1]);
                crossings.push_back((static_cast<sph::Real>(i - 1) + fraction) * dt_physical);
            }
        }
        std::vector<sph::Real> periods;
        for (sph::Size i = 1; i < crossings.size(); ++i) {
            periods.push_back(crossings[i] - crossings[i - 1]);
        }
        if (!periods.empty()) {
            std::sort(periods.begin(), periods.end());
            const sph::Real period = periods[periods.size() / 2];
            if (period > sph::Real(1e-9)) {
                const sph::Real actual_speed = std::max(u_mean, sph::Real(1e-6));
                st = reference_length * u_lattice / (period * actual_speed);
            }
        }
        const sph::Size n = cl_history.size();
        int best_k = 0;
        sph::Real best_power = 0;
        std::vector<sph::Real> powers(n / 2, sph::Real(0));
        for (sph::Size k = 1; k < n / 2; ++k) {
            sph::Real re = 0;
            sph::Real im = 0;
            for (sph::Size i = 0; i < n; ++i) {
                const sph::Real window_value = sph::Real(0.5) - sph::Real(0.5) * std::cos(
                    sph::Real(6.283185307179586) * static_cast<sph::Real>(i) /
                    static_cast<sph::Real>(n - 1));
                const sph::Real value = (cl_history[i] - cl_mean) * window_value;
                const sph::Real phase = sph::Real(6.283185307179586) *
                    static_cast<sph::Real>(k * i) / static_cast<sph::Real>(n);
                re += value * std::cos(phase);
                im -= value * std::sin(phase);
            }
            const sph::Real power = re * re + im * im;
            powers[k] = power;
            if (power > best_power) { best_power = power; best_k = static_cast<int>(k); }
        }
        if (best_k > 0) {
            sph::Real peak = static_cast<sph::Real>(best_k);
            if (best_k > 1 && best_k + 1 < static_cast<int>(powers.size())) {
                const sph::Real left = powers[best_k - 1];
                const sph::Real center = powers[best_k];
                const sph::Real right = powers[best_k + 1];
                const sph::Real denominator = left - sph::Real(2) * center + right;
                if (std::fabs(denominator) > sph::Real(1e-30)) {
                    const sph::Real delta = sph::Real(0.5) * (left - right) / denominator;
                    peak += std::max(sph::Real(-0.5), std::min(sph::Real(0.5), delta));
                }
            }
            const sph::Real frequency = peak /
                (static_cast<sph::Real>(n) * dt_physical);
            const sph::Real actual_speed = std::max(u_mean, sph::Real(1e-6));
            st_fft = frequency * reference_length * u_lattice / actual_speed;
        }
    }
    std::cout << std::setprecision(10)
              << "{\"solver\":\"lbm\",\"scene\":\"" << scene
              << "\",\"nx\":" << nx << ",\"ny\":" << ny
              << ",\"dx\":" << actual_dx
              << ",\"re\":" << reynolds
              << ",\"steps\":" << steps
              << ",\"residual\":" << final_residual
              << ",\"converged\":" << (converged ? "true" : "false")
              << ",\"cd_mean\":" << cd_mean
              << ",\"cl_mean\":" << cl_mean
              << ",\"cl_rms\":" << cl_rms
              << ",\"st\":" << st
              << ",\"st_fft\":" << st_fft
              << ",\"u_mean\":" << u_mean
              << ",\"samples\":" << samples
              << "}\n";
    return 0;
}
