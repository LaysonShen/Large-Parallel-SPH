#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "sph/preprocess/naca0012.hpp"
#include "sph/validation/vortex_panel.hpp"

namespace {
sph::Real env_real(const char* name, sph::Real fallback) {
    const char* value = std::getenv(name);
    return value ? static_cast<sph::Real>(std::atof(value)) : fallback;
}
int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}
}

int main() {
    const sph::Real angle_deg = env_real("SPH_ANGLE", sph::Real(0));
    const sph::Real angle = angle_deg * sph::Real(3.14159265358979323846 / 180.0);
    const sph::Real chord = env_real("SPH_CHORD", sph::Real(0.5));
    const int points = env_int("SPH_POINTS", 160);
    const bool csv = env_int("SPH_CSV", 0) != 0;
    std::vector<sph::Vec3> contour = sph::preprocess::naca0012_surface(points, chord);
    sph::Real residual = 0;
    const sph::Real cl = sph::validation::vortex_panel_lift(
        contour, angle, chord, sph::Real(1), &residual);
    if (csv) {
        for (sph::Size i = 0; i < contour.size(); ++i) {
            std::cerr << contour[i].x << "," << contour[i].y << "\n";
        }
    }
    std::cout << std::setprecision(12)
              << "{\"solver\":\"panel\",\"scene\":\"naca0012\""
              << ",\"angle_deg\":" << angle_deg
              << ",\"chord\":" << chord
              << ",\"points\":" << points
              << ",\"cl\":" << cl
              << ",\"cd\":0"
              << ",\"cm\":0"
              << ",\"residual\":" << residual
              << ",\"converged\":" << (residual < sph::Real(1e-10) ? "true" : "false")
              << "}\n";
    return 0;
}
