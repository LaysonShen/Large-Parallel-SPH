#include <cmath>
#include <iostream>
#include <vector>

#include "sph/physics/lattice_boltzmann.hpp"
#include "sph/preprocess/naca0012.hpp"
#include "sph/validation/vortex_panel.hpp"

namespace {
int failures = 0;
void check(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}
}

int main() {
    // Uniform periodic flow must remain uniform and finite.
    {
        sph::physics::LatticeBoltzmann2D lbm(32, 16, sph::Real(0.05), sph::Real(0.05), 0, 0);
        lbm.set_boundary(sph::physics::LatticeBoltzmann2D::periodic(),
                         sph::physics::LatticeBoltzmann2D::periodic(),
                         sph::physics::LatticeBoltzmann2D::periodic(),
                         sph::physics::LatticeBoltzmann2D::periodic());
        lbm.set_inlet_velocity(sph::Real(0.1), sph::Real(0));
        lbm.set_reynolds(sph::Real(100), sph::Real(0.1), sph::Real(0.1));
        lbm.initialize();
        for (int step = 0; step < 20; ++step) lbm.step();
        check(std::isfinite(lbm.mean_u()), "LBM uniform flow remains finite");
        check(std::fabs(lbm.mean_u() - sph::Real(0.1)) < sph::Real(1e-5),
              "LBM uniform flow preserves mean velocity");
    }
    // A coarse cylinder must produce a finite positive drag signal.
    {
        const int nx = 160;
        const int ny = 80;
        const sph::Real dx = sph::Real(0.01);
        const sph::Real x0 = 0;
        const sph::Real y0 = sph::Real(-0.4);
        sph::physics::LatticeBoltzmann2D lbm(nx, ny, dx, dx, x0, y0);
        lbm.set_boundary(sph::physics::LatticeBoltzmann2D::inlet(),
                         sph::physics::LatticeBoltzmann2D::outlet(),
                         sph::physics::LatticeBoltzmann2D::wall(),
                         sph::physics::LatticeBoltzmann2D::wall());
        lbm.set_inlet_velocity(sph::Real(0.1), sph::Real(0));
        lbm.set_reynolds(sph::Real(100), sph::Real(0.1), sph::Real(0.1));
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const sph::Real x = x0 + (static_cast<sph::Real>(i) + sph::Real(0.5)) * dx;
                const sph::Real y = y0 + (static_cast<sph::Real>(j) + sph::Real(0.5)) * dx;
                const sph::Real rx = x - sph::Real(0.4);
                lbm.set_solid(i, j, rx * rx + y * y < sph::Real(0.0025));
            }
        }
        lbm.initialize();
        for (int step = 0; step < 150; ++step) lbm.step();
        const sph::Real cd = lbm.drag_coefficient(sph::Real(0.1), sph::Real(0.1));
        check(std::isfinite(cd), "LBM cylinder drag is finite");
        check(cd > sph::Real(0), "LBM cylinder drag is positive");
    }
    // Steady NACA0012 panel solution: zero lift at zero incidence and a
    // plausible lift slope at five degrees, with a converged linear residual.
    {
        std::vector<sph::Vec3> contour = sph::preprocess::naca0012_surface(160, sph::Real(0.5));
        sph::Real residual0 = 0;
        const sph::Real cl0 = sph::validation::vortex_panel_lift(
            contour, sph::Real(0), sph::Real(0.5), sph::Real(1), &residual0);
        sph::Real residual5 = 0;
        const sph::Real cl5 = sph::validation::vortex_panel_lift(
            contour, sph::Real(5) * sph::Real(3.14159265358979323846 / 180.0),
            sph::Real(0.5), sph::Real(1), &residual5);
        check(std::fabs(cl0) < sph::Real(1e-8), "panel NACA0012 0 deg has zero lift");
        check(cl5 > sph::Real(0.55) && cl5 < sph::Real(0.66),
              "panel NACA0012 5 deg has plausible lift");
        check(residual0 < sph::Real(1e-10) && residual5 < sph::Real(1e-10),
              "panel linear system is converged");
    }
    if (failures == 0) std::cout << "CFD validation checks passed\n";
    return failures == 0 ? 0 : 1;
}
