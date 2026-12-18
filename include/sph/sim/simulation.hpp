#pragma once

#include <iomanip>
#include <sstream>
#include <string>

#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/io/vtk_writer.hpp"
#include "sph/physics/sph_solver.hpp"

namespace sph {
namespace sim {

// Time loop + file output.  The solver owns the particles; the simulation
// only decides how long to run and when to write VTK frames.
template <class Backend>
class Simulation {
public:
    Simulation(const Domain& domain, const typename physics::SphSolver<Backend>::Params& params)
        : solver_(domain, params) {}

    physics::SphSolver<Backend>& solver() { return solver_; }
    const physics::SphSolver<Backend>& solver() const { return solver_; }

    void run(int steps, Real dt, Real dt_max, int output_interval,
             const std::string& output_dir, bool automatic_dt) {
        io::ensure_directory(output_dir);

        for (int step = 0; step <= steps; ++step) {
            if (output_interval > 0 && step % output_interval == 0) {
                std::ostringstream name;
                name << output_dir << "/particles_" << std::setw(6)
                     << std::setfill('0') << step << ".vtk";
                io::write_vtk(name.str(), solver_.particles());
            }
            if (step == steps) break;

            const Real step_dt = automatic_dt ? solver_.recommended_dt(dt_max) : dt;
            solver_.step(step_dt);
        }
    }

private:
    physics::SphSolver<Backend> solver_;
};

} // namespace sim
} // namespace sph
