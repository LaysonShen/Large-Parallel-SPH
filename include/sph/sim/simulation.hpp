#pragma once

#include <iomanip>
#include <sstream>
#include <string>

#include "sph/comm/comm.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/io/cgns_writer.hpp"
#include "sph/io/output_format.hpp"
#include "sph/io/tecplot_writer.hpp"
#include "sph/io/vtk_writer.hpp"
#include "sph/io/vtp_writer.hpp"
#include "sph/physics/sph_solver.hpp"
#include "sph/sim/output_schedule.hpp"

namespace sph {
namespace sim {

// Time loop + file output.  The solver owns the particles; the simulation
// only decides how long to run and when to write a frame.
template <class Backend>
class Simulation {
public:
    Simulation(const Domain& domain,
               const typename physics::SphSolver<Backend>::Params& params,
               const comm::Comm* communicator = nullptr)
        : solver_(domain, params, communicator) {}

    physics::SphSolver<Backend>& solver() { return solver_; }
    const physics::SphSolver<Backend>& solver() const { return solver_; }

    void run(int steps, Real dt, Real dt_max, int output_frequency,
             const std::string& output_dir, bool automatic_dt,
             io::OutputFormat format = io::OutputFormat::VtkXmlUnstructuredGrid) {
        validate_output_frequency(output_frequency);
        io::ensure_directory(output_dir);

        for (int step = 0; step <= steps; ++step) {
            if (output_frame_due(step, steps, output_frequency)) {
                std::ostringstream name;
                name << output_dir << "/particles_" << std::setw(6)
                     << std::setfill('0') << step;
                write_frame(name.str(), format, solver_.particles());
            }
            if (step == steps) break;

            const Real step_dt = automatic_dt ? solver_.recommended_dt(dt_max) : dt;
            solver_.step(step_dt);
        }
    }

private:
    static void write_frame(const std::string& base, io::OutputFormat format,
                            const ParticleSet<Backend>& particles) {
        switch (format) {
        case io::OutputFormat::VtkXmlUnstructuredGrid:
            io::write_vtk(base, particles);
            break;
        case io::OutputFormat::VtkXmlPolyData:
            io::write_vtp(base + ".vtp", particles);
            break;
        case io::OutputFormat::TecplotAscii:
            io::write_tecplot_ascii(base + ".dat", particles);
            break;
        case io::OutputFormat::Cgns:
            io::write_cgns(base + ".cgns", particles);
            break;
        }
    }

    physics::SphSolver<Backend> solver_;
};

} // namespace sim
} // namespace sph
