#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/comm/comm.hpp"
#include "sph/comm/distributed_particle_set.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/comm/slab_halo_exchange.hpp"
#include "sph/comm/slab_load_balance.hpp"
#include "sph/comm/slab_particle_migration.hpp"
#include "sph/core/types.hpp"
#include "sph/io/cgns_writer.hpp"
#include "sph/io/checkpoint.hpp"
#include "sph/io/output_format.hpp"
#include "sph/io/tecplot_writer.hpp"
#include "sph/io/vtk_writer.hpp"
#include "sph/io/vtp_writer.hpp"
#include "sph/physics/forces.hpp"
#include "sph/physics/sph_solver.hpp"
#include "sph/sim/output_schedule.hpp"

namespace sph {
namespace sim {

struct DistributedStepStats {
    Size ghost_count;
    comm::SlabMigrationStats migration;
};

// Move particles one slab at a time until every rank owns only particles
// inside its current slab.  A single pass is insufficient after a large
// load-balance boundary move: a particle can be several slabs away from its
// new owner and would otherwise be forwarded only one rank per call.
template <class Backend>
comm::SlabMigrationStats migrate_slab_particles_until_settled(
        ParticleSet<Backend>& particles,
        const comm::SlabDecomposition& slabs,
        const comm::Comm& communicator, int tag = 200, bool trace = false,
        std::vector<Real>* smoothing_lengths = nullptr) {
    comm::SlabMigrationStats total;
    const int max_passes = std::max(1, slabs.size());
    for (int pass = 0; pass < max_passes; ++pass) {
        const comm::SlabMigrationStats step =
            comm::migrate_slab_particles(particles, slabs, communicator,
                                         tag, trace, smoothing_lengths);
        total.sent_lower += step.sent_lower;
        total.sent_upper += step.sent_upper;
        total.received_lower += step.received_lower;
        total.received_upper += step.received_upper;
        const Real moved = communicator.allreduce_sum(
            static_cast<Real>(step.sent_lower + step.sent_upper));
        if (!(moved > Real(0))) break;
    }
    total.remaining = particles.size();
    return total;
}
// One distributed solver step for a slab-decomposed particle set:
//   halo exchange -> local+ghost neighbour search/solver -> owned extraction
//   -> particle migration.
// The solver's ParticleSet must contain only particles owned by this rank on
// entry; on exit it contains only particles owned after migration.
template <class Backend>
DistributedStepStats distributed_step(
        physics::SphSolver<Backend>& solver,
        const comm::SlabDecomposition& slabs,
        const comm::Comm& communicator,
        Real dt,
        Real halo_width,
        int halo_tag = 100,
        int migration_tag = 200, bool trace = false,
        std::vector<Real>* smoothing_lengths = nullptr) {
    auto mark = [&](const char* phase) {
        if (!trace) return;
        std::cerr << "rank " << communicator.rank() << " " << phase
                  << std::endl;
    };
    mark("halo_begin");
    const std::vector<comm::GhostParticle> ghosts =
        comm::exchange_slab_halo(solver.particles(), slabs, communicator,
                                 halo_width, halo_tag,
                                 smoothing_lengths);
    mark("halo_end");

    solver.particles() = comm::make_local_with_ghosts(solver.particles(), ghosts);
    if (smoothing_lengths) {
        std::vector<Real> local_h = *smoothing_lengths;
        local_h.reserve(local_h.size() + ghosts.size());
        for (Size g = 0; g < ghosts.size(); ++g) {
            local_h.push_back(ghosts[g].h > Real(0)
                                ? ghosts[g].h
                                : solver.params().h);
        }
        solver.set_smoothing_length(local_h);
    }
    mark("solve_begin");
    solver.step(dt);
    mark("solve_end");
    solver.particles() = comm::extract_owned_particles(solver.particles());
    mark("extract_end");

    DistributedStepStats stats;
    stats.ghost_count = ghosts.size();
    mark("migrate_begin");
    stats.migration = migrate_slab_particles_until_settled(
        solver.particles(), slabs, communicator, migration_tag, trace,
        smoothing_lengths);
    mark("migrate_end");
    return stats;
}

namespace distributed_detail {

template <class Backend>
void write_frame(const std::string& base, io::OutputFormat format,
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

template <class Backend>
std::vector<Vec3> owned_positions(const ParticleSet<Backend>& particles) {
    typename Backend::template View<Vec3> position = particles.position;
    backend::HostBuffer<Backend, Vec3> host(position, false);
    std::vector<Vec3> result(particles.local_count);
    for (Size i = 0; i < particles.local_count; ++i) {
        result[i] = host[i];
    }
    return result;
}

inline std::string merged_frame_filename(int step) {
    std::ostringstream name;
    name << "particles_" << std::setw(6) << std::setfill('0') << step;
    return name.str();
}

inline std::string part_frame_filename(int step, int rank) {
    std::ostringstream name;
    name << merged_frame_filename(step) << "_r" << rank;
    return name.str();
}

inline std::string frame_name(const std::string& directory, int step,
                             int rank, int size) {
    return directory + "/" +
           (size > 1 ? part_frame_filename(step, rank)
                     : merged_frame_filename(step));
}

inline std::string merged_frame_name(const std::string& directory, int step) {
    return directory + "/" + merged_frame_filename(step);
}

inline std::string part_frame_name(const std::string& directory, int step,
                                   int rank) {
    return directory + "/" + part_frame_filename(step, rank);
}

// A compact, fixed-size output record: position, velocity, density, pressure
// and material.  The layout is explicit (memcpy on every field) so gathered
// buffers do not depend on compiler padding.
inline Size output_particle_record_size() {
    return Size(8) * sizeof(Real) + sizeof(Index);
}

inline void write_record_real(unsigned char* record, Size index, Real value) {
    std::memcpy(record + index * sizeof(Real), &value, sizeof(Real));
}

inline void write_record_index(unsigned char* record, Index value) {
    std::memcpy(record + Size(8) * sizeof(Real), &value, sizeof(Index));
}

inline Real read_record_real(const unsigned char* record, Size index) {
    Real value = Real(0);
    std::memcpy(&value, record + index * sizeof(Real), sizeof(Real));
    return value;
}

inline Index read_record_index(const unsigned char* record) {
    Index value = 0;
    std::memcpy(&value, record + Size(8) * sizeof(Real), sizeof(Index));
    return value;
}

// Pack only the owned prefix of a rank-local particle set.  Ghost entries are
// never part of an output file or a global merge.
template <class Backend>
std::vector<unsigned char> pack_output_particles(
        const ParticleSet<Backend>& particles) {
    if (particles.local_count > particles.count) {
        throw std::runtime_error("particle local_count exceeds count");
    }
    const Size n = particles.local_count;
    const Size record_size = output_particle_record_size();
    if (n > std::numeric_limits<Size>::max() / record_size) {
        throw std::runtime_error("particle output buffer is too large");
    }
    std::vector<unsigned char> packed(n * record_size);
    if (n == 0) return packed;

    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::RealView density_view = particles.density;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    backend::HostBuffer<Backend, Vec3> position(position_view, false);
    backend::HostBuffer<Backend, Vec3> velocity(velocity_view, false);
    backend::HostBuffer<Backend, Real> density(density_view, false);
    backend::HostBuffer<Backend, Real> pressure(pressure_view, false);
    backend::HostBuffer<Backend, Index> material(material_view, false);

    for (Size i = 0; i < n; ++i) {
        unsigned char* record = packed.data() + i * record_size;
        const Vec3 p = position[i];
        const Vec3 v = velocity[i];
        write_record_real(record, 0, p.x);
        write_record_real(record, 1, p.y);
        write_record_real(record, 2, p.z);
        write_record_real(record, 3, v.x);
        write_record_real(record, 4, v.y);
        write_record_real(record, 5, v.z);
        write_record_real(record, 6, density[i]);
        write_record_real(record, 7, pressure[i]);
        write_record_index(record, material[i]);
    }
    return packed;
}

template <class Backend>
ParticleSet<Backend> unpack_output_particles(
        const std::vector<unsigned char>& packed) {
    const Size record_size = output_particle_record_size();
    if (packed.size() % record_size != 0) {
        throw std::runtime_error("merged particle payload has an invalid size");
    }
    const Size n = packed.size() / record_size;
    ParticleSet<Backend> particles;
    particles.resize(n);
    if (n == 0) return particles;

    typename ParticleSet<Backend>::Vec3View position_view = particles.position;
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::RealView density_view = particles.density;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    {
        backend::HostBuffer<Backend, Vec3> position(position_view, true, false);
        backend::HostBuffer<Backend, Vec3> velocity(velocity_view, true, false);
        backend::HostBuffer<Backend, Real> density(density_view, true, false);
        backend::HostBuffer<Backend, Real> pressure(pressure_view, true, false);
        backend::HostBuffer<Backend, Index> material(material_view, true, false);
        for (Size i = 0; i < n; ++i) {
            const unsigned char* record = packed.data() + i * record_size;
            position[i] = Vec3(read_record_real(record, 0),
                               read_record_real(record, 1),
                               read_record_real(record, 2));
            velocity[i] = Vec3(read_record_real(record, 3),
                               read_record_real(record, 4),
                               read_record_real(record, 5));
            density[i] = read_record_real(record, 6);
            pressure[i] = read_record_real(record, 7);
            material[i] = read_record_index(record);
        }
    }
    return particles;
}

template <class Backend>
void write_part_frame(const std::string& base, io::OutputFormat format,
                      const ParticleSet<Backend>& particles) {
    switch (format) {
    case io::OutputFormat::VtkXmlUnstructuredGrid:
        io::write_vtu(base + ".vtu", particles);
        break;
    case io::OutputFormat::VtkXmlPolyData:
        io::write_vtp(base + ".vtp", particles);
        break;
    case io::OutputFormat::TecplotAscii:
        if (particles.count > 0) {
            io::write_tecplot_ascii(base + ".dat", particles);
        }
        break;
    case io::OutputFormat::Cgns:
        if (particles.count > 0) {
            io::write_cgns(base + ".cgns", particles);
        }
        break;
    }
}

template <class Backend>
void write_owned_frame(const std::string& base, io::OutputFormat format,
                       const ParticleSet<Backend>& particles) {
    if (particles.local_count > particles.count) {
        throw std::runtime_error("particle local_count exceeds count");
    }
    if (particles.local_count == 0) {
        // VTK XML/VTP can represent an empty partition.  Tecplot ASCII and
        // CGNS cannot, so an empty partition has no file in those formats.
        if (format == io::OutputFormat::VtkXmlUnstructuredGrid ||
            format == io::OutputFormat::VtkXmlPolyData) {
            const ParticleSet<Backend> empty;
            write_part_frame(base, format, empty);
        }
        return;
    }
    if (particles.local_count == particles.count) {
        write_part_frame(base, format, particles);
        return;
    }
    const ParticleSet<Backend> owned =
        comm::extract_owned_particles(particles);
    write_part_frame(base, format, owned);
}

template <class Backend>
void write_output_frame(const std::string& output_dir, int step,
                        io::OutputFormat format, bool output_parts,
                        const comm::Comm& communicator,
                        const ParticleSet<Backend>& particles) {
    const std::vector<unsigned char> local =
        pack_output_particles<Backend>(particles);
    const std::vector<unsigned char> gathered = communicator.gather_bytes(
        local.empty() ? nullptr : local.data(), local.size());

    if (output_parts && communicator.size() > 1) {
        write_owned_frame(
            part_frame_name(output_dir, step, communicator.rank()),
            format, particles);
        if (format == io::OutputFormat::VtkXmlUnstructuredGrid) {
            // Make sure every partition .vtu exists before rank 0 publishes
            // the .vtm master index that references them.
            communicator.barrier();
        }
    }
    if (communicator.rank() == 0) {
        const ParticleSet<Backend> merged =
            unpack_output_particles<Backend>(gathered);
        const std::string merged_base =
            merged_frame_name(output_dir, step);
        if (format == io::OutputFormat::VtkXmlUnstructuredGrid) {
            io::write_vtu(merged_base + ".vtu", merged);
            std::vector<std::string> blocks;
            if (output_parts && communicator.size() > 1) {
                for (int rank = 0; rank < communicator.size(); ++rank) {
                    blocks.push_back(part_frame_filename(step, rank) + ".vtu");
                }
            } else {
                blocks.push_back(merged_frame_filename(step) + ".vtu");
            }
            io::write_vtm(merged_base + ".vtm", blocks);
        } else {
            write_frame(merged_base, format, merged);
        }
    }
}

inline std::string checkpoint_name(const std::string& directory, int step,
                                  int rank) {
    std::ostringstream name;
    name << directory << "/checkpoint_" << std::setw(6) << std::setfill('0')
         << step << "_r" << rank << ".chk";
    return name.str();
}

template <class Backend>
void particle_diagnostics(const physics::SphSolver<Backend>& solver,
                          Real rho0, Real& max_velocity,
                          Real& max_density_error, Real& pressure_min,
                          Real& pressure_max) {
    max_velocity = Real(0);
    max_density_error = Real(0);
    pressure_min = Real(0);
    pressure_max = Real(0);
    bool first_pressure = true;
    const ParticleSet<Backend>& particles = solver.particles();
    typename ParticleSet<Backend>::Vec3View velocity_view = particles.velocity;
    typename ParticleSet<Backend>::RealView density_view = particles.density;
    typename ParticleSet<Backend>::RealView pressure_view = particles.pressure;
    typename ParticleSet<Backend>::IndexView material_view = particles.material;
    backend::HostBuffer<Backend, Vec3> velocity(velocity_view, false);
    backend::HostBuffer<Backend, Real> density(density_view, false);
    backend::HostBuffer<Backend, Real> pressure(pressure_view, false);
    backend::HostBuffer<Backend, Index> material(material_view, false);
    const Real rho = rho0 > Real(1e-30) ? rho0 : Real(1);
    for (Size i = 0; i < particles.local_count; ++i) {
        if (material[i] == material_boundary) continue;
        const Real speed = norm(velocity[i]);
        if (speed > max_velocity) max_velocity = speed;
        const Real density_error = std::fabs(density[i] - rho) / rho;
        if (density_error > max_density_error) {
            max_density_error = density_error;
        }
        if (first_pressure || pressure[i] < pressure_min) {
            pressure_min = pressure[i];
        }
        if (first_pressure || pressure[i] > pressure_max) {
            pressure_max = pressure[i];
        }
        first_pressure = false;
    }
}
} // namespace distributed_detail

struct DistributedRunOptions {
    int steps;
    Real dt;
    Real dt_max;
    int output_interval;    // legacy alias for output_frequency (0 = unused)
    int output_frequency;   // -1 final only, 0 disabled, n > 0 every n steps
    bool output_parts;      // also write per-rank particles_<step>_r<rank>
    bool output_initial;    // legacy output_interval initial-state output
    std::string output_dir;
    bool automatic_dt;
    Real halo_width;
    io::OutputFormat format;
    int checkpoint_interval;
    std::string checkpoint_dir;
    int load_balance_interval;
    Size load_balance_bins;
    int halo_tag;
    int migration_tag;
    std::string history_file;
    int history_interval;
    Real divergence_limit;
    Real density_error_limit;
    Real pressure_limit;
    Vec3 force_center;
    Real force_radius;
    Real reference_length;
    Real reference_speed;
    Real reference_density;
    bool steady;
    Real steady_tolerance;
    int watchdog_seconds;
    bool trace_collectives;
    bool history_verbose;

    DistributedRunOptions()
        : steps(0), dt(Real(0)), dt_max(Real(0)), output_interval(0),
          output_frequency(-1), output_parts(false), output_initial(false),
          output_dir("output"), automatic_dt(false), halo_width(Real(0)),
          format(io::OutputFormat::VtkXmlUnstructuredGrid),
          checkpoint_interval(0),
          checkpoint_dir("checkpoint"), load_balance_interval(0),
          load_balance_bins(256), halo_tag(100), migration_tag(200),
          history_file(), history_interval(1),
          divergence_limit(Real(1e6)), density_error_limit(Real(1)),
          pressure_limit(Real(1e12)), force_center(), force_radius(Real(0)),
          reference_length(Real(1)), reference_speed(Real(1)),
          reference_density(Real(1000)), steady(false),
          steady_tolerance(Real(1e-6)), watchdog_seconds(120),
          trace_collectives(false), history_verbose(true) {}
};

// Distributed time loop with globally merged output and optional per-rank
// partition files, optional checkpoints and optional histogram-based slab
// rebalancing.  slabs is updated in place when load balancing runs, and
// particles are migrated immediately to the new ownership ranges.
template <class Backend>
void run_distributed(physics::SphSolver<Backend>& solver,
                     comm::SlabDecomposition& slabs,
                     const comm::Comm& communicator,
                     const DistributedRunOptions& options,
                     std::vector<Real>* smoothing_lengths = nullptr) {
    io::ensure_directory(options.output_dir);
    std::ofstream history;
    if (communicator.rank() == 0 && !options.history_file.empty()) {
        history.open(options.history_file.c_str());
        if (!history) {
            throw std::runtime_error(
                "cannot open history file: " + options.history_file);
        }
        history << "iteration,"
               << (options.steady ? "pseudo_time" : "time")
               << ",dt,iterations,residual,log10_residual,"
               << "divergence_before,divergence_after,"
               << "pressure_min,pressure_max,max_velocity,"
               << "max_density_error,du_rel,drho_rel,dp_rel,cl,cd,cm,particles,rank_min,rank_max,rank_imbalance,"
               << "converged\n";
        history.flush();
    }
    Real history_time = Real(0);
    Real previous_velocity = Real(0);
    Real previous_density_error = Real(0);
    Real previous_pressure = Real(0);
    Real previous_cl = Real(0);
    Real previous_cd = Real(0);
    Real previous_cm = Real(0);
    bool have_previous = false;
    int steady_count = 0;
    std::atomic<unsigned long long> watchdog_heartbeat(0);
    std::atomic<bool> watchdog_done(false);
    if (options.watchdog_seconds > 0) {
        std::thread([&]() {
            auto last_beat = watchdog_heartbeat.load();
            auto last_change = std::chrono::steady_clock::now();
            while (!watchdog_done.load()) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const auto beat = watchdog_heartbeat.load();
                const auto now = std::chrono::steady_clock::now();
                if (beat != last_beat) {
                    last_beat = beat;
                    last_change = now;
                    continue;
                }
                if (std::chrono::duration_cast<std::chrono::seconds>(
                        now - last_change).count() >=
                    options.watchdog_seconds) {
                    std::cerr
                        << "watchdog: no progress for "
                        << options.watchdog_seconds
                        << " s; terminating the process"
                        << std::endl;
                    std::_Exit(3);
                }
            }
        }).detach();
    }
    if (options.checkpoint_interval > 0) {
        io::ensure_directory(options.checkpoint_dir);
    }

    int output_frequency = options.output_frequency;
    bool include_initial = options.output_initial;
    if (options.output_interval > 0 && options.output_frequency == -1) {
        // Deprecated output_interval callers keep the old initial-state and
        // multiple-of-interval schedule.
        output_frequency = options.output_interval;
        include_initial = true;
    }
    validate_output_frequency(output_frequency);

    Real last_dt = options.dt;

    for (int step = 0; step <= options.steps; ++step) {
        ++watchdog_heartbeat;
        if (output_frame_due(step, options.steps, output_frequency,
                             include_initial)) {
            distributed_detail::write_output_frame(
                options.output_dir, step, options.format, options.output_parts,
                communicator, solver.particles());
        }

        if (options.checkpoint_interval > 0 &&
            step % options.checkpoint_interval == 0) {
            io::CheckpointMetadata metadata;
            metadata.step = static_cast<std::uint64_t>(step);
            metadata.dt = last_dt;
            metadata.rank = communicator.rank();
            metadata.rank_count = communicator.size();
            const comm::SlabBounds bounds = slabs.bounds(communicator.rank());
            metadata.slab_lower = bounds.lower;
            metadata.slab_upper = bounds.upper;
            metadata.periodic = slabs.periodic();
            io::write_checkpoint(
                distributed_detail::checkpoint_name(
                    options.checkpoint_dir, step, communicator.rank()),
                solver.particles(), metadata);
        }

        if (step == options.steps) break;

        if (options.load_balance_interval > 0 && step > 0 &&
            step % options.load_balance_interval == 0) {
            const std::vector<Vec3> positions =
                distributed_detail::owned_positions(solver.particles());
            const std::vector<Real> boundaries =
                comm::compute_balanced_slab_boundaries(
                    solver.domain(), slabs, communicator, positions,
                    options.load_balance_bins);
            slabs = comm::SlabDecomposition(boundaries, slabs.periodic());
            migrate_slab_particles_until_settled(
                solver.particles(), slabs, communicator,
                options.migration_tag, options.trace_collectives,
                smoothing_lengths);
        }

        if (smoothing_lengths) {
            solver.set_smoothing_length(*smoothing_lengths);
        }
        const Real step_dt = options.automatic_dt
                                 ? solver.recommended_dt(options.dt_max)
                                 : options.dt;
        last_dt = step_dt;
        history_time += step_dt;
        bool local_failed = false;
        std::string failure_message;
        try {
            distributed_step(solver, slabs, communicator, step_dt,
                             options.halo_width, options.halo_tag,
                             options.migration_tag, options.trace_collectives,
                             smoothing_lengths);
        } catch (const std::exception& error) {
            local_failed = true;
            failure_message = error.what();
        }
        const Real failed = communicator.allreduce_sum(
            local_failed ? Real(1) : Real(0));
        if (failed > Real(0)) {
            if (communicator.rank() == 0) {
                if (history.is_open()) {
                    history << step + 1 << ',' << history_time << ','
                            << step_dt
                            << ",,,,,,,,,,,0,failed\n";
                    history.flush();
                }
                std::cout << "step " << step + 1 << " FAILED: "
                          << failure_message << std::endl;
            }
            communicator.abort(1);
            throw std::runtime_error(
                "solution diverged at step " + std::to_string(step + 1));
        }

        const physics::PressureProjectionResult& projection =
            solver.last_projection();
        Real local_velocity = Real(0);
        Real local_density_error = Real(0);
        Real local_pressure_min = Real(0);
        Real local_pressure_max = Real(0);
        distributed_detail::particle_diagnostics(
            solver, solver.params().rho0, local_velocity,
            local_density_error, local_pressure_min, local_pressure_max);
        const Real max_velocity = communicator.allreduce_max(local_velocity);
        const Real max_density_error =
            communicator.allreduce_max(local_density_error);
        const Real pressure_min =
            -communicator.allreduce_max(-local_pressure_min);
        const Real pressure_max =
            communicator.allreduce_max(local_pressure_max);
        const Real pressure_abs =
            std::max(std::fabs(pressure_min), std::fabs(pressure_max));
        const Real total_particles_real = communicator.allreduce_sum(
            static_cast<Real>(solver.particles().local_count));
        const Size total_particles =
            static_cast<Size>(total_particles_real + Real(0.5));
        const Real local_particles_real =
            static_cast<Real>(solver.particles().local_count);
        const Real max_rank_particles =
            communicator.allreduce_max(local_particles_real);
        const Real min_rank_particles =
            -communicator.allreduce_max(-local_particles_real);
        const Real mean_rank_particles =
            communicator.size() > 0
                ? total_particles_real / static_cast<Real>(communicator.size())
                : Real(0);
        const Real rank_imbalance =
            max_rank_particles > Real(0)
                ? (max_rank_particles - mean_rank_particles) /
                      max_rank_particles
                : Real(0);
        Real cl = Real(0);
        Real cd = Real(0);
        Real cm = Real(0);
        if (options.force_radius > Real(0)) {
            solver.refresh_cells();
            const physics::BoundaryRegion region(
                options.force_center, options.force_radius);
            const physics::HydrodynamicForce local_force =
                physics::boundary_hydrodynamic_force(
                    solver.particles(), solver.cells(),
                    solver.domain(), solver.params().h,
                    solver.params().dimension,
                    solver.params().kinematic_viscosity,
                    solver.params().viscosity_scheme,
                    options.force_center, nullptr, &region, false);
            const Real fx =
                communicator.allreduce_sum(local_force.force.x);
            const Real fy =
                communicator.allreduce_sum(local_force.force.y);
            const Real mz =
                communicator.allreduce_sum(local_force.moment.z);
            const Real q = Real(0.5) * options.reference_density *
                           options.reference_speed *
                           options.reference_speed *
                           options.reference_length;
            if (q > Real(1e-30)) {
                cd = fx / q;
                cl = fy / q;
                cm = mz / (q * options.reference_length);
            }
        }
        const Real epsilon = Real(1e-30);
        const Real velocity_change =
            previous_velocity > epsilon
                ? std::fabs(max_velocity - previous_velocity) /
                      previous_velocity
                : Real(0);
        const Real density_change =
            previous_density_error > epsilon
                ? std::fabs(max_density_error - previous_density_error) /
                      previous_density_error
                : Real(0);
        const Real pressure_change =
            previous_pressure > epsilon
                ? std::fabs(pressure_abs - previous_pressure) /
                      previous_pressure
                : Real(0);
        Real cl_change = Real(0);
        Real cd_change = Real(0);
        Real cm_change = Real(0);
        if (have_previous) {
            cl_change = std::fabs(cl - previous_cl) /
                        std::max(std::fabs(previous_cl), epsilon);
            cd_change = std::fabs(cd - previous_cd) /
                        std::max(std::fabs(previous_cd), epsilon);
            cm_change = std::fabs(cm - previous_cm) /
                        std::max(std::fabs(previous_cm), epsilon);
        }
        if (options.steady && have_previous) {
            const Real worst_change = std::max(
                std::max(std::max(velocity_change, density_change),
                         std::max(pressure_change, cl_change)),
                std::max(cd_change, cm_change));
            if (worst_change < options.steady_tolerance) {
                ++steady_count;
            } else {
                steady_count = 0;
            }
        }
        const bool finite =
            std::isfinite(max_velocity) &&
            std::isfinite(max_density_error) &&
            std::isfinite(pressure_min) && std::isfinite(pressure_max) &&
            std::isfinite(projection.residual_norm);
        const bool diverged =
            !finite || max_velocity > options.divergence_limit ||
            max_density_error > options.density_error_limit ||
            pressure_abs > options.pressure_limit;
        if (communicator.rank() == 0 &&
            (options.history_interval <= 0 ||
             (step + 1) % options.history_interval == 0 || diverged)) {
            if (history.is_open()) {
                history << step + 1 << ',' << history_time << ','
                        << step_dt << ',' << projection.iterations << ','
                        << projection.residual_norm << ','
                        << std::log10(std::max(
                               projection.residual_norm, Real(1e-300))) << ','
                        << projection.max_divergence_before << ','
                        << projection.max_divergence_after << ','
                        << pressure_min << ',' << pressure_max << ','
                        << max_velocity << ',' << max_density_error << ','
                        << velocity_change << ',' << density_change << ','
                        << pressure_change << ',' << cl << ',' << cd << ','
                        << cm << ',' << total_particles << ',' << min_rank_particles << ',' << max_rank_particles << ',' << rank_imbalance << ',' << (diverged ? 0 : 1) << '\n';
                history.flush();
            }
            if (options.history_verbose) {
                std::cout << "step " << step + 1 << " t=" << history_time
                          << " it=" << projection.iterations
                          << " res=" << projection.residual_norm
                          << " log10_res="
                          << std::log10(std::max(
                                 projection.residual_norm, Real(1e-300)))
                          << " div=" << projection.max_divergence_after
                          << " dvmax=" << projection.max_velocity_change
                          << " proj_pmin=" << projection.pressure_min
                          << " proj_pmax=" << projection.pressure_max
                          << " vmax=" << max_velocity
                          << " rho_err=" << max_density_error
                          << " du=" << velocity_change
                          << " drho=" << density_change
                          << " dp=" << pressure_change
                          << " cl=" << cl << " cd=" << cd
                          << " cm=" << cm
                          << " p=" << total_particles
                          << " pmin=" << min_rank_particles
                          << " pmax=" << max_rank_particles
                          << " imb=" << rank_imbalance;
                if (diverged) std::cout << " DIVERGED";
                std::cout << std::endl;
            }
        }
        if (diverged) {
            communicator.abort(1);
            throw std::runtime_error(
                "solution diverged at step " + std::to_string(step + 1));
        }
        previous_velocity = max_velocity;
        previous_density_error = max_density_error;
        previous_pressure = pressure_abs;
        previous_cl = cl;
        previous_cd = cd;
        previous_cm = cm;
        have_previous = true;
        if (options.steady && steady_count >= 5) {
            if (communicator.rank() == 0 && options.history_verbose) {
                std::cout << "steady state converged at iteration "
                          << step + 1 << std::endl;
            }
            if (output_frequency == -1 ||
                output_frame_due(step + 1, options.steps, output_frequency,
                                 include_initial)) {
                distributed_detail::write_output_frame(
                    options.output_dir, step + 1, options.format,
                    options.output_parts, communicator, solver.particles());
            }
            break;
        }
    }
    watchdog_done = true;
}

// Backward-compatible convenience overload without checkpoints or rebalancing.
template <class Backend>
void run_distributed(physics::SphSolver<Backend>& solver,
                     const comm::SlabDecomposition& slabs,
                     const comm::Comm& communicator,
                     int steps, Real dt, Real dt_max, int output_interval,
                     const std::string& output_dir, bool automatic_dt,
                     Real halo_width,
                     io::OutputFormat format =
                         io::OutputFormat::VtkXmlUnstructuredGrid) {
    DistributedRunOptions options;
    options.steps = steps;
    options.dt = dt;
    options.dt_max = dt_max;
    options.output_interval = output_interval;
    options.output_frequency = output_interval > 0 ? -1 : 0;
    options.output_parts = true; // preserve legacy per-rank output files
    options.output_dir = output_dir;
    options.automatic_dt = automatic_dt;
    options.halo_width = halo_width;
    options.format = format;

    comm::SlabDecomposition local_slabs = slabs;
    run_distributed(solver, local_slabs, communicator, options);
}

// Restart from per-rank checkpoint files.  Every rank reads its own file; the
// slab boundaries stored in the metadata are combined into a new
// SlabDecomposition with one allreduce per rank.
template <class Backend>
io::CheckpointMetadata restart_distributed(
        physics::SphSolver<Backend>& solver,
        comm::SlabDecomposition& slabs,
        const comm::Comm& communicator,
        const std::string& checkpoint_path) {
    io::CheckpointMetadata metadata;
    solver.particles() = io::read_checkpoint<Backend>(checkpoint_path, metadata);

    if (metadata.rank != communicator.rank() ||
        metadata.rank_count != communicator.size()) {
        throw std::runtime_error(
            "checkpoint rank metadata does not match the communicator");
    }

    std::vector<Real> boundaries(
        static_cast<Size>(communicator.size()) + 1, Real(0));
    for (int r = 0; r < communicator.size(); ++r) {
        const Real lower = communicator.allreduce_sum(
            communicator.rank() == r ? metadata.slab_lower : Real(0));
        const Real upper = communicator.allreduce_sum(
            communicator.rank() == r ? metadata.slab_upper : Real(0));
        boundaries[static_cast<Size>(r)] = lower;
        boundaries[static_cast<Size>(r) + 1] = upper;
    }
    slabs = comm::SlabDecomposition(boundaries, metadata.periodic);
    return metadata;
}
} // namespace sim
} // namespace sph
