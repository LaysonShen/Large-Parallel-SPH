#pragma once

#include <iomanip>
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
#include "sph/physics/sph_solver.hpp"

namespace sph {
namespace sim {

struct DistributedStepStats {
    Size ghost_count;
    comm::SlabMigrationStats migration;
};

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
        int migration_tag = 200) {
    const std::vector<comm::GhostParticle> ghosts =
        comm::exchange_slab_halo(solver.particles(), slabs, communicator,
                                 halo_width, halo_tag);

    solver.particles() = comm::make_local_with_ghosts(solver.particles(), ghosts);
    solver.step(dt);
    solver.particles() = comm::extract_owned_particles(solver.particles());

    DistributedStepStats stats;
    stats.ghost_count = ghosts.size();
    stats.migration = comm::migrate_slab_particles(
        solver.particles(), slabs, communicator, migration_tag);
    return stats;
}

namespace distributed_detail {

template <class Backend>
void write_frame(const std::string& base, io::OutputFormat format,
                 const ParticleSet<Backend>& particles) {
    switch (format) {
    case io::OutputFormat::VtkLegacy:
        io::write_vtk(base + ".vtk", particles);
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

inline std::string frame_name(const std::string& directory, int step,
                             int rank, int size) {
    std::ostringstream name;
    name << directory << "/particles_" << std::setw(6) << std::setfill('0')
         << step;
    if (size > 1) name << "_r" << rank;
    return name.str();
}

inline std::string checkpoint_name(const std::string& directory, int step,
                                  int rank) {
    std::ostringstream name;
    name << directory << "/checkpoint_" << std::setw(6) << std::setfill('0')
         << step << "_r" << rank << ".chk";
    return name.str();
}

} // namespace distributed_detail

struct DistributedRunOptions {
    int steps;
    Real dt;
    Real dt_max;
    int output_interval;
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

    DistributedRunOptions()
        : steps(0), dt(Real(0)), dt_max(Real(0)), output_interval(0),
          output_dir("output"), automatic_dt(false), halo_width(Real(0)),
          format(io::OutputFormat::VtkLegacy), checkpoint_interval(0),
          checkpoint_dir("checkpoint"), load_balance_interval(0),
          load_balance_bins(256), halo_tag(100), migration_tag(200) {}
};

// Distributed time loop with rank-local output, optional checkpoints and
// optional histogram-based slab rebalancing.  slabs is updated in place when
// load balancing runs, and particles are migrated immediately to the new
// ownership ranges.
template <class Backend>
void run_distributed(physics::SphSolver<Backend>& solver,
                     comm::SlabDecomposition& slabs,
                     const comm::Comm& communicator,
                     const DistributedRunOptions& options) {
    io::ensure_directory(options.output_dir);
    if (options.checkpoint_interval > 0) {
        io::ensure_directory(options.checkpoint_dir);
    }

    Real last_dt = options.dt;

    for (int step = 0; step <= options.steps; ++step) {
        if (options.output_interval > 0 &&
            step % options.output_interval == 0) {
            distributed_detail::write_frame(
                distributed_detail::frame_name(
                    options.output_dir, step, communicator.rank(),
                    communicator.size()),
                options.format, solver.particles());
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
            comm::migrate_slab_particles(solver.particles(), slabs,
                                         communicator,
                                         options.migration_tag);
        }

        const Real step_dt = options.automatic_dt
                                 ? solver.recommended_dt(options.dt_max)
                                 : options.dt;
        last_dt = step_dt;
        distributed_step(solver, slabs, communicator, step_dt,
                         options.halo_width, options.halo_tag,
                         options.migration_tag);
    }
}

// Backward-compatible convenience overload without checkpoints or rebalancing.
template <class Backend>
void run_distributed(physics::SphSolver<Backend>& solver,
                     const comm::SlabDecomposition& slabs,
                     const comm::Comm& communicator,
                     int steps, Real dt, Real dt_max, int output_interval,
                     const std::string& output_dir, bool automatic_dt,
                     Real halo_width,
                     io::OutputFormat format = io::OutputFormat::VtkLegacy) {
    DistributedRunOptions options;
    options.steps = steps;
    options.dt = dt;
    options.dt_max = dt_max;
    options.output_interval = output_interval;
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
