#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/core/domain.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/physics/sph_solver.hpp"
#include "sph/sim/distributed_simulation.hpp"
#include "fake_cluster_comm.hpp"

namespace {

using Backend = sph::backend::SerialBackend;
using ParticleSet = sph::ParticleSet<Backend>;
using Solver = sph::physics::SphSolver<Backend>;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void set_particle(ParticleSet& p, sph::Size i, const sph::Vec3& position,
                  const sph::Vec3& velocity, sph::Real mass,
                  sph::Index material) {
    p.position.vector()[i] = position;
    p.velocity.vector()[i] = velocity;
    p.acceleration.vector()[i] = sph::Vec3();
    p.mass.vector()[i] = mass;
    p.density.vector()[i] = sph::Real(1000);
    p.pressure.vector()[i] = sph::Real(0);
    p.material.vector()[i] = material;
}

ParticleSet make_rank_particles(int rank) {
    ParticleSet p;
    p.resize(3);
    const sph::Real mass = sph::Real(2.5);
    if (rank == 0) {
        set_particle(p, 0, sph::Vec3(0.10, 0.10, 0), sph::Vec3(), mass,
                     sph::material_fluid);
        set_particle(p, 1, sph::Vec3(0.45, 0.10, 0), sph::Vec3(), mass,
                     sph::material_fluid);
        set_particle(p, 2, sph::Vec3(0.49, 0.10, 0), sph::Vec3(10, 0, 0), mass,
                     sph::material_fluid);
    } else {
        set_particle(p, 0, sph::Vec3(0.51, 0.10, 0), sph::Vec3(), mass,
                     sph::material_fluid);
        set_particle(p, 1, sph::Vec3(0.55, 0.10, 0), sph::Vec3(), mass,
                     sph::material_fluid);
        set_particle(p, 2, sph::Vec3(0.90, 0.10, 0), sph::Vec3(), mass,
                     sph::material_fluid);
    }
    return p;
}

} // namespace

int main() {
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 0.2, 0),
                             sph::Vec3i(1, 0, 0));
    const sph::comm::SlabDecomposition slabs(0, 1, 2, true);

    Solver::Params params;
    params.dimension = 2;
    params.h = sph::Real(0.1);
    params.rho0 = sph::Real(1000);
    params.c0 = sph::Real(20);
    params.gravity = sph::Vec3(0, -9.81, 0);

    std::shared_ptr<sph::test::FakeCluster> cluster(
        new sph::test::FakeCluster(2));
    std::vector<ParticleSet> particles(2);
    particles[0] = make_rank_particles(0);
    particles[1] = make_rank_particles(1);

    std::vector<sph::sim::DistributedStepStats> stats(2);

    auto run_rank = [&](int rank) {
        sph::test::FakeComm comm(cluster, rank);
        Solver solver(domain, params, &comm);
        solver.particles() = particles[static_cast<std::size_t>(rank)];
        stats[static_cast<std::size_t>(rank)] =
            sph::sim::distributed_step(solver, slabs, comm, sph::Real(0.002),
                                       sph::Real(0.2));
        particles[static_cast<std::size_t>(rank)] = solver.particles();
    };

    std::thread t0(run_rank, 0);
    std::thread t1(run_rank, 1);
    t0.join();
    t1.join();

    const sph::Size total = particles[0].count + particles[1].count;
    check(total == 6, "particle count is conserved");
    check(stats[0].ghost_count + stats[1].ghost_count > 0,
          "halo exchange produced ghosts");
    check(stats[0].migration.sent_upper >= 1,
          "fast particle migrated from rank 0 to rank 1");
    check(stats[1].migration.received_lower >= 1,
          "rank 1 received the migrated particle");

    for (int rank = 0; rank < 2; ++rank) {
        const ParticleSet& p = particles[static_cast<std::size_t>(rank)];
        for (sph::Size i = 0; i < p.count; ++i) {
            const sph::Vec3 x = p.position.vector()[i];
            check(std::isfinite(x.x) && std::isfinite(x.y) && std::isfinite(x.z),
                  "position is finite");
            check(x.x >= sph::Real(0) && x.x <= sph::Real(1),
                  "position stays inside the domain");
        }
    }

    {
        const std::string output_dir = "p0_rank_output";
        std::remove((output_dir + "/particles_000000_r0.vtp").c_str());
        std::remove((output_dir + "/particles_000000_r1.vtp").c_str());
        for (int rank = 0; rank < 2; ++rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::sim::run_distributed(
                solver, slabs, comm, 0, sph::Real(0), sph::Real(0), 1,
                output_dir, false, sph::Real(0.2),
                sph::io::OutputFormat::VtkXmlPolyData);
        }
        std::ifstream rank0(output_dir + "/particles_000000_r0.vtp");
        std::ifstream rank1(output_dir + "/particles_000000_r1.vtp");
        check(rank0.good(), "rank 0 wrote a rank-local frame");
        check(rank1.good(), "rank 1 wrote a rank-local frame");
    }

    {
        const std::string output_dir = "p0_rank_output_run";
        const std::string checkpoint_dir = "p0_checkpoints";

        sph::sim::DistributedRunOptions options;
        options.steps = 2;
        options.dt = sph::Real(0.001);
        options.dt_max = sph::Real(0.001);
        options.output_interval = 1;
        options.output_dir = output_dir;
        options.automatic_dt = false;
        options.halo_width = sph::Real(0.2);
        options.format = sph::io::OutputFormat::VtkXmlPolyData;
        options.checkpoint_interval = 1;
        options.checkpoint_dir = checkpoint_dir;
        options.load_balance_interval = 1;
        options.load_balance_bins = 32;

        std::vector<ParticleSet> run_particles(2);

        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::comm::SlabDecomposition local_slabs(0, 1, 2, true);
            sph::sim::run_distributed(solver, local_slabs, comm, options);
            run_particles[static_cast<std::size_t>(rank)] = solver.particles();
        };

        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();

        check(run_particles[0].count + run_particles[1].count == 6,
              "distributed run conserves particles");

        bool checkpoints_exist = true;
        for (int step = 0; step <= 2; ++step) {
            for (int rank = 0; rank < 2; ++rank) {
                std::ostringstream path;
                path << checkpoint_dir << "/checkpoint_" << std::setw(6)
                     << std::setfill('0') << step << "_r" << rank << ".chk";
                std::ifstream file(path.str());
                if (!file.good()) checkpoints_exist = false;
            }
        }
        check(checkpoints_exist, "checkpoint frames were written for both ranks");

        if (checkpoints_exist) {
            std::vector<sph::io::CheckpointMetadata> metadata(2);
            std::vector<ParticleSet> restarted(2);
            std::vector<sph::comm::SlabDecomposition> restored_slabs(
                2, sph::comm::SlabDecomposition(0, 1, 2, true));

            auto restart_rank = [&](int rank) {
                sph::test::FakeComm comm(cluster, rank);
                Solver solver(domain, params, &comm);
                std::ostringstream path;
                path << checkpoint_dir << "/checkpoint_000002_r" << rank
                     << ".chk";
                metadata[static_cast<std::size_t>(rank)] =
                    sph::sim::restart_distributed(
                        solver, restored_slabs[static_cast<std::size_t>(rank)],
                        comm, path.str());
                restarted[static_cast<std::size_t>(rank)] = solver.particles();
            };

            std::thread r0(restart_rank, 0);
            std::thread r1(restart_rank, 1);
            r0.join();
            r1.join();

            check(metadata[0].step == 2 && metadata[1].step == 2,
                  "restart restores the checkpoint step");
            check(restarted[0].count + restarted[1].count == 6,
                  "restart restores all owned particles");
            check(restored_slabs[0].bounds(0).lower <=
                      restored_slabs[0].bounds(1).lower &&
                  restored_slabs[0].bounds(1).lower <=
                      restored_slabs[0].bounds(1).upper,
                  "restart reconstructs monotone slab boundaries");
        }
    }

    if (failures != 0) {
        std::cerr << failures << " distributed-step checks failed\n";
        return 1;
    }
    std::cout << "distributed step checks passed\n";
    return 0;
}
