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

std::string read_text_file(const std::string& path) {
    std::ifstream in(path.c_str());
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

bool file_exists(const std::string& path) {
    std::ifstream in(path.c_str());
    return in.good();
}

void remove_output_frames(const std::string& directory, int max_step) {
    for (int step = 0; step <= max_step; ++step) {
        std::ostringstream base;
        base << directory << "/particles_" << std::setw(6)
             << std::setfill('0') << step;
        for (const char* suffix : {"", "_r0", "_r1"}) {
            for (const char* extension : {".vtp", ".vtm", ".vtu", ".vtk"}) {
                std::remove((base.str() + suffix + extension).c_str());
            }
        }
    }
}

bool contains_text(const std::string& contents, const std::string& expected) {
    return contents.find(expected) != std::string::npos;
}

sph::Size frame_point_count(const std::string& contents) {
    const std::string key = "NumberOfPoints=\"";
    const sph::Size at = contents.find(key);
    if (at == std::string::npos) return 0;
    sph::Size pos = at + key.size();
    sph::Size value = 0;
    bool any = false;
    while (pos < contents.size() && contents[pos] >= '0' &&
           contents[pos] <= '9') {
        value = value * 10 + static_cast<sph::Size>(contents[pos] - '0');
        ++pos;
        any = true;
    }
    return any ? value : 0;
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
        // Deprecated convenience overload: merges output and keeps the old
        // per-rank partition files for compatibility.
        const std::string output_dir = "p0_rank_output";
        remove_output_frames(output_dir, 0);
        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::sim::run_distributed(
                solver, slabs, comm, 0, sph::Real(0), sph::Real(0), 1,
                output_dir, false, sph::Real(0.2),
                sph::io::OutputFormat::VtkXmlPolyData);
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();
        const std::string merged_path = output_dir + "/particles_000000.vtp";
        check(file_exists(merged_path), "legacy overload wrote a merged frame");
        check(file_exists(output_dir + "/particles_000000_r0.vtp"),
              "legacy overload kept rank 0 output");
        check(file_exists(output_dir + "/particles_000000_r1.vtp"),
              "legacy overload kept rank 1 output");
        check(frame_point_count(read_text_file(merged_path)) == 6,
              "legacy overload merged all particles");
    }

    {
        // Default settings: output_frequency = -1 (final only) and
        // output_parts = false (merged file only).
        const std::string output_dir = "p0_merged_output";
        remove_output_frames(output_dir, 2);
        sph::sim::DistributedRunOptions options;
        options.steps = 2;
        options.dt = sph::Real(0.001);
        options.dt_max = sph::Real(0.001);
        options.output_dir = output_dir;
        options.automatic_dt = false;
        options.halo_width = sph::Real(0.2);
        options.format = sph::io::OutputFormat::VtkXmlPolyData;

        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::comm::SlabDecomposition local_slabs(0, 1, 2, true);
            sph::sim::run_distributed(solver, local_slabs, comm, options);
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();

        const std::string final_path = output_dir + "/particles_000002.vtp";
        check(file_exists(final_path), "default frequency wrote final frame");
        check(frame_point_count(read_text_file(final_path)) == 6,
              "final merged frame contains particles from every rank");
        check(!file_exists(output_dir + "/particles_000000.vtp"),
              "default frequency does not write the initial state");
        check(!file_exists(output_dir + "/particles_000001.vtp"),
              "default frequency does not write intermediate frames");
        check(!file_exists(output_dir + "/particles_000002_r0.vtp") &&
              !file_exists(output_dir + "/particles_000002_r1.vtp"),
              "default output_parts=false suppresses partition files");
    }

    {
        // output_frequency = 1 (after every step) and output_parts = true.
        const std::string output_dir = "p0_merged_parts_output";
        remove_output_frames(output_dir, 2);
        sph::sim::DistributedRunOptions options;
        options.steps = 2;
        options.dt = sph::Real(0.001);
        options.dt_max = sph::Real(0.001);
        options.output_frequency = 1;
        options.output_parts = true;
        options.output_dir = output_dir;
        options.automatic_dt = false;
        options.halo_width = sph::Real(0.2);
        options.format = sph::io::OutputFormat::VtkXmlPolyData;

        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::comm::SlabDecomposition local_slabs(0, 1, 2, true);
            sph::sim::run_distributed(solver, local_slabs, comm, options);
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();

        check(!file_exists(output_dir + "/particles_000000.vtp"),
              "positive frequency starts after the first step");
        for (int step = 1; step <= 2; ++step) {
            std::ostringstream base;
            base << output_dir << "/particles_" << std::setw(6)
                 << std::setfill('0') << step;
            const std::string merged_path = base.str() + ".vtp";
            const std::string part0_path = base.str() + "_r0.vtp";
            const std::string part1_path = base.str() + "_r1.vtp";
            check(file_exists(merged_path),
                  "periodic merged frame was written");
            check(file_exists(part0_path) && file_exists(part1_path),
                  "output_parts=true writes every partition file");
            const sph::Size merged_points =
                frame_point_count(read_text_file(merged_path));
            const sph::Size part_points =
                frame_point_count(read_text_file(part0_path)) +
                frame_point_count(read_text_file(part1_path));
            check(merged_points == 6 && part_points == 6,
                  "merged frame matches the sum of partition files");
        }
    }

    {
        // Default VTK output: final merged .vtm/.vtu, no .vtk and no
        // partition files.
        const std::string output_dir = "p0_vtk_xml_output";
        remove_output_frames(output_dir, 2);
        sph::sim::DistributedRunOptions options;
        options.steps = 2;
        options.dt = sph::Real(0.001);
        options.dt_max = sph::Real(0.001);
        options.output_dir = output_dir;
        options.automatic_dt = false;
        options.halo_width = sph::Real(0.2);
        options.format = sph::io::OutputFormat::VtkXmlUnstructuredGrid;

        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::comm::SlabDecomposition local_slabs(0, 1, 2, true);
            sph::sim::run_distributed(solver, local_slabs, comm, options);
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();

        const std::string base = output_dir + "/particles_000002";
        check(file_exists(base + ".vtm"), "VTK output wrote final .vtm master");
        check(file_exists(base + ".vtu"), "VTK output wrote final .vtu data");
        check(!file_exists(base + ".vtk"),
              "VTK output did not write legacy .vtk");
        check(!file_exists(output_dir + "/particles_000000.vtm") &&
              !file_exists(output_dir + "/particles_000001.vtm"),
              "VTK default frequency skips initial/intermediate frames");
        check(!file_exists(base + "_r0.vtu") &&
              !file_exists(base + "_r1.vtu"),
              "VTK output_parts=false suppresses partition .vtu files");
        check(frame_point_count(read_text_file(base + ".vtu")) == 6,
              "VTK merged .vtu contains all particles");
        const std::string vtm = read_text_file(base + ".vtm");
        check(contains_text(vtm, "type=\"vtkMultiBlockDataSet\""),
              "VTK master uses MultiBlockData format");
        check(contains_text(vtm, "file=\"particles_000002.vtu\""),
              "VTK master references the merged .vtu");
    }

    {
        // Periodic VTK output with per-rank .vtu partition files; the .vtm
        // master indexes the partitions while the merged .vtu is also kept.
        const std::string output_dir = "p0_vtk_xml_parts_output";
        remove_output_frames(output_dir, 2);
        sph::sim::DistributedRunOptions options;
        options.steps = 2;
        options.dt = sph::Real(0.001);
        options.dt_max = sph::Real(0.001);
        options.output_frequency = 1;
        options.output_parts = true;
        options.output_dir = output_dir;
        options.automatic_dt = false;
        options.halo_width = sph::Real(0.2);
        options.format = sph::io::OutputFormat::VtkXmlUnstructuredGrid;

        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() = make_rank_particles(rank);
            sph::comm::SlabDecomposition local_slabs(0, 1, 2, true);
            sph::sim::run_distributed(solver, local_slabs, comm, options);
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();

        check(!file_exists(output_dir + "/particles_000000.vtm"),
              "VTK positive frequency starts after the first step");
        for (int step = 1; step <= 2; ++step) {
            std::ostringstream base;
            base << output_dir << "/particles_" << std::setw(6)
                 << std::setfill('0') << step;
            const std::string merged_path = base.str() + ".vtu";
            const std::string part0_path = base.str() + "_r0.vtu";
            const std::string part1_path = base.str() + "_r1.vtu";
            const std::string vtm_path = base.str() + ".vtm";
            check(file_exists(vtm_path) && file_exists(merged_path),
                  "VTK periodic frame wrote master and merged .vtu");
            check(file_exists(part0_path) && file_exists(part1_path),
                  "VTK output_parts=true wrote every partition .vtu");
            check(!file_exists(base.str() + ".vtk"),
                  "VTK periodic frame did not write legacy .vtk");
            const sph::Size merged_points =
                frame_point_count(read_text_file(merged_path));
            const sph::Size part_points =
                frame_point_count(read_text_file(part0_path)) +
                frame_point_count(read_text_file(part1_path));
            check(merged_points == 6 && part_points == 6,
                  "VTK merged frame matches the partition .vtu files");
            const std::string vtm = read_text_file(vtm_path);
            std::ostringstream part0_ref;
            part0_ref << "file=\"particles_" << std::setw(6)
                      << std::setfill('0') << step << "_r0.vtu\"";
            std::ostringstream part1_ref;
            part1_ref << "file=\"particles_" << std::setw(6)
                      << std::setfill('0') << step << "_r1.vtu\"";
            check(contains_text(vtm, part0_ref.str()) &&
                  contains_text(vtm, part1_ref.str()),
                  "VTK master indexes partition .vtu files");
        }
    }

    {
        // An empty rank still gets an empty .vtu so every .vtm block resolves.
        const std::string output_dir = "p0_vtk_xml_empty_part_output";
        remove_output_frames(output_dir, 0);
        sph::sim::DistributedRunOptions options;
        options.steps = 0;
        options.output_dir = output_dir;
        options.output_parts = true;
        options.automatic_dt = false;
        options.format = sph::io::OutputFormat::VtkXmlUnstructuredGrid;

        auto run_rank = [&](int rank) {
            sph::test::FakeComm comm(cluster, rank);
            Solver solver(domain, params, &comm);
            solver.particles() =
                rank == 0 ? make_rank_particles(0) : ParticleSet();
            sph::comm::SlabDecomposition local_slabs(0, 1, 2, true);
            sph::sim::run_distributed(solver, local_slabs, comm, options);
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();

        const std::string base = output_dir + "/particles_000000";
        check(file_exists(base + ".vtm") &&
              file_exists(base + ".vtu") &&
              file_exists(base + "_r0.vtu") &&
              file_exists(base + "_r1.vtu"),
              "empty VTK partition still writes every referenced .vtu");
        check(frame_point_count(read_text_file(base + ".vtu")) == 3 &&
              frame_point_count(read_text_file(base + "_r0.vtu")) == 3 &&
              frame_point_count(read_text_file(base + "_r1.vtu")) == 0,
              "empty VTK partition contains zero points and merged keeps all");
        const std::string vtm = read_text_file(base + ".vtm");
        check(contains_text(vtm, "index=\"0\" file=\"particles_000000_r0.vtu\"") &&
              contains_text(vtm, "index=\"1\" file=\"particles_000000_r1.vtu\""),
              "VTK master indexes an empty partition");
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
