#include <iostream>
#include <string>

#include "sph/sph.hpp"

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

void usage() {
    std::cout
        << "Large-Parallel-SPH " << "0.1.0\n"
        << "usage:\n"
        << "  sph-sim run <config.cfg>   run a dam-break simulation\n"
        << "  sph-sim info              show the compiled backend\n"
        << "  sph-sim --help            this message\n";
}

int run(const std::string& path) {
    const sph::io::Config cfg = sph::io::Config::from_file(path);
    auto scene = sph::sim::make_dam_break<Backend>(cfg);

    sph::sim::Simulation<Backend> simulation(scene.domain, scene.params);
    simulation.solver().particles() = scene.particles;

    const int steps = cfg.integer("steps", 500);
    const int output_interval = cfg.integer("output_interval", 50);
    const std::string output_dir = cfg.string("output_dir", "out");
    const sph::Real dt_max = cfg.real("dt_max", sph::Real(1e-4));
    const sph::Real dt_cfg = cfg.real("dt", sph::Real(0));
    const bool automatic_dt = dt_cfg <= sph::Real(0);
    const sph::Real dt = automatic_dt ? dt_max : dt_cfg;

    std::cout << "backend:  " << Backend::name() << '\n'
              << "particles: " << scene.particles.size()
              << " (domain " << scene.domain.extent().x << " x "
              << scene.domain.extent().y << " x " << scene.domain.extent().z << ")\n"
              << "steps:    " << steps << '\n'
              << "dt:       " << (automatic_dt ? "automatic" : "fixed") << '\n'
              << "output:   " << output_dir << '\n';

    simulation.run(steps, dt, dt_max, output_interval, output_dir, automatic_dt);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    KokkosGuard kokkos(argc, argv);

    if (argc < 2) {
        usage();
        return 0;
    }

    const std::string command = argv[1];
    if (command == "--help" || command == "-h" || command == "help") {
        usage();
        return 0;
    }
    if (command == "info") {
        std::cout << "backend: " << Backend::name() << '\n'
                  << "dimensions: 1D / 2D / 3D\n"
                  << "physics: weakly compressible SPH\n";
        return 0;
    }
    if (command == "run") {
        if (argc < 3) {
            std::cerr << "error: run needs a configuration file\n";
            return 2;
        }
        try {
            return run(argv[2]);
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
    }

    std::cerr << "error: unknown command '" << command << "'\n";
    usage();
    return 2;
}
