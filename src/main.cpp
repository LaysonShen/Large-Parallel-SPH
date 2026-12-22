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

// MPI must be initialized before Kokkos and finalized after it.  The guard
// records whether this process owns MPI so an externally initialized runtime
// is never finalized by us.
struct MpiGuard {
    MpiGuard(int& argc, char**& argv) : owns_(!sph::comm::initialized()) {
        sph::comm::initialize(argc, argv);
    }
    ~MpiGuard() {
        if (owns_) sph::comm::finalize();
    }

private:
    bool owns_;
};

namespace {

sph::boundary::FaceBoundary make_face_boundary(const std::string& kind,
                                               const sph::Vec3& velocity,
                                               sph::Real restitution) {
    if (kind == "wall") return sph::boundary::FaceBoundary::wall(restitution);
    if (kind == "slip_wall" || kind == "slip") {
        return sph::boundary::FaceBoundary::slip_wall();
    }
    if (kind == "no_slip_wall" || kind == "no-slip" || kind == "noslip") {
        return sph::boundary::FaceBoundary::no_slip_wall(velocity);
    }
    if (kind == "inlet") return sph::boundary::FaceBoundary::inlet(velocity);
    if (kind == "outlet") return sph::boundary::FaceBoundary::outlet(velocity);
    if (kind == "farfield" || kind == "far_field") {
        return sph::boundary::FaceBoundary::far_field(velocity);
    }
    if (kind == "open") return sph::boundary::FaceBoundary::open();
    throw std::runtime_error("unknown boundary kind: " + kind);
}

void usage() {
    std::cout
        << "Large-Parallel-SPH 0.1.0\n"
        << "usage:\n"
        << "  sph-sim run <config.cfg>   run a simulation from a configuration file\n"
        << "  sph-sim info              show the compiled backend\n"
        << "  sph-sim --help            this message\n";
}

int run(const std::string& path) {
    const sph::io::Config cfg = sph::io::Config::from_file(path);
    auto scene = sph::sim::make_scene<Backend>(cfg);
    scene.params.density_scheme =
        sph::math::parse_density_scheme(cfg.string("density_scheme", "summation"));
    scene.params.density_diffusion = cfg.real("density_diffusion", sph::Real(0));
    scene.params.pressure_gradient_scheme =
        sph::math::parse_pressure_gradient_scheme(
            cfg.string("pressure_gradient_scheme", "symmetric"));
    scene.params.kinematic_viscosity =
        cfg.real("kinematic_viscosity", sph::Real(0));
    scene.params.viscosity_scheme = sph::math::parse_viscosity_scheme(
        cfg.string("viscosity_scheme", "standard"));
    scene.params.implicit_viscosity =
        cfg.boolean("implicit_viscosity", false);
    scene.params.implicit_viscosity_options.relative_tolerance =
        cfg.real("implicit_viscosity_tolerance", sph::Real(1e-10));
    scene.params.implicit_viscosity_options.max_iterations =
        cfg.integer("implicit_viscosity_max_iterations", 1000);
    scene.params.implicit_pressure =
        cfg.boolean("implicit_pressure", false);
    scene.params.incompressible_projection =
        cfg.boolean("incompressible_projection", false);
    scene.params.projection_relaxation =
        cfg.real("projection_relaxation", sph::Real(1));
    scene.params.xsph_strength =
        cfg.real("xsph_strength", sph::Real(0));
    scene.params.particle_shifting =
        cfg.real("particle_shifting", sph::Real(0));
    scene.params.grid_projection =
        cfg.boolean("grid_projection", false);
    scene.params.projection_grid_spacing =
        cfg.real("projection_grid_spacing", sph::Real(0));
    scene.params.implicit_pressure_options.relative_tolerance =
        cfg.real("implicit_pressure_tolerance", sph::Real(1e-8));
    scene.params.implicit_pressure_options.max_iterations =
        cfg.integer("implicit_pressure_max_iterations", 1000);
    scene.params.time_integrator = sph::time::parse_time_integrator(
        cfg.string("time_integrator", "symplectic-euler"));
    scene.params.mls_correction = cfg.boolean("mls_correction", false);
    scene.params.les_enabled = cfg.boolean("les", false);
    scene.params.les_model = sph::turbulence::SmagorinskyModel(
        cfg.real("smagorinsky_cs", sph::Real(0.1)),
        cfg.real("smagorinsky_filter", scene.params.h));
    scene.params.wale_model.coefficient =
        cfg.real("wale_cw", sph::Real(0.325));
    scene.params.wale_model.filter_width =
        cfg.real("wale_filter", scene.params.h);
    scene.params.dynamic_model.filter_width =
        cfg.real("dynamic_filter", scene.params.h);
    scene.params.turbulence_model = sph::turbulence::parse_turbulence_model(
        cfg.string("turbulence_model",
                   cfg.boolean("les", false) ? "smagorinsky" : "inviscid"));
    scene.params.sa_model.molecular_viscosity =
        cfg.real("molecular_viscosity",
                 scene.params.sa_model.molecular_viscosity);
    scene.params.sa_nu_tilde = cfg.real("sa_nu_tilde", sph::Real(0));
    scene.params.sa_wall_distance =
        cfg.real("sa_wall_distance", scene.params.h);
    scene.params.ddes_model.c_des = cfg.real("ddes_c_des", sph::Real(0.65));
    scene.params.ddes_model.filter_width =
        cfg.real("ddes_delta", scene.params.h);
    scene.params.turbulence_transport =
        cfg.boolean("turbulence_transport", false);
    scene.params.turbulence_sigma_k =
        cfg.real("turbulence_sigma_k", scene.params.turbulence_sigma_k);
    scene.params.turbulence_sigma_epsilon =
        cfg.real("turbulence_sigma_epsilon", scene.params.turbulence_sigma_epsilon);
    scene.params.turbulence_sigma_omega =
        cfg.real("turbulence_sigma_omega", scene.params.turbulence_sigma_omega);
    scene.params.turbulence_sigma_nu =
        cfg.real("turbulence_sigma_nu", scene.params.turbulence_sigma_nu);
    scene.params.wall_function_enabled =
        cfg.boolean("wall_function", false);
    scene.params.inlet_ramp_time =
        cfg.real("inlet_ramp_time", sph::Real(0));
    scene.params.outlet_sponge = cfg.boolean("outlet_sponge", false);
    scene.params.recycle_outflow = cfg.boolean("recycle_outflow", true);
    scene.params.outlet_sponge_width =
        cfg.real("outlet_sponge_width", sph::Real(0.1));
    scene.params.outlet_sponge_strength =
        cfg.real("outlet_sponge_strength", sph::Real(10));
    scene.params.ghost_fluid_boundary =
        cfg.boolean("ghost_fluid_boundary", false);
    scene.params.dg_density_filter =
        cfg.boolean("dg_density_filter", false);
    scene.params.dg_filter_strength =
        cfg.real("dg_filter_strength", sph::Real(0.5));
    scene.params.dg_cells_x = cfg.integer("dg_cells_x", 8);
    scene.params.dg_cells_y = cfg.integer("dg_cells_y", 8);
    scene.params.dg_velocity = cfg.vec3("dg_velocity", sph::Vec3());
    scene.params.wall_function.kappa =
        cfg.real("wall_function_kappa", scene.params.wall_function.kappa);
    scene.params.wall_function.intercept =
        cfg.real("wall_function_intercept", scene.params.wall_function.intercept);

    sph::comm::MpiComm communicator;
    sph::sim::Simulation<Backend> simulation(scene.domain, scene.params, &communicator);
    simulation.solver().particles() = scene.particles;
    if (!scene.smoothing_lengths.empty()) {
        simulation.solver().set_smoothing_length(scene.smoothing_lengths);
    }

    const sph::Real restitution =
        cfg.real("restitution", scene.params.restitution);
    const sph::Vec3 inlet_velocity =
        cfg.vec3("inlet_velocity", sph::Vec3(1, 0, 0));
    const sph::Vec3 outlet_velocity =
        cfg.vec3("outlet_velocity", sph::Vec3(0, 0, 0));
    const sph::Vec3 farfield_velocity =
        cfg.vec3("farfield_velocity", sph::Vec3(1, 0, 0));
    sph::boundary::BoundaryConditions boundaries =
        sph::boundary::BoundaryConditions::reflecting_box(scene.domain, restitution);
    boundaries.x_min = make_face_boundary(
        cfg.string("boundary_x_min", "wall"), inlet_velocity, restitution);
    boundaries.x_max = make_face_boundary(
        cfg.string("boundary_x_max", "wall"), outlet_velocity, restitution);
    boundaries.y_min = make_face_boundary(
        cfg.string("boundary_y_min", "wall"), farfield_velocity, restitution);
    boundaries.y_max = make_face_boundary(
        cfg.string("boundary_y_max", "wall"), farfield_velocity, restitution);
    boundaries.z_min = make_face_boundary(
        cfg.string("boundary_z_min", "wall"), farfield_velocity, restitution);
    boundaries.z_max = make_face_boundary(
        cfg.string("boundary_z_max", "wall"), farfield_velocity, restitution);
    simulation.solver().set_boundary_conditions(boundaries);

    const int steps = cfg.integer("steps", 500);
    const int output_frequency =
        cfg.has("output_frequency")
            ? cfg.integer("output_frequency", -1)
            : (cfg.has("output_interval") ? cfg.integer("output_interval", 50)
                                          : -1);
    const bool output_parts = cfg.boolean("output_parts", false);
    sph::sim::validate_output_frequency(output_frequency);
    const std::string output_dir = cfg.string("output_dir", "out");
    const sph::Real dt_max = cfg.real("dt_max", sph::Real(1e-4));
    const sph::Real dt_cfg = cfg.real("dt", sph::Real(0));
    const bool automatic_dt = dt_cfg <= sph::Real(0);
    const sph::Real dt = automatic_dt ? dt_max : dt_cfg;
    const sph::io::OutputFormat format =
        sph::io::parse_output_format(cfg.string("output_format", "vtk"));

    if (format == sph::io::OutputFormat::Cgns) {
#if !defined(SPH_HAS_CGNS)
        throw std::runtime_error(
            "CGNS output requested but this build has no CGNS support");
#endif
    }

    std::cout << "backend:  " << Backend::name() << '\n'
              << "ranks:    " << communicator.size() << '\n'
              << "particles: " << scene.particles.size()
              << " (domain " << scene.domain.extent().x << " x "
              << scene.domain.extent().y << " x " << scene.domain.extent().z << ")\n"
              << "steps:    " << steps << '\n'
              << "dt:       " << (automatic_dt ? "automatic" : "fixed") << '\n'
              << "format:   " << sph::io::output_format_name(format) << '\n'
              << "output:   " << output_dir << '\n'
              << "frequency: " << output_frequency << '\n'
              << "parts:    " << (output_parts ? "true" : "false") << '\n';

    if (communicator.size() > 1) {
        sph::comm::SlabDecomposition slabs(
            scene.domain.lower.x, scene.domain.upper.x,
            communicator.size(), scene.domain.is_periodic(0));
        simulation.solver().particles() =
            sph::comm::extract_slab_particles(
                scene.particles, slabs, communicator.rank());
        std::vector<sph::Real> local_smoothing;
        if (!scene.smoothing_lengths.empty()) {
            local_smoothing = sph::comm::extract_slab_smoothing_lengths(
                scene.smoothing_lengths, scene.particles, slabs,
                communicator.rank());
        }

        sph::sim::DistributedRunOptions options;
        options.steps = steps;
        options.dt = dt;
        options.dt_max = dt_max;
        options.output_interval = 0;
        options.output_frequency = output_frequency;
        options.output_parts = output_parts;
        options.output_dir = output_dir;
        options.automatic_dt = automatic_dt;
        options.halo_width = cfg.real("halo_width", sph::Real(2) * scene.params.h);
        options.format = format;
        options.checkpoint_interval = cfg.integer("checkpoint_interval", 0);
        options.checkpoint_dir = cfg.string("checkpoint_dir", output_dir + "/checkpoint");
        options.load_balance_interval = cfg.integer("load_balance_interval", 0);
        options.load_balance_bins = static_cast<sph::Size>(
            cfg.integer("load_balance_bins", 256));
        options.history_file =
            cfg.string("history_file", output_dir + "/history.csv");
        options.history_interval = cfg.integer("history_interval", 1);
        options.divergence_limit =
            cfg.real("divergence_limit", sph::Real(1e6));
        options.density_error_limit =
            cfg.real("density_error_limit", sph::Real(1));
        options.pressure_limit =
            cfg.real("pressure_limit", sph::Real(1e12));
        options.force_center =
            cfg.vec3("force_center", sph::Vec3());
        options.force_radius = cfg.real("force_radius", sph::Real(0));
        options.reference_length =
            cfg.real("reference_length", sph::Real(1));
        options.reference_speed =
            cfg.real("reference_speed", sph::Real(1));
        options.reference_density =
            cfg.real("reference_density", sph::Real(1000));
        options.steady = cfg.boolean("steady", false);
        options.steady_tolerance =
            cfg.real("steady_tolerance", sph::Real(1e-6));
        options.watchdog_seconds =
            cfg.integer("watchdog_seconds", 120);
        options.trace_collectives =
            cfg.boolean("trace_collectives", false);
        options.history_verbose =
            cfg.boolean("history_verbose", true);

        sph::sim::run_distributed(
            simulation.solver(), slabs, communicator, options,
            local_smoothing.empty() ? nullptr : &local_smoothing);
        return 0;
    }

    simulation.run(steps, dt, dt_max, output_frequency, output_dir,
                    automatic_dt, format);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    MpiGuard mpi(argc, argv);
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
        sph::comm::MpiComm communicator;
        std::cout << "backend: " << Backend::name() << '\n'
                  << "ranks: " << communicator.size() << '\n'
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
