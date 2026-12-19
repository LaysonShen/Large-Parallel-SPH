#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "sph/comm/pairwise_exchange.hpp"
#include "sph/sph.hpp"

namespace test {

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back(Case{name, fn}); }
};

inline int& failures() {
    static int value = 0;
    return value;
}

inline int& checks() {
    static int value = 0;
    return value;
}

} // namespace test

#define TEST(name)                                                     \
    static void name();                                                \
    static ::test::Registrar registrar_##name(#name, &name);           \
    static void name()

#define CHECK(cond)                                                    \
    do {                                                               \
        ++::test::checks();                                            \
        if (!(cond)) {                                                 \
            std::cerr << __FILE__ << ':' << __LINE__                    \
                      << " CHECK failed: " #cond "\n";                  \
            ++::test::failures();                                      \
        }                                                              \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                           \
    do {                                                               \
        ++::test::checks();                                            \
        const double va_ = (a);                                        \
        const double vb_ = (b);                                        \
        if (std::abs(va_ - vb_) > (tol)) {                              \
            std::cerr << __FILE__ << ':' << __LINE__                    \
                      << " CHECK_NEAR failed: " << va_ << " vs " << vb_ \
                      << " (tol " << (tol) << ")\n";                    \
            ++::test::failures();                                      \
        }                                                              \
    } while (0)

namespace {

using B = sph::backend::SerialBackend;
using sph::Index;
using sph::Real;
using sph::Size;
using sph::Vec3;

constexpr Real pi = Real(3.14159265358979323846264338327950288);

template <int Dim, class Kernel>
Real integrate_kernel(const Kernel& kernel) {
    const Real radius = kernel.support_radius();
    const int samples = 40000;
    const Real dr = radius / Real(samples);
    Real total = Real(0);
    for (int i = 0; i < samples; ++i) {
        const Real r = (Real(i) + Real(0.5)) * dr;
        const Real w = kernel.value(r);
        if (Dim == 1) total += Real(2) * w * dr;
        if (Dim == 2) total += Real(2) * pi * r * w * dr;
        if (Dim == 3) total += Real(4) * pi * r * r * w * dr;
    }
    return total;
}

TEST(kernel_normalization) {
    const Real h = Real(0.1);
    CHECK_NEAR(integrate_kernel<1>(sph::math::CubicSpline(h, 1)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<2>(sph::math::CubicSpline(h, 2)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<3>(sph::math::CubicSpline(h, 3)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<1>(sph::math::QuinticSpline(h, 1)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<2>(sph::math::QuinticSpline(h, 2)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<3>(sph::math::QuinticSpline(h, 3)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<1>(sph::math::Gaussian(h, 1)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<2>(sph::math::Gaussian(h, 2)), Real(1), Real(1e-3));
    CHECK_NEAR(integrate_kernel<3>(sph::math::Gaussian(h, 3)), Real(1), Real(1e-3));
}

TEST(kernel_derivative_matches_finite_difference) {
    const Real h = Real(0.1);
    const sph::math::CubicSpline kernel(h, 3);
    const Real points[] = {Real(0.4) * h, Real(1.3) * h, Real(1.7) * h};
    const Real eps = Real(1e-7);
    for (Real r : points) {
        const Real fd = (kernel.value(r + eps) - kernel.value(r - eps)) / (Real(2) * eps);
        CHECK_NEAR(kernel.derivative(r), fd, Real(1e-4));
    }
}

TEST(kernel_derivative_matches_finite_difference_more)
{
    const Real h = Real(0.1);
    const Real eps = Real(1e-7);
    const sph::math::QuinticSpline quintic(h, 3);
    const Real quintic_points[] = {Real(0.4) * h, Real(1.3) * h, Real(2.2) * h};
    for (Real r : quintic_points) {
        const Real fd = (quintic.value(r + eps) - quintic.value(r - eps)) /
                        (Real(2) * eps);
        CHECK_NEAR(quintic.derivative(r), fd, Real(1e-4));
    }
    const sph::math::Gaussian gaussian(h, 3);
    const Real gaussian_points[] = {Real(0.4) * h, Real(1.3) * h, Real(2.2) * h};
    for (Real r : gaussian_points) {
        const Real fd = (gaussian.value(r + eps) - gaussian.value(r - eps)) /
                        (Real(2) * eps);
        CHECK_NEAR(gaussian.derivative(r), fd, Real(1e-4));
    }
}
TEST(cell_list_matches_brute_force) {
    const Size n = 400;
    const Real support = Real(0.15);
    const sph::Domain domain(Vec3(0, 0, 0), Vec3(1, 1, 0), sph::Vec3i(1, 1, 0));

    typename B::View<Vec3> pos = B::make_view<Vec3>(n);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<Real> uniform(Real(0), Real(1));
    for (Size i = 0; i < n; ++i) pos[i] = Vec3(uniform(rng), uniform(rng), Real(0));

    sph::neighbor::CellList<B> cells;
    cells.build(pos, n, domain, support);

    typename B::View<Index> counts = B::make_view<Index>(n);
    B::fill(counts, Index(0));

    const auto cells_copy = cells;
    const auto pos_copy = pos;
    const auto counts_copy = counts;
    B::for_each(n, [=](Size i) {
        Index count = 0;
        cells_copy.for_neighbors(i, pos_copy(i), [&](Index j) {
            const Vec3 r = domain.minimum_image(pos_copy(i) - pos_copy(Size(j)));
            if (sph::norm(r) < support) ++count;
        });
        counts_copy(i) = count;
    });

    for (Size i = 0; i < n; ++i) {
        Index expected = 0;
        for (Size j = 0; j < n; ++j) {
            if (i == j) continue;
            const Vec3 r = domain.minimum_image(pos[i] - pos[j]);
            if (sph::norm(r) < support) ++expected;
        }
        CHECK(counts[i] == expected);
    }
}

TEST(lattice_density_is_close_to_rest_density) {
    const Real dx = Real(0.01);
    const Real h = Real(2) * dx;
    const Real rho0 = Real(1000);
    const sph::math::CubicSpline kernel(h, 2);
    const Real mass = rho0 * dx * dx;

    Real rho = Real(0);
    for (int j = -12; j <= 12; ++j) {
        for (int i = -12; i <= 12; ++i) {
            const Vec3 p(Real(i) * dx, Real(j) * dx, Real(0));
            rho += mass * kernel.value(sph::norm(p));
        }
    }
    CHECK_NEAR(rho, rho0, Real(0.05) * rho0);
}

TEST(eos_is_monotone_and_zero_at_rest) {
    const Real rho0 = Real(1000);
    const Real c0 = Real(20);
    const Real gamma = Real(7);

    CHECK_NEAR(sph::physics::tait_pressure(rho0, rho0, c0, gamma), Real(0), Real(1e-12));
    CHECK(sph::physics::tait_pressure(Real(1.1) * rho0, rho0, c0, gamma) > Real(0));
    CHECK(sph::physics::tait_pressure(Real(0.9) * rho0, rho0, c0, gamma) == Real(0));
    CHECK(sph::physics::boundary_pressure(Real(1.1) * rho0, rho0, c0) > Real(0));
}

TEST(config_parses_values) {
    std::istringstream in(
        "h = 0.05\n"
        "gravity = 0 -9.81 0\n"
        "periodic = 1 0 1\n"
        "flag = true\n"
        "[solver]\n"
        "alpha = 0.2\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);

    CHECK_NEAR(cfg.real("h", Real(0)), Real(0.05), Real(1e-15));
    const Vec3 g = cfg.vec3("gravity", Vec3());
    CHECK_NEAR(g.x, Real(0), Real(1e-15));
    CHECK_NEAR(g.y, Real(-9.81), Real(1e-15));
    const sph::Vec3i periodic = cfg.vec3i("periodic", sph::Vec3i());
    CHECK(periodic.x == 1);
    CHECK(periodic.y == 0);
    CHECK(periodic.z == 1);
    CHECK(cfg.boolean("flag", false));
    CHECK_NEAR(cfg.real("solver.alpha", Real(0)), Real(0.2), Real(1e-15));
}

TEST(preprocess_regions_and_particles) {
    const sph::preprocess::BoxRegion box(Vec3(0, 0, 0), Vec3(1, 1, 1));
    CHECK(box.contains(Vec3(0.5, 0.5, 0.5)));
    CHECK(!box.contains(Vec3(1.5, 0.5, 0.5)));
    CHECK_NEAR(box.signed_distance(Vec3(0.5, 0.5, 0.5)), Real(-0.5), Real(1e-12));

    const sph::preprocess::SphereRegion sphere(Vec3(0.5, 0.5, 0.5), Real(0.25));
    CHECK(sphere.contains(Vec3(0.5, 0.5, 0.5)));
    CHECK(!sphere.contains(Vec3(0.9, 0.5, 0.5)));

    const std::vector<Vec3> points =
        sph::preprocess::generate_lattice(box, Real(0.1), 3);
    CHECK(points.size() > 0);

    const std::vector<Vec3> boundary =
        sph::preprocess::generate_box_shell_lattice(box, Real(0.1), Real(0.1), 3);
    CHECK(boundary.size() > 0);

    const auto particles = sph::preprocess::build_particles<B>(
        points, boundary, Real(0.1), Real(1000), 3);
    CHECK(particles.size() == points.size() + boundary.size());
}
TEST(comm_serial_and_slab_decomposition) {
    const sph::comm::SerialComm comm;
    CHECK(comm.rank() == 0);
    CHECK(comm.size() == 1);
    CHECK_NEAR(comm.allreduce_sum(Real(3.5)), Real(3.5), Real(0));
    CHECK_NEAR(comm.allreduce_max(Real(-2.0)), Real(-2.0), Real(0));
    Real value = Real(4.0);
    comm.bcast(value);
    CHECK_NEAR(value, Real(4.0), Real(0));

    const sph::comm::SlabDecomposition slabs(Real(0), Real(1), 4, false);
    CHECK(slabs.owner_rank(Real(0.1)) == 0);
    CHECK(slabs.owner_rank(Real(0.3)) == 1);
    CHECK(slabs.owner_rank(Real(0.9)) == 3);
    CHECK(slabs.lower_neighbor(0) == -1);
    CHECK(slabs.upper_neighbor(0) == 1);
    CHECK(slabs.lower_neighbor(3) == 2);
    CHECK(slabs.upper_neighbor(3) == -1);

    const sph::comm::SlabDecomposition periodic(Real(0), Real(1), 4, true);
    CHECK(periodic.lower_neighbor(0) == 3);
    CHECK(periodic.upper_neighbor(3) == 0);

    CHECK(sph::comm::slab_edge_phase(0, 1, 0));
    CHECK(!sph::comm::slab_edge_phase(0, 1, 1));
    CHECK(sph::comm::slab_edge_phase(1, 0, 0));
    CHECK(sph::comm::slab_edge_phase(1, 2, 1));
    CHECK(!sph::comm::slab_edge_phase(1, 2, 0));
    CHECK(!sph::comm::slab_edge_phase(0, -1, 0));
}
TEST(scene_builds_in_1d_and_3d) {
    {
        std::istringstream in(
            "dimension = 1\n"
            "spacing = 0.02\n"
            "h = 0.04\n"
            "domain_min = 0 0 0\n"
            "domain_max = 0.4 0 0\n"
            "fluid_min = 0.1 0 0\n"
            "fluid_max = 0.28 0 0\n"
            "boundary_layers = 2\n"
        "boundary_x_min = inlet\n"
        "boundary_x_max = outlet\n"
        "boundary_y_min = far_field\n"
        "boundary_y_max = far_field\n");
        const sph::io::Config cfg = sph::io::Config::parse(in);
        const auto scene = sph::sim::make_dam_break<B>(cfg);
        CHECK(scene.particles.size() > 0);
    }
    {
        std::istringstream in(
            "dimension = 3\n"
            "spacing = 0.02\n"
            "h = 0.04\n"
            "domain_min = 0 0 0\n"
            "domain_max = 0.2 0.2 0.2\n"
            "fluid_min = 0.06 0.06 0.06\n"
            "fluid_max = 0.14 0.14 0.14\n"
            "boundary_layers = 2\n"
        "boundary_x_min = inlet\n"
        "boundary_x_max = outlet\n"
        "boundary_y_min = far_field\n"
        "boundary_y_max = far_field\n");
        const sph::io::Config cfg = sph::io::Config::parse(in);
        const auto scene = sph::sim::make_dam_break<B>(cfg);
        CHECK(scene.particles.size() > 0);
    }
}
TEST(sphere_obstacle_scene_builds) {
    std::istringstream in(
        "scene = sphere_obstacle\n"
        "dimension = 3\n"
        "spacing = 0.02\n"
        "h = 0.04\n"
        "domain_min = 0 0 0\n"
        "domain_max = 0.3 0.2 0.2\n"
        "fluid_min = 0.06 0.06 0.06\n"
        "fluid_max = 0.16 0.15 0.15\n"
        "obstacle_center = 0.21 0.1 0.1\n"
        "obstacle_radius = 0.035\n"
        "boundary_layers = 2\n"
        "boundary_x_min = inlet\n"
        "boundary_x_max = outlet\n"
        "boundary_y_min = far_field\n"
        "boundary_y_max = far_field\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);
    const auto scene = sph::sim::make_scene<B>(cfg);
    CHECK(scene.particles.size() > 0);
    CHECK(scene.domain.extent().z > Real(0));
}
TEST(taylor_green_vortex_decay) {
    const Real spacing = Real(0.05);
    const Real h = Real(2) * spacing;
    const Real rho0 = Real(1);
    const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 0),
                             sph::Vec3i(1, 1, 0));
    sph::physics::SphSolver<B>::Params params;
    params.dimension = 2;
    params.h = h;
    params.rho0 = rho0;
    params.c0 = Real(10);
    params.gravity = sph::Vec3();
    params.alpha = Real(0.1);
    sph::physics::SphSolver<B> solver(domain, params);
    sph::ParticleSet<B>& particles = solver.particles();

    const int nx = 20;
    const int ny = 20;
    particles.resize(static_cast<sph::Size>(nx * ny));
    const sph::Real pi = sph::Real(3.14159265358979323846);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const sph::Size index = static_cast<sph::Size>(j * nx + i);
            const Real x = (static_cast<Real>(i) + Real(0.5)) * spacing;
            const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing;
            particles.position[index] = sph::Vec3(x, y, 0);
            particles.velocity[index] = sph::Vec3(
                std::sin(Real(2) * pi * x) * std::cos(Real(2) * pi * y),
                -std::cos(Real(2) * pi * x) * std::sin(Real(2) * pi * y), 0);
            particles.mass[index] = rho0 * spacing * spacing;
            particles.density[index] = rho0;
            particles.pressure[index] = Real(0);
            particles.material[index] = sph::material_fluid;
        }
    }

    auto kinetic_energy = [&]() {
        sph::backend::HostBuffer<B, sph::Vec3> velocity(
            particles.velocity, false);
        Real energy = Real(0);
        for (sph::Size i = 0; i < particles.local_count; ++i) {
            energy += particles.mass[i] * sph::norm2(velocity[i]);
        }
        return Real(0.5) * energy;
    };

    solver.reset_density();
    const Real initial_energy = kinetic_energy();
    for (int step = 0; step < 50; ++step) solver.step(Real(1e-4));
    const Real final_energy = kinetic_energy();
    CHECK(std::isfinite(final_energy));
    CHECK(final_energy < initial_energy);
}
TEST(taylor_green_convergence) {
    const sph::Real pi = sph::Real(3.14159265358979323846);
    const Real rho0 = Real(1);
    const Real viscosity = Real(0.01);
    const Real final_time = Real(0.01);
    auto run = [&](int n) {
        const Real spacing = Real(1) / static_cast<Real>(n);
        const sph::Domain domain(sph::Vec3(0, 0, 0), sph::Vec3(1, 1, 0),
                                 sph::Vec3i(1, 1, 0));
        sph::physics::SphSolver<B>::Params params;
        params.dimension = 2;
        params.h = Real(2) * spacing;
        params.rho0 = rho0;
        params.c0 = Real(50);
        params.gravity = sph::Vec3();
        params.alpha = Real(0);
        params.kinematic_viscosity = viscosity;
        params.viscosity_scheme = sph::math::ViscosityScheme::Morris;
        sph::physics::SphSolver<B> solver(domain, params);
        sph::ParticleSet<B>& particles = solver.particles();
        particles.resize(static_cast<sph::Size>(n * n));
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const sph::Size index = static_cast<sph::Size>(j * n + i);
                const Real x = (static_cast<Real>(i) + Real(0.5)) * spacing;
                const Real y = (static_cast<Real>(j) + Real(0.5)) * spacing;
                particles.position[index] = sph::Vec3(x, y, 0);
                particles.velocity[index] = sph::Vec3(
                    std::sin(Real(2) * pi * x) * std::cos(Real(2) * pi * y),
                    -std::cos(Real(2) * pi * x) * std::sin(Real(2) * pi * y), 0);
                particles.mass[index] = rho0 * spacing * spacing;
                particles.density[index] = rho0;
                particles.pressure[index] = Real(0);
                particles.material[index] = sph::material_fluid;
            }
        }
        solver.reset_density();
        Real time = Real(0);
        while (time < final_time) {
            solver.step(Real(1e-4));
            time += Real(1e-4);
        }
        const Real decay = std::exp(-Real(4) * pi * pi * viscosity * final_time);
        sph::backend::HostBuffer<B, sph::Vec3> velocity(
            particles.velocity, false);
        Real error = Real(0);
        Real reference = Real(0);
        for (sph::Size i = 0; i < particles.local_count; ++i) {
            const sph::Vec3 p = particles.position[i];
            const sph::Vec3 exact(
                std::sin(Real(2) * pi * p.x) * std::cos(Real(2) * pi * p.y) * decay,
                -std::cos(Real(2) * pi * p.x) * std::sin(Real(2) * pi * p.y) * decay,
                0);
            const sph::Vec3 difference = velocity[i] - exact;
            error += particles.mass[i] * sph::norm2(difference);
            reference += particles.mass[i] * sph::norm2(exact);
        }
        return std::sqrt(error / reference);
    };
    const Real coarse = run(16);
    const Real middle = run(24);
    const Real fine = run(32);
    CHECK(std::isfinite(coarse));
    CHECK(std::isfinite(middle));
    CHECK(std::isfinite(fine));
    CHECK(fine < middle);
    CHECK(middle < coarse);
    const Real order1 = std::log(coarse / middle) / std::log(Real(1.5));
    const Real order2 = std::log(middle / fine) / std::log(Real(32.0 / 24.0));
    CHECK(order1 > Real(0.2));
    CHECK(order2 > Real(0.1));
}
TEST(poiseuille_flow_profile) {
    const Real rho0 = Real(1);
    const Real viscosity = Real(0.05);
    const Real gravity = Real(1);
    const Real channel_height = Real(0.12);
    const Real length = Real(0.08);
    auto run = [&](Real spacing, Real dt, int steps) {
        const Real h = Real(2) * spacing;
        const int nx = std::max(2, static_cast<int>(length / spacing + Real(0.5)));
        const int ny = std::max(
            2, static_cast<int>(channel_height / spacing + Real(0.5)) + 1);
        const Real y0 = Real(2.5) * spacing;
        const Real y_top = y0 + channel_height;
        const sph::Domain domain(sph::Vec3(0, 0, 0),
                                 sph::Vec3(length, y_top + Real(2) * spacing, 0),
                                 sph::Vec3i(1, 0, 0));
        sph::physics::SphSolver<B>::Params params;
        params.dimension = 2;
        params.h = h;
        params.rho0 = rho0;
        params.c0 = Real(20);
        params.gravity = sph::Vec3(gravity, 0, 0);
        params.alpha = Real(0);
        params.kinematic_viscosity = viscosity;
        params.viscosity_scheme = sph::math::ViscosityScheme::Morris;
        sph::physics::SphSolver<B> solver(domain, params);
        sph::boundary::BoundaryConditions boundaries;
        boundaries.y_min = sph::boundary::FaceBoundary::no_slip_wall();
        boundaries.y_max = sph::boundary::FaceBoundary::no_slip_wall();
        solver.set_boundary_conditions(boundaries);

        sph::ParticleSet<B>& particles = solver.particles();
        const int wall_count = nx * 4 * 2;
        particles.resize(static_cast<sph::Size>(nx * ny + wall_count));
        sph::Size index = 0;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                particles.position[index] =
                    sph::Vec3((static_cast<Real>(i) + Real(0.5)) * spacing,
                              y0 + static_cast<Real>(j) * spacing, 0);
                particles.velocity[index] = sph::Vec3();
                particles.mass[index] = rho0 * spacing * spacing;
                particles.density[index] = rho0;
                particles.pressure[index] = Real(0);
                particles.material[index] = sph::material_fluid;
                ++index;
            }
        }
        for (int layer = 0; layer < 4; ++layer) {
            for (int side = 0; side < 2; ++side) {
                const Real y = side == 0
                                   ? y0 - (Real(3.5) - static_cast<Real>(layer)) * spacing
                                   : y_top + (Real(0.5) + static_cast<Real>(layer)) *
                                                 spacing;
                for (int i = 0; i < nx; ++i) {
                    particles.position[index] =
                        sph::Vec3((static_cast<Real>(i) + Real(0.5)) * spacing,
                                  y, 0);
                    particles.velocity[index] = sph::Vec3();
                    particles.mass[index] = rho0 * spacing * spacing;
                    particles.density[index] = rho0;
                    particles.pressure[index] = Real(0);
                    particles.material[index] = sph::material_boundary;
                    ++index;
                }
            }
        }
        solver.reset_density();
        for (int step = 0; step < steps; ++step) solver.step(dt);

        sph::backend::HostBuffer<B, sph::Vec3> velocity(particles.velocity, false);
        std::vector<Real> mean_u(static_cast<std::size_t>(ny), Real(0));
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                mean_u[static_cast<std::size_t>(j)] +=
                    velocity[static_cast<sph::Size>(j * nx + i)].x;
            }
            mean_u[static_cast<std::size_t>(j)] /= static_cast<Real>(nx);
        }
        const Real peak = *std::max_element(mean_u.begin(), mean_u.end());
        for (int j = 1; j < ny / 2; ++j) {
            CHECK(std::fabs(mean_u[static_cast<std::size_t>(j)] -
                           mean_u[static_cast<std::size_t>(ny - 1 - j)]) <
                  Real(0.02) * peak + Real(1e-8));
        }
        CHECK(mean_u[static_cast<std::size_t>(ny / 2)] > mean_u[0]);
        CHECK(mean_u[static_cast<std::size_t>(ny / 2)] >
              mean_u[static_cast<std::size_t>(ny - 1)]);
        return peak;
    };

    const Real coarse_peak = run(Real(0.02), Real(2e-4), 2500);
    const Real fine_peak = run(Real(0.01), Real(1e-4), 5000);
    CHECK(std::isfinite(coarse_peak));
    CHECK(std::isfinite(fine_peak));
    CHECK(coarse_peak > Real(0));
    CHECK(fine_peak > Real(0));
    const Real coarse_viscosity =
        gravity * channel_height * channel_height / (Real(8) * coarse_peak);
    const Real fine_viscosity =
        gravity * channel_height * channel_height / (Real(8) * fine_peak);
    CHECK(std::fabs(fine_viscosity - viscosity) <
          std::fabs(coarse_viscosity - viscosity));
    CHECK(fine_viscosity > viscosity * Real(0.8));
    CHECK(fine_viscosity < viscosity * Real(1.2));
}
TEST(naca0012_flow_scene_builds) {
    std::istringstream in(
        "scene = naca0012_flow\n"
        "dimension = 2\n"
        "spacing = 0.05\n"
        "h = 0.1\n"
        "rho0 = 1000\n"
        "domain_min = -0.2 -0.4 0\n"
        "domain_max = 1.2 0.4 0\n"
        "chord = 0.4\n"
        "angle_of_attack = 5\n"
        "airfoil_leading_edge = 0.2 0 0\n"
        "boundary_layers = 1\n"
        "inflow_velocity = 1 0 0\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);
    auto scene = sph::sim::make_scene<B>(cfg);
    CHECK(scene.particles.size() > 0);
    sph::backend::HostBuffer<B, sph::Index> material(
        scene.particles.material, false);
    int fluid = 0;
    int boundary = 0;
    for (sph::Size i = 0; i < scene.particles.local_count; ++i) {
        if (material[i] == sph::material_fluid) ++fluid;
        if (material[i] == sph::material_boundary) ++boundary;
    }
    CHECK(fluid > 0);
    CHECK(boundary > 0);
    const Real angle = Real(5) * Real(3.14159265358979323846) / Real(180);
    sph::backend::HostBuffer<B, sph::Vec3> position(
        scene.particles.position, false);
    for (sph::Size i = 0; i < scene.particles.local_count; ++i) {
        if (material[i] != sph::material_fluid) continue;
        CHECK(!sph::sim::detail::inside_naca0012(
            position[i], sph::Vec3(Real(0.2), Real(0), Real(0)),
            Real(0.4), -angle, Real(0)));
    }
}
TEST(naca0012_flow_force_smoke) {
    struct Coefficients {
        Real cd;
        Real cl;
    };
    auto run = [](Real angle) {
        std::ostringstream text;
        text << "scene = naca0012_flow\n"
             << "dimension = 2\n"
             << "spacing = 0.02\n"
             << "h = 0.04\n"
             << "rho0 = 1000\n"
             << "c0 = 20\n"
             << "alpha = 0.1\n"
             << "domain_min = -0.2 -0.3 0\n"
             << "domain_max = 1.0 0.3 0\n"
             << "chord = 0.4\n"
             << "angle_of_attack = " << angle << "\n"
             << "airfoil_leading_edge = 0.2 0 0\n"
             << "boundary_layers = 2\n"
             << "inflow_velocity = 1 0 0\n";
        std::istringstream in(text.str());
        const sph::io::Config cfg = sph::io::Config::parse(in);
        auto scene = sph::sim::make_scene<B>(cfg);
        scene.params.kinematic_viscosity = Real(0.01);
        sph::physics::SphSolver<B> solver(scene.domain, scene.params);
        solver.particles() = scene.particles;
        sph::boundary::BoundaryConditions boundaries;
        boundaries.x_min = sph::boundary::FaceBoundary::inlet(
            sph::Vec3(Real(1), Real(0), Real(0)));
        boundaries.x_max = sph::boundary::FaceBoundary::outlet();
        boundaries.y_min =
            sph::boundary::FaceBoundary::far_field(sph::Vec3(1, 0, 0));
        boundaries.y_max =
            sph::boundary::FaceBoundary::far_field(sph::Vec3(1, 0, 0));
        solver.set_boundary_conditions(boundaries);
        solver.reset_density();
        for (int step = 0; step < 100; ++step) solver.step(Real(1e-4));

        const sph::physics::BoundaryRegion region(
            sph::Vec3(Real(0.4), Real(0), Real(0)), Real(0.25));
        const sph::physics::HydrodynamicForce force =
            sph::physics::boundary_hydrodynamic_force<B>(
                solver.particles(), solver.cells(), solver.domain(),
                scene.params.h, 2, scene.params.kinematic_viscosity,
                sph::math::ViscosityScheme::Standard, region.center, nullptr,
                &region, false);
        Coefficients result;
        result.cd = sph::physics::drag_coefficient(
            force.force, scene.params.rho0, Real(1), Real(0.4));
        result.cl = sph::physics::lift_coefficient(
            force.force, scene.params.rho0, Real(1), Real(0.4));
        return result;
    };

    const Coefficients positive = run(Real(5));
    const Coefficients negative = run(Real(-5));
    CHECK(std::isfinite(positive.cd));
    CHECK(std::isfinite(positive.cl));
    CHECK(std::isfinite(negative.cd));
    CHECK(std::isfinite(negative.cl));
    CHECK(positive.cl > Real(0));
    CHECK(negative.cl < Real(0));
    CHECK(positive.cl > negative.cl);
}TEST(cylinder_flow_smoke_test) {
    std::istringstream in(
        "scene = cylinder_flow\n"
        "dimension = 2\n"
        "spacing = 0.05\n"
        "h = 0.1\n"
        "rho0 = 1000\n"
        "domain_min = 0 -0.5 0\n"
        "domain_max = 1.0 0.5 0\n"
        "periodic = 0 0 0\n"
        "obstacle_diameter = 0.1\n"
        "obstacle_center = 0.3 0 0\n"
        "inflow_velocity = 1 0 0\n"
        "boundary_layers = 1\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);
    const auto scene = sph::sim::make_scene<B>(cfg);
    CHECK(scene.particles.size() > 0);
    CHECK(scene.domain.axis_active(0));
}
TEST(cylinder_flow_force_smoke) {
    std::istringstream in(
        "scene = cylinder_flow\n"
        "dimension = 2\n"
        "spacing = 0.05\n"
        "h = 0.1\n"
        "rho0 = 1000\n"
        "c0 = 20\n"
        "alpha = 0.05\n"
        "domain_min = 0 -0.5 0\n"
        "domain_max = 1.0 0.5 0\n"
        "periodic = 0 0 0\n"
        "obstacle_diameter = 0.1\n"
        "obstacle_center = 0.3 0 0\n"
        "inflow_velocity = 1 0 0\n"
        "boundary_layers = 1\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);
    auto scene = sph::sim::make_scene<B>(cfg);
    scene.params.kinematic_viscosity = Real(0.01);
    sph::physics::SphSolver<B> solver(scene.domain, scene.params);
    solver.particles() = scene.particles;
    sph::boundary::BoundaryConditions boundaries;
    boundaries.x_min = sph::boundary::FaceBoundary::inlet(
        sph::Vec3(Real(1), Real(0), Real(0)));
    boundaries.x_max = sph::boundary::FaceBoundary::outlet();
    boundaries.y_min =
        sph::boundary::FaceBoundary::far_field(sph::Vec3(1, 0, 0));
    boundaries.y_max =
        sph::boundary::FaceBoundary::far_field(sph::Vec3(1, 0, 0));
    solver.set_boundary_conditions(boundaries);
    solver.reset_density();
    for (int step = 0; step < 100; ++step) solver.step(Real(1e-4));

    const sph::Vec3 center(Real(0.3), Real(0), Real(0));
    const sph::physics::BoundaryRegion region(center, Real(0.15));
    const sph::physics::HydrodynamicForce force =
        sph::physics::boundary_hydrodynamic_force<B>(
            solver.particles(), solver.cells(), solver.domain(), scene.params.h,
            2, scene.params.kinematic_viscosity,
            sph::math::ViscosityScheme::Standard, center, nullptr, &region,
            false);
    const Real diameter = Real(0.1);
    const Real cd = sph::physics::drag_coefficient(
        force.force, scene.params.rho0, Real(1), diameter);
    const Real cl = sph::physics::lift_coefficient(
        force.force, scene.params.rho0, Real(1), diameter);
    CHECK(std::isfinite(cd));
    CHECK(std::isfinite(cl));
    CHECK(cd > Real(0));
    CHECK(std::fabs(cl) < std::fabs(cd));
}TEST(cylinder_unsteady_probe) {
    std::istringstream in(
        "scene = cylinder_flow\n"
        "dimension = 2\n"
        "spacing = 0.025\n"
        "h = 0.05\n"
        "rho0 = 1000\n"
        "c0 = 10\n"
        "alpha = 0.05\n"
        "domain_min = 0 -0.5 0\n"
        "domain_max = 1.6 0.5 0\n"
        "periodic = 0 0 0\n"
        "obstacle_diameter = 0.1\n"
        "obstacle_center = 0.4 0 0\n"
        "inflow_velocity = 1 0 0\n"
        "boundary_layers = 2\n"
        "boundary_x_min = inlet\n"
        "boundary_x_max = outlet\n"
        "boundary_y_min = far_field\n"
        "boundary_y_max = far_field\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);
    auto scene = sph::sim::make_scene<B>(cfg);
    scene.params.kinematic_viscosity = Real(0.001);
    scene.params.density_diffusion = Real(0.1);
    scene.params.incompressible_projection = true;
    scene.params.projection_relaxation = Real(0.2);
    scene.params.xsph_strength = Real(0);
    scene.params.particle_shifting = Real(0);
    scene.params.implicit_pressure_preconditioner =
        sph::linalg::PreconditionerKind::Jacobi;
    sph::physics::SphSolver<B> solver(scene.domain, scene.params);
    solver.particles() = scene.particles;
    sph::boundary::BoundaryConditions boundaries;
    boundaries.x_min = sph::boundary::FaceBoundary::inlet(
        sph::Vec3(Real(1), Real(0), Real(0)));
    boundaries.x_max = sph::boundary::FaceBoundary::outlet();
    boundaries.y_min = sph::boundary::FaceBoundary::far_field(
        sph::Vec3(Real(1), Real(0), Real(0)));
    boundaries.y_max = sph::boundary::FaceBoundary::far_field(
        sph::Vec3(Real(1), Real(0), Real(0)));
    solver.set_boundary_conditions(boundaries);
    solver.reset_density();

    const sph::Vec3 center(Real(0.4), Real(0), Real(0));
    const sph::physics::BoundaryRegion region(center, Real(0.12));
    const Real diameter = Real(0.1);
    Real cd_sum = Real(0);
    Real cl_sum = Real(0);
    Real cl2_sum = Real(0);
    int samples = 0;
    // Startup stability probe only: this is not yet a quantitative cylinder
    // benchmark.  The projection is under-relaxed because the current SPH
    // pressure operator is still being validated.
    const int probe_steps = 100;
    Real max_speed = Real(0);
    for (int step = 0; step < probe_steps; ++step) {
        solver.step(Real(1e-2));
        if (step % 10 == 0) {
            sph::backend::HostBuffer<B, Vec3> vv(
                solver.particles().velocity, false);
            for (Size i = 0; i < solver.particles().local_count; ++i) {
                const Real speed = norm(vv[i]);
                if (speed > max_speed) max_speed = speed;
            }
        }
        if (step % 20 == 0) {
            const sph::physics::HydrodynamicForce force =
                sph::physics::boundary_hydrodynamic_force<B>(
                    solver.particles(), solver.cells(), solver.domain(),
                    scene.params.h, 2, scene.params.kinematic_viscosity,
                    sph::math::ViscosityScheme::Standard, center, nullptr,
                    &region, false);
            const Real cd = sph::physics::drag_coefficient(
                force.force, scene.params.rho0, Real(1), diameter);
            const Real cl = sph::physics::lift_coefficient(
                force.force, scene.params.rho0, Real(1), diameter);
            cd_sum += cd;
            cl_sum += cl;
            cl2_sum += cl * cl;
            ++samples;
            if (step % 200 == 0) {
                std::cout << "cylinder probe t=" << (step + 1) * 1e-2
                          << " cd=" << cd << " cl=" << cl << '\n';
            }
        }
    }
    const Real cd_mean = cd_sum / static_cast<Real>(samples);
    const Real cl_mean = cl_sum / static_cast<Real>(samples);
    const Real cl_rms = std::sqrt(cl2_sum / static_cast<Real>(samples));
    std::cout << "cylinder probe mean: cd=" << cd_mean
              << " cl=" << cl_mean << " cl_rms=" << cl_rms << '\n';
    CHECK(std::isfinite(cd_mean));
    CHECK(std::isfinite(cl_mean));
    CHECK(std::isfinite(cl_rms));
    CHECK(max_speed < Real(3));
}
TEST(dam_break_convergence) {
    struct Metrics {
        Real front;
        Real energy;
    };
    auto run = [](Real spacing) {
        std::ostringstream text;
        text << "dimension = 2\n"
             << "spacing = " << spacing << "\n"
             << "h = " << Real(2) * spacing << "\n"
             << "rho0 = 1000\n"
             << "c0 = 10\n"
             << "gamma = 7\n"
             << "alpha = 0.1\n"
             << "restitution = 0.3\n"
             << "domain_min = 0 0 0\n"
             << "domain_max = 0.2 0.2 0\n"
             << "periodic = 0 0 0\n"
             << "gravity = 0 -9.81 0\n"
             << "fluid_min = 0.06 0.06 0\n"
             << "fluid_max = 0.12 0.14 0\n"
             << "boundary_layers = 2\n";
        std::istringstream in(text.str());
        const sph::io::Config cfg = sph::io::Config::parse(in);
        auto scene = sph::sim::make_dam_break<B>(cfg);
        sph::physics::SphSolver<B> solver(scene.domain, scene.params);
        solver.particles() = scene.particles;
        const Real dt = Real(0.2) * spacing;
        const int steps = static_cast<int>(Real(0.02) / dt + Real(0.5));
        for (int step = 0; step < steps; ++step) solver.step(dt);

        auto position = solver.particles().position;
        auto velocity = solver.particles().velocity;
        auto mass = solver.particles().mass;
        auto material = solver.particles().material;
        sph::backend::HostBuffer<B, Vec3> pos(position, false);
        sph::backend::HostBuffer<B, Vec3> vel(velocity, false);
        sph::backend::HostBuffer<B, Real> m(mass, false);
        sph::backend::HostBuffer<B, sph::Index> mat(material, false);
        Metrics result{Real(0), Real(0)};
        for (sph::Size i = 0; i < solver.particles().local_count; ++i) {
            if (mat[i] != sph::material_fluid) continue;
            if (pos[i].x > result.front) result.front = pos[i].x;
            result.energy += Real(0.5) * m[i] * sph::norm2(vel[i]);
        }
        return result;
    };
    const Metrics coarse = run(Real(0.02));
    const Metrics middle = run(Real(0.01));
    const Metrics fine = run(Real(0.005));
    const Real front_gap1 = std::fabs(middle.front - coarse.front);
    const Real front_gap2 = std::fabs(fine.front - middle.front);
    const Real energy_gap1 = std::fabs(middle.energy - coarse.energy);
    const Real energy_gap2 = std::fabs(fine.energy - middle.energy);
    CHECK(front_gap2 < front_gap1);
    CHECK(energy_gap2 < energy_gap1);
}

TEST(dam_break_smoke_test) {
    std::istringstream in(
        "dimension = 2\n"
        "spacing = 0.02\n"
        "h = 0.04\n"
        "rho0 = 1000\n"
        "c0 = 10\n"
        "gamma = 7\n"
        "alpha = 0.05\n"
        "restitution = 0.3\n"
        "domain_min = 0 0 0\n"
        "domain_max = 0.2 0.2 0\n"
        "periodic = 0 0 0\n"
        "gravity = 0 -9.81 0\n"
        "fluid_min = 0.06 0.06 0\n"
        "fluid_max = 0.12 0.14 0\n"
        "boundary_layers = 2\n"
        "boundary_x_min = inlet\n"
        "boundary_x_max = outlet\n"
        "boundary_y_min = far_field\n"
        "boundary_y_max = far_field\n");
    const sph::io::Config cfg = sph::io::Config::parse(in);
    auto scene = sph::sim::make_dam_break<B>(cfg);

    CHECK(scene.particles.size() > 0);

    sph::physics::SphSolver<B> solver(scene.domain, scene.params);
    solver.particles() = scene.particles;

    for (int step = 0; step < 25; ++step) solver.step(Real(1e-4));

    auto pos_view = solver.particles().position;
    auto vel_view = solver.particles().velocity;
    auto rho_view = solver.particles().density;
    sph::backend::HostBuffer<B, Vec3> pos(pos_view, false);
    sph::backend::HostBuffer<B, Vec3> vel(vel_view, false);
    sph::backend::HostBuffer<B, Real> rho(rho_view, false);

    for (Size i = 0; i < scene.particles.size(); ++i) {
        const Vec3 p = pos[i];
        const Vec3 v = vel[i];
        CHECK(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
        CHECK(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z));
        CHECK(std::isfinite(rho[i]));
        CHECK(rho[i] > Real(0));
        CHECK(p.x >= Real(-1e-9) && p.x <= Real(0.2) + Real(1e-9));
        CHECK(p.y >= Real(-1e-9) && p.y <= Real(0.2) + Real(1e-9));
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string filter = argc > 1 ? argv[1] : std::string();
    for (const auto& test_case : test::registry()) {
        if (!filter.empty() && filter != test_case.name) continue;
        const int before = test::failures();
        std::cout << "[ RUN      ] " << test_case.name << '\n';
        test_case.fn();
        if (test::failures() == before) {
            std::cout << "[       OK ] " << test_case.name << '\n';
        } else {
            std::cout << "[  FAILED  ] " << test_case.name << '\n';
        }
    }

    std::cout << "\n" << (test::checks() - test::failures()) << "/" << test::checks()
              << " checks passed, " << test::failures() << " failure(s)\n";
    return test::failures() == 0 ? 0 : 1;
}
