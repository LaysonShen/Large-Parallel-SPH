#pragma once

#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace io {

// Tecplot ASCII ordered zone (I=n, J=K=1, point packing) carrying position,
// state and material fields.  The output is accepted by Tecplot 360 and by
// preplot; an empty zone cannot be represented in the Tecplot ASCII format.
template <class Backend>
void write_tecplot_ascii(const std::string& path, const ParticleSet<Backend>& particles) {
    const Size n = particles.count;
    if (n == 0) {
        throw std::runtime_error(
            "cannot write an empty Tecplot ASCII zone: " + path);
    }

    typename Backend::template View<Vec3> pos_view = particles.position;
    typename Backend::template View<Vec3> vel_view = particles.velocity;
    typename Backend::template View<Real> rho_view = particles.density;
    typename Backend::template View<Real> p_view = particles.pressure;
    typename Backend::template View<Index> mat_view = particles.material;

    backend::HostBuffer<Backend, Vec3> pos(pos_view, false);
    backend::HostBuffer<Backend, Vec3> vel(vel_view, false);
    backend::HostBuffer<Backend, Real> rho(rho_view, false);
    backend::HostBuffer<Backend, Real> pressure(p_view, false);
    backend::HostBuffer<Backend, Index> material(mat_view, false);

    std::ofstream out(path.c_str());
    if (!out) throw std::runtime_error("cannot open output file: " + path);
    out << std::setprecision(std::numeric_limits<Real>::max_digits10);

    out << "TITLE = \"Large-Parallel-SPH particles\"\n";
    out << "VARIABLES = \"X\" \"Y\" \"Z\" \"Density\" \"Pressure\" "
           "\"U\" \"V\" \"W\" \"Material\"\n";
    // N/E are finite-element zone keys; a particle cloud is a 1-D ordered
    // zone with one point per particle (I=n, J=K=1) in POINT packing.
    out << "ZONE T=\"particles\", I=" << n
        << ", J=1, K=1, ZONETYPE=ORDERED, DATAPACKING=POINT\n";

    for (Size i = 0; i < n; ++i) {
        const Vec3 p = pos[i];
        const Vec3 v = vel[i];
        out << p.x << ' ' << p.y << ' ' << p.z << ' '
            << rho[i] << ' ' << pressure[i] << ' '
            << v.x << ' ' << v.y << ' ' << v.z << ' '
            << material[i] << '\n';
    }
    if (!out) {
        throw std::runtime_error("failed while writing Tecplot ASCII file: " + path);
    }
}

} // namespace io
} // namespace sph
