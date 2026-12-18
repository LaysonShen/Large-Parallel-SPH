#pragma once

#include <fstream>
#include <stdexcept>
#include <string>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace io {

// Tecplot ASCII point zone carrying position, state and material fields.
template <class Backend>
void write_tecplot_ascii(const std::string& path, const ParticleSet<Backend>& particles) {
    const Size n = particles.count;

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

    out << "TITLE = \"Large-Parallel-SPH particles\"\n";
    out << "VARIABLES = \"X\" \"Y\" \"Z\" \"Density\" \"Pressure\" "
           "\"U\" \"V\" \"W\" \"Material\"\n";
    out << "ZONE T=\"particles\", N=" << n << ", E=0, DATAPACKING=POINT\n";

    for (Size i = 0; i < n; ++i) {
        const Vec3 p = pos[i];
        const Vec3 v = vel[i];
        out << p.x << ' ' << p.y << ' ' << p.z << ' '
            << rho[i] << ' ' << pressure[i] << ' '
            << v.x << ' ' << v.y << ' ' << v.z << ' '
            << material[i] << '\n';
    }
}

} // namespace io
} // namespace sph
