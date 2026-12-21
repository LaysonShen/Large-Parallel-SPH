#pragma once

#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

namespace sph {
namespace io {

inline void ensure_directory(const std::string& path) {
    if (path.empty()) return;
#ifdef _WIN32
    _mkdir(path.c_str());
#else
    mkdir(path.c_str(), 0755);
#endif
}

// Legacy ASCII VTK (POLYDATA with one vertex cell per particle) carrying
// density, pressure, velocity and material fields.  View it with ParaView,
// VisIt or any VTK reader.
template <class Backend>
void write_vtk(const std::string& path, const ParticleSet<Backend>& particles) {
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
    out << std::setprecision(std::numeric_limits<Real>::max_digits10);

    out << "# vtk DataFile Version 3.0\n";
    out << "Large-Parallel-SPH particles\n";
    out << "ASCII\n";
    out << "DATASET POLYDATA\n";
    out << "POINTS " << n << " double\n";
    for (Size i = 0; i < n; ++i) {
        const Vec3 p = pos[i];
        out << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }

    // VTK legacy cell list: cell count, total integer list length, then
    // "number of points, point ids..." for every vertex cell.
    out << "VERTICES " << n << ' ' << (2 * n) << '\n';
    for (Size i = 0; i < n; ++i) out << "1 " << i << '\n';

    out << "POINT_DATA " << n << '\n';

    out << "SCALARS density double 1\nLOOKUP_TABLE default\n";
    for (Size i = 0; i < n; ++i) out << rho[i] << '\n';

    out << "SCALARS pressure double 1\nLOOKUP_TABLE default\n";
    for (Size i = 0; i < n; ++i) out << pressure[i] << '\n';

    out << "VECTORS velocity double\n";
    for (Size i = 0; i < n; ++i) {
        const Vec3 v = vel[i];
        out << v.x << ' ' << v.y << ' ' << v.z << '\n';
    }

    out << "SCALARS material int 1\nLOOKUP_TABLE default\n";
    for (Size i = 0; i < n; ++i) out << material[i] << '\n';

    if (!out) {
        throw std::runtime_error("failed while writing VTK legacy file: " + path);
    }
}

} // namespace io
} // namespace sph
