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

// VTK XML PolyData (ASCII) with one vertex cell per particle.
template <class Backend>
void write_vtp(const std::string& path, const ParticleSet<Backend>& particles) {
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

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\">\n";
    out << "  <PolyData>\n";
    out << "    <Piece NumberOfPoints=\"" << n << "\" NumberOfVerts=\"" << n
        << "\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n";

    out << "      <PointData Scalars=\"density\" Vectors=\"velocity\">\n";

    out << "        <DataArray type=\"Float64\" Name=\"density\" "
           "NumberOfComponents=\"1\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << rho[i] << '\n';
    out << "        </DataArray>\n";

    out << "        <DataArray type=\"Float64\" Name=\"pressure\" "
           "NumberOfComponents=\"1\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << pressure[i] << '\n';
    out << "        </DataArray>\n";

    out << "        <DataArray type=\"Float64\" Name=\"velocity\" "
           "NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) {
        const Vec3 v = vel[i];
        out << "          " << v.x << ' ' << v.y << ' ' << v.z << '\n';
    }
    out << "        </DataArray>\n";

    out << "        <DataArray type=\"Int32\" Name=\"material\" "
           "NumberOfComponents=\"1\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << material[i] << '\n';
    out << "        </DataArray>\n";

    out << "      </PointData>\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) {
        const Vec3 p = pos[i];
        out << "          " << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Verts>\n";
    out << "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << i << '\n';
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << (i + 1) << '\n';
    out << "        </DataArray>\n";
    out << "      </Verts>\n";

    out << "    </Piece>\n";
    out << "  </PolyData>\n";
    out << "</VTKFile>\n";

    if (!out) {
        throw std::runtime_error("failed while writing VTK XML file: " + path);
    }
}

} // namespace io
} // namespace sph
