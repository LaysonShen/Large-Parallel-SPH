#pragma once

#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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

inline std::string vtk_xml_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (char c : value) {
        switch (c) {
        case '&': escaped += "&amp;"; break;
        case '<': escaped += "&lt;"; break;
        case '>': escaped += "&gt;"; break;
        case '"': escaped += "&quot;"; break;
        case '\'': escaped += "&apos;"; break;
        default: escaped += c; break;
        }
    }
    return escaped;
}

inline std::string vtk_file_basename(const std::string& path) {
    const std::string::size_type slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

inline std::string vtk_frame_stem(const std::string& path) {
    const std::string extension = ".vtk";
    if (path.size() >= extension.size() &&
        path.compare(path.size() - extension.size(), extension.size(),
                     extension) == 0) {
        return path.substr(0, path.size() - extension.size());
    }
    return path;
}

// VTK XML UnstructuredGrid (ASCII) with one vertex cell per particle.
// Unlike the legacy PolyData writer, this format is the .vtu building block
// used by ParaView/VTK multi-block (.vtm) datasets.
template <class Backend>
void write_vtu(const std::string& path, const ParticleSet<Backend>& particles) {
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
    if (!out) throw std::runtime_error("cannot open VTK XML file: " + path);
    out << std::setprecision(std::numeric_limits<Real>::max_digits10);

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n";
    out << "  <UnstructuredGrid>\n";
    out << "    <Piece NumberOfPoints=\"" << n << "\" NumberOfCells=\"" << n
        << "\">\n";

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
    out << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" "
           "format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) {
        const Vec3 p = pos[i];
        out << "          " << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Cells>\n";
    out << "        <DataArray type=\"Int64\" Name=\"connectivity\" "
           "format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << i << '\n';
    out << "        </DataArray>\n";

    out << "        <DataArray type=\"Int64\" Name=\"offsets\" "
           "format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          " << (i + 1) << '\n';
    out << "        </DataArray>\n";

    out << "        <DataArray type=\"UInt8\" Name=\"types\" "
           "format=\"ascii\">\n";
    for (Size i = 0; i < n; ++i) out << "          1\n";
    out << "        </DataArray>\n";
    out << "      </Cells>\n";

    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "</VTKFile>\n";

    if (!out) {
        throw std::runtime_error("failed while writing VTK XML file: " + path);
    }
}

// VTK XML MultiBlockData (.vtm) index.  Referenced paths are written relative
// to the directory containing the master file.
inline void write_vtm(const std::string& path,
                      const std::vector<std::string>& relative_vtu_files) {
    std::ofstream out(path.c_str());
    if (!out) {
        throw std::runtime_error("cannot open VTK multiblock file: " + path);
    }

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" "
           "byte_order=\"LittleEndian\">\n";
    out << "  <vtkMultiBlockDataSet>\n";
    for (std::size_t i = 0; i < relative_vtu_files.size(); ++i) {
        out << "    <DataSet index=\"" << i << "\" file=\""
            << vtk_xml_escape(relative_vtu_files[i]) << "\"/>\n";
    }
    out << "  </vtkMultiBlockDataSet>\n";
    out << "</VTKFile>\n";

    if (!out) {
        throw std::runtime_error(
            "failed while writing VTK multiblock file: " + path);
    }
}

// Write the complete VTK frame as a .vtm master plus a merged .vtu dataset.
// The base may be provided with or without the obsolete .vtk suffix.
template <class Backend>
void write_vtk_frame(const std::string& base,
                     const ParticleSet<Backend>& particles) {
    const std::string stem = vtk_frame_stem(base);
    write_vtu(stem + ".vtu", particles);
    write_vtm(stem + ".vtm",
              std::vector<std::string>(1, vtk_file_basename(stem) + ".vtu"));
}

// Backwards-compatible entry point.  The legacy ASCII .vtk writer has been
// retired; the VTK output option now always produces .vtm/.vtu.
template <class Backend>
void write_vtk(const std::string& path, const ParticleSet<Backend>& particles) {
    write_vtk_frame(path, particles);
}

} // namespace io
} // namespace sph
