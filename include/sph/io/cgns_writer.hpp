#pragma once

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"

#if defined(SPH_HAS_CGNS)

#include <cgnslib.h>

#include <vector>

// CGNS 3.0 uses plain enum names and int for index/size values.  CGNS 4.x
// wraps enums in CGNS_ENUMV and uses cgsize_t.
#ifdef CGNS_ENUMV
#define SPH_CGNS_ENUM(name) CGNS_ENUMV(name)
#else
#define SPH_CGNS_ENUM(name) name
#endif

#if CGNS_VERSION < 3100
using CgnsSize = int;
#else
using CgnsSize = cgsize_t;
#endif

namespace sph {
namespace io {
namespace detail {

inline void cgns_check(int status, const char* operation) {
    if (status != CG_OK) {
        const char* message = cg_get_error();
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 (message != nullptr ? message : "unknown CGNS error"));
    }
}

class CgnsFile {
public:
    explicit CgnsFile(const std::string& path) : path_(path), file_(-1) {
        cgns_check(cg_open(path.c_str(), CG_MODE_WRITE, &file_), "cg_open");
    }

    ~CgnsFile() {
        if (file_ == -1) return;
        // Writing failed before close(): close the handle and remove the
        // incomplete file so callers never see a half-written CGNS database.
        cg_close(file_);
        file_ = -1;
        std::remove(path_.c_str());
    }

    CgnsFile(const CgnsFile&) = delete;
    CgnsFile& operator=(const CgnsFile&) = delete;

    int get() const { return file_; }

    void close() {
        if (file_ == -1) return;
        const int file = file_;
        cgns_check(cg_close(file), "cg_close");
        file_ = -1;
    }

private:
    std::string path_;
    int file_;
};

} // namespace detail

// Write particles as one 1-D structured CGNS 3.0 (SIDS) zone.  Each particle
// is a vertex along I (J = K = 1).  A structured zone is read as an ordered
// point list by Tecplot's CGNS loader and by standard IJK CGNS readers, while
// NODE-only unstructured zones are not supported by Tecplot's loader.
template <class Backend>
void write_cgns(const std::string& path, const ParticleSet<Backend>& particles) {
    const Size n = particles.count;
    if (n == 0) {
        throw std::runtime_error(
            "cannot write CGNS output with zero particles: " + path);
    }
    if (n > static_cast<Size>(std::numeric_limits<CgnsSize>::max()) - 1) {
        throw std::runtime_error(
            "particle count exceeds the CGNS index range: " + path);
    }

    typename Backend::template View<Vec3> pos_view = particles.position;
    typename Backend::template View<Vec3> vel_view = particles.velocity;
    typename Backend::template View<Real> rho_view = particles.density;
    typename Backend::template View<Real> p_view = particles.pressure;
    typename Backend::template View<Index> mat_view = particles.material;

    backend::HostBuffer<Backend, Vec3> position(pos_view, false);
    backend::HostBuffer<Backend, Vec3> velocity(vel_view, false);
    backend::HostBuffer<Backend, Real> density(rho_view, false);
    backend::HostBuffer<Backend, Real> pressure(p_view, false);
    backend::HostBuffer<Backend, Index> material(mat_view, false);

    std::vector<double> x(n), y(n), z(n);
    std::vector<double> vx(n), vy(n), vz(n);
    std::vector<double> rho(n), p(n);
    std::vector<int> mat(n);

    for (Size i = 0; i < n; ++i) {
        const Vec3 position_i = position[i];
        const Vec3 velocity_i = velocity[i];
        x[i] = position_i.x;
        y[i] = position_i.y;
        z[i] = position_i.z;
        vx[i] = velocity_i.x;
        vy[i] = velocity_i.y;
        vz[i] = velocity_i.z;
        rho[i] = density[i];
        p[i] = pressure[i];
        mat[i] = static_cast<int>(material[i]);
    }

    detail::CgnsFile file(path);
    const int fn = file.get();

    int base = -1;
    detail::cgns_check(cg_base_write(fn, "Base", 1, 3, &base), "cg_base_write");

    // Structured 1-D zone sizes are {VertexSize[0], CellSize[0],
    // BoundaryVertexSize[0]} with CellSize[0] = VertexSize[0] - 1, matching
    // the base cell dimension (1).  PhysicalDimension remains 3 so the
    // particles keep full X/Y/Z coordinates.  CGNS 3.0 permits CellDimension
    // 1 (the CGNS distribution's own dbtest.c writes such a base); cgnscheck
    // 4.5 reports an INTERNAL limitation for it, not a file error.
    CgnsSize zone_size[3] = {
        static_cast<CgnsSize>(n),
        static_cast<CgnsSize>(n - 1),
        static_cast<CgnsSize>(0)
    };

    int zone = -1;
    detail::cgns_check(
        cg_zone_write(fn, base, "Particles", zone_size, SPH_CGNS_ENUM(Structured), &zone),
        "cg_zone_write");

    int coord = -1;
    detail::cgns_check(
        cg_coord_write(fn, base, zone, SPH_CGNS_ENUM(RealDouble), "CoordinateX",
                       x.data(), &coord),
        "cg_coord_write(CoordinateX)");
    detail::cgns_check(
        cg_coord_write(fn, base, zone, SPH_CGNS_ENUM(RealDouble), "CoordinateY",
                       y.data(), &coord),
        "cg_coord_write(CoordinateY)");
    detail::cgns_check(
        cg_coord_write(fn, base, zone, SPH_CGNS_ENUM(RealDouble), "CoordinateZ",
                       z.data(), &coord),
        "cg_coord_write(CoordinateZ)");

    int solution = -1;
    detail::cgns_check(
        cg_sol_write(fn, base, zone, "Solution", SPH_CGNS_ENUM(Vertex), &solution),
        "cg_sol_write");

    int field = -1;
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "Density",
                       rho.data(), &field),
        "cg_field_write(Density)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "Pressure",
                       p.data(), &field),
        "cg_field_write(Pressure)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "VelocityX",
                       vx.data(), &field),
        "cg_field_write(VelocityX)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "VelocityY",
                       vy.data(), &field),
        "cg_field_write(VelocityY)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "VelocityZ",
                       vz.data(), &field),
        "cg_field_write(VelocityZ)");

    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(Integer), "Material",
                       mat.data(), &field),
        "cg_field_write(Material)");

    file.close();
}

} // namespace io
} // namespace sph

#else

namespace sph {
namespace io {

template <class Backend>
inline void write_cgns(const std::string&, const ParticleSet<Backend>&) {
    throw std::runtime_error("CGNS support is not enabled");
}

} // namespace io
} // namespace sph

#endif
