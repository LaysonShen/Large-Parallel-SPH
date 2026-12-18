#pragma once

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
    explicit CgnsFile(const std::string& path) : file_(-1) {
        cgns_check(cg_open(path.c_str(), CG_MODE_WRITE, &file_), "cg_open");
    }

    ~CgnsFile() {
        if (file_ != -1) cg_close(file_);
    }

    CgnsFile(const CgnsFile&) = delete;
    CgnsFile& operator=(const CgnsFile&) = delete;

    int get() const { return file_; }

    void close() {
        if (file_ == -1) return;
        const int file = file_;
        file_ = -1;
        cgns_check(cg_close(file), "cg_close");
    }

private:
    int file_;
};

template <class T>
const T* data_or_dummy(const std::vector<T>& values, const T& dummy) {
    return values.empty() ? &dummy : values.data();
}

} // namespace detail

// Write particles as one unstructured CGNS zone. Every particle is a NODE
// element (one node per element), and solution fields are stored at vertices.
template <class Backend>
void write_cgns(const std::string& path, const ParticleSet<Backend>& particles) {
    const Size n = particles.count;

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
    std::vector<CgnsSize> connectivity(n);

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
        connectivity[i] = static_cast<CgnsSize>(i + 1);
    }

    detail::CgnsFile file(path);
    const int fn = file.get();

    int base = -1;
    detail::cgns_check(cg_base_write(fn, "Base", 3, 3, &base), "cg_base_write");

    // Unstructured zone sizes are vertices, cells, boundary vertices. A NODE
    // element has one node and counts as one cell. A zero-particle set is
    // passed through as a zero-sized zone; CGNS versions that reject it will
    // report the exact reason through cg_get_error().
    CgnsSize zone_size[3] = {
        static_cast<CgnsSize>(n),
        static_cast<CgnsSize>(n),
        static_cast<CgnsSize>(0)
    };

    int zone = -1;
    detail::cgns_check(
        cg_zone_write(fn, base, "Particles", zone_size, SPH_CGNS_ENUM(Unstructured), &zone),
        "cg_zone_write");

    int coord = -1;
    const double zero = 0.0;
    detail::cgns_check(
        cg_coord_write(fn, base, zone, SPH_CGNS_ENUM(RealDouble), "CoordinateX",
                       detail::data_or_dummy(x, zero), &coord),
        "cg_coord_write(CoordinateX)");
    detail::cgns_check(
        cg_coord_write(fn, base, zone, SPH_CGNS_ENUM(RealDouble), "CoordinateY",
                       detail::data_or_dummy(y, zero), &coord),
        "cg_coord_write(CoordinateY)");
    detail::cgns_check(
        cg_coord_write(fn, base, zone, SPH_CGNS_ENUM(RealDouble), "CoordinateZ",
                       detail::data_or_dummy(z, zero), &coord),
        "cg_coord_write(CoordinateZ)");

    int section = -1;
    const CgnsSize empty_connectivity = 0;
    detail::cgns_check(
        cg_section_write(fn, base, zone, "Particles", SPH_CGNS_ENUM(NODE),
                         static_cast<CgnsSize>(1), static_cast<CgnsSize>(n),
                         static_cast<int>(n),
                         detail::data_or_dummy(connectivity, empty_connectivity),
                         &section),
        "cg_section_write");

    int solution = -1;
    detail::cgns_check(
        cg_sol_write(fn, base, zone, "Solution", SPH_CGNS_ENUM(Vertex), &solution),
        "cg_sol_write");

    int field = -1;
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "Density",
                       detail::data_or_dummy(rho, zero), &field),
        "cg_field_write(Density)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "Pressure",
                       detail::data_or_dummy(p, zero), &field),
        "cg_field_write(Pressure)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "VelocityX",
                       detail::data_or_dummy(vx, zero), &field),
        "cg_field_write(VelocityX)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "VelocityY",
                       detail::data_or_dummy(vy, zero), &field),
        "cg_field_write(VelocityY)");
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(RealDouble), "VelocityZ",
                       detail::data_or_dummy(vz, zero), &field),
        "cg_field_write(VelocityZ)");

    const int zero_material = 0;
    detail::cgns_check(
        cg_field_write(fn, base, zone, solution, SPH_CGNS_ENUM(Integer), "Material",
                       detail::data_or_dummy(mat, zero_material), &field),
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
