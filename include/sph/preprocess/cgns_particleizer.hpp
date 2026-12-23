#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/particle_file.hpp"
#include "sph/math/kernel.hpp"
#include "sph/neighbor/cell_list.hpp"

#if defined(SPH_HAS_CGNS)

#include <cgnslib.h>

#ifdef CGNS_ENUMV
#define SPH_CGNS_MESH_ENUM(name) CGNS_ENUMV(name)
#else
#define SPH_CGNS_MESH_ENUM(name) name
#endif

#if CGNS_VERSION < 3100
using CgnsMeshSize = int;
#else
using CgnsMeshSize = cgsize_t;
#endif

namespace sph {
namespace preprocess {
namespace cgns_detail {

inline void check(int status, const char* operation) {
    if (status != CG_OK) {
        const char* message = cg_get_error();
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 (message != nullptr ? message : "unknown CGNS error"));
    }
}

inline Real triangle_area(const Vec3& a, const Vec3& b, const Vec3& c) {
    return Real(0.5) * norm(cross(b - a, c - a));
}

inline Real quad_area(const Vec3& a, const Vec3& b, const Vec3& c,
                      const Vec3& d) {
    return triangle_area(a, b, c) + triangle_area(a, c, d);
}

inline Real tet_volume(const Vec3& a, const Vec3& b, const Vec3& c,
                       const Vec3& d) {
    return std::fabs(dot(b - a, cross(c - a, d - a))) / Real(6);
}

inline Real polygon_face_volume(const Vec3& center,
                               const std::vector<Vec3>& face) {
    Real volume = Real(0);
    for (Size i = 1; i + 1 < face.size(); ++i) {
        volume += tet_volume(center, face[0], face[i], face[i + 1]);
    }
    return volume;
}

inline Real element_measure(ElementType_t type, const std::vector<Vec3>& p,
                            int dimension) {
    if (p.empty()) return Real(0);
    if (type == SPH_CGNS_MESH_ENUM(TRI_3)) {
        return p.size() >= 3 ? triangle_area(p[0], p[1], p[2]) : Real(0);
    }
    if (type == SPH_CGNS_MESH_ENUM(QUAD_4)) {
        return p.size() >= 4 ? quad_area(p[0], p[1], p[2], p[3]) : Real(0);
    }
    if (type == SPH_CGNS_MESH_ENUM(TETRA_4)) {
        return p.size() >= 4 ? tet_volume(p[0], p[1], p[2], p[3]) : Real(0);
    }
    if (p.size() < 4) return Real(0);

    Vec3 center;
    for (Size i = 0; i < p.size(); ++i) center += p[i];
    center *= Real(1) / static_cast<Real>(p.size());

    if (type == SPH_CGNS_MESH_ENUM(HEXA_8) && p.size() >= 8) {
        static const int faces[6][4] = {
            {0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4},
            {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
        Real volume = Real(0);
        for (int f = 0; f < 6; ++f) {
            std::vector<Vec3> face;
            for (int k = 0; k < 4; ++k) face.push_back(p[faces[f][k]]);
            volume += polygon_face_volume(center, face);
        }
        return volume;
    }
    if (type == SPH_CGNS_MESH_ENUM(PENTA_6) && p.size() >= 6) {
        static const int faces[5][4] = {
            {0, 1, 2, -1}, {3, 4, 5, -1}, {0, 1, 4, 3},
            {1, 2, 5, 4}, {2, 0, 3, 5}};
        Real volume = Real(0);
        for (int f = 0; f < 5; ++f) {
            std::vector<Vec3> face;
            for (int k = 0; k < 4; ++k) {
                if (faces[f][k] >= 0) face.push_back(p[faces[f][k]]);
            }
            volume += polygon_face_volume(center, face);
        }
        return volume;
    }
    if (type == SPH_CGNS_MESH_ENUM(PYRA_5) && p.size() >= 5) {
        std::vector<Vec3> base = {p[0], p[1], p[2], p[3]};
        Real volume = polygon_face_volume(center, base);
        for (int k = 0; k < 4; ++k) {
            std::vector<Vec3> face = {p[k], p[(k + 1) % 4], p[4]};
            volume += polygon_face_volume(center, face);
        }
        return volume;
    }

    // Fallback: bounding-box measure, still positive for degenerate CGNS cells.
    Vec3 lo = p[0], hi = p[0];
    for (Size i = 1; i < p.size(); ++i) {
        lo.x = std::min(lo.x, p[i].x); lo.y = std::min(lo.y, p[i].y); lo.z = std::min(lo.z, p[i].z);
        hi.x = std::max(hi.x, p[i].x); hi.y = std::max(hi.y, p[i].y); hi.z = std::max(hi.z, p[i].z);
    }
    if (dimension == 2) return std::max(Real(0), (hi.x - lo.x) * (hi.y - lo.y));
    return std::max(Real(0), (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z));
}

inline int element_node_count(ElementType_t type) {
    if (type == SPH_CGNS_MESH_ENUM(TRI_3)) return 3;
    if (type == SPH_CGNS_MESH_ENUM(QUAD_4)) return 4;
    if (type == SPH_CGNS_MESH_ENUM(TETRA_4)) return 4;
    if (type == SPH_CGNS_MESH_ENUM(PYRA_5)) return 5;
    if (type == SPH_CGNS_MESH_ENUM(PENTA_6)) return 6;
    if (type == SPH_CGNS_MESH_ENUM(HEXA_8)) return 8;
    return 0;
}

inline Vec3 node_position(const std::vector<double>& x,
                          const std::vector<double>& y,
                          const std::vector<double>& z, CgnsMeshSize index_1based) {
    const Size i = static_cast<Size>(index_1based - 1);
    if (i >= x.size()) return Vec3();
    return Vec3(x[i], i < y.size() ? y[i] : Real(0),
                i < z.size() ? z[i] : Real(0));
}

// Rescale fluid masses so the SPH summation density is close to rho0.
// Total fluid mass is restored after every iteration.  The cell list depends
// only on positions and smoothing lengths, so it is built once.
inline Real normalize_fluid_density(
        std::vector<Vec3>& fluid_positions, std::vector<Real>& fluid_masses,
        const std::vector<Real>& fluid_h,
        const std::vector<Vec3>& boundary_positions,
        const std::vector<Real>& boundary_masses,
        const std::vector<Real>& boundary_h, int dimension,
        const Vec3& lower, const Vec3& upper, Real rho0, int iterations) {
    if (fluid_positions.empty()) return Real(0);
    using NeighborBackend = backend::SerialBackend;
    const Size fluid_count = fluid_positions.size();
    const Size boundary_count = boundary_positions.size();
    const Size total = fluid_count + boundary_count;

    ParticleSet<NeighborBackend> particles;
    particles.resize(total);
    auto h_view = NeighborBackend::template make_view<Real>(total);
    Real max_h = Real(0);
    for (Size i = 0; i < fluid_count; ++i) {
        particles.position[i] = fluid_positions[i];
        h_view[i] = fluid_h[i];
        max_h = std::max(max_h, fluid_h[i]);
    }
    for (Size i = 0; i < boundary_count; ++i) {
        particles.position[fluid_count + i] = boundary_positions[i];
        h_view[fluid_count + i] = boundary_h[i];
        max_h = std::max(max_h, boundary_h[i]);
    }
    const Domain domain(lower, upper, Vec3i(0, 0, 0));
    neighbor::CellList<NeighborBackend> cells;
    cells.build(particles.position, h_view, total, domain, Real(2) * max_h);

    Real initial_mass = Real(0);
    for (Size i = 0; i < fluid_count; ++i) initial_mass += fluid_masses[i];
    Real max_error = Real(0);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        std::vector<Real> density(fluid_count, Real(0));
        for (Size i = 0; i < fluid_count; ++i) {
            const math::CubicSpline self_kernel(fluid_h[i], dimension);
            Real rho = fluid_masses[i] * self_kernel.value(Real(0));
            const Vec3 position = particles.position[i];
            cells.for_neighbors(i, position, [&](Index neighbor) {
                const Size j = static_cast<Size>(neighbor);
                const Real h_j = h_view[j];
                const Real h_ij = Real(0.5) * (fluid_h[i] + h_j);
                const math::CubicSpline kernel(h_ij, dimension);
                const Vec3 r = position - particles.position[j];
                const Real distance = norm(r);
                if (distance >= kernel.support_radius()) return;
                const Real mass_j = j < fluid_count
                    ? fluid_masses[j] : boundary_masses[j - fluid_count];
                rho += mass_j * kernel.value(distance);
            });
            density[i] = rho > Real(1e-30) ? rho : Real(1e-30);
        }
        max_error = Real(0);
        for (Size i = 0; i < fluid_count; ++i) {
            const Real ratio = rho0 / density[i];
            const Real factor = std::max(Real(0.25), std::min(Real(4),
                std::sqrt(std::max(ratio, Real(1e-12)))));
            fluid_masses[i] *= factor;
            max_error = std::max(max_error, std::fabs(ratio - Real(1)));
        }
        Real total_mass = Real(0);
        for (Size i = 0; i < fluid_count; ++i) total_mass += fluid_masses[i];
        if (total_mass > Real(0) && initial_mass > Real(0)) {
            const Real scale = initial_mass / total_mass;
            for (Size i = 0; i < fluid_count; ++i) fluid_masses[i] *= scale;
        }
    }
    return max_error;
}
inline std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return value;
}

inline std::string classify_boundary(const std::string& name, BCType_t type) {
    const std::string text = lower(name);
    if (text.find("wall") != std::string::npos ||
        type == SPH_CGNS_MESH_ENUM(BCWall) ||
        type == SPH_CGNS_MESH_ENUM(BCWallViscous) ||
        type == SPH_CGNS_MESH_ENUM(BCWallInviscid)) {
        return "wall";
    }
    if (text.find("inlet") != std::string::npos ||
        text.find("inflow") != std::string::npos ||
        type == SPH_CGNS_MESH_ENUM(BCInflow)) {
        return "inlet";
    }
    if (text.find("outlet") != std::string::npos ||
        text.find("outflow") != std::string::npos ||
        type == SPH_CGNS_MESH_ENUM(BCOutflow)) {
        return "outlet";
    }
    if (text.find("symmetry") != std::string::npos ||
        text.find("symmetryplane") != std::string::npos ||
        type == SPH_CGNS_MESH_ENUM(BCSymmetryPlane)) {
        return "symmetry";
    }
    if (text.find("far") != std::string::npos ||
        text.find("freestream") != std::string::npos ||
        type == SPH_CGNS_MESH_ENUM(BCFarfield)) {
        return "farfield";
    }
    return "open";
}

inline bool point_in_polygon_2d(const Vec3& p, const std::vector<Vec3>& poly) {
    bool inside = false;
    const Size count = poly.size();
    if (count < 3) return false;
    for (Size i = 0, j = count - 1; i < count; j = i++) {
        const Vec3& a = poly[i];
        const Vec3& b = poly[j];
        const bool crosses = ((a.y > p.y) != (b.y > p.y));
        if (!crosses) continue;
        const Real x_intersection =
            (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x;
        if (p.x < x_intersection) inside = !inside;
    }
    return inside;
}
} // namespace cgns_detail

struct CgnsParticleizationOptions {
    Real rho0;
    Vec3 inflow_velocity;
    Real pressure;
    Real smoothing_contrast;
    Real resample_spacing;
    Real clip_radius;
    bool uniform_lattice;
    bool graded_lattice;
    Real near_spacing;
    Real far_spacing;
    bool normalize_density;
    CgnsParticleizationOptions()
        : rho0(Real(1.225)), inflow_velocity(Real(1), Real(0), Real(0)),
          pressure(Real(0)), smoothing_contrast(Real(8)),
          resample_spacing(Real(0)), clip_radius(Real(0)),
          uniform_lattice(false), graded_lattice(false),
          near_spacing(Real(0.02)), far_spacing(Real(2.0)),
          normalize_density(true) {}
};

struct CgnsParticleizationResult {
    io::ParticleFileData particles;
    Vec3 lower;
    Vec3 upper;
    int dimension;
    std::map<std::string, std::string> face_kinds;
    std::vector<std::string> boundary_labels;
    bool wall_present;
    Vec3 wall_lower;
    Vec3 wall_upper;
    bool wall_bounds;
    Real particle_spacing;
    Real clip_radius;
    Real density_error;
    Size fluid_count;
    Size boundary_count;

    CgnsParticleizationResult()
        : lower(), upper(), dimension(2), face_kinds(), boundary_labels(),
          wall_present(false), wall_lower(), wall_upper(), wall_bounds(false),
          particle_spacing(Real(0)), clip_radius(Real(0)),
          density_error(Real(0)), fluid_count(0), boundary_count(0) {}
};

inline CgnsParticleizationResult particleize_cgns(
        const std::string& path, const CgnsParticleizationOptions& options) {
    using namespace cgns_detail;
    CgnsParticleizationResult result;
    int file = -1;
    check(cg_open(path.c_str(), CG_MODE_READ, &file), "cg_open");
    struct Closer {
        int file;
        ~Closer() { if (file >= 0) cg_close(file); }
    } closer{file};

    int bases = 0;
    check(cg_nbases(file, &bases), "cg_nbases");
    if (bases <= 0) throw std::runtime_error("CGNS file has no bases: " + path);

    Real min_x = std::numeric_limits<Real>::max(), min_y = min_x, min_z = min_x;
    Real max_x = -min_x, max_y = -min_x, max_z = -min_x;
    bool have_bounds = false;

    std::vector<Vec3> fluid_positions_all;
    std::vector<Real> fluid_masses_all;
    std::vector<Real> fluid_h_all;
    for (int base = 1; base <= bases; ++base) {
        char base_name[33] = {0};
        int cell_dim = 0, phys_dim = 0;
        check(cg_base_read(file, base, base_name, &cell_dim, &phys_dim), "cg_base_read");
        int zones = 0;
        check(cg_nzones(file, base, &zones), "cg_nzones");
        for (int zone = 1; zone <= zones; ++zone) {
            char zone_name[33] = {0};
            CgnsMeshSize zone_size[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            check(cg_zone_read(file, base, zone, zone_name, zone_size), "cg_zone_read");
            ZoneType_t zone_type = SPH_CGNS_MESH_ENUM(ZoneTypeNull);
            check(cg_zone_type(file, base, zone, &zone_type), "cg_zone_type");

            const bool structured = zone_type == SPH_CGNS_MESH_ENUM(Structured);
            CgnsMeshSize ni = structured ? std::max<CgnsMeshSize>(1, zone_size[0])
                                          : zone_size[0];
            CgnsMeshSize nj = structured && cell_dim >= 2
                                  ? std::max<CgnsMeshSize>(1, zone_size[1]) : 1;
            CgnsMeshSize nk = structured && cell_dim >= 3
                                  ? std::max<CgnsMeshSize>(1, zone_size[2]) : 1;
            const Size node_count = structured
                ? static_cast<Size>(ni) * static_cast<Size>(nj) * static_cast<Size>(nk)
                : static_cast<Size>(ni);

            std::vector<double> x(node_count, 0.0), y(node_count, 0.0), z(node_count, 0.0);
            CgnsMeshSize rmin[3] = {1, 1, 1};
            CgnsMeshSize rmax[3] = {ni, structured ? nj : 1, structured ? nk : 1};
            check(cg_coord_read(file, base, zone, "CoordinateX", SPH_CGNS_MESH_ENUM(RealDouble),
                                rmin, rmax, x.data()), "cg_coord_read(X)");
            if (phys_dim >= 2) {
                check(cg_coord_read(file, base, zone, "CoordinateY", SPH_CGNS_MESH_ENUM(RealDouble),
                                    rmin, rmax, y.data()), "cg_coord_read(Y)");
            }
            if (phys_dim >= 3) {
                check(cg_coord_read(file, base, zone, "CoordinateZ", SPH_CGNS_MESH_ENUM(RealDouble),
                                    rmin, rmax, z.data()), "cg_coord_read(Z)");
            }

            for (Size i = 0; i < node_count; ++i) {
                min_x = std::min(min_x, x[i]); max_x = std::max(max_x, x[i]);
                min_y = std::min(min_y, y[i]); max_y = std::max(max_y, y[i]);
                min_z = std::min(min_z, z[i]); max_z = std::max(max_z, z[i]);
                have_bounds = true;
            }

            std::vector<Vec3> cell_centers;
            std::vector<Real> cell_h;
            std::vector<Real> cell_measure;

            if (structured) {
                const CgnsMeshSize ci = std::max<CgnsMeshSize>(1, ni - 1);
                const CgnsMeshSize cj = std::max<CgnsMeshSize>(1, nj - 1);
                const CgnsMeshSize ck = std::max<CgnsMeshSize>(1, nk - 1);
                for (CgnsMeshSize k = 0; k < ck; ++k) {
                    for (CgnsMeshSize j = 0; j < cj; ++j) {
                        for (CgnsMeshSize i = 0; i < ci; ++i) {
                            std::vector<Vec3> vertices;
                            for (int dk = 0; dk < (nk > 1 ? 2 : 1); ++dk) {
                                for (int dj = 0; dj < (nj > 1 ? 2 : 1); ++dj) {
                                    for (int di = 0; di < 2; ++di) {
                                        const Size index =
                                            static_cast<Size>(i + di) +
                                            static_cast<Size>(j + dj) * static_cast<Size>(ni) +
                                            static_cast<Size>(k + dk) * static_cast<Size>(ni) * static_cast<Size>(nj);
                                        vertices.push_back(Vec3(x[index], y[index], z[index]));
                                    }
                                }
                            }
                            ElementType_t type = SPH_CGNS_MESH_ENUM(QUAD_4);
                            if (nk > 1) type = SPH_CGNS_MESH_ENUM(HEXA_8);
                            const Real measure = element_measure(type, vertices, phys_dim);
                            if (!(measure > Real(0))) continue;
                            Vec3 center;
                            for (Size q = 0; q < vertices.size(); ++q) center += vertices[q];
                            center *= Real(1) / static_cast<Real>(vertices.size());
                            cell_centers.push_back(center);
                            cell_measure.push_back(measure);
                            cell_h.push_back(Real(1.3) * std::pow(measure, Real(1) / static_cast<Real>(phys_dim)));
                        }
                    }
                }
            } else {
                int sections = 0;
                check(cg_nsections(file, base, zone, &sections), "cg_nsections");
                for (int section = 1; section <= sections; ++section) {
                    char section_name[33] = {0};
                    ElementType_t type = SPH_CGNS_MESH_ENUM(ElementTypeNull);
                    CgnsMeshSize start = 0, end = 0;
                    int nbndry = 0, parent = 0;
                    check(cg_section_read(file, base, zone, section, section_name, &type,
                                          &start, &end, &nbndry, &parent), "cg_section_read");
                    const int nodes_per_element = element_node_count(type);
                    if (nodes_per_element <= 0 || end < start) continue;
                    const Size element_count = static_cast<Size>(end - start + 1);
                    std::vector<CgnsMeshSize> connectivity(element_count * static_cast<Size>(nodes_per_element));
                    int parent_data = 0;
                    check(cg_elements_read(file, base, zone, section, connectivity.data(), &parent_data),
                          "cg_elements_read");
                    for (Size e = 0; e < element_count; ++e) {
                        std::vector<Vec3> vertices;
                        for (int q = 0; q < nodes_per_element; ++q) {
                            vertices.push_back(node_position(
                                x, y, z, connectivity[e * static_cast<Size>(nodes_per_element) + static_cast<Size>(q)]));
                        }
                        const Real measure = element_measure(type, vertices, phys_dim);
                        if (!(measure > Real(0))) continue;
                        Vec3 center;
                        for (Size q = 0; q < vertices.size(); ++q) center += vertices[q];
                        center *= Real(1) / static_cast<Real>(vertices.size());
                        cell_centers.push_back(center);
                        cell_measure.push_back(measure);
                        cell_h.push_back(Real(1.3) * std::pow(measure, Real(1) / static_cast<Real>(phys_dim)));
                    }
                }
            }

            for (Size c = 0; c < cell_centers.size(); ++c) {
                fluid_positions_all.push_back(cell_centers[c]);
                fluid_masses_all.push_back(options.rho0 * cell_measure[c]);
                fluid_h_all.push_back(cell_h[c]);
            }

            // Boundary conditions become boundary particles.  Point sets are
            // the common case in CGNS; element sets use the cell centres above.
            int boundary_count = 0;
            check(cg_nbocos(file, base, zone, &boundary_count), "cg_nbocos");
            std::set<std::string> seen;
            for (int bc = 1; bc <= boundary_count; ++bc) {
                char bc_name[33] = {0};
                BCType_t bc_type = SPH_CGNS_MESH_ENUM(BCTypeNull);
                PointSetType_t point_set = SPH_CGNS_MESH_ENUM(PointSetTypeNull);
                CgnsMeshSize points = 0;
                int normal_index[3] = {0, 0, 0};
                CgnsMeshSize normal_list = 0;
                DataType_t normal_type = SPH_CGNS_MESH_ENUM(DataTypeNull);
                int data_sets = 0;
                check(cg_boco_info(file, base, zone, bc, bc_name, &bc_type, &point_set,
                                   &points, normal_index, &normal_list, &normal_type,
                                   &data_sets), "cg_boco_info");
                if (points <= 0) continue;
                std::vector<CgnsMeshSize> boco(static_cast<Size>(points) * 3 + 6, 0);
                check(cg_boco_read(file, base, zone, bc, boco.data(), nullptr), "cg_boco_read");

                const std::string kind = classify_boundary(bc_name, bc_type);
                Vec3 bc_average;
                Size bc_used = 0;
                auto add_boundary = [&](const Vec3& p) {
                    const long long qx = static_cast<long long>(std::llround(p.x * Real(1e10)));
                    const long long qy = static_cast<long long>(std::llround(p.y * Real(1e10)));
                    const long long qz = static_cast<long long>(std::llround(p.z * Real(1e10)));
                    std::ostringstream key;
                    key << qx << ':' << qy << ':' << qz;
                    if (!seen.insert(key.str()).second) return;
                    bc_average += p;
                    ++bc_used;
                    if (kind == "wall") {
                        if (!result.wall_bounds) {
                            result.wall_lower = p;
                            result.wall_upper = p;
                            result.wall_bounds = true;
                        } else {
                            result.wall_lower.x = std::min(result.wall_lower.x, p.x);
                            result.wall_lower.y = std::min(result.wall_lower.y, p.y);
                            result.wall_lower.z = std::min(result.wall_lower.z, p.z);
                            result.wall_upper.x = std::max(result.wall_upper.x, p.x);
                            result.wall_upper.y = std::max(result.wall_upper.y, p.y);
                            result.wall_upper.z = std::max(result.wall_upper.z, p.z);
                        }
                    }
                    result.particles.position.push_back(p);
                    result.particles.velocity.push_back(Vec3());
                    result.particles.mass.push_back(Real(0));
                    result.particles.smoothing_length.push_back(Real(0));
                    result.particles.density.push_back(options.rho0);
                    result.particles.pressure.push_back(Real(0));
                    result.particles.material.push_back(material_boundary);
                };
                if (point_set == SPH_CGNS_MESH_ENUM(PointList)) {
                    for (CgnsMeshSize q = 0; q < points; ++q) {
                        const CgnsMeshSize node = boco[static_cast<Size>(q)];
                        Vec3 p;
                        if (structured) {
                            const Size idx = static_cast<Size>(node - 1);
                            const Size ii = idx % static_cast<Size>(ni);
                            const Size jj = (idx / static_cast<Size>(ni)) % static_cast<Size>(nj);
                            const Size kk = idx / (static_cast<Size>(ni) * static_cast<Size>(nj));
                            const Size linear = ii + jj * static_cast<Size>(ni) +
                                                kk * static_cast<Size>(ni) * static_cast<Size>(nj);
                            p = Vec3(x[linear], y[linear], z[linear]);
                        } else {
                            p = node_position(x, y, z, node);
                        }
                        add_boundary(p);
                    }
                } else if (point_set == SPH_CGNS_MESH_ENUM(PointRange)) {
                    if (structured) {
                        CgnsMeshSize i0 = boco[0], j0 = 1, k0 = 1;
                        CgnsMeshSize i1 = boco[1], j1 = 1, k1 = 1;
                        if (cell_dim == 2) {
                            j0 = boco[1]; i1 = boco[2]; j1 = boco[3];
                        } else if (cell_dim >= 3) {
                            j0 = boco[1]; k0 = boco[2];
                            i1 = boco[3]; j1 = boco[4]; k1 = boco[5];
                        }
                        for (CgnsMeshSize k = k0; k <= k1; ++k) {
                            for (CgnsMeshSize j = j0; j <= j1; ++j) {
                                for (CgnsMeshSize i = i0; i <= i1; ++i) {
                                    const Size idx = static_cast<Size>(i - 1) +
                                                     static_cast<Size>(j - 1) * static_cast<Size>(ni) +
                                                     static_cast<Size>(k - 1) * static_cast<Size>(ni) * static_cast<Size>(nj);
                                    add_boundary(Vec3(x[idx], y[idx], z[idx]));
                                }
                            }
                        }
                    } else {
                        for (CgnsMeshSize node = boco[0]; node <= boco[1]; ++node) {
                            add_boundary(node_position(x, y, z, node));
                        }
                    }
                } else if ((point_set == SPH_CGNS_MESH_ENUM(ElementList) ||
                            point_set == SPH_CGNS_MESH_ENUM(ElementRange)) &&
                           !cell_centers.empty()) {
                    const CgnsMeshSize first = boco[0];
                    const CgnsMeshSize last = point_set == SPH_CGNS_MESH_ENUM(ElementRange)
                                                   ? boco[1] : first + points - 1;
                    for (CgnsMeshSize e = first; e <= last; ++e) {
                        const Size index = static_cast<Size>(e - 1);
                        if (index < cell_centers.size()) add_boundary(cell_centers[index]);
                    }
                }

                if (kind == "wall") result.wall_present = true;
                result.boundary_labels.push_back(
                    std::string(bc_name) + ": " + kind + " n=" +
                    std::to_string(static_cast<long long>(points)));
                if (bc_used > 0) {
                    const Vec3 average = bc_average * (Real(1) / static_cast<Real>(bc_used));
                    const Real tol = Real(1e-6) * std::max(Real(1), max_x - min_x);
                    const bool two_dimensional = max_z - min_z <=
                        Real(1e-10) * std::max(Real(1), std::max(max_x - min_x, max_y - min_y));
                    std::string face;
                    if (average.x <= min_x + tol) face = "x_min";
                    else if (average.x >= max_x - tol) face = "x_max";
                    else if (average.y <= min_y + tol) face = "y_min";
                    else if (average.y >= max_y - tol) face = "y_max";
                    else if (!two_dimensional && average.z <= min_z + tol) face = "z_min";
                    else if (!two_dimensional && average.z >= max_z - tol) face = "z_max";
                    if (!face.empty()) result.face_kinds[face] = kind;
                }
            }
        }
    }

    Real clip = options.clip_radius;
    if (clip < Real(0) && result.wall_bounds) {
        const Real chord = std::max(result.wall_upper.x - result.wall_lower.x,
                                    result.wall_upper.y - result.wall_lower.y);
        clip = Real(10) * std::max(chord, Real(1e-6));
    }
    if (clip > Real(0) && result.wall_bounds) {
        const Vec3 center = (result.wall_lower + result.wall_upper) * Real(0.5);
        const Real margin = clip;
        std::vector<Vec3> kept_positions;
        std::vector<Real> kept_masses;
        std::vector<Real> kept_h;
        for (Size i = 0; i < fluid_positions_all.size(); ++i) {
            const Vec3 p = fluid_positions_all[i];
            if (std::fabs(p.x - center.x) <= margin &&
                std::fabs(p.y - center.y) <= margin &&
                std::fabs(p.z - center.z) <= margin) {
                kept_positions.push_back(p);
                kept_masses.push_back(fluid_masses_all[i]);
                kept_h.push_back(fluid_h_all[i]);
            }
        }
        fluid_positions_all.swap(kept_positions);
        fluid_masses_all.swap(kept_masses);
        fluid_h_all.swap(kept_h);

        io::ParticleFileData kept_boundary;
        for (Size i = 0; i < result.particles.position.size(); ++i) {
            const Vec3 p = result.particles.position[i];
            if (std::fabs(p.x - center.x) > margin ||
                std::fabs(p.y - center.y) > margin ||
                std::fabs(p.z - center.z) > margin) {
                continue;
            }
            kept_boundary.position.push_back(p);
            kept_boundary.velocity.push_back(result.particles.velocity[i]);
            kept_boundary.mass.push_back(result.particles.mass[i]);
            kept_boundary.smoothing_length.push_back(
                result.particles.smoothing_length[i]);
            kept_boundary.density.push_back(result.particles.density[i]);
            kept_boundary.pressure.push_back(result.particles.pressure[i]);
            kept_boundary.material.push_back(result.particles.material[i]);
        }
        result.particles = kept_boundary;
        result.lower = Vec3(center.x - margin, center.y - margin, min_z);
        result.upper = Vec3(center.x + margin, center.y + margin, max_z);
        result.face_kinds.clear();
        result.face_kinds["x_min"] = "farfield";
        result.face_kinds["x_max"] = "farfield";
        result.face_kinds["y_min"] = "farfield";
        result.face_kinds["y_max"] = "farfield";
        result.clip_radius = clip;
    }
    bool uniform_lattice_ready = false;
    if (options.uniform_lattice) {
        const Real extent_z_uniform = max_z - min_z;
        const Real extent_xy_uniform = std::max(max_x - min_x, max_y - min_y);
        const bool two_dimensional =
            extent_z_uniform <= Real(1e-10) * std::max(Real(1), extent_xy_uniform);
        if (!two_dimensional) {
            throw std::runtime_error(
                "uniform_lattice particleization is currently supported for 2D CGNS domains");
        }
        std::vector<Vec3> wall_polygon;
        const Real wall_margin = Real(0.05) *
            std::max(Real(1), std::max(max_x - min_x, max_y - min_y));
        for (Size i = 0; i < result.particles.position.size(); ++i) {
            if (result.particles.material[i] != material_boundary) continue;
            const Vec3 p = result.particles.position[i];
            if (result.wall_bounds) {
                if (p.x < result.wall_lower.x - wall_margin ||
                    p.x > result.wall_upper.x + wall_margin ||
                    p.y < result.wall_lower.y - wall_margin ||
                    p.y > result.wall_upper.y + wall_margin) {
                    continue;
                }
            }
            wall_polygon.push_back(p);
        }
        if (wall_polygon.size() < 3) {
            throw std::runtime_error(
                "uniform_lattice requires a closed 2D wall boundary");
        }
        Real polygon_area2 = Real(0);
        for (Size i = 0; i < wall_polygon.size(); ++i) {
            const Vec3& a = wall_polygon[i];
            const Vec3& b = wall_polygon[(i + 1) % wall_polygon.size()];
            polygon_area2 += a.x * b.y - b.x * a.y;
        }
        if (std::fabs(polygon_area2) <= Real(1e-14)) {
            throw std::runtime_error(
                "uniform_lattice requires a non-degenerate closed wall polygon");
        }
        Real spacing = options.graded_lattice ? options.near_spacing : options.resample_spacing;
        if (spacing <= Real(0)) {
            const Real characteristic = result.wall_bounds
                ? std::max(result.wall_upper.x - result.wall_lower.x,
                           result.wall_upper.y - result.wall_lower.y)
                : std::max(max_x - min_x, max_y - min_y);
            spacing = characteristic / Real(40);
        }
        const Real uniform_h = Real(1.3) * spacing;
        const Real uniform_mass = options.rho0 * spacing * spacing;
        const Vec3 lower = result.lower;
        const Vec3 upper = result.upper;
        std::vector<Vec3> lattice_positions;
        std::vector<Real> lattice_masses;
        std::vector<Real> lattice_h;
        std::vector<Vec3> boundary_positions;
        std::vector<Real> boundary_masses;
        std::vector<Real> boundary_h;
        if (options.graded_lattice) {
            const Vec3 center = result.wall_bounds
                ? (result.wall_lower + result.wall_upper) * Real(0.5)
                : Vec3(Real(0.5) * (lower.x + upper.x), Real(0.5) * (lower.y + upper.y), lower.z);
            const Real near_s = spacing;
            const Real far_s = std::max(near_s, options.far_spacing);
            auto make_axis = [&](Real lo, Real hi, Real c) {
                std::vector<Real> axis;
                std::vector<Real> right;
                right.push_back(c);
                const Real max_dist = std::max(hi - c, c - lo);
                const Real slope = max_dist > Real(0) ? (far_s - near_s) / max_dist : Real(0);
                Real pos = c;
                while (pos < hi) {
                    const Real d = pos - c;
                    const Real s = std::min(far_s, near_s + slope * d);
                    if (!(s > Real(1e-14))) break;
                    pos = (pos + s >= hi) ? hi : pos + s;
                    right.push_back(pos);
                }
                std::vector<Real> left;
                left.push_back(c);
                pos = c;
                while (pos > lo) {
                    const Real d = c - pos;
                    const Real s = std::min(far_s, near_s + slope * d);
                    if (!(s > Real(1e-14))) break;
                    pos = (pos - s <= lo) ? lo : pos - s;
                    left.push_back(pos);
                }
                for (int k = static_cast<int>(left.size()) - 1; k >= 1; --k) {
                    axis.push_back(left[static_cast<std::size_t>(k)]);
                }
                for (std::size_t k = 0; k < right.size(); ++k) axis.push_back(right[k]);
                return axis;
            };
            const std::vector<Real> xs = make_axis(lower.x, upper.x, center.x);
            const std::vector<Real> ys = make_axis(lower.y, upper.y, center.y);
            for (std::size_t j = 0; j + 1 < ys.size(); ++j) {
                const Real dy = ys[j + 1] - ys[j];
                for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                    const Real dx = xs[i + 1] - xs[i];
                    const Real area = dx * dy;
                    if (!(area > Real(0))) continue;
                    const Vec3 p(Real(0.5) * (xs[i] + xs[i + 1]),
                                 Real(0.5) * (ys[j] + ys[j + 1]), lower.z);
                    const Real mass = options.rho0 * area;
                    const Real h = Real(1.3) * std::sqrt(area);
                    if (point_in_polygon_2d(p, wall_polygon)) {
                        boundary_positions.push_back(p);
                        boundary_masses.push_back(mass);
                        boundary_h.push_back(h);
                    } else {
                        lattice_positions.push_back(p);
                        lattice_masses.push_back(mass);
                        lattice_h.push_back(h);
                    }
                }
            }
            const Real dy_first = ys.size() > 1 ? ys[1] - ys[0] : near_s;
            const Real dy_last = ys.size() > 1 ? ys[ys.size() - 1] - ys[ys.size() - 2] : near_s;
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                const Real dx = xs[i + 1] - xs[i];
                const Real xm = Real(0.5) * (xs[i] + xs[i + 1]);
                boundary_positions.push_back(Vec3(xm, lower.y, lower.z));
                boundary_masses.push_back(options.rho0 * dx * dy_first);
                boundary_h.push_back(Real(1.3) * std::sqrt(dx * dy_first));
                boundary_positions.push_back(Vec3(xm, upper.y, lower.z));
                boundary_masses.push_back(options.rho0 * dx * dy_last);
                boundary_h.push_back(Real(1.3) * std::sqrt(dx * dy_last));
            }
            const Real dx_first = xs.size() > 1 ? xs[1] - xs[0] : near_s;
            const Real dx_last = xs.size() > 1 ? xs[xs.size() - 1] - xs[xs.size() - 2] : near_s;
            for (std::size_t j = 0; j + 1 < ys.size(); ++j) {
                const Real dy = ys[j + 1] - ys[j];
                const Real ym = Real(0.5) * (ys[j] + ys[j + 1]);
                boundary_positions.push_back(Vec3(lower.x, ym, lower.z));
                boundary_masses.push_back(options.rho0 * dx_first * dy);
                boundary_h.push_back(Real(1.3) * std::sqrt(dx_first * dy));
                boundary_positions.push_back(Vec3(upper.x, ym, lower.z));
                boundary_masses.push_back(options.rho0 * dx_last * dy);
                boundary_h.push_back(Real(1.3) * std::sqrt(dx_last * dy));
            }
        } else {
            std::vector<Vec3> solid_lattice;
            const long long nx = static_cast<long long>(
                std::floor((upper.x - lower.x) / spacing));
            const long long ny = static_cast<long long>(
                std::floor((upper.y - lower.y) / spacing));
            for (long long j = 0; j < ny; ++j) {
                const Real y = lower.y + (static_cast<Real>(j) + Real(0.5)) * spacing;
                for (long long i = 0; i < nx; ++i) {
                    const Real x = lower.x + (static_cast<Real>(i) + Real(0.5)) * spacing;
                    const Vec3 p(x, y, lower.z);
                    if (point_in_polygon_2d(p, wall_polygon)) {
                        solid_lattice.push_back(p);
                        continue;
                    }
                    lattice_positions.push_back(p);
                    lattice_masses.push_back(uniform_mass);
                    lattice_h.push_back(uniform_h);
                }
            }
            std::set<std::pair<long long, long long> > outer_seen;
            auto add_outer_edge = [&](const Vec3& a, const Vec3& b) {
                const Real edge_length = norm(b - a);
                if (!(edge_length > Real(1e-14))) return;
                const long long segments = std::max<long long>(
                    1, static_cast<long long>(std::llround(edge_length / spacing)));
                for (long long k = 0; k < segments; ++k) {
                    const Real t = (static_cast<Real>(k) + Real(0.5)) /
                        static_cast<Real>(segments);
                    const Vec3 p = a + (b - a) * t;
                    const long long qx = static_cast<long long>(std::llround(p.x * Real(1e10)));
                    const long long qy = static_cast<long long>(std::llround(p.y * Real(1e10)));
                    if (outer_seen.insert(std::make_pair(qx, qy)).second) {
                        boundary_positions.push_back(p);
                        boundary_masses.push_back(uniform_mass);
                        boundary_h.push_back(uniform_h);
                    }
                }
            };
            const Vec3 domain_lower(lower.x, lower.y, lower.z);
            const Vec3 domain_upper(upper.x, upper.y, lower.z);
            add_outer_edge(Vec3(domain_lower.x, domain_lower.y, lower.z),
                           Vec3(domain_upper.x, domain_lower.y, lower.z));
            add_outer_edge(Vec3(domain_upper.x, domain_lower.y, lower.z),
                           Vec3(domain_upper.x, domain_upper.y, lower.z));
            add_outer_edge(Vec3(domain_upper.x, domain_upper.y, lower.z),
                           Vec3(domain_lower.x, domain_upper.y, lower.z));
            add_outer_edge(Vec3(domain_lower.x, domain_upper.y, lower.z),
                           Vec3(domain_lower.x, domain_lower.y, lower.z));
            for (Size i = 0; i < solid_lattice.size(); ++i) {
                boundary_positions.push_back(solid_lattice[i]);
                boundary_masses.push_back(uniform_mass);
                boundary_h.push_back(uniform_h);
            }
        }
        io::ParticleFileData boundary_data;
        for (Size i = 0; i < boundary_positions.size(); ++i) {
            boundary_data.position.push_back(boundary_positions[i]);
            boundary_data.velocity.push_back(options.inflow_velocity);
            boundary_data.mass.push_back(boundary_masses[i]);
            boundary_data.smoothing_length.push_back(boundary_h[i]);
            boundary_data.density.push_back(options.rho0);
            boundary_data.pressure.push_back(Real(0));
            boundary_data.material.push_back(material_boundary);
        }
        result.particles = boundary_data;
        fluid_positions_all.swap(lattice_positions);
        fluid_masses_all.swap(lattice_masses);
        fluid_h_all.swap(lattice_h);
        result.particle_spacing = spacing;
        uniform_lattice_ready = true;
    }
    Real resample = options.resample_spacing;
    if (resample < Real(0)) {
        const Real characteristic = result.wall_bounds
            ? std::max(result.wall_upper.x - result.wall_lower.x,
                       result.wall_upper.y - result.wall_lower.y)
            : std::max(max_x - min_x, max_y - min_y);
        resample = characteristic / Real(40);
    }
    if (!uniform_lattice_ready && resample > Real(0) && !fluid_positions_all.empty()) {
        result.particle_spacing = resample;
        const Real cell_size = resample;
        std::map<std::array<long long, 2>, std::vector<Size> > buckets;
        std::vector<Vec3> positions;
        std::vector<Real> masses;
        std::vector<Real> lengths;
        const Real search2 = cell_size * cell_size;
        for (Size i = 0; i < fluid_positions_all.size(); ++i) {
            const Vec3 p = fluid_positions_all[i];
            const long long ix = static_cast<long long>(std::floor(p.x / cell_size));
            const long long iy = static_cast<long long>(std::floor(p.y / cell_size));
            Size found = static_cast<Size>(-1);
            Real best = search2;
            for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                    const std::array<long long, 2> key = {{ix + di, iy + dj}};
                    const auto bucket = buckets.find(key);
                    if (bucket == buckets.end()) continue;
                    for (Size q = 0; q < bucket->second.size(); ++q) {
                        const Size candidate = bucket->second[q];
                        const Vec3 delta = positions[candidate] - p;
                        const Real distance2 = dot(delta, delta);
                        if (distance2 <= best) {
                            best = distance2;
                            found = candidate;
                        }
                    }
                }
            }
            if (found != static_cast<Size>(-1)) {
                masses[found] += fluid_masses_all[i];
                lengths[found] = std::max(lengths[found], fluid_h_all[i]);
            } else {
                positions.push_back(p);
                masses.push_back(fluid_masses_all[i]);
                lengths.push_back(std::max(Real(1.3) * resample, fluid_h_all[i]));
                const std::array<long long, 2> key = {{ix, iy}};
                buckets[key].push_back(positions.size() - 1);
            }
        }
        fluid_positions_all.swap(positions);
        fluid_masses_all.swap(masses);
        fluid_h_all.swap(lengths);
    }
    if (!(result.clip_radius > Real(0))) {
        result.lower = Vec3(min_x, min_y, min_z);
        result.upper = Vec3(max_x, max_y, max_z);
    }
    const Real extent_z = max_z - min_z;
    const Real extent_xy = std::max(max_x - min_x, max_y - min_y);
    result.dimension = extent_z <= Real(1e-10) * std::max(Real(1), extent_xy) ? 2 : 3;

    if (!uniform_lattice_ready && resample > Real(0)) {
        const Real min_h = Real(1.3) * resample;
        const Real inv_dim = Real(1) / static_cast<Real>(result.dimension);
        for (Size i = 0; i < fluid_h_all.size(); ++i) {
            Real h = std::max(fluid_h_all[i], min_h);
            const Real mass_h = Real(1.3) * std::pow(fluid_masses_all[i] / options.rho0, inv_dim);
            if (mass_h > h) h = mass_h;
            fluid_h_all[i] = h;
            fluid_masses_all[i] = options.rho0 * std::pow(h / Real(1.3), static_cast<Real>(result.dimension));
        }
    }

    if (!uniform_lattice_ready && options.smoothing_contrast > Real(1) && !fluid_h_all.empty()) {
        std::vector<Real> sorted_h = fluid_h_all;
        std::sort(sorted_h.begin(), sorted_h.end());
        const Real h_mid = sorted_h[sorted_h.size() / 2];
        const Real h_lo = h_mid / options.smoothing_contrast;
        const Real h_hi = h_mid * options.smoothing_contrast;
        for (Size i = 0; i < fluid_h_all.size(); ++i) {
            fluid_h_all[i] = std::max(h_lo, std::min(h_hi, fluid_h_all[i]));
        }
    }

    const Real boundary_h = fluid_h_all.empty()
        ? Real(1e-3)
        : *std::min_element(fluid_h_all.begin(), fluid_h_all.end());
    std::vector<Vec3> boundary_positions;
    std::vector<Vec3> boundary_velocities;
    std::vector<Real> boundary_masses;
    std::vector<Real> boundary_h_values;
    for (Size i = 0; i < result.particles.material.size(); ++i) {
        if (result.particles.material[i] == material_boundary) {
            if (!uniform_lattice_ready) {
                result.particles.smoothing_length[i] = boundary_h;
                result.particles.mass[i] = options.rho0 * std::pow(boundary_h / Real(1.3), static_cast<Real>(result.dimension));
            }
            boundary_positions.push_back(result.particles.position[i]);
            boundary_velocities.push_back(result.particles.velocity[i]);
            boundary_masses.push_back(result.particles.mass[i]);
            boundary_h_values.push_back(result.particles.smoothing_length[i]);
        }
    }

    if ((uniform_lattice_ready && !options.graded_lattice) || !options.normalize_density) {
        result.density_error = Real(0);
    } else {
        result.density_error = normalize_fluid_density(
            fluid_positions_all, fluid_masses_all, fluid_h_all,
            boundary_positions, boundary_masses, boundary_h_values,
            result.dimension, result.lower, result.upper, options.rho0, 12);
    }

    result.particles.position.clear();
    result.particles.velocity.clear();
    result.particles.mass.clear();
    result.particles.smoothing_length.clear();
    result.particles.density.clear();
    result.particles.pressure.clear();
    result.particles.material.clear();
    for (Size i = 0; i < boundary_positions.size(); ++i) {
        result.particles.position.push_back(boundary_positions[i]);
        result.particles.velocity.push_back(boundary_velocities[i]);
        result.particles.mass.push_back(boundary_masses[i]);
        result.particles.smoothing_length.push_back(boundary_h_values[i]);
        result.particles.density.push_back(options.rho0);
        result.particles.pressure.push_back(Real(0));
        result.particles.material.push_back(material_boundary);
    }
    for (Size i = 0; i < fluid_positions_all.size(); ++i) {
        result.particles.position.push_back(fluid_positions_all[i]);
        result.particles.velocity.push_back(options.inflow_velocity);
        result.particles.mass.push_back(fluid_masses_all[i]);
        result.particles.smoothing_length.push_back(fluid_h_all[i]);
        result.particles.density.push_back(options.rho0);
        result.particles.pressure.push_back(options.pressure);
        result.particles.material.push_back(material_fluid);
    }
    result.fluid_count = fluid_positions_all.size();
    result.boundary_count = boundary_positions.size();
    if (result.particles.position.empty()) {
        throw std::runtime_error("CGNS mesh produced no SPH particles: " + path);
    }
    return result;
}

inline void write_particleized_case(const std::string& cfg_path,
                                    const std::string& particle_file_name,
                                    const CgnsParticleizationResult& result,
                                    const CgnsParticleizationOptions& options) {
    std::ofstream out(cfg_path.c_str());
    if (!out) throw std::runtime_error("cannot write configuration: " + cfg_path);
    Real max_h = Real(0);
    for (Size i = 0; i < result.particles.smoothing_length.size(); ++i) {
        max_h = std::max(max_h, result.particles.smoothing_length[i]);
    }
    out << std::setprecision(17);
    out << "scene = particle_file\n";
    out << "particle_file = " << particle_file_name << "\n";
    if (result.particle_spacing > Real(0)) {
        out << "resample_spacing = " << result.particle_spacing << "\n";
    }
    if (result.clip_radius > Real(0)) {
        out << "clip_radius = " << result.clip_radius << "\n";
    }
    out << "dimension = " << result.dimension << "\n";
    out << "domain_min = " << result.lower.x << ' ' << result.lower.y << ' ' << result.lower.z << "\n";
    out << "domain_max = " << result.upper.x << ' ' << result.upper.y << ' ' << result.upper.z << "\n";
    out << "periodic = 0 0 0\n";
    out << "h = " << max_h << "\n";
    out << "rho0 = " << options.rho0 << "\n";
    out << "c0 = 20\n";
    out << "gamma = 7\n";
    out << "alpha = 0.1\n";
    out << "inflow_velocity = " << options.inflow_velocity.x << ' '
        << options.inflow_velocity.y << ' ' << options.inflow_velocity.z << "\n";
    out << "inlet_velocity = " << options.inflow_velocity.x << ' '
        << options.inflow_velocity.y << ' ' << options.inflow_velocity.z << "\n";
    out << "farfield_velocity = " << options.inflow_velocity.x << ' '
        << options.inflow_velocity.y << ' ' << options.inflow_velocity.z << "\n";
    const char* faces[6] = {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"};
    for (int f = 0; f < 6; ++f) {
        const auto it = result.face_kinds.find(faces[f]);
        std::string kind = "farfield";
        if (result.dimension == 2 && (f == 4 || f == 5)) kind = "open";
        if (it != result.face_kinds.end()) kind = it->second;
        out << "boundary_" << faces[f] << " = " << kind << "\n";
    }
    out << "wall_function = " << (result.wall_present ? "true" : "false") << "\n";
    if (result.wall_bounds) {
        const Vec3 center = (result.wall_lower + result.wall_upper) * Real(0.5);
        const Real extent_x = result.wall_upper.x - result.wall_lower.x;
        const Real extent_y = result.wall_upper.y - result.wall_lower.y;
        const Real extent = std::max(extent_x, extent_y);
        out << "force_center = " << center.x << ' ' << center.y << ' ' << center.z << "\n";
        out << "force_radius = " << (Real(0.75) * extent + 4 * max_h) << "\n";
        out << "reference_length = " << std::max(extent_x, Real(1e-6)) << "\n";
        out << "reference_speed = 1\n";
        out << "reference_density = " << options.rho0 << "\n";
    }
    out << "density_scheme = continuity\n";
    out << "density_diffusion = 0.5\n";
    out << "incompressible_projection = false\n";
    out << "projection_relaxation = 1.0\n";
    out << "outlet_sponge = true\n";
    const Real domain_extent_x = result.upper.x - result.lower.x;
    const Real domain_extent_y = result.upper.y - result.lower.y;
    const Real sponge_width = std::min(Real(8) * max_h, Real(0.1) * std::min(domain_extent_x, domain_extent_y));
    out << "outlet_sponge_width = " << sponge_width << "\n";
    out << "outlet_sponge_strength = 10\n";
    out << "xsph_strength = 0.1\n";
    out << "particle_shifting = 0.01\n";
    out << "kinematic_viscosity = 0.001\n";
    out << "implicit_pressure_tolerance = 1e-4\n";
    out << "implicit_pressure_max_iterations = 100\n";
    out << "dt = 0\n";
    out << "dt_max = 0.05\n";
    out << "load_balance_interval = 10\n";
    out << "load_balance_bins = 4096\n";
    out << "turbulence_model = k-omega-sst\n";
    out << "turbulence_transport = true\n";
    out << "minimum_separation = " << (Real(0.5) * (result.particle_spacing > Real(0) ? result.particle_spacing : max_h / Real(1.3))) << "\n";
    out << "clamp_negative_pressure = true\n";
    out << "dynamic_boundary_density = true\n";
    out << "steady = true\n";
    out << "history_interval = 1\n";
    out << "steps = 10000\n";
    out << "output_interval = 100\n";
    out << "output_format = cgns\n";
    out << "output_parts = false\n";
    std::string stem = cfg_path;
    if (stem.size() >= 4 && stem.substr(stem.size() - 4) == ".cfg") {
        stem = stem.substr(0, stem.size() - 4);
    }
    out << "output_dir = " << stem << "_out\n";
    out << "divergence_limit = 1e6\n";
    out << "density_error_limit = 50\n";
    out << "pressure_limit = 1e12\n";
}

} // namespace preprocess
} // namespace sph

#undef SPH_CGNS_MESH_ENUM

#else

namespace sph {
namespace preprocess {
struct CgnsParticleizationOptions {};
struct CgnsParticleizationResult {};
inline CgnsParticleizationResult particleize_cgns(const std::string&, const CgnsParticleizationOptions&) {
    throw std::runtime_error("CGNS support is not enabled");
}
inline void write_particleized_case(const std::string&, const std::string&,
                                    const CgnsParticleizationResult&,
                                    const CgnsParticleizationOptions&) {
    throw std::runtime_error("CGNS support is not enabled");
}
} // namespace preprocess
} // namespace sph

#endif
