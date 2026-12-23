#if defined(SPH_HAS_CGNS)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/io/hdf5_runtime.hpp"
#include "sph/preprocess/cgns_particleizer.hpp"

#ifdef CGNS_ENUMV
#define SPH_HDF5_CGNS_ENUM(name) CGNS_ENUMV(name)
#else
#define SPH_HDF5_CGNS_ENUM(name) name
#endif

namespace sph {
namespace preprocess {
namespace hdf5_detail {

using io::hdf5::Runtime;
using io::hdf5::hid_t;
using io::hdf5::hsize_t;

inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

inline std::vector<std::string> children(hid_t object) {
    Runtime& h5 = Runtime::instance();
    std::vector<std::string> names;
    for (hsize_t n = 0;; ++n) {
        char name[512] = {0};
        const long long length =
            h5.Lget_name(object, ".", 0, 0, n, name, sizeof(name), 0);
        if (length < 0) break;
        names.push_back(std::string(name));
    }
    return names;
}

inline hid_t open(hid_t parent, const std::string& path) {
    Runtime& h5 = Runtime::instance();
    const hid_t object = h5.Oopen(parent, path.c_str(), 0);
    check(object >= 0, "HDF5 object not found: " + path);
    return object;
}

inline bool exists(hid_t parent, const std::string& path) {
    Runtime& h5 = Runtime::instance();
    const hid_t object = h5.Oopen(parent, path.c_str(), 0);
    if (object < 0) return false;
    h5.Oclose(object);
    return true;
}
inline bool is_dataset(hid_t parent, const std::string& path) {
    Runtime& h5 = Runtime::instance();
    const hid_t object = h5.Oopen(parent, path.c_str(), 0);
    if (object < 0) return false;
    const bool dataset = h5.Iget_type(object) == io::hdf5::object_dataset;
    h5.Oclose(object);
    return dataset;
}

template <class T>
inline std::vector<T> read(const hid_t file, const std::string& path) {
    Runtime& h5 = Runtime::instance();
    const hid_t dataset = open(file, path);
    check(h5.Iget_type(dataset) == io::hdf5::object_dataset,
          "HDF5 object is not a dataset: " + path);
    const hid_t space = h5.Dget_space(dataset);
    const int rank = h5.Sget_ndims(space);
    check(rank >= 0, "invalid HDF5 dataspace: " + path);
    std::vector<hsize_t> dims(rank > 0 ? static_cast<std::size_t>(rank) : 0, 0);
    std::vector<hsize_t> maxdims(dims.size(), 0);
    h5.Sget_dims(space, dims.data(), maxdims.data());
    std::size_t count = 1;
    for (int i = 0; i < rank; ++i) count *= static_cast<std::size_t>(dims[static_cast<std::size_t>(i)]);
    const hid_t type = h5.Dget_type(dataset);
    const std::size_t type_size = h5.Tget_size(type);
    check(type_size == sizeof(T), "HDF5 dataset element size mismatch: " + path);
    std::vector<T> values(count);
    h5.Dread(dataset, type, 0, 0, 0, values.data());
    h5.Tclose(type);
    h5.Sclose(space);
    h5.Oclose(dataset);
    return values;
}

inline std::vector<hsize_t> dataset_dimensions(const hid_t file,
                                              const std::string& path) {
    Runtime& h5 = Runtime::instance();
    const hid_t dataset = open(file, path);
    const hid_t space = h5.Dget_space(dataset);
    const int rank = h5.Sget_ndims(space);
    std::vector<hsize_t> dims(rank > 0 ? static_cast<std::size_t>(rank) : 0, 0);
    std::vector<hsize_t> maxdims(dims.size(), 0);
    h5.Sget_dims(space, dims.data(), maxdims.data());
    h5.Sclose(space);
    h5.Oclose(dataset);
    return dims;
}

inline std::string read_string(const hid_t file, const std::string& path) {
    const std::vector<unsigned char> bytes = read<unsigned char>(file, path);
    std::string text;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (bytes[i] == 0) continue;
        text.push_back(static_cast<char>(bytes[i]));
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\0')) text.pop_back();
    return text;
}

inline std::string classify_family(const std::string& name) {
    const std::string text = cgns_detail::lower(name);
    if (text.find("wall") != std::string::npos) return "wall";
    if (text.find("inlet") != std::string::npos ||
        text.find("inflow") != std::string::npos) return "inlet";
    if (text.find("outlet") != std::string::npos ||
        text.find("outflow") != std::string::npos) return "outlet";
    if (text.find("symmetry") != std::string::npos ||
        text.find("symmtry") != std::string::npos) return "symmetry";
    if (text.find("far") != std::string::npos ||
        text.find("freestream") != std::string::npos) return "farfield";
    return "open";
}

inline std::string face_name(const Vec3& p, const Vec3& lower, const Vec3& upper,
                             const Real tolerance) {
    if (p.x <= lower.x + tolerance) return "x_min";
    if (p.x >= upper.x - tolerance) return "x_max";
    if (p.y <= lower.y + tolerance) return "y_min";
    if (p.y >= upper.y - tolerance) return "y_max";
    if (p.z <= lower.z + tolerance) return "z_min";
    if (p.z >= upper.z - tolerance) return "z_max";
    return std::string();
}

inline long long coordinate_key(const Vec3& p) {
    // Quantize coordinates so duplicate boundary nodes are only emitted once.
    const long long qx = static_cast<long long>(std::llround(p.x * Real(1e10)));
    const long long qy = static_cast<long long>(std::llround(p.y * Real(1e10)));
    const long long qz = static_cast<long long>(std::llround(p.z * Real(1e10)));
    return qx * 73856093LL ^ qy * 19349663LL ^ qz * 83492791LL;
}

} // namespace hdf5_detail

inline CgnsParticleizationResult particleize_cgns_hdf5(
        const std::string& path, const CgnsParticleizationOptions& options,
        const std::string& hdf5_library = std::string()) {
    using namespace hdf5_detail;
    Runtime& h5 = Runtime::instance();
    h5.load(hdf5_library);

    CgnsParticleizationResult result;
    result.dimension = 2;
    result.wall_present = false;
    result.wall_bounds = false;
    result.particle_spacing = Real(0);
    result.clip_radius = options.clip_radius;

    const hid_t file = h5.Fopen(path.c_str(), io::hdf5::read_only,
                                io::hdf5::default_properties);
    check(file >= 0, "cannot open HDF5 CGNS file: " + path);

    std::vector<Vec3> fluid_positions;
    std::vector<Real> fluid_masses;
    std::vector<Real> fluid_h;
    std::vector<Vec3> boundary_positions;
    std::vector<std::string> boundary_kinds;
    std::set<long long> seen_boundary;

    Real min_x = std::numeric_limits<Real>::max(), max_x = -min_x;
    Real min_y = min_x, max_y = -min_x;
    Real min_z = min_x, max_z = -min_x;

    std::map<std::string, std::string> face_kinds;
    const std::vector<std::string> root_names = children(file);
    for (std::size_t rb = 0; rb < root_names.size(); ++rb) {
        const std::string& base_name = root_names[rb];
        const std::string base_lower = cgns_detail::lower(base_name);
        if (base_lower.size() < 4 || base_lower.substr(0, 4) != "base") continue;
        const hid_t base = h5.Oopen(file, base_name.c_str(), 0);
        if (base < 0) continue;
        const std::vector<std::string> zone_names = children(base);
        for (std::size_t rz = 0; rz < zone_names.size(); ++rz) {
            const std::string& zone_name = zone_names[rz];
            if (cgns_detail::lower(zone_name).find("data") != std::string::npos) continue;
            const std::string coord_path = zone_name + "/GridCoordinates";
            if (!is_dataset(base, coord_path + "/CoordinateX/ data")) continue;
            const std::string x_path = coord_path + "/CoordinateX/ data";
            const std::string y_path = coord_path + "/CoordinateY/ data";
            const std::string z_path = coord_path + "/CoordinateZ/ data";
            const std::vector<Real> x = read<Real>(base, x_path);
            const std::vector<Real> y = read<Real>(base, y_path);
            const std::vector<Real> z = read<Real>(base, z_path);
            check(x.size() == y.size() && x.size() == z.size(),
                  "CGNS coordinate arrays have inconsistent sizes");
            for (std::size_t i = 0; i < x.size(); ++i) {
                min_x = std::min(min_x, x[i]); max_x = std::max(max_x, x[i]);
                min_y = std::min(min_y, y[i]); max_y = std::max(max_y, y[i]);
                min_z = std::min(min_z, z[i]); max_z = std::max(max_z, z[i]);
            }
            const Real extent_z = max_z - min_z;
            const Real extent_xy = std::max(max_x - min_x, max_y - min_y);
            const int phys_dim = extent_z <= Real(1e-10) * std::max(Real(1), extent_xy)
                                     ? 2 : 3;
            result.dimension = phys_dim;

            std::string zone_type;
            if (exists(base, zone_name + "/ZoneType/ data")) {
                zone_type = read_string(base, zone_name + "/ZoneType/ data");
            }
            const std::vector<hsize_t> xdims = dataset_dimensions(base, x_path);
            const bool structured = zone_type.find("Structured") != std::string::npos ||
                                    (xdims.size() == 3 && xdims[2] <= 2) ||
                                    (xdims.size() == 2);

            if (structured) {
                const hsize_t ni = xdims[0];
                const hsize_t nj = xdims.size() > 1 ? xdims[1] : 1;
                const hsize_t nk = xdims.size() > 2 ? xdims[2] : 1;
                const hsize_t ci = ni > 1 ? ni - 1 : 1;
                const hsize_t cj = nj > 1 ? nj - 1 : 1;
                const hsize_t ck = nk > 1 ? nk - 1 : 1;
                for (hsize_t k = 0; k < ck; ++k) {
                    for (hsize_t j = 0; j < cj; ++j) {
                        for (hsize_t i = 0; i < ci; ++i) {
                            std::vector<Vec3> vertices;
                            for (hsize_t dk = 0; dk < (nk > 1 ? 2 : 1); ++dk) {
                                for (hsize_t dj = 0; dj < (nj > 1 ? 2 : 1); ++dj) {
                                    for (hsize_t di = 0; di < 2; ++di) {
                                        const std::size_t index =
                                            static_cast<std::size_t>(i + di) +
                                            static_cast<std::size_t>(j + dj) * static_cast<std::size_t>(ni) +
                                            static_cast<std::size_t>(k + dk) * static_cast<std::size_t>(ni) * static_cast<std::size_t>(nj);
                                        vertices.push_back(Vec3(x[index], y[index], z[index]));
                                    }
                                }
                            }
                            const ElementType_t type = nk > 1
                                ? SPH_HDF5_CGNS_ENUM(HEXA_8)
                                : SPH_HDF5_CGNS_ENUM(QUAD_4);
                            const Real measure = cgns_detail::element_measure(type, vertices, phys_dim);
                            if (!(measure > Real(0))) continue;
                            Vec3 center;
                            for (std::size_t q = 0; q < vertices.size(); ++q) center += vertices[q];
                            center *= Real(1) / static_cast<Real>(vertices.size());
                            fluid_positions.push_back(center);
                            fluid_masses.push_back(options.rho0 * measure);
                            fluid_h.push_back(Real(1.3) * std::pow(measure, Real(1) / static_cast<Real>(phys_dim)));
                        }
                    }
                }
            } else {
                const std::vector<std::string> zone_children = children(base);
                for (std::size_t rzc = 0; rzc < zone_children.size(); ++rzc) {
                    const std::string& section_name = zone_children[rzc];
                    if (section_name.size() < 8 ||
                        section_name.substr(section_name.size() - 8) != "Elements") continue;
                    const std::string range_path = zone_name + "/" + section_name + "/ElementRange/ data";
                    const std::string conn_path = zone_name + "/" + section_name + "/ElementConnectivity/ data";
                    if (!exists(base, range_path) || !exists(base, conn_path)) continue;
                    const std::vector<long long> range = read<long long>(base, range_path);
                    const std::vector<long long> connectivity = read<long long>(base, conn_path);
                    if (range.size() < 2) continue;
                    ElementType_t type = SPH_HDF5_CGNS_ENUM(ElementTypeNull);
                    if (section_name.find("Hex") != std::string::npos) type = SPH_HDF5_CGNS_ENUM(HEXA_8);
                    else if (section_name.find("Prism") != std::string::npos) type = SPH_HDF5_CGNS_ENUM(PENTA_6);
                    else if (section_name.find("Tet") != std::string::npos) type = SPH_HDF5_CGNS_ENUM(TETRA_4);
                    else if (section_name.find("Pyra") != std::string::npos) type = SPH_HDF5_CGNS_ENUM(PYRA_5);
                    else if (section_name.find("Quad") != std::string::npos) type = SPH_HDF5_CGNS_ENUM(QUAD_4);
                    else if (section_name.find("Tri") != std::string::npos) type = SPH_HDF5_CGNS_ENUM(TRI_3);
                    const int nodes_per_element = cgns_detail::element_node_count(type);
                    if (nodes_per_element <= 0) continue;
                    const std::size_t element_count = static_cast<std::size_t>(range[1] - range[0] + 1);
                    for (std::size_t e = 0; e < element_count; ++e) {
                        std::vector<Vec3> vertices;
                        for (int q = 0; q < nodes_per_element; ++q) {
                            const long long node = connectivity[e * static_cast<std::size_t>(nodes_per_element) +
                                                                 static_cast<std::size_t>(q)] - 1;
                            if (node < 0 || static_cast<std::size_t>(node) >= x.size()) {
                                throw std::runtime_error("CGNS connectivity references an invalid node");
                            }
                            const std::size_t index = static_cast<std::size_t>(node);
                            vertices.push_back(Vec3(x[index], y[index], z[index]));
                        }
                        const Real measure = cgns_detail::element_measure(type, vertices, phys_dim);
                        if (!(measure > Real(0))) continue;
                        Vec3 center;
                        for (std::size_t q = 0; q < vertices.size(); ++q) center += vertices[q];
                        center *= Real(1) / static_cast<Real>(vertices.size());
                        fluid_positions.push_back(center);
                        fluid_masses.push_back(options.rho0 * measure);
                        fluid_h.push_back(Real(1.3) * std::pow(measure, Real(1) / static_cast<Real>(phys_dim)));
                    }
                }
            }

            const std::string bc_root = zone_name + "/ZoneBC";
            if (exists(base, bc_root)) {
                const hid_t zone_bc = h5.Oopen(base, bc_root.c_str(), 0);
                const std::vector<std::string> bc_names = children(zone_bc);
                for (std::size_t bc = 0; bc < bc_names.size(); ++bc) {
                    const std::string& bc_name = bc_names[bc];
                    std::string family = bc_name;
                    const std::string family_path = bc_name + "/FamilyName/ data";
                    if (exists(zone_bc, family_path)) family = read_string(zone_bc, family_path);
                    const std::string kind = classify_family(family);
                    const std::string range_path = bc_name + "/PointRange/ data";
                    if (!exists(zone_bc, range_path)) continue;
                    const std::vector<long long> range = read<long long>(zone_bc, range_path);
                    if (range.size() < 2) continue;
                    const std::size_t points_per_range = range.size() / 2;
                    Vec3 sum;
                    int count = 0;
                    for (std::size_t q = 0; q < points_per_range; ++q) {
                        const long long first_node = range[q] - 1;
                        const long long last_node = range[points_per_range + q] - 1;
                        for (long long node = first_node; node <= last_node; ++node) {
                            if (node < 0 || static_cast<std::size_t>(node) >= x.size()) continue;
                            const std::size_t index = static_cast<std::size_t>(node);
                            const Vec3 p(x[index], y[index], z[index]);
                            sum += p; ++count;
                            if (!seen_boundary.insert(coordinate_key(p)).second) continue;
                            boundary_positions.push_back(p);
                            boundary_kinds.push_back(kind);
                            if (kind == "wall") {
                                result.wall_present = true;
                                if (!result.wall_bounds) {
                                    result.wall_lower = p; result.wall_upper = p;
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
                        }
                    }
                    if (count > 0) {
                        const Vec3 average = sum * (Real(1) / static_cast<Real>(count));
                        const std::string face = face_name(average,
                            Vec3(min_x, min_y, min_z), Vec3(max_x, max_y, max_z),
                            Real(1e-6) * std::max(Real(1), std::max(max_x - min_x, max_y - min_y)));
                        if (!face.empty()) face_kinds[face] = kind;
                    }
                    result.boundary_labels.push_back(kind + " " + family);
                }
                h5.Oclose(zone_bc);
            }
        }
        h5.Oclose(base);
    }

    h5.Fclose(file);
    check(!fluid_positions.empty(), "HDF5 CGNS mesh produced no SPH particles");

    result.lower = Vec3(min_x, min_y, min_z);
    result.upper = Vec3(max_x, max_y, max_z);
    result.face_kinds = face_kinds;

    const Real boundary_h = *std::min_element(fluid_h.begin(), fluid_h.end());
    for (std::size_t i = 0; i < boundary_positions.size(); ++i) {
        result.particles.position.push_back(boundary_positions[i]);
        result.particles.velocity.push_back(options.inflow_velocity);
        result.particles.mass.push_back(options.rho0 *
            std::pow(boundary_h / Real(1.3), static_cast<Real>(result.dimension)));
        result.particles.smoothing_length.push_back(boundary_h);
        result.particles.density.push_back(options.rho0);
        result.particles.pressure.push_back(Real(0));
        result.particles.material.push_back(material_boundary);
    }
    for (std::size_t i = 0; i < fluid_positions.size(); ++i) {
        result.particles.position.push_back(fluid_positions[i]);
        result.particles.velocity.push_back(options.inflow_velocity);
        result.particles.mass.push_back(fluid_masses[i]);
        result.particles.smoothing_length.push_back(fluid_h[i]);
        result.particles.density.push_back(options.rho0);
        result.particles.pressure.push_back(options.pressure);
        result.particles.material.push_back(material_fluid);
    }
    result.boundary_count = boundary_positions.size();
    result.fluid_count = fluid_positions.size();
    result.density_error = Real(0);
    return result;
}

} // namespace preprocess
#undef SPH_HDF5_CGNS_ENUM
} // namespace sph

#endif
