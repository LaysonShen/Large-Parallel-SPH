#pragma once

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace io {

// Backend-independent text particle payload used by the CGNS particleizer.
// One line per particle: x y z vx vy vz mass h density pressure material.
struct ParticleFileData {
    std::vector<Vec3> position;
    std::vector<Vec3> velocity;
    std::vector<Real> mass;
    std::vector<Real> smoothing_length;
    std::vector<Real> density;
    std::vector<Real> pressure;
    std::vector<Index> material;
};

inline void write_particle_file(const std::string& path,
                                const ParticleFileData& data) {
    if (data.position.size() != data.mass.size() ||
        data.position.size() != data.smoothing_length.size()) {
        throw std::runtime_error("particle file arrays have inconsistent sizes");
    }
    std::ofstream out(path.c_str());
    if (!out) {
        throw std::runtime_error("cannot write particle file: " + path);
    }
    out << "# sph particle file v1\n";
    out << "# x y z vx vy vz mass h density pressure material\n";
    out << std::setprecision(17);
    for (Size i = 0; i < data.position.size(); ++i) {
        const Vec3 p = data.position[i];
        const Vec3 v = i < data.velocity.size() ? data.velocity[i] : Vec3();
        const Real rho = i < data.density.size() ? data.density[i] : Real(0);
        const Real pressure =
            i < data.pressure.size() ? data.pressure[i] : Real(0);
        const Index material =
            i < data.material.size() ? data.material[i] : material_fluid;
        out << p.x << ' ' << p.y << ' ' << p.z << ' '
            << v.x << ' ' << v.y << ' ' << v.z << ' '
            << data.mass[i] << ' ' << data.smoothing_length[i] << ' '
            << rho << ' ' << pressure << ' ' << material << '\n';
    }
}

inline ParticleFileData read_particle_file(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) {
        throw std::runtime_error("cannot open particle file: " + path);
    }
    ParticleFileData data;
    std::string line;
    while (std::getline(in, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream row(line);
        Vec3 p, v;
        Real mass = Real(0), h = Real(0), rho = Real(0), pressure = Real(0);
        int material = 0;
        if (!(row >> p.x >> p.y >> p.z >> v.x >> v.y >> v.z >> mass >> h >>
              rho >> pressure >> material)) {
            throw std::runtime_error("invalid particle file row: " + line);
        }
        data.position.push_back(p);
        data.velocity.push_back(v);
        data.mass.push_back(mass);
        data.smoothing_length.push_back(h);
        data.density.push_back(rho);
        data.pressure.push_back(pressure);
        data.material.push_back(static_cast<Index>(material));
    }
    if (data.position.empty()) {
        throw std::runtime_error("particle file contains no particles: " + path);
    }
    return data;
}

} // namespace io
} // namespace sph
