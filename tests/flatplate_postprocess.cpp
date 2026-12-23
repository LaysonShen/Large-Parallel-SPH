#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) throw std::runtime_error("cannot open VTK file: " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

std::size_t find_header(const std::vector<std::string>& lines,
                        const std::string& prefix) {
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].compare(0, prefix.size(), prefix) == 0) return i;
    }
    throw std::runtime_error("missing VTK section: " + prefix);
}

Vec3d parse_vec(const std::string& line) {
    std::istringstream in(line);
    Vec3d value;
    in >> value.x >> value.y >> value.z;
    return value;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: sph-flatplate-postprocess <frame.vtk> <x> "
                     "[nu] [U] [profile.csv]\n";
        return 2;
    }
    const std::string path = argv[1];
    const double x_target = std::atof(argv[2]);
    const double nu = argc > 3 ? std::atof(argv[3]) : 2e-7;
    const double U = argc > 4 ? std::atof(argv[4]) : 1.0;
    const std::string csv_path = argc > 5 ? argv[5] : std::string();

    const std::vector<std::string> lines = read_lines(path);
    const std::size_t points_header = find_header(lines, "POINTS ");
    std::istringstream points_stream(lines[points_header]);
    std::string word;
    std::size_t count = 0;
    points_stream >> word >> count;
    std::vector<Vec3d> points(count);
    for (std::size_t i = 0; i < count; ++i) {
        points[i] = parse_vec(lines[points_header + 1 + i]);
    }

    const std::size_t velocity_header = find_header(lines, "VECTORS velocity");
    std::vector<Vec3d> velocity(count);
    for (std::size_t i = 0; i < count; ++i) {
        velocity[i] = parse_vec(lines[velocity_header + 1 + i]);
    }

    const std::size_t material_header = find_header(lines, "SCALARS material");
    std::vector<int> material(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        std::istringstream in(lines[material_header + 2 + i]);
        in >> material[i];
    }

    std::map<long long, std::pair<double, int> > rows;
    const double x_window = 0.03;
    for (std::size_t i = 0; i < count; ++i) {
        if (material[i] != 0) continue;
        if (std::fabs(points[i].x - x_target) > x_window) continue;
        if (!(points[i].y > 0.0) || points[i].y > 0.05) continue;
        const long long key = static_cast<long long>(std::llround(points[i].y * 1e7));
        std::pair<double, int>& row = rows[key];
        row.first += velocity[i].x;
        row.second += 1;
    }
    std::vector<std::pair<double, double> > samples;
    for (std::map<long long, std::pair<double, int> >::const_iterator it = rows.begin();
         it != rows.end(); ++it) {
        if (it->second.second <= 0) continue;
        samples.push_back(std::make_pair(
            static_cast<double>(it->first) * 1e-7,
            it->second.first / static_cast<double>(it->second.second)));
    }
    if (samples.size() < 3) {
        std::cerr << "not enough fluid samples near x=" << x_target << "\n";
        return 1;
    }

    const double kappa = 0.41;
    const double B = 5.0;
    auto error_for = [&](double u_tau) {
        double error = 0.0;
        int used = 0;
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const double y = samples[i].first;
            const double u = samples[i].second;
            if (y < 0.002 || y > 0.02 || !(u > 0.0)) continue;
            const double y_plus = y * u_tau / nu;
            if (y_plus < 30.0) continue;
            const double model = u_tau * (std::log(y_plus) / kappa + B);
            const double difference = u - model;
            error += difference * difference;
            ++used;
        }
        if (used < 3) return 1e300;
        return error / static_cast<double>(used);
    };

    double best_tau = 0.0;
    double best_error = 1e300;
    const int coarse = 4000;
    const double tau_min = 1e-4;
    const double tau_max = 0.2;
    for (int i = 0; i < coarse; ++i) {
        const double fraction = static_cast<double>(i) / static_cast<double>(coarse - 1);
        const double tau = tau_min * std::pow(tau_max / tau_min, fraction);
        const double error = error_for(tau);
        if (error < best_error) { best_error = error; best_tau = tau; }
    }
    const double lo = best_tau * 0.9;
    const double hi = best_tau * 1.1;
    for (int i = 0; i < 2000; ++i) {
        const double tau = lo + (hi - lo) * static_cast<double>(i) / 1999.0;
        const double error = error_for(tau);
        if (error < best_error) { best_error = error; best_tau = tau; }
    }
    const double cf = 2.0 * best_tau * best_tau / (U * U);

    std::cout << "x=" << x_target << " samples=" << samples.size()
              << " u_tau=" << best_tau << " Cf=" << cf
              << " fit_rms=" << std::sqrt(best_error) << "\n";

    if (!csv_path.empty()) {
        std::ofstream out(csv_path.c_str());
        out << "y,u,y_plus,u_plus\n";
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const double y_plus = samples[i].first * best_tau / nu;
            out << samples[i].first << ',' << samples[i].second << ','
                << y_plus << ',' << samples[i].second / best_tau << "\n";
        }
    }
    return 0;
}
