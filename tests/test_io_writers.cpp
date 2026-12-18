#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "sph/backend/serial_backend.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/tecplot_writer.hpp"
#include "sph/io/vtp_writer.hpp"

namespace io_test {

using B = sph::backend::SerialBackend;

int failures = 0;

std::string read_file(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    std::ostringstream contents;
    contents << in.rdbuf();
    std::string text = contents.str();
    std::string::size_type pos = 0;
    while ((pos = text.find("\r\n", pos)) != std::string::npos) {
        text.replace(pos, 2, "\n");
    }
    return text;
}

bool contains(const std::string& text, const std::string& expected) {
    return text.find(expected) != std::string::npos;
}

} // namespace io_test

#define CHECK(cond)                                                     \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::cerr << __FILE__ << ':' << __LINE__                    \
                      << " CHECK failed: " #cond "\n";                  \
            ++::io_test::failures;                                     \
        }                                                              \
    } while (0)

int main() {
    using namespace io_test;
    using sph::Vec3;

    sph::ParticleSet<B> particles;
    particles.resize(3);

    particles.position[0] = Vec3(0, 0, 0);
    particles.position[1] = Vec3(1, 0, 0);
    particles.position[2] = Vec3(0, 1, 0);

    particles.velocity[0] = Vec3(0.5, 0, 0);
    particles.velocity[1] = Vec3(0, 0.5, 0);
    particles.velocity[2] = Vec3(0, 0, 0.5);

    particles.density[0] = 1000;
    particles.density[1] = 1001;
    particles.density[2] = 1002;

    particles.pressure[0] = 10;
    particles.pressure[1] = 20;
    particles.pressure[2] = 30;

    particles.material[0] = 0;
    particles.material[1] = 1;
    particles.material[2] = 0;

    const std::string vtp_path = "test_io_writers.vtp";
    const std::string tecplot_path = "test_io_writers.dat";
    const std::string empty_vtp_path = "test_io_writers_empty.vtp";

    sph::io::write_vtp(vtp_path, particles);
    sph::io::write_tecplot_ascii(tecplot_path, particles);

    const std::string vtp = read_file(vtp_path);
    CHECK(contains(vtp, "<?xml version=\"1.0\"?>"));
    CHECK(contains(vtp, "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\">"));
    CHECK(contains(vtp, "<Piece NumberOfPoints=\"3\" NumberOfVerts=\"3\">"));
    CHECK(contains(vtp, "<PointData Scalars=\"density\" Vectors=\"velocity\">"));
    CHECK(contains(vtp, "Name=\"density\""));
    CHECK(contains(vtp, "Name=\"pressure\""));
    CHECK(contains(vtp, "Name=\"velocity\" NumberOfComponents=\"3\""));
    CHECK(contains(vtp, "Name=\"material\""));
    CHECK(contains(vtp, "<Points>"));
    CHECK(contains(vtp, "<Verts>"));
    CHECK(contains(vtp, "Name=\"connectivity\""));
    CHECK(contains(vtp, "Name=\"offsets\""));
    CHECK(contains(vtp, "          1000\n          1001\n          1002\n"));
    CHECK(contains(vtp, "          10\n          20\n          30\n"));
    CHECK(contains(vtp, "          0.5 0 0\n          0 0.5 0\n          0 0 0.5\n"));
    CHECK(contains(vtp, "          0\n          1\n          2\n"));
    CHECK(contains(vtp, "          1\n          2\n          3\n"));

    const std::string tecplot = read_file(tecplot_path);
    CHECK(contains(tecplot, "TITLE = \"Large-Parallel-SPH particles\""));
    CHECK(contains(tecplot, "VARIABLES = \"X\" \"Y\" \"Z\" \"Density\" \"Pressure\" "
                            "\"U\" \"V\" \"W\" \"Material\""));
    CHECK(contains(tecplot, "ZONE T=\"particles\", N=3, E=0, DATAPACKING=POINT"));
    CHECK(contains(tecplot, "0 0 0 1000 10 0.5 0 0 0\n"));
    CHECK(contains(tecplot, "1 0 0 1001 20 0 0.5 0 1\n"));
    CHECK(contains(tecplot, "0 1 0 1002 30 0 0 0.5 0\n"));

    sph::ParticleSet<B> empty;
    sph::io::write_vtp(empty_vtp_path, empty);
    const std::string empty_vtp = read_file(empty_vtp_path);
    CHECK(contains(empty_vtp, "<Piece NumberOfPoints=\"0\" NumberOfVerts=\"0\">"));
    CHECK(contains(empty_vtp, "Name=\"density\""));

    std::remove(vtp_path.c_str());
    std::remove(tecplot_path.c_str());
    std::remove(empty_vtp_path.c_str());

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }

    std::cout << "io writer checks passed\n";
    return 0;
}
