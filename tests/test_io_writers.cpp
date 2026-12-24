#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/output_format.hpp"
#include "sph/io/particle_file.hpp"
#include "sph/io/tecplot_writer.hpp"
#include "sph/io/vtk_writer.hpp"
#include "sph/io/vtp_writer.hpp"
#include "sph/sim/output_schedule.hpp"

#if defined(SPH_HAS_CGNS)
#include "sph/io/cgns_writer.hpp"
#include "sph/preprocess/cgns_particleizer.hpp"
#include "sph/preprocess/hdf5_cgns_particleizer.hpp"
#endif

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

    CHECK(sph::io::parse_output_format("vtk") ==
              sph::io::OutputFormat::VtkXmlUnstructuredGrid &&
          sph::io::parse_output_format("vtm") ==
              sph::io::OutputFormat::VtkXmlUnstructuredGrid &&
          sph::io::parse_output_format("vtu") ==
              sph::io::OutputFormat::VtkXmlUnstructuredGrid);
    CHECK(std::string(sph::io::output_format_name(
              sph::io::OutputFormat::VtkXmlUnstructuredGrid)) == "vtk");
    CHECK(std::string(sph::io::output_format_extension(
              sph::io::OutputFormat::VtkXmlUnstructuredGrid)) == ".vtm");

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

    const std::string vtk_input_path = "test_io_writers.vtk";
    const std::string vtm_path = "test_io_writers.vtm";
    const std::string vtu_path = "test_io_writers.vtu";
    const std::string multi_vtm_path = "test_io_writers_multi.vtm";
    const std::string vtp_path = "test_io_writers.vtp";
    const std::string tecplot_path = "test_io_writers.dat";
    const std::string empty_vtk_input_path = "test_io_writers_empty.vtk";
    const std::string empty_vtm_path = "test_io_writers_empty.vtm";
    const std::string empty_vtu_path = "test_io_writers_empty.vtu";
    const std::string empty_vtp_path = "test_io_writers_empty.vtp";
    const std::string empty_tecplot_path = "test_io_writers_empty.dat";

    std::remove(vtk_input_path.c_str());
    std::remove(vtm_path.c_str());
    std::remove(vtu_path.c_str());
    std::remove(multi_vtm_path.c_str());
    sph::io::write_vtk(vtk_input_path, particles);
    sph::io::write_vtm(multi_vtm_path, {"first&part.vtu", "second.vtu"});
    sph::io::write_vtp(vtp_path, particles);
    sph::io::write_tecplot_ascii(tecplot_path, particles);

    {
        std::ifstream legacy_file(vtk_input_path.c_str());
        CHECK(!legacy_file.good());
    }

    const std::string vtm = read_file(vtm_path);
    CHECK(contains(vtm, "<?xml version=\"1.0\"?>"));
    CHECK(contains(vtm, "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" "
                        "byte_order=\"LittleEndian\">"));
    CHECK(contains(vtm, "    <DataSet index=\"0\" file=\"test_io_writers.vtu\"/>"));

    const std::string vtu = read_file(vtu_path);
    CHECK(contains(vtu, "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
                        "byte_order=\"LittleEndian\">"));
    CHECK(contains(vtu, "<Piece NumberOfPoints=\"3\" NumberOfCells=\"3\">"));
    CHECK(contains(vtu, "<PointData Scalars=\"density\" Vectors=\"velocity\">"));
    CHECK(contains(vtu, "Name=\"density\" NumberOfComponents=\"1\" format=\"ascii\">"));
    CHECK(contains(vtu, "Name=\"pressure\" NumberOfComponents=\"1\" format=\"ascii\">"));
    CHECK(contains(vtu, "Name=\"velocity\" NumberOfComponents=\"3\" format=\"ascii\">"));
    CHECK(contains(vtu, "Name=\"material\" NumberOfComponents=\"1\" format=\"ascii\">"));
    CHECK(contains(vtu, "<Points>"));
    CHECK(contains(vtu, "<Cells>"));
    CHECK(contains(vtu, "Name=\"connectivity\" format=\"ascii\">"));
    CHECK(contains(vtu, "Name=\"offsets\" format=\"ascii\">"));
    CHECK(contains(vtu, "Name=\"types\" format=\"ascii\">"));
    CHECK(contains(vtu, "          1000\n          1001\n          1002\n"));
    CHECK(contains(vtu, "          10\n          20\n          30\n"));
    CHECK(contains(vtu, "          0.5 0 0\n          0 0.5 0\n          0 0 0.5\n"));
    CHECK(contains(vtu, "          0 0 0\n          1 0 0\n          0 1 0\n"));
    CHECK(contains(vtu, "          0\n          1\n          2\n"));
    CHECK(contains(vtu, "          1\n          2\n          3\n"));
    CHECK(contains(vtu, "          1\n          1\n          1\n"));

    const std::string multi_vtm = read_file(multi_vtm_path);
    CHECK(contains(multi_vtm, "    <DataSet index=\"0\" file=\"first&amp;part.vtu\"/>"));
    CHECK(contains(multi_vtm, "    <DataSet index=\"1\" file=\"second.vtu\"/>"));

    const std::string vtp = read_file(vtp_path);
    CHECK(contains(vtp, "<?xml version=\"1.0\"?>"));
    CHECK(contains(vtp, "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\">"));
    CHECK(contains(vtp, "<Piece NumberOfPoints=\"3\" NumberOfVerts=\"3\" "
                        "NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">"));
    CHECK(contains(vtp, "<PointData Scalars=\"density\" Vectors=\"velocity\">"));
    CHECK(contains(vtp, "Name=\"density\" NumberOfComponents=\"1\""));
    CHECK(contains(vtp, "Name=\"pressure\" NumberOfComponents=\"1\""));
    CHECK(contains(vtp, "Name=\"velocity\" NumberOfComponents=\"3\""));
    CHECK(contains(vtp, "Name=\"material\" NumberOfComponents=\"1\""));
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
    CHECK(contains(tecplot, "TITLE = \"lpSPH particles\""));
    CHECK(contains(tecplot, "VARIABLES = \"X\" \"Y\" \"Z\" \"Density\" \"Pressure\" "
                            "\"U\" \"V\" \"W\" \"Material\""));
    CHECK(contains(tecplot, "ZONE T=\"particles\", I=3, J=1, K=1, "
                            "ZONETYPE=ORDERED, DATAPACKING=POINT"));
    CHECK(!contains(tecplot, "N=3, E=0"));
    CHECK(contains(tecplot, "0 0 0 1000 10 0.5 0 0 0\n"));
    CHECK(contains(tecplot, "1 0 0 1001 20 0 0.5 0 1\n"));
    CHECK(contains(tecplot, "0 1 0 1002 30 0 0 0.5 0\n"));

    sph::ParticleSet<B> empty;
    std::remove(empty_vtk_input_path.c_str());
    std::remove(empty_vtm_path.c_str());
    std::remove(empty_vtu_path.c_str());
    sph::io::write_vtk(empty_vtk_input_path, empty);
    {
        std::ifstream legacy_file(empty_vtk_input_path.c_str());
        CHECK(!legacy_file.good());
    }
    const std::string empty_vtm = read_file(empty_vtm_path);
    CHECK(contains(empty_vtm, "    <DataSet index=\"0\" file=\"test_io_writers_empty.vtu\"/>"));
    const std::string empty_vtu = read_file(empty_vtu_path);
    CHECK(contains(empty_vtu, "<Piece NumberOfPoints=\"0\" NumberOfCells=\"0\">"));
    CHECK(contains(empty_vtu, "Name=\"density\" NumberOfComponents=\"1\" format=\"ascii\">"));
    CHECK(contains(empty_vtu, "Name=\"connectivity\" format=\"ascii\">"));
    CHECK(contains(empty_vtu, "Name=\"types\" format=\"ascii\">"));

    sph::io::write_vtp(empty_vtp_path, empty);
    const std::string empty_vtp = read_file(empty_vtp_path);
    CHECK(contains(empty_vtp, "<Piece NumberOfPoints=\"0\" NumberOfVerts=\"0\" "
                              "NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">"));
    CHECK(contains(empty_vtp, "Name=\"density\" NumberOfComponents=\"1\""));

    bool empty_tecplot_threw = false;
    try {
        sph::io::write_tecplot_ascii(empty_tecplot_path, empty);
    } catch (const std::exception&) {
        empty_tecplot_threw = true;
    }
    CHECK(empty_tecplot_threw);
    {
        const std::string particle_path = "test_particle_file.dat";
        sph::io::ParticleFileData payload;
        payload.position = {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0)};
        payload.velocity = {Vec3(1, 2, 3), Vec3(4, 5, 6), Vec3(7, 8, 9)};
        payload.mass = {sph::Real(0.5), sph::Real(1.5), sph::Real(2.5)};
        payload.smoothing_length = {sph::Real(0.1), sph::Real(0.2), sph::Real(0.3)};
        payload.density = {sph::Real(1.225), sph::Real(1.225), sph::Real(1.225)};
        payload.pressure = {sph::Real(0), sph::Real(1), sph::Real(2)};
        payload.material = {sph::material_fluid, sph::material_boundary, sph::material_fluid};
        sph::io::write_particle_file(particle_path, payload);
        const sph::io::ParticleFileData restored =
            sph::io::read_particle_file(particle_path);
        CHECK(restored.position.size() == 3);
        CHECK(restored.position[1].x == 1 && restored.position[2].y == 1);
        CHECK(restored.velocity[2].z == 9);
        CHECK(restored.mass[1] == 1.5);
        CHECK(restored.smoothing_length[2] == 0.3);
        CHECK(restored.material[1] == sph::material_boundary);
        std::remove(particle_path.c_str());
    }

#if defined(SPH_HAS_CGNS)
    const std::string cgns_path = "test_io_writers.cgns";
    const std::string empty_cgns_path = "test_io_writers_empty.cgns";
    std::remove(cgns_path.c_str());
    std::remove(empty_cgns_path.c_str());

    bool empty_cgns_threw = false;
    try {
        sph::io::write_cgns(empty_cgns_path, empty);
    } catch (const std::exception&) {
        empty_cgns_threw = true;
    }
    CHECK(empty_cgns_threw);
    {
        std::ifstream leftover(empty_cgns_path.c_str());
        CHECK(!leftover.good());
    }

    const int cgns_n = 8;
    sph::ParticleSet<B> cgns_particles;
    cgns_particles.resize(static_cast<sph::Size>(cgns_n));
    for (int i = 0; i < cgns_n; ++i) {
        const double t = static_cast<double>(i);
        const sph::Size k = static_cast<sph::Size>(i);
        cgns_particles.position[k] = Vec3(t, t * 0.5, t * 0.25);
        cgns_particles.velocity[k] = Vec3(1 + t, 2 + t, 3 + t);
        cgns_particles.density[k] = 1000 + t;
        cgns_particles.pressure[k] = 10 + t;
        cgns_particles.material[k] = i % 2;
    }
    sph::io::write_cgns(cgns_path, cgns_particles);

    int fn = -1;
    CHECK(cg_open(cgns_path.c_str(), CG_MODE_READ, &fn) == CG_OK);
    if (fn != -1) {
        int nbases = 0;
        CHECK(cg_nbases(fn, &nbases) == CG_OK && nbases == 1);
        char base_name[33] = {0};
        int cell_dim = 0;
        int phys_dim = 0;
        CHECK(cg_base_read(fn, 1, base_name, &cell_dim, &phys_dim) == CG_OK);
        CHECK(cell_dim == 1 && phys_dim == 3);

        int nzones = 0;
        CHECK(cg_nzones(fn, 1, &nzones) == CG_OK && nzones == 1);
        char zone_name[33] = {0};
        CgnsSize zone_size[3] = {0, 0, 0};
        CHECK(cg_zone_read(fn, 1, 1, zone_name, zone_size) == CG_OK);
        CHECK(zone_size[0] == static_cast<CgnsSize>(cgns_n));
        CHECK(zone_size[1] == static_cast<CgnsSize>(cgns_n - 1));
        CHECK(zone_size[2] == 0);
        auto zone_type = SPH_CGNS_ENUM(Structured);
        CHECK(cg_zone_type(fn, 1, 1, &zone_type) == CG_OK);
        CHECK(zone_type == SPH_CGNS_ENUM(Structured));

        CgnsSize rmin[3] = {1, 1, 1};
        CgnsSize rmax[3] = {static_cast<CgnsSize>(cgns_n), 1, 1};
        std::vector<double> values(static_cast<sph::Size>(cgns_n), 0.0);
        CHECK(cg_coord_read(fn, 1, 1, "CoordinateX", SPH_CGNS_ENUM(RealDouble),
                            rmin, rmax, values.data()) == CG_OK);
        CHECK(values[0] == 0.0 && values[1] == 1.0 && values[7] == 7.0);
        CHECK(cg_coord_read(fn, 1, 1, "CoordinateY", SPH_CGNS_ENUM(RealDouble),
                            rmin, rmax, values.data()) == CG_OK);
        CHECK(values[7] == 3.5);

        int nsols = 0;
        CHECK(cg_nsols(fn, 1, 1, &nsols) == CG_OK && nsols == 1);
        char solution_name[33] = {0};
        auto location = SPH_CGNS_ENUM(Vertex);
        CHECK(cg_sol_info(fn, 1, 1, 1, solution_name, &location) == CG_OK);
        CHECK(location == SPH_CGNS_ENUM(Vertex));

        int nfields = 0;
        CHECK(cg_nfields(fn, 1, 1, 1, &nfields) == CG_OK && nfields == 6);
        char density_name[] = "Density";
        CHECK(cg_field_read(fn, 1, 1, 1, density_name, SPH_CGNS_ENUM(RealDouble),
                            rmin, rmax, values.data()) == CG_OK);
        CHECK(values[0] == 1000.0 && values[7] == 1007.0);
        char pressure_name[] = "Pressure";
        CHECK(cg_field_read(fn, 1, 1, 1, pressure_name, SPH_CGNS_ENUM(RealDouble),
                            rmin, rmax, values.data()) == CG_OK);
        CHECK(values[0] == 10.0 && values[7] == 17.0);
        char velocity_x_name[] = "VelocityX";
        CHECK(cg_field_read(fn, 1, 1, 1, velocity_x_name, SPH_CGNS_ENUM(RealDouble),
                            rmin, rmax, values.data()) == CG_OK);
        CHECK(values[0] == 1.0 && values[7] == 8.0);
        std::vector<int> material_values(static_cast<sph::Size>(cgns_n), -1);
        char material_name[] = "Material";
        CHECK(cg_field_read(fn, 1, 1, 1, material_name, SPH_CGNS_ENUM(Integer),
                            rmin, rmax, material_values.data()) == CG_OK);
        CHECK(material_values[0] == 0 && material_values[1] == 1 && material_values[7] == 1);
        CHECK(cg_close(fn) == CG_OK);
    }
    std::remove(cgns_path.c_str());
    std::remove(empty_cgns_path.c_str());

    {
        const std::string mesh_path = "test_particleizer.cgns";
        const std::string cfg_path = "test_particleizer.cfg";
        const std::string particle_path = "test_particleizer.particles";
        std::remove(mesh_path.c_str());
        std::remove(cfg_path.c_str());
        std::remove(particle_path.c_str());

        int mesh_fn = -1;
        CHECK(cg_open(mesh_path.c_str(), CG_MODE_WRITE, &mesh_fn) == CG_OK);
        int mesh_base = -1;
        CHECK(cg_base_write(mesh_fn, "Base", 2, 2, &mesh_base) == CG_OK);
        CgnsSize zone_size[6] = {3, 3, 2, 2, 0, 0};
        int mesh_zone = -1;
        CHECK(cg_zone_write(mesh_fn, mesh_base, "Zone", zone_size,
                            SPH_CGNS_ENUM(Structured), &mesh_zone) == CG_OK);
        std::vector<double> cx(9, 0.0), cy(9, 0.0);
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                cx[static_cast<std::size_t>(i + j * 3)] = i;
                cy[static_cast<std::size_t>(i + j * 3)] = j;
            }
        }
        int coord = -1;
        CHECK(cg_coord_write(mesh_fn, mesh_base, mesh_zone,
                             SPH_CGNS_ENUM(RealDouble), "CoordinateX",
                             cx.data(), &coord) == CG_OK);
        CHECK(cg_coord_write(mesh_fn, mesh_base, mesh_zone,
                             SPH_CGNS_ENUM(RealDouble), "CoordinateY",
                             cy.data(), &coord) == CG_OK);
        CgnsSize range[6] = {1, 1, 3, 1, 0, 0};
        int bc = -1;
        CHECK(cg_boco_write(mesh_fn, mesh_base, mesh_zone, "Wall",
                            SPH_CGNS_ENUM(BCWall),
                            SPH_CGNS_ENUM(PointRange), 2, range,
                            &bc) == CG_OK);
        CgnsSize symmetry_range[6] = {3, 1, 3, 3, 0, 0};
        CHECK(cg_boco_write(mesh_fn, mesh_base, mesh_zone, "Symmetry",
                            SPH_CGNS_ENUM(BCSymmetryPlane),
                            SPH_CGNS_ENUM(PointRange), 2, symmetry_range,
                            &bc) == CG_OK);
        CHECK(cg_close(mesh_fn) == CG_OK);

        sph::preprocess::CgnsParticleizationOptions options;
        options.rho0 = sph::Real(1.225);
        const sph::preprocess::CgnsParticleizationResult result =
            sph::preprocess::particleize_cgns(mesh_path, options);
        CHECK(result.fluid_count == 4);

        CHECK(result.boundary_count == 5);
        CHECK(result.dimension == 2);
        CHECK(result.wall_present);

        const auto y_min = result.face_kinds.find("y_min");
        CHECK(y_min != result.face_kinds.end() && y_min->second == "wall");
        const auto x_max = result.face_kinds.find("x_max");
        CHECK(x_max != result.face_kinds.end() && x_max->second == "symmetry");
        sph::Real fluid_mass = sph::Real(0);
        for (sph::Size i = 0; i < result.particles.material.size(); ++i) {
            if (result.particles.material[i] == sph::material_fluid) {
                fluid_mass += result.particles.mass[i];
            }
        }
        CHECK(std::fabs(fluid_mass - sph::Real(4) * sph::Real(1.225)) < sph::Real(1e-12));

        sph::io::write_particle_file(particle_path, result.particles);
        sph::preprocess::write_particleized_case(
            cfg_path, "test_particleizer.particles", result, options);
        const std::string cfg_text = read_file(cfg_path);
        CHECK(contains(cfg_text, "scene = particle_file\n"));
        CHECK(contains(cfg_text, "boundary_y_min = wall\n"));
        CHECK(contains(cfg_text, "force_center = 1 0 0\n"));
        CHECK(contains(cfg_text, "reference_length = 2\n"));

        std::remove(mesh_path.c_str());
        std::remove(cfg_path.c_str());
        std::remove(particle_path.c_str());
    }

    {
        const char* hdf5_file = std::getenv("SPH_HDF5_CGNS_TEST_FILE");
        const char* hdf5_dll = std::getenv("SPH_HDF5_DLL");
        if (hdf5_file != nullptr && hdf5_dll != nullptr) {
            sph::preprocess::CgnsParticleizationOptions options;
            options.rho0 = 1.225;
            const sph::preprocess::CgnsParticleizationResult result =
                sph::preprocess::particleize_cgns_hdf5(hdf5_file, options, hdf5_dll);
            CHECK(result.fluid_count > 0);
            CHECK(result.boundary_count > 0);
            CHECK(result.dimension == 2 || result.dimension == 3);
        }
    }
#endif

    std::remove(vtk_input_path.c_str());
    std::remove(vtm_path.c_str());
    std::remove(vtu_path.c_str());
    std::remove(multi_vtm_path.c_str());
    std::remove(vtp_path.c_str());
    std::remove(tecplot_path.c_str());
    std::remove(empty_vtk_input_path.c_str());
    std::remove(empty_vtm_path.c_str());
    std::remove(empty_vtu_path.c_str());
    std::remove(empty_vtp_path.c_str());
    std::remove(empty_tecplot_path.c_str());

    CHECK(!sph::sim::output_frame_due(0, 4, -1));
    CHECK(sph::sim::output_frame_due(4, 4, -1));
    CHECK(!sph::sim::output_frame_due(0, 4, 2));
    CHECK(!sph::sim::output_frame_due(1, 4, 2));
    CHECK(sph::sim::output_frame_due(2, 4, 2));
    CHECK(sph::sim::output_frame_due(4, 4, 2));
    CHECK(!sph::sim::output_frame_due(2, 4, 0));
    CHECK(sph::sim::output_frame_due(0, 0, -1));

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }

    std::cout << "io writer checks passed\n";
    return 0;
}
