#pragma once

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace sph {
namespace io {

enum class OutputFormat {
    VtkXmlUnstructuredGrid,
    VtkXmlPolyData,
    TecplotAscii,
    Cgns,
    // Deprecated source-compatible alias.  It now writes VTK XML
    // MultiBlockData (.vtm) with UnstructuredGrid (.vtu) pieces.
    VtkLegacy = VtkXmlUnstructuredGrid
};

inline std::string lower_format_name(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return value;
}

inline OutputFormat parse_output_format(const std::string& value) {
    const std::string name = lower_format_name(value);
    if (name == "vtk" || name == "vtm" || name == "vtu" ||
        name == "vtk-xml-unstructured" || name == "legacy" ||
        name == "vtk-legacy") {
        return OutputFormat::VtkXmlUnstructuredGrid;
    }
    if (name == "vtp" || name == "vtk-xml" || name == "xml") {
        return OutputFormat::VtkXmlPolyData;
    }
    if (name == "tecplot" || name == "tecplot-ascii" || name == "dat") {
        return OutputFormat::TecplotAscii;
    }
    if (name == "plt") {
        throw std::runtime_error(
            "Tecplot binary .plt is not supported; use output_format = tecplot for ASCII .dat");
    }
    if (name == "cgns") return OutputFormat::Cgns;
    throw std::runtime_error("unknown output_format '" + value +
                             "' (expected vtk, vtp, tecplot or cgns)");
}

inline const char* output_format_name(OutputFormat format) {
    switch (format) {
    case OutputFormat::VtkXmlUnstructuredGrid: return "vtk";
    case OutputFormat::VtkXmlPolyData: return "vtp";
    case OutputFormat::TecplotAscii: return "tecplot";
    case OutputFormat::Cgns: return "cgns";
    }
    return "unknown";
}

inline const char* output_format_extension(OutputFormat format) {
    switch (format) {
    case OutputFormat::VtkXmlUnstructuredGrid: return ".vtm";
    case OutputFormat::VtkXmlPolyData: return ".vtp";
    case OutputFormat::TecplotAscii: return ".dat";
    case OutputFormat::Cgns: return ".cgns";
    }
    return ".dat";
}

} // namespace io
} // namespace sph
