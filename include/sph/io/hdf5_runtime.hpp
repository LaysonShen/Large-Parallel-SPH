#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryA(const char*);
extern "C" __declspec(dllimport) void* __stdcall GetProcAddress(void*, const char*);
#else
#include <dlfcn.h>
#endif

namespace sph {
namespace io {
namespace hdf5 {

using hid_t = long long;
using herr_t = int;
using hsize_t = unsigned long long;

constexpr hid_t default_properties = 0;
constexpr unsigned read_only = 0;
constexpr int object_dataset = 5;
constexpr int object_group = 2;

// Minimal runtime binding to the HDF5 C API.  The library is loaded from an
// explicit path or from the platform search path, so builds without HDF5
// headers can still read HDF5-based CGNS files when the DLL/so is available.
class Runtime {
public:
    using H5Fopen = hid_t (*)(const char*, unsigned, hid_t);
    using H5Fclose = herr_t (*)(hid_t);
    using H5Oopen = hid_t (*)(hid_t, const char*, hid_t);
    using H5Oclose = herr_t (*)(hid_t);
    using H5Iget_type = int (*)(hid_t);
    using H5Dget_space = hid_t (*)(hid_t);
    using H5Sget_simple_extent_ndims = int (*)(hid_t);
    using H5Sget_simple_extent_dims = int (*)(hid_t, hsize_t*, hsize_t*);
    using H5Sclose = herr_t (*)(hid_t);
    using H5Dget_type = hid_t (*)(hid_t);
    using H5Tget_class = int (*)(hid_t);
    using H5Tget_size = std::size_t (*)(hid_t);
    using H5Tclose = herr_t (*)(hid_t);
    using H5Dread = herr_t (*)(hid_t, hid_t, hid_t, hid_t, hid_t, void*);
    using H5Lget_name_by_idx = long long (*)(hid_t, const char*, int, int, hsize_t,
                                             char*, std::size_t, hid_t);
    using H5Eset_auto2 = herr_t (*)(hid_t, void*, void*);

    H5Fopen Fopen = nullptr;
    H5Fclose Fclose = nullptr;
    H5Oopen Oopen = nullptr;
    H5Oclose Oclose = nullptr;
    H5Iget_type Iget_type = nullptr;
    H5Dget_space Dget_space = nullptr;
    H5Sget_simple_extent_ndims Sget_ndims = nullptr;
    H5Sget_simple_extent_dims Sget_dims = nullptr;
    H5Sclose Sclose = nullptr;
    H5Dget_type Dget_type = nullptr;
    H5Tget_class Tget_class = nullptr;
    H5Tget_size Tget_size = nullptr;
    H5Tclose Tclose = nullptr;
    H5Dread Dread = nullptr;
    H5Lget_name_by_idx Lget_name = nullptr;
    H5Eset_auto2 Eset_auto = nullptr;

    static Runtime& instance() {
        static Runtime runtime;
        return runtime;
    }

    bool loaded() const { return handle_ != nullptr; }

    void load(const std::string& library_path = std::string()) {
        if (loaded()) return;
        const std::string path = library_path.empty() ? default_library_name()
                                                      : library_path;
#if defined(_WIN32)
        handle_ = static_cast<void*>(LoadLibraryA(path.c_str()));
#else
        handle_ = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
#endif
        if (!handle_) {
            throw std::runtime_error("cannot load HDF5 library: " + path);
        }
        Fopen = reinterpret_cast<H5Fopen>(symbol("H5Fopen"));
        Fclose = reinterpret_cast<H5Fclose>(symbol("H5Fclose"));
        Oopen = reinterpret_cast<H5Oopen>(symbol("H5Oopen"));
        Oclose = reinterpret_cast<H5Oclose>(symbol("H5Oclose"));
        Iget_type = reinterpret_cast<H5Iget_type>(symbol("H5Iget_type"));
        Dget_space = reinterpret_cast<H5Dget_space>(symbol("H5Dget_space"));
        Sget_ndims = reinterpret_cast<H5Sget_simple_extent_ndims>(
            symbol("H5Sget_simple_extent_ndims"));
        Sget_dims = reinterpret_cast<H5Sget_simple_extent_dims>(
            symbol("H5Sget_simple_extent_dims"));
        Sclose = reinterpret_cast<H5Sclose>(symbol("H5Sclose"));
        Dget_type = reinterpret_cast<H5Dget_type>(symbol("H5Dget_type"));
        Tget_class = reinterpret_cast<H5Tget_class>(symbol("H5Tget_class"));
        Tget_size = reinterpret_cast<H5Tget_size>(symbol("H5Tget_size"));
        Tclose = reinterpret_cast<H5Tclose>(symbol("H5Tclose"));
        Dread = reinterpret_cast<H5Dread>(symbol("H5Dread"));
        Lget_name = reinterpret_cast<H5Lget_name_by_idx>(
            symbol("H5Lget_name_by_idx"));
        Eset_auto = reinterpret_cast<H5Eset_auto2>(symbol("H5Eset_auto2"));
        if (Eset_auto) Eset_auto(0, nullptr, nullptr);
    }

private:
    static const char* default_library_name() {
#if defined(_WIN32)
        return "hdf5.dll";
#else
        return "libhdf5.so";
#endif
    }

    void* symbol(const char* name) const {
#if defined(_WIN32)
        void* value = reinterpret_cast<void*>(
            GetProcAddress(handle_, name));
#else
        void* value = dlsym(handle_, name);
#endif
        if (!value) {
            throw std::runtime_error(std::string("HDF5 symbol not found: ") +
                                     name);
        }
        return value;
    }

    void* handle_ = nullptr;
};

} // namespace hdf5
} // namespace io
} // namespace sph
