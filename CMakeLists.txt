cmake_minimum_required(VERSION 3.20)

project(LargeParallelSPH
    VERSION 0.1.0
    DESCRIPTION "Lightweight, modular, backend-portable meshless SPH solver"
    LANGUAGES CXX)

option(SPH_WITH_KOKKOS "Use the Kokkos backend when Kokkos is available" ON)
option(SPH_BUILD_TESTS "Build the test suite" ON)
option(SPH_BUILD_EXAMPLES "Install example configuration files" ON)
option(SPH_WITH_MPI "Enable the MPI communication layer when MPI is available" OFF)
option(SPH_WITH_CGNS "Enable CGNS output when CGNS is available" OFF)
option(SPH_WITH_EIGEN "Enable Eigen sparse linear algebra when Eigen is available" ON)

# C++14 is the project baseline. If Kokkos is enabled, its imported target may
# raise the requirement for the targets that link it (Kokkos 4 requires C++17).
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Workspace-local dependency installs (created by the install helper scripts).
# These are intentionally untracked; if present, CMake finds them without the
# caller having to pass CMAKE_PREFIX_PATH.
set(SPH_DEPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.deps"
    CACHE PATH "Workspace-local dependency install root")
if(EXISTS "${SPH_DEPS_DIR}/kokkos/install")
    list(APPEND CMAKE_PREFIX_PATH "${SPH_DEPS_DIR}/kokkos/install")
endif()
# Prefer the CGNS 3.0 tree; fall back to an unversioned install.
if(EXISTS "${SPH_DEPS_DIR}/cgns-3.0/install")
    list(APPEND CMAKE_PREFIX_PATH "${SPH_DEPS_DIR}/cgns-3.0/install")
elseif(EXISTS "${SPH_DEPS_DIR}/cgns/install")
    list(APPEND CMAKE_PREFIX_PATH "${SPH_DEPS_DIR}/cgns/install")
endif()

# Platform MPI:
#   Windows -> MS-MPI (SDK in .deps/msmpi/install)
#   Linux   -> Open MPI 3.1 (build tree in .deps/openmpi-3.1/install)
if(WIN32)
    if(EXISTS "${SPH_DEPS_DIR}/msmpi/install/Bin")
        list(APPEND CMAKE_PROGRAM_PATH "${SPH_DEPS_DIR}/msmpi/install/Bin")
    endif()
else()
    if(EXISTS "${SPH_DEPS_DIR}/openmpi-3.1/install")
        list(APPEND CMAKE_PREFIX_PATH "${SPH_DEPS_DIR}/openmpi-3.1/install")
        list(APPEND CMAKE_PROGRAM_PATH "${SPH_DEPS_DIR}/openmpi-3.1/install/bin")
    endif()
endif()

add_library(sph_core INTERFACE)
add_library(sph::core ALIAS sph_core)

target_include_directories(sph_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

target_compile_features(sph_core INTERFACE cxx_std_14)

set(SPH_EIGEN_FOUND OFF)
if(SPH_WITH_EIGEN)
    find_package(Eigen3 3.3 QUIET NO_MODULE)
    if(TARGET Eigen3::Eigen)
        target_link_libraries(sph_core INTERFACE Eigen3::Eigen)
        set(SPH_EIGEN_FOUND ON)
    elseif(EXISTS "${SPH_DEPS_DIR}/eigen/src/Eigen/Dense")
        target_include_directories(sph_core INTERFACE "${SPH_DEPS_DIR}/eigen/src")
        set(SPH_EIGEN_FOUND ON)
    endif()
    if(SPH_EIGEN_FOUND)
        message(STATUS "Eigen found: enabling sparse linear algebra")
        target_compile_definitions(sph_core INTERFACE SPH_HAS_EIGEN)
    else()
        message(STATUS "Eigen not found: sparse linear algebra disabled")
    endif()
endif()

if(MSVC)
    target_compile_options(sph_core INTERFACE /utf-8)
    # /permissive- exists from VS2017 15.5 onwards; keep older VS2017 usable.
    if(MSVC_VERSION GREATER_EQUAL 1912)
        target_compile_options(sph_core INTERFACE /permissive-)
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(sph_core INTERFACE -Wall -Wextra)
endif()

if(SPH_WITH_KOKKOS)
    find_package(Kokkos QUIET)
    if(Kokkos_FOUND)
        message(STATUS "Kokkos found: enabling the Kokkos backend")
        target_link_libraries(sph_core INTERFACE Kokkos::kokkos)
        target_compile_definitions(sph_core INTERFACE SPH_HAS_KOKKOS)
    else()
        message(STATUS "Kokkos not found: building the serial backend only")
    endif()
endif()

if(SPH_WITH_MPI)
    if(WIN32)
        set(SPH_MSMPI_ROOT "${SPH_DEPS_DIR}/msmpi/install"
            CACHE PATH "Workspace-local MS-MPI SDK/runtime root")
        set(SPH_MSMPI_SDK_ROOT "C:/Program Files (x86)/Microsoft SDKs/MPI"
            CACHE PATH "Installed MS-MPI SDK root")
        set(_sph_msmpi_root "")
        if(EXISTS "${SPH_MSMPI_ROOT}/Include")
            set(_sph_msmpi_root "${SPH_MSMPI_ROOT}")
        elseif(EXISTS "${SPH_MSMPI_SDK_ROOT}/Include")
            set(_sph_msmpi_root "${SPH_MSMPI_SDK_ROOT}")
        endif()
        if(_sph_msmpi_root)
            if(NOT DEFINED ENV{MSMPI_INC})
                set(ENV{MSMPI_INC} "${_sph_msmpi_root}/Include")
            endif()
            if(EXISTS "${_sph_msmpi_root}/Lib/x64" AND NOT DEFINED ENV{MSMPI_LIB64})
                set(ENV{MSMPI_LIB64} "${_sph_msmpi_root}/Lib/x64")
            endif()
            if(EXISTS "${_sph_msmpi_root}/Bin")
                list(APPEND CMAKE_PROGRAM_PATH "${_sph_msmpi_root}/Bin")
            endif()
        endif()
        unset(_sph_msmpi_root)
    endif()

    find_package(MPI QUIET COMPONENTS CXX)
    if(MPI_CXX_FOUND)
        if(WIN32)
            message(STATUS "MPI found (Windows/MS-MPI): enabling the MPI communication layer")
        else()
            message(STATUS "MPI found (Linux/Open MPI): enabling the MPI communication layer")
            if(MPI_CXX_VERSION AND NOT MPI_CXX_VERSION MATCHES "^3\\.1")
                message(WARNING "Open MPI 3.1 is the supported Linux baseline; found ${MPI_CXX_VERSION}")
            endif()
        endif()
        target_link_libraries(sph_core INTERFACE MPI::MPI_CXX)
        target_compile_definitions(sph_core INTERFACE SPH_HAS_MPI)
    else()
        message(STATUS "MPI not found: MPI communication layer disabled")
    endif()
endif()

if(SPH_WITH_CGNS)
    find_package(CGNS QUIET)
    if(CGNS_FOUND)
        message(STATUS "CGNS found: enabling CGNS output")
        target_link_libraries(sph_core INTERFACE CGNS::CGNS)
        target_compile_definitions(sph_core INTERFACE SPH_HAS_CGNS)
    else()
        message(STATUS "CGNS not found: CGNS output disabled")
    endif()
endif()

add_executable(sph-sim src/main.cpp)
target_link_libraries(sph-sim PRIVATE sph_core)

if(SPH_BUILD_TESTS)
    enable_testing()
    add_executable(sph-tests tests/test_main.cpp)
    target_link_libraries(sph-tests PRIVATE sph_core)
    add_test(NAME sph-tests COMMAND sph-tests)

    add_executable(sph-io-tests tests/test_io_writers.cpp)
    target_link_libraries(sph-io-tests PRIVATE sph_core)
    add_test(NAME sph-io-tests COMMAND sph-io-tests)

    add_executable(sph-halo-tests tests/test_slab_halo_exchange.cpp)
    target_link_libraries(sph-halo-tests PRIVATE sph_core)
    add_test(NAME sph-halo-tests COMMAND sph-halo-tests)

    add_executable(sph-migration-tests tests/test_slab_particle_migration.cpp)
    target_link_libraries(sph-migration-tests PRIVATE sph_core)
    add_test(NAME sph-migration-tests COMMAND sph-migration-tests)

    find_package(Threads REQUIRED)

    add_executable(sph-fake-comm-tests tests/test_fake_cluster_comm.cpp)
    target_include_directories(sph-fake-comm-tests PRIVATE tests/support)
    target_link_libraries(sph-fake-comm-tests PRIVATE sph_core Threads::Threads)
    add_test(NAME sph-fake-comm-tests COMMAND sph-fake-comm-tests)

    add_executable(sph-distributed-step-tests tests/test_distributed_step.cpp)
    target_include_directories(sph-distributed-step-tests PRIVATE tests/support)
    target_link_libraries(sph-distributed-step-tests PRIVATE sph_core Threads::Threads)
    add_test(NAME sph-distributed-step-tests COMMAND sph-distributed-step-tests)

    add_executable(sph-checkpoint-tests tests/test_checkpoint.cpp)
    target_link_libraries(sph-checkpoint-tests PRIVATE sph_core)
    add_test(NAME sph-checkpoint-tests COMMAND sph-checkpoint-tests)

    add_executable(sph-load-balance-tests tests/test_slab_load_balance.cpp)
    target_include_directories(sph-load-balance-tests PRIVATE tests/support)
    target_link_libraries(sph-load-balance-tests PRIVATE sph_core Threads::Threads)
    add_test(NAME sph-load-balance-tests COMMAND sph-load-balance-tests)
    if(SPH_EIGEN_FOUND)
        add_executable(sph-linalg-tests tests/test_linalg.cpp)
        target_link_libraries(sph-linalg-tests PRIVATE sph_core)
        add_test(NAME sph-linalg-tests COMMAND sph-linalg-tests)

        add_executable(sph-distributed-linalg-tests tests/test_distributed_linalg.cpp)
        target_include_directories(sph-distributed-linalg-tests PRIVATE tests/support)
        target_link_libraries(sph-distributed-linalg-tests PRIVATE sph_core Threads::Threads)
        add_test(NAME sph-distributed-linalg-tests COMMAND sph-distributed-linalg-tests)
    endif()

    add_executable(sph-p1-model-tests tests/test_p1_models.cpp)
    target_link_libraries(sph-p1-model-tests PRIVATE sph_core)
    add_test(NAME sph-p1-model-tests COMMAND sph-p1-model-tests)

    add_executable(sph-cfd-validation-tests tests/test_cfd_validation.cpp)
    target_link_libraries(sph-cfd-validation-tests PRIVATE sph_core)
    add_test(NAME sph-cfd-validation-tests COMMAND sph-cfd-validation-tests)
    add_executable(sph-panel-benchmark tests/benchmark_panel.cpp)
    target_link_libraries(sph-panel-benchmark PRIVATE sph_core)
    add_executable(sph-lbm-benchmark tests/benchmark_lbm.cpp)
    target_link_libraries(sph-lbm-benchmark PRIVATE sph_core)
    add_executable(sph-flow-benchmark tests/benchmark_flow.cpp)
    target_link_libraries(sph-flow-benchmark PRIVATE sph_core)
endif()

if(SPH_BUILD_EXAMPLES)
    # Examples are plain files, nothing to compile; keep them visible in IDEs.
    target_sources(sph-sim PRIVATE examples/dam_break.cfg examples/dam_break_3d.cfg examples/sphere_obstacle_3d.cfg examples/cylinder_flow.cfg examples/naca0012_flow.cfg)
endif()
