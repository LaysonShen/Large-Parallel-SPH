cmake_minimum_required(VERSION 3.20)

project(LargeParallelSPH
    VERSION 0.1.0
    DESCRIPTION "Lightweight, modular, backend-portable meshless SPH solver"
    LANGUAGES CXX)

option(SPH_WITH_KOKKOS "Use the Kokkos backend when Kokkos is available" ON)
option(SPH_BUILD_TESTS "Build the test suite" ON)
option(SPH_BUILD_EXAMPLES "Install example configuration files" ON)

# C++14 is the project baseline. If Kokkos is enabled, its imported target may
# raise the requirement for the targets that link it (Kokkos 4 requires C++17).
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(sph_core INTERFACE)
add_library(sph::core ALIAS sph_core)

target_include_directories(sph_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

target_compile_features(sph_core INTERFACE cxx_std_14)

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

add_executable(sph-sim src/main.cpp)
target_link_libraries(sph-sim PRIVATE sph_core)

if(SPH_BUILD_TESTS)
    enable_testing()
    add_executable(sph-tests tests/test_main.cpp)
    target_link_libraries(sph-tests PRIVATE sph_core)
    add_test(NAME sph-tests COMMAND sph-tests)
endif()

if(SPH_BUILD_EXAMPLES)
    # Examples are plain files, nothing to compile; keep them visible in IDEs.
    target_sources(sph-sim PRIVATE examples/dam_break.cfg)
endif()

