# FindCGNS.cmake
#
# Locate the CGNS C library and its header.
#
# Result variables:
#   CGNS_FOUND
#   CGNS_INCLUDE_DIRS
#   CGNS_LIBRARIES
#
# Imported target:
#   CGNS::CGNS

find_path(CGNS_INCLUDE_DIR
    NAMES cgnslib.h
    HINTS
        ${CGNS_ROOT}
        $ENV{CGNS_ROOT}
        ${CGNS_DIR}
        $ENV{CGNS_DIR}
    PATH_SUFFIXES
        include
        include/cgns)

find_library(CGNS_LIBRARY
    NAMES cgns
    HINTS
        ${CGNS_ROOT}
        $ENV{CGNS_ROOT}
        ${CGNS_DIR}
        $ENV{CGNS_DIR}
    PATH_SUFFIXES
        lib
        lib64)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CGNS
    REQUIRED_VARS
        CGNS_LIBRARY
        CGNS_INCLUDE_DIR)

if(CGNS_FOUND)
    set(CGNS_INCLUDE_DIRS "${CGNS_INCLUDE_DIR}")
    set(CGNS_LIBRARIES "${CGNS_LIBRARY}")

    if(NOT TARGET CGNS::CGNS)
        add_library(CGNS::CGNS UNKNOWN IMPORTED)
        set_target_properties(CGNS::CGNS PROPERTIES
            IMPORTED_LOCATION "${CGNS_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${CGNS_INCLUDE_DIR}")
    endif()
else()
    set(CGNS_INCLUDE_DIRS "")
    set(CGNS_LIBRARIES "")
endif()

mark_as_advanced(CGNS_INCLUDE_DIR CGNS_LIBRARY)