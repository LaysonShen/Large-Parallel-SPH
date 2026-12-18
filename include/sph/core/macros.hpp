#pragma once

// Portability macros shared by every layer.  The core of the solver is plain
// C++14; only this header knows that a Kokkos build exists.

#if defined(SPH_HAS_KOKKOS)
#include <Kokkos_Macros.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#define SPH_HD KOKKOS_INLINE_FUNCTION
#define SPH_DEVICE_LAMBDA KOKKOS_LAMBDA
#define SPH_SQRT(x) Kokkos::sqrt(x)
#define SPH_POW(x, y) Kokkos::pow((x), (y))
#define SPH_TANH(x) Kokkos::tanh(x)
#define SPH_LOG(x) Kokkos::log(x)
#define SPH_EXP(x) Kokkos::exp(x)
#else
#include <cmath>
#define SPH_HD
#define SPH_DEVICE_LAMBDA [=]
#define SPH_SQRT(x) std::sqrt(x)
#define SPH_POW(x, y) std::pow((x), (y))
#define SPH_TANH(x) std::tanh(x)
#define SPH_LOG(x) std::log(x)
#define SPH_EXP(x) std::exp(x)
#endif
