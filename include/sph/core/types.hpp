#pragma once

#include <cstddef>
#include <cstdint>

namespace sph {

// Particle ids are 32-bit on purpose: they are stored in the neighbour list
// and 64-bit index arithmetic is noticeably slower on GPUs.
using Index = std::int32_t;
using Size = std::size_t;
using Real = double;

constexpr Index invalid_index = Index(-1);

constexpr Index material_fluid = Index(0);
constexpr Index material_boundary = Index(1);

} // namespace sph
