#pragma once

#include <stdexcept>

namespace sph {
namespace sim {

// output_frequency controls when complete (merged) frames are written:
//   -1  only after all requested steps have completed (the final state)
//    0  disable output (kept for legacy output_interval = 0 configurations)
//   n>0 write after every n completed steps
inline void validate_output_frequency(int frequency) {
    if (frequency < -1) {
        throw std::invalid_argument(
            "output_frequency must be -1, 0 or a positive integer");
    }
}

// completed_steps is the number of solver steps already performed when the
// check is made.  include_initial preserves the legacy output_interval
// convention of writing the initial state at completed_steps == 0.
inline bool output_frame_due(int completed_steps, int total_steps,
                             int frequency, bool include_initial = false) {
    validate_output_frequency(frequency);
    if (frequency == -1) {
        return completed_steps == total_steps;
    }
    if (frequency == 0) {
        return false;
    }
    if (include_initial && completed_steps == 0) {
        return true;
    }
    return completed_steps > 0 && completed_steps % frequency == 0;
}

} // namespace sim
} // namespace sph
