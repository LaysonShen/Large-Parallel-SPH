#pragma once

#include "sph/core/types.hpp"

namespace sph {
namespace time {

// Termination policy for steady and unsteady SPH runs.  The computation
// stops as soon as either the iteration limit or the relative-error limit is
// reached.  For unsteady runs the caller advances one user time step as
// sub_iterations sub-steps and may stop the inner loop on sub_tolerance.
struct TerminationCriteria {
    int max_iterations;
    Real relative_tolerance;
    bool unsteady;
    int sub_iterations;
    Real sub_tolerance;

    TerminationCriteria()
        : max_iterations(0), relative_tolerance(Real(0)), unsteady(false),
          sub_iterations(1), sub_tolerance(Real(0)) {}

    bool enabled() const {
        return max_iterations > 0 || relative_tolerance > Real(0);
    }

    bool reached(int iteration, Real relative_error) const {
        const bool iteration_limit =
            max_iterations > 0 && iteration >= max_iterations;
        const bool error_limit =
            relative_tolerance > Real(0) &&
            relative_error <= relative_tolerance;
        return iteration_limit || error_limit;
    }

    bool sub_reached(Real relative_error) const {
        return sub_tolerance > Real(0) &&
               relative_error <= sub_tolerance;
    }
};

} // namespace time
} // namespace sph