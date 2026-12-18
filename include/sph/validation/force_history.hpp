#pragma once

#include <cmath>
#include <vector>

#include "sph/core/types.hpp"

namespace sph {
namespace validation {

struct ForceSample {
    Real time;
    Real drag;
    Real lift;

    ForceSample() : time(0), drag(0), lift(0) {}
    ForceSample(Real t, Real d, Real l) : time(t), drag(d), lift(l) {}
};

// Time history of boundary force coefficients.  The Strouhal estimate uses
// upward zero crossings of lift, which is robust for a periodic vortex street.
class ForceHistory {
public:
    void clear() { samples_.clear(); }
    void add(Real time, Real drag, Real lift) {
        samples_.push_back(ForceSample(time, drag, lift));
    }
    const std::vector<ForceSample>& samples() const { return samples_; }
    bool empty() const { return samples_.empty(); }

    Real mean_drag() const {
        if (samples_.empty()) return Real(0);
        Real sum = Real(0);
        for (Size i = 0; i < samples_.size(); ++i) sum += samples_[i].drag;
        return sum / static_cast<Real>(samples_.size());
    }

    Real rms_lift() const {
        if (samples_.empty()) return Real(0);
        Real sum = Real(0);
        for (Size i = 0; i < samples_.size(); ++i) {
            sum += samples_[i].lift * samples_[i].lift;
        }
        return std::sqrt(sum / static_cast<Real>(samples_.size()));
    }

    Real dominant_period() const {
        std::vector<Real> crossings;
        for (Size i = 1; i < samples_.size(); ++i) {
            const ForceSample& previous = samples_[i - 1];
            const ForceSample& current = samples_[i];
            if (previous.lift < Real(0) && current.lift >= Real(0)) {
                const Real span = current.time - previous.time;
                if (span > Real(0)) {
                    const Real fraction =
                        -previous.lift / (current.lift - previous.lift);
                    crossings.push_back(previous.time + fraction * span);
                }
            }
        }
        if (crossings.size() < 2) return Real(0);
        Real sum = Real(0);
        for (Size i = 1; i < crossings.size(); ++i) {
            sum += crossings[i] - crossings[i - 1];
        }
        return sum / static_cast<Real>(crossings.size() - 1);
    }

    Real strouhal(Real length, Real speed) const {
        const Real period = dominant_period();
        if (period <= Real(0) || speed <= Real(0)) return Real(0);
        return length / (speed * period);
    }

private:
    std::vector<ForceSample> samples_;
};

} // namespace validation
} // namespace sph
