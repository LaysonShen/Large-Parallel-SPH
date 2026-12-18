#include <cmath>
#include <exception>
#include <iostream>
#include <thread>
#include <vector>

#include "fake_cluster_comm.hpp"
#include "sph/comm/serial_comm.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/comm/slab_load_balance.hpp"
#include "sph/core/domain.hpp"

namespace {

int checks = 0;
int failures = 0;

void check(bool condition, const char* expression, int line) {
    ++checks;
    if (!condition) {
        std::cerr << __FILE__ << ':' << line
                  << " CHECK failed: " << expression << '\n';
        ++failures;
    }
}

} // namespace

#define CHECK(expression) check((expression), #expression, __LINE__)

#define CHECK_NEAR(actual, expected, tolerance)                                  \
    do {                                                                        \
        ++checks;                                                               \
        const double actual_ = static_cast<double>(actual);                      \
        const double expected_ = static_cast<double>(expected);                  \
        if (std::abs(actual_ - expected_) > static_cast<double>(tolerance)) {     \
            std::cerr << __FILE__ << ':' << __LINE__                             \
                      << " CHECK_NEAR failed: " << actual_ << " vs "            \
                      << expected_ << " (tol " << (tolerance) << ")\n";           \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

namespace {

using sph::Domain;
using sph::Real;
using sph::Size;
using sph::Vec3;

Domain make_domain(Real lower, Real upper) {
    return Domain(Vec3(lower, Real(-1), Real(-1)),
                  Vec3(upper, Real(1), Real(1)),
                  sph::Vec3i(0, 0, 0));
}

std::vector<Vec3> positions_x(const std::vector<Real>& x_values) {
    std::vector<Vec3> result;
    result.reserve(x_values.size());
    for (Size i = 0; i < x_values.size(); ++i) {
        result.push_back(Vec3(x_values[i], Real(0), Real(0)));
    }
    return result;
}

struct RankResult {
    std::vector<Real> boundaries;
    std::exception_ptr error;
};

void compute_two_rank(const Domain& domain,
                      const sph::comm::SlabDecomposition& slabs,
                      const std::vector<std::vector<Vec3> >& positions,
                      Size bins,
                      std::vector<RankResult>& results) {
    results.assign(2, RankResult());
    sph::test::FakeCluster cluster(2);

    std::thread rank0([&] {
        try {
            sph::test::FakeComm comm(cluster, 0);
            results[0].boundaries = sph::comm::compute_balanced_slab_boundaries(
                domain, slabs, comm, positions[0], bins);
        } catch (...) {
            results[0].error = std::current_exception();
        }
    });
    std::thread rank1([&] {
        try {
            sph::test::FakeComm comm(cluster, 1);
            results[1].boundaries = sph::comm::compute_balanced_slab_boundaries(
                domain, slabs, comm, positions[1], bins);
        } catch (...) {
            results[1].error = std::current_exception();
        }
    });

    rank0.join();
    rank1.join();
}

void test_single_rank_uniform_noop() {
    const Domain domain = make_domain(Real(0), Real(10));
    const sph::comm::SlabDecomposition slabs(Real(0), Real(10), 1);
    const sph::comm::SerialComm comm;

    std::vector<Real> x;
    for (int i = 0; i < 10; ++i) x.push_back(Real(0.5) + Real(i));

    const std::vector<Real> boundaries =
        sph::comm::compute_balanced_slab_boundaries(
            domain, slabs, comm, positions_x(x), 16);

    CHECK(boundaries.size() == 2);
    if (boundaries.size() == 2) {
        CHECK_NEAR(boundaries[0], Real(0), 1e-12);
        CHECK_NEAR(boundaries[1], Real(10), 1e-12);
    }
}

void test_two_rank_uneven_distribution() {
    const Domain domain = make_domain(Real(0), Real(10));
    const sph::comm::SlabDecomposition slabs(Real(0), Real(10), 2);
    std::vector<std::vector<Vec3> > positions(2);
    positions[0] = positions_x({Real(1), Real(2), Real(3), Real(4), Real(5)});
    positions[1] = positions_x({Real(8)});

    std::vector<RankResult> results;
    compute_two_rank(domain, slabs, positions, 100, results);

    CHECK(!results[0].error);
    CHECK(!results[1].error);
    if (!results[0].error && !results[1].error) {
        const std::vector<Real>& boundaries = results[0].boundaries;
        CHECK(boundaries == results[1].boundaries);
        CHECK(boundaries.size() == 3);
        if (boundaries.size() == 3) {
            CHECK_NEAR(boundaries[0], Real(0), 1e-12);
            CHECK_NEAR(boundaries[2], Real(10), 1e-12);
            // Rank 0 owns most particles, so the equal-count boundary moves
            // left of the uniform midpoint at x = 5.
            CHECK(boundaries[1] > Real(0));
            CHECK(boundaries[1] < Real(5));
            CHECK(boundaries[0] <= boundaries[1]);
            CHECK(boundaries[1] <= boundaries[2]);
        }
    }
}

void test_two_rank_monotone_non_degenerate() {
    const Domain domain = make_domain(Real(0), Real(10));
    const sph::comm::SlabDecomposition slabs(Real(0), Real(10), 2);
    std::vector<std::vector<Vec3> > positions(2);
    positions[0] = positions_x({Real(0), Real(0), Real(0)});
    positions[1] = positions_x({Real(0), Real(0), Real(0)});

    std::vector<RankResult> results;
    compute_two_rank(domain, slabs, positions, 16, results);

    CHECK(!results[0].error);
    CHECK(!results[1].error);
    if (!results[0].error && !results[1].error) {
        const std::vector<Real>& boundaries = results[0].boundaries;
        CHECK(boundaries == results[1].boundaries);
        CHECK(boundaries.size() == 3);
        if (boundaries.size() == 3) {
            CHECK_NEAR(boundaries[0], Real(0), 1e-12);
            CHECK_NEAR(boundaries[2], Real(10), 1e-12);
            CHECK(boundaries[0] <= boundaries[1]);
            CHECK(boundaries[1] <= boundaries[2]);
            CHECK(boundaries[1] > Real(0));
            CHECK(boundaries[1] < Real(10));
        }
    }
}

void test_two_rank_zero_particle_fallback() {
    const Domain domain = make_domain(Real(0), Real(10));
    const sph::comm::SlabDecomposition slabs(Real(0), Real(10), 2);
    std::vector<std::vector<Vec3> > positions(2);

    std::vector<RankResult> results;
    compute_two_rank(domain, slabs, positions, 32, results);

    CHECK(!results[0].error);
    CHECK(!results[1].error);
    if (!results[0].error && !results[1].error) {
        const std::vector<Real>& boundaries = results[0].boundaries;
        CHECK(boundaries == results[1].boundaries);
        CHECK(boundaries.size() == 3);
        if (boundaries.size() == 3) {
            CHECK_NEAR(boundaries[0], Real(0), 1e-12);
            CHECK_NEAR(boundaries[1], Real(5), 1e-12);
            CHECK_NEAR(boundaries[2], Real(10), 1e-12);
        }
    }
}

} // namespace

int main() {
    test_single_rank_uniform_noop();
    test_two_rank_uneven_distribution();
    test_two_rank_monotone_non_degenerate();
    test_two_rank_zero_particle_fallback();

    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
