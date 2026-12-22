#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/comm/serial_comm.hpp"
#include "sph/comm/slab_decomposition.hpp"
#include "sph/comm/slab_particle_migration.hpp"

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

using Backend = sph::backend::SerialBackend;
using ParticleSet = sph::ParticleSet<Backend>;
using Index = sph::Index;
using Real = sph::Real;
using Size = sph::Size;
using Vec3 = sph::Vec3;

// Echoes every outgoing byte payload back as incoming data.  This lets a
// single-process test exercise count exchange, payload packing, unpacking and
// the deterministic append order without a real second process.
class EchoComm final : public sph::comm::Comm {
public:
    EchoComm(int rank, int size) : rank_(rank), size_(size) {}

    int rank() const override { return rank_; }
    int size() const override { return size_; }

    void barrier() const override {}
    void abort(int) const override {}

    Real allreduce_sum(Real value) const override { return value; }
    Real allreduce_max(Real value) const override { return value; }
    void bcast(Real&) const override {}

    void send_recv(const void* send_data, int send_count, int dest,
                   int send_tag, void* recv_data, int recv_count,
                   int source, int recv_tag) const override {
        (void)dest;
        (void)send_tag;
        (void)source;
        (void)recv_tag;
        if (recv_count < send_count) {
            throw std::runtime_error("EchoComm receive buffer is too small");
        }
        if (send_count > 0) {
            std::memcpy(recv_data, send_data, static_cast<std::size_t>(send_count));
        }
    }

private:
    int rank_;
    int size_;
};

struct Record {
    Vec3 position;
    Vec3 velocity;
    Vec3 acceleration;
    Real mass;
    Real density;
    Real pressure;
    Index material;
};

ParticleSet make_particles(const std::vector<Real>& x_values) {
    ParticleSet particles;
    particles.resize(x_values.size());
    for (Size i = 0; i < x_values.size(); ++i) {
        const Real x = x_values[i];
        particles.position[i] = Vec3(x, Real(2) * x, -x);
        particles.velocity[i] = Vec3(x + Real(1), x + Real(2), x + Real(3));
        particles.acceleration[i] = Vec3(-x, Real(-2) * x, Real(-3) * x);
        particles.mass[i] = Real(10) + x;
        particles.density[i] = Real(20) + x;
        particles.pressure[i] = Real(30) + x;
        particles.material[i] = static_cast<Index>(i % 2);
    }
    return particles;
}

Record capture(const ParticleSet& particles, Size i) {
    Record record;
    record.position = particles.position[i];
    record.velocity = particles.velocity[i];
    record.acceleration = particles.acceleration[i];
    record.mass = particles.mass[i];
    record.density = particles.density[i];
    record.pressure = particles.pressure[i];
    record.material = particles.material[i];
    return record;
}

std::vector<Record> capture_all(const ParticleSet& particles) {
    std::vector<Record> records;
    records.reserve(particles.size());
    for (Size i = 0; i < particles.size(); ++i) records.push_back(capture(particles, i));
    return records;
}

void expect_same(const Record& actual, const Record& expected) {
    CHECK_NEAR(actual.position.x, expected.position.x, 1e-12);
    CHECK_NEAR(actual.position.y, expected.position.y, 1e-12);
    CHECK_NEAR(actual.position.z, expected.position.z, 1e-12);
    CHECK_NEAR(actual.velocity.x, expected.velocity.x, 1e-12);
    CHECK_NEAR(actual.velocity.y, expected.velocity.y, 1e-12);
    CHECK_NEAR(actual.velocity.z, expected.velocity.z, 1e-12);
    CHECK_NEAR(actual.acceleration.x, expected.acceleration.x, 1e-12);
    CHECK_NEAR(actual.acceleration.y, expected.acceleration.y, 1e-12);
    CHECK_NEAR(actual.acceleration.z, expected.acceleration.z, 1e-12);
    CHECK_NEAR(actual.mass, expected.mass, 1e-12);
    CHECK_NEAR(actual.density, expected.density, 1e-12);
    CHECK_NEAR(actual.pressure, expected.pressure, 1e-12);
    CHECK(actual.material == expected.material);
}

void test_single_rank_noop() {
    ParticleSet particles = make_particles({Real(0.1), Real(0.5), Real(0.9)});
    const std::vector<Record> before = capture_all(particles);

    sph::comm::SerialComm comm;
    const sph::comm::SlabDecomposition slabs(Real(0), Real(1), 1, true);
    const sph::comm::SlabMigrationStats stats =
        sph::comm::migrate_slab_particles(particles, slabs, comm);

    CHECK(stats.sent_lower == Size(0));
    CHECK(stats.sent_upper == Size(0));
    CHECK(stats.received_lower == Size(0));
    CHECK(stats.received_upper == Size(0));
    CHECK(stats.remaining == Size(3));
    CHECK(particles.size() == Size(3));
    for (Size i = 0; i < particles.size(); ++i) {
        expect_same(capture(particles, i), before[i]);
    }

    ParticleSet empty = make_particles(std::vector<Real>());
    const sph::comm::SlabMigrationStats empty_stats =
        sph::comm::migrate_slab_particles(empty, slabs, comm);
    CHECK(empty.size() == Size(0));
    CHECK(empty_stats.remaining == Size(0));
    CHECK(empty_stats.sent_lower == Size(0));
    CHECK(empty_stats.received_upper == Size(0));
}

void test_domain_edge_without_neighbor_is_retained() {
    ParticleSet particles = make_particles({Real(-0.1), Real(0.0), Real(1.0)});
    const std::vector<Record> before = capture_all(particles);

    sph::comm::SerialComm comm;
    const sph::comm::SlabDecomposition slabs(Real(0), Real(1), 1, false);
    const sph::comm::SlabMigrationStats stats =
        sph::comm::migrate_slab_particles(particles, slabs, comm);

    CHECK(stats.sent_lower == Size(0));
    CHECK(stats.sent_upper == Size(0));
    CHECK(stats.remaining == Size(3));
    for (Size i = 0; i < particles.size(); ++i) {
        expect_same(capture(particles, i), before[i]);
    }
}

void test_boundary_classification_and_conservation() {
    // Rank 1 of 3 owns [1, 2).  x=1 is the inclusive lower boundary and x=2
    // belongs to the upper neighbour.
    EchoComm comm(1, 3);
    const sph::comm::SlabDecomposition slabs(Real(0), Real(3), 3, false);
    ParticleSet particles = make_particles({Real(0.5), Real(1.0), Real(1.5), Real(2.5)});
    const std::vector<Record> before = capture_all(particles);

    const sph::comm::SlabMigrationStats stats =
        sph::comm::migrate_slab_particles(particles, slabs, comm);

    CHECK(stats.sent_lower == Size(1));
    CHECK(stats.sent_upper == Size(1));
    CHECK(stats.received_lower == Size(1));
    CHECK(stats.received_upper == Size(1));
    CHECK(stats.remaining == Size(4));
    CHECK(particles.size() == Size(4));

    // Remaining particles keep their order; incoming data is appended lower
    // first, then upper.
    expect_same(capture(particles, 0), before[1]);
    expect_same(capture(particles, 1), before[2]);
    expect_same(capture(particles, 2), before[0]);
    expect_same(capture(particles, 3), before[3]);
}

void test_periodic_wrap_uses_separate_phase() {
    // Rank 0 of 3 owns [0, 1).  x=-0.1 wraps to the last rank; x=1.0 goes to
    // the ordinary upper neighbour.
    EchoComm comm(0, 3);
    const sph::comm::SlabDecomposition slabs(Real(0), Real(3), 3, true);
    ParticleSet particles = make_particles({Real(-0.1), Real(0.0), Real(0.5), Real(1.0)});
    const std::vector<Record> before = capture_all(particles);

    const sph::comm::SlabMigrationStats stats =
        sph::comm::migrate_slab_particles(particles, slabs, comm);

    CHECK(stats.sent_lower == Size(1));
    CHECK(stats.sent_upper == Size(1));
    CHECK(stats.received_lower == Size(1));
    CHECK(stats.received_upper == Size(1));
    CHECK(stats.remaining == Size(4));

    expect_same(capture(particles, 0), before[1]);
    expect_same(capture(particles, 1), before[2]);
    expect_same(capture(particles, 2), before[0]);
    expect_same(capture(particles, 3), before[3]);
}

void test_two_rank_periodic_combines_same_peer() {
    // With two periodic ranks both neighbours are the same peer, so both
    // outgoing queues must be packed into the one edge exchange.
    EchoComm comm(0, 2);
    const sph::comm::SlabDecomposition slabs(Real(0), Real(2), 2, true);
    ParticleSet particles = make_particles({Real(-0.1), Real(0.5), Real(1.1)});
    const std::vector<Record> before = capture_all(particles);

    const sph::comm::SlabMigrationStats stats =
        sph::comm::migrate_slab_particles(particles, slabs, comm);

    CHECK(stats.sent_lower == Size(1));
    CHECK(stats.sent_upper == Size(1));
    CHECK(stats.received_lower == Size(2));
    CHECK(stats.received_upper == Size(0));
    CHECK(stats.remaining == Size(3));

    expect_same(capture(particles, 0), before[1]);
    expect_same(capture(particles, 1), before[0]);
    expect_same(capture(particles, 2), before[2]);
}

} // namespace

int main() {
    test_single_rank_noop();
    test_domain_edge_without_neighbor_is_retained();
    test_boundary_classification_and_conservation();
    test_periodic_wrap_uses_separate_phase();
    test_two_rank_periodic_combines_same_peer();

    if (failures != 0) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << checks << " checks passed\n";
    return 0;
}
