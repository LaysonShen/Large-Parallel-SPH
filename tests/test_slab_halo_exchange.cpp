// Standalone tests for slab halo/ghost exchange.  The harness is intentionally
// minimal so this file can be compiled without the project's test framework.
//
//   cl /nologo /std:c++14 /EHsc /Iinclude tests\test_slab_halo_exchange.cpp

#include <cmath>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/comm/serial_comm.hpp"
#include "sph/comm/slab_halo_exchange.hpp"

namespace {

int checks = 0;
int failures = 0;

} // namespace

#define CHECK(cond)                                                        \
    do {                                                                   \
        ++checks;                                                          \
        if (!(cond)) {                                                     \
            std::cerr << __FILE__ << ':' << __LINE__                        \
                      << " CHECK failed: " #cond "\n";                      \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                               \
    do {                                                                   \
        ++checks;                                                          \
        const double va_ = static_cast<double>(a);                          \
        const double vb_ = static_cast<double>(b);                          \
        if (std::abs(va_ - vb_) > (tol)) {                                  \
            std::cerr << __FILE__ << ':' << __LINE__                        \
                      << " CHECK_NEAR failed: " << va_ << " vs " << vb_     \
                      << " (tol " << (tol) << ")\n";                        \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

namespace {

using B = sph::backend::SerialBackend;
using sph::comm::GhostParticle;

// One particle per x coordinate; every other field is a deterministic function
// of x so a field-copy bug shows up as a mismatch after the exchange.
sph::ParticleSet<B> make_particles(const std::vector<double>& xs) {
    sph::ParticleSet<B> p;
    p.resize(xs.size());
    for (sph::Size i = 0; i < xs.size(); ++i) {
        const double x = xs[i];
        p.position[i] = sph::Vec3(x, 0.5, 0.25);
        p.velocity[i] = sph::Vec3(x, 2.0 * x, 3.0 * x);
        p.acceleration[i] = sph::Vec3(-x, -2.0 * x, -3.0 * x);
        p.mass[i] = 1.0 + x;
        p.density[i] = 2.0 + x;
        p.pressure[i] = 10.0 * (2.0 + x);
        p.material[i] = sph::material_fluid;
    }
    return p;
}

// Records what a rank would send and pretends the peer never answers.  That is
// enough to check packing and phase selection without a second process.
class RecordingComm final : public sph::comm::Comm {
public:
    RecordingComm(int rank, int size) : rank_(rank), size_(size) {}

    int rank() const override { return rank_; }
    int size() const override { return size_; }

    void barrier() const override {}
    void abort(int) const override {}

    sph::Real allreduce_sum(sph::Real value) const override { return value; }
    sph::Real allreduce_max(sph::Real value) const override { return value; }
    void bcast(sph::Real&) const override {}

    void send_recv(const void* send_data, int send_count, int dest,
                   int send_tag, void* recv_data, int recv_count,
                   int source, int recv_tag) const override {
        (void)dest;
        (void)source;
        (void)recv_tag;
        tags.push_back(send_tag);

        // exchange_edge uses tag for the element count and tag + 1 for the
        // payload (the wrap edge uses tag + 2 / tag + 3), so odd tags carry
        // GhostParticle data.
        if ((send_tag % 2) == 1 && send_count > 0) {
            const GhostParticle* ghosts =
                static_cast<const GhostParticle*>(send_data);
            const int count = send_count /
                              static_cast<int>(sizeof(GhostParticle));
            sent_particles.insert(sent_particles.end(), ghosts, ghosts + count);
        }

        if (recv_count > 0 && recv_data) {
            std::memset(recv_data, 0, static_cast<std::size_t>(recv_count));
        }
    }

    mutable std::vector<int> tags;
    mutable std::vector<GhostParticle> sent_particles;

private:
    int rank_;
    int size_;
};

// A tiny in-process MPI: one mailbox per (from, to, tag), blocking on receive.
struct Channel {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<unsigned char> payload;
    bool ready = false;
};

class SimNetwork {
public:
    std::shared_ptr<Channel> channel(int from, int to, int tag) {
        const Key key(from, to, tag);
        std::lock_guard<std::mutex> lock(mutex_);
        std::shared_ptr<Channel>& slot = channels_[key];
        if (!slot) slot.reset(new Channel());
        return slot;
    }

private:
    using Key = std::tuple<int, int, int>;
    std::mutex mutex_;
    std::map<Key, std::shared_ptr<Channel>> channels_;
};

class SimComm final : public sph::comm::Comm {
public:
    SimComm(SimNetwork& network, int rank, int size)
        : network_(network), rank_(rank), size_(size) {}

    int rank() const override { return rank_; }
    int size() const override { return size_; }

    void barrier() const override {}
    void abort(int) const override {}

    sph::Real allreduce_sum(sph::Real value) const override { return value; }
    sph::Real allreduce_max(sph::Real value) const override { return value; }
    void bcast(sph::Real&) const override {}

    void send_recv(const void* send_data, int send_count, int dest,
                   int send_tag, void* recv_data, int recv_count,
                   int source, int recv_tag) const override {
        {
            std::shared_ptr<Channel> out = network_.channel(rank_, dest, send_tag);
            std::lock_guard<std::mutex> lock(out->mutex);
            const unsigned char* bytes =
                static_cast<const unsigned char*>(send_data);
            out->payload.assign(bytes, bytes + send_count);
            out->ready = true;
            out->cv.notify_all();
        }
        {
            std::shared_ptr<Channel> in =
                network_.channel(source, rank_, recv_tag);
            std::unique_lock<std::mutex> lock(in->mutex);
            in->cv.wait(lock, [&in] { return in->ready; });
            const std::size_t requested =
                static_cast<std::size_t>(recv_count);
            const std::size_t n = requested < in->payload.size()
                                      ? requested
                                      : in->payload.size();
            if (n > 0 && recv_data) {
                std::memcpy(recv_data, in->payload.data(), n);
            }
            in->ready = false;
            in->payload.clear();
        }
    }

private:
    SimNetwork& network_;
    int rank_;
    int size_;
};

const GhostParticle* find_by_x(const std::vector<GhostParticle>& ghosts,
                               double x, double tol = 1e-12) {
    for (std::size_t i = 0; i < ghosts.size(); ++i) {
        if (std::abs(ghosts[i].position.x - x) <= tol) return &ghosts[i];
    }
    return nullptr;
}

void test_single_rank_noop() {
    sph::comm::SerialComm comm;
    const sph::ParticleSet<B> p = make_particles({0.1, 0.5, 0.9});

    const sph::comm::SlabDecomposition slabs(0.0, 1.0, 1, false);
    CHECK(sph::comm::exchange_slab_halo(p, slabs, comm, 0.2).empty());

    const sph::comm::SlabDecomposition periodic(0.0, 1.0, 1, true);
    CHECK(sph::comm::exchange_slab_halo(p, periodic, comm, 0.2).empty());
}

void test_edge_phase_selection() {
    // Edge (i, i+1) runs in phase min(i, i+1) % 2.
    CHECK(sph::comm::slab_edge_phase(0, 1, 0));
    CHECK(!sph::comm::slab_edge_phase(0, 1, 1));
    CHECK(sph::comm::slab_edge_phase(1, 0, 0));
    CHECK(sph::comm::slab_edge_phase(1, 2, 1));
    CHECK(!sph::comm::slab_edge_phase(1, 2, 0));
    CHECK(sph::comm::slab_edge_phase(2, 1, 1));

    // No peer or self is never an exchange.
    CHECK(!sph::comm::slab_edge_phase(0, -1, 0));
    CHECK(!sph::comm::slab_edge_phase(0, 0, 0));

    // At most one *normal* edge per rank per phase, otherwise a rank would
    // have to talk to two peers at once and the pairwise exchange would
    // deadlock.
    for (int rank = 0; rank < 4; ++rank) {
        for (int phase = 0; phase < 2; ++phase) {
            int count = 0;
            if (rank > 0 && sph::comm::slab_edge_phase(rank, rank - 1, phase)) {
                ++count;
            }
            if (rank + 1 < 4 &&
                sph::comm::slab_edge_phase(rank, rank + 1, phase)) {
                ++count;
            }
            CHECK(count <= 1);
        }
    }

    // The wrap edge (0, 3) would share phase 0 with rank 0's normal upper
    // edge (0, 1); that is exactly why it is exchanged in a separate phase.
    CHECK(sph::comm::slab_edge_phase(0, 3, 0));
    CHECK(sph::comm::slab_edge_phase(0, 1, 0));
}

void test_packing_selection() {
    const double halo = 0.2;

    // Rank 0 of 2, non-periodic: only the upper halo exists.
    {
        RecordingComm comm(0, 2);
        const sph::comm::SlabDecomposition slabs(0.0, 2.0, 2, false);
        const sph::ParticleSet<B> p = make_particles({0.05, 0.5, 0.95});
        sph::comm::exchange_slab_halo(p, slabs, comm, halo);

        CHECK(comm.sent_particles.size() == 1);
        if (comm.sent_particles.size() == 1) {
            CHECK_NEAR(comm.sent_particles[0].position.x, 0.95, 1e-12);
            CHECK(comm.sent_particles[0].owner_rank == 0);
            CHECK_NEAR(comm.sent_particles[0].density, 2.95, 1e-12);
            CHECK_NEAR(comm.sent_particles[0].pressure, 29.5, 1e-12);
        }
        CHECK(comm.tags == std::vector<int>({100, 101}));
    }

    // Rank 1 of 2, non-periodic: only the lower halo exists.
    {
        RecordingComm comm(1, 2);
        const sph::comm::SlabDecomposition slabs(0.0, 2.0, 2, false);
        const sph::ParticleSet<B> p = make_particles({1.05, 1.5, 1.95});
        sph::comm::exchange_slab_halo(p, slabs, comm, halo);

        CHECK(comm.sent_particles.size() == 1);
        if (comm.sent_particles.size() == 1) {
            CHECK_NEAR(comm.sent_particles[0].position.x, 1.05, 1e-12);
            CHECK(comm.sent_particles[0].owner_rank == 1);
        }
        CHECK(comm.tags == std::vector<int>({100, 101}));
    }

    // Rank 1 of 3: lower edge in phase 0, upper edge in phase 1.
    {
        RecordingComm comm(1, 3);
        const sph::comm::SlabDecomposition slabs(0.0, 3.0, 3, false);
        const sph::ParticleSet<B> p = make_particles({1.05, 1.5, 1.95});
        sph::comm::exchange_slab_halo(p, slabs, comm, halo);

        CHECK(comm.sent_particles.size() == 2);
        if (comm.sent_particles.size() == 2) {
            CHECK_NEAR(comm.sent_particles[0].position.x, 1.05, 1e-12);
            CHECK_NEAR(comm.sent_particles[1].position.x, 1.95, 1e-12);
        }
        CHECK(comm.tags == std::vector<int>({100, 101, 100, 101}));
    }

    // Rank 0 of 4, periodic: normal upper edge first, then the wrap edge on
    // separate tags (102/103), never mixed with the normal edge.
    {
        RecordingComm comm(0, 4);
        const sph::comm::SlabDecomposition slabs(0.0, 4.0, 4, true);
        const sph::ParticleSet<B> p = make_particles({0.05, 0.5, 0.95});
        sph::comm::exchange_slab_halo(p, slabs, comm, halo);

        CHECK(comm.sent_particles.size() == 2);
        if (comm.sent_particles.size() == 2) {
            CHECK_NEAR(comm.sent_particles[0].position.x, 0.95, 1e-12);
            CHECK_NEAR(comm.sent_particles[1].position.x, 0.05, 1e-12);
        }
        CHECK(comm.tags == std::vector<int>({100, 101, 102, 103}));
    }
}

void test_two_rank_exchange() {
    SimNetwork network;
    const sph::comm::SlabDecomposition slabs(0.0, 2.0, 2, false);
    const sph::ParticleSet<B> p0 = make_particles({0.05, 0.5, 0.95});
    const sph::ParticleSet<B> p1 = make_particles({1.05, 1.5, 1.95});

    std::vector<GhostParticle> g0;
    std::vector<GhostParticle> g1;
    std::thread t0([&] {
        SimComm comm(network, 0, 2);
        g0 = sph::comm::exchange_slab_halo(p0, slabs, comm, 0.2);
    });
    std::thread t1([&] {
        SimComm comm(network, 1, 2);
        g1 = sph::comm::exchange_slab_halo(p1, slabs, comm, 0.2);
    });
    t0.join();
    t1.join();

    CHECK(g0.size() == 1);
    if (g0.size() == 1) {
        CHECK_NEAR(g0[0].position.x, 1.05, 1e-12);
        CHECK(g0[0].owner_rank == 1);
        CHECK_NEAR(g0[0].density, 3.05, 1e-12);
        CHECK_NEAR(g0[0].mass, 2.05, 1e-12);
        CHECK(g0[0].material == sph::material_fluid);
    }

    CHECK(g1.size() == 1);
    if (g1.size() == 1) {
        CHECK_NEAR(g1[0].position.x, 0.95, 1e-12);
        CHECK(g1[0].owner_rank == 0);
        CHECK_NEAR(g1[0].density, 2.95, 1e-12);
    }
}

void test_periodic_wrap_exchange() {
    SimNetwork network;
    const sph::comm::SlabDecomposition slabs(0.0, 2.0, 2, true);
    const sph::ParticleSet<B> p0 = make_particles({0.05, 0.5, 0.95});
    const sph::ParticleSet<B> p1 = make_particles({1.05, 1.5, 1.95});

    std::vector<GhostParticle> g0;
    std::vector<GhostParticle> g1;
    std::thread t0([&] {
        SimComm comm(network, 0, 2);
        g0 = sph::comm::exchange_slab_halo(p0, slabs, comm, 0.2);
    });
    std::thread t1([&] {
        SimComm comm(network, 1, 2);
        g1 = sph::comm::exchange_slab_halo(p1, slabs, comm, 0.2);
    });
    t0.join();
    t1.join();

    // Rank 0 receives the normal lower halo of rank 1 (1.05) and the wrapped
    // upper halo of rank 1 (1.95).
    CHECK(g0.size() == 2);
    const GhostParticle* r0_normal = find_by_x(g0, 1.05);
    const GhostParticle* r0_wrap = find_by_x(g0, 1.95);
    CHECK(r0_normal != nullptr);
    CHECK(r0_wrap != nullptr);
    if (r0_normal) CHECK(r0_normal->owner_rank == 1);
    if (r0_wrap) CHECK(r0_wrap->owner_rank == 1);

    // Rank 1 receives the normal upper halo of rank 0 (0.95) and the wrapped
    // lower halo of rank 0 (0.05).
    CHECK(g1.size() == 2);
    const GhostParticle* r1_normal = find_by_x(g1, 0.95);
    const GhostParticle* r1_wrap = find_by_x(g1, 0.05);
    CHECK(r1_normal != nullptr);
    CHECK(r1_wrap != nullptr);
    if (r1_normal) CHECK(r1_normal->owner_rank == 0);
    if (r1_wrap) CHECK(r1_wrap->owner_rank == 0);
}

} // namespace

int main() {
    test_single_rank_noop();
    test_edge_phase_selection();
    test_packing_selection();
    test_two_rank_exchange();
    test_periodic_wrap_exchange();

    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
