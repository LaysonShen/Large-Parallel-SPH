#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <thread>
#include <vector>

#include "support/fake_cluster_comm.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                \
    do {                                                                \
        if (!(condition)) {                                             \
            std::cerr << __FILE__ << ':' << __LINE__                     \
                      << " CHECK failed: " #condition "\n";              \
            ++failures;                                                \
        }                                                               \
    } while (0)

#define CHECK_NEAR(actual, expected, tolerance)                         \
    do {                                                                \
        const double actual_ = (actual);                                 \
        const double expected_ = (expected);                             \
        if (std::abs(actual_ - expected_) > (tolerance)) {               \
            std::cerr << __FILE__ << ':' << __LINE__                     \
                      << " CHECK_NEAR failed: " << actual_ << " vs "     \
                      << expected_ << "\n";                            \
            ++failures;                                                \
        }                                                               \
    } while (0)

void run_ranks(int count,
               const std::function<void(sph::test::FakeComm&)>& body) {
    const std::shared_ptr<sph::test::FakeCluster> cluster(
        new sph::test::FakeCluster(count));
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(count));
    threads.reserve(static_cast<std::size_t>(count));
    for (int rank = 0; rank < count; ++rank) {
        threads.push_back(std::thread([&, rank]() {
            try {
                sph::test::FakeComm comm(cluster, rank);
                body(comm);
            } catch (...) {
                errors[static_cast<std::size_t>(rank)] =
                    std::current_exception();
            }
        }));
    }
    for (std::size_t i = 0; i < threads.size(); ++i) {
        threads[i].join();
    }
    for (std::size_t i = 0; i < errors.size(); ++i) {
        if (errors[i]) {
            std::rethrow_exception(errors[i]);
        }
    }
}

void test_ring_exchange() {
    const int rank_count = 4;
    const int recv_sizes[rank_count] = {2, 8, 2, 8};
    std::vector<std::vector<unsigned char> > received(
        static_cast<std::size_t>(rank_count));

    run_ranks(rank_count, [&](sph::test::FakeComm& comm) {
        const int rank = comm.rank();
        const int next = (rank + 1) % rank_count;
        const int previous = (rank + rank_count - 1) % rank_count;
        std::vector<unsigned char> outgoing(
            static_cast<std::size_t>(rank + 1));
        for (std::size_t i = 0; i < outgoing.size(); ++i) {
            outgoing[i] = static_cast<unsigned char>(17 * rank + int(i));
        }
        std::vector<unsigned char> incoming(
            static_cast<std::size_t>(recv_sizes[rank]), 0xEE);
        comm.send_recv(outgoing.data(), static_cast<int>(outgoing.size()),
                       next, 100 + rank,
                       incoming.data(), static_cast<int>(incoming.size()),
                       previous, 100 + previous);
        received[static_cast<std::size_t>(rank)] = incoming;
    });

    for (int rank = 0; rank < rank_count; ++rank) {
        const int previous = (rank + rank_count - 1) % rank_count;
        const int sent = previous + 1;
        const int copied = std::min(sent, recv_sizes[rank]);
        for (int i = 0; i < copied; ++i) {
            {
                const unsigned char actual =
                    received[static_cast<std::size_t>(rank)]
                            [static_cast<std::size_t>(i)];
                const unsigned char expected =
                    static_cast<unsigned char>(17 * previous + i);
                if (actual != expected) {
                    std::cerr << "ring mismatch rank=" << rank
                              << " i=" << i << " actual="
                              << int(actual) << " expected="
                              << int(expected) << "\n";
                    ++failures;
                }
            }
        }
        for (int i = copied; i < recv_sizes[rank]; ++i) {
            CHECK(received[static_cast<std::size_t>(rank)]
                          [static_cast<std::size_t>(i)] == 0xEE);
        }
    }
}

void test_zero_byte_messages() {
    const int rank_count = 4;

    // A zero-byte send still rendezvous with a non-empty receive buffer.  The
    // receive buffer must remain untouched.
    std::vector<std::vector<unsigned char> > unchanged(
        static_cast<std::size_t>(rank_count),
        std::vector<unsigned char>(4, 0xAB));
    run_ranks(rank_count, [&](sph::test::FakeComm& comm) {
        const int rank = comm.rank();
        const int next = (rank + 1) % rank_count;
        const int previous = (rank + rank_count - 1) % rank_count;
        std::vector<unsigned char>& buffer =
            unchanged[static_cast<std::size_t>(rank)];
        comm.send_recv(nullptr, 0, next, 200 + rank,
                       buffer.data(), static_cast<int>(buffer.size()),
                       previous, 200 + previous);
    });
    for (int rank = 0; rank < rank_count; ++rank) {
        for (std::size_t i = 0; i < unchanged[rank].size(); ++i) {
            CHECK(unchanged[static_cast<std::size_t>(rank)][i] == 0xAB);
        }
    }

    // Both endpoints may exchange a zero-byte payload.
    run_ranks(2, [&](sph::test::FakeComm& comm) {
        const int rank = comm.rank();
        const int peer = 1 - rank;
        comm.send_recv(nullptr, 0, peer, 400 + rank,
                       nullptr, 0, peer, 400 + peer);
    });

    // A non-empty send matched with a zero-byte receive is consumed without
    // touching the null receive buffer.
    run_ranks(rank_count, [&](sph::test::FakeComm& comm) {
        const int rank = comm.rank();
        const int next = (rank + 1) % rank_count;
        const int previous = (rank + rank_count - 1) % rank_count;
        unsigned char payload[2] = {
            static_cast<unsigned char>(rank),
            static_cast<unsigned char>(rank + 10)};
        comm.send_recv(payload, 2, next, 300 + rank,
                       nullptr, 0, previous, 300 + previous);
    });
}

void test_collectives() {
    const int rank_count = 4;
    std::vector<sph::Real> sums(static_cast<std::size_t>(rank_count));
    std::vector<sph::Real> second_sums(static_cast<std::size_t>(rank_count));
    std::vector<sph::Real> maxima(static_cast<std::size_t>(rank_count));
    std::vector<sph::Real> broadcasts(static_cast<std::size_t>(rank_count));
    std::vector<int> barrier_observed(static_cast<std::size_t>(rank_count), 0);
    std::atomic<int> arrived(0);

    run_ranks(rank_count, [&](sph::test::FakeComm& comm) {
        const int rank = comm.rank();
        arrived.fetch_add(1);
        comm.barrier();
        barrier_observed[static_cast<std::size_t>(rank)] = arrived.load();

        sums[static_cast<std::size_t>(rank)] =
            comm.allreduce_sum(static_cast<sph::Real>(rank + 1));
        second_sums[static_cast<std::size_t>(rank)] =
            comm.allreduce_sum(static_cast<sph::Real>(10 * rank));
        maxima[static_cast<std::size_t>(rank)] =
            comm.allreduce_max(static_cast<sph::Real>(
                (rank + 1) * (rank % 2 == 0 ? 1 : -1)));

        sph::Real value = rank == 0 ? sph::Real(42.5) : sph::Real(-1);
        comm.bcast(value);
        broadcasts[static_cast<std::size_t>(rank)] = value;
    });

    for (int rank = 0; rank < rank_count; ++rank) {
        CHECK(barrier_observed[static_cast<std::size_t>(rank)] == rank_count);
        CHECK_NEAR(sums[static_cast<std::size_t>(rank)], 10.0, 1e-12);
        CHECK_NEAR(second_sums[static_cast<std::size_t>(rank)], 60.0, 1e-12);
        CHECK_NEAR(maxima[static_cast<std::size_t>(rank)], 3.0, 1e-12);
        CHECK_NEAR(broadcasts[static_cast<std::size_t>(rank)], 42.5, 1e-12);
    }
}

void test_gather_bytes() {
    const int rank_count = 3;
    std::vector<std::vector<unsigned char> > first(
        static_cast<std::size_t>(rank_count));
    std::vector<std::vector<unsigned char> > second(
        static_cast<std::size_t>(rank_count));

    run_ranks(rank_count, [&](sph::test::FakeComm& comm) {
        const int rank = comm.rank();
        std::vector<unsigned char> payload(static_cast<std::size_t>(rank * 2));
        for (std::size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<unsigned char>(10 * rank + i);
        }
        first[static_cast<std::size_t>(rank)] = comm.gather_bytes(
            payload.empty() ? nullptr : payload.data(), payload.size());

        const unsigned char extra = static_cast<unsigned char>(0x41 + rank);
        second[static_cast<std::size_t>(rank)] = comm.gather_bytes(
            rank == 1 ? &extra : nullptr, rank == 1 ? 1 : 0);
    });

    std::vector<unsigned char> expected_first;
    for (int rank = 0; rank < rank_count; ++rank) {
        for (int i = 0; i < rank * 2; ++i) {
            expected_first.push_back(
                static_cast<unsigned char>(10 * rank + i));
        }
    }
    CHECK(first[0] == expected_first);
    CHECK(first[1].empty());
    CHECK(first[2].empty());

    CHECK(second[0] == std::vector<unsigned char>(1, 0x42));
    CHECK(second[1].empty());
    CHECK(second[2].empty());
}

} // namespace

int main() {
    test_ring_exchange();
    test_zero_byte_messages();
    test_collectives();
    test_gather_bytes();

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "fake cluster comm checks passed\n";
    return 0;
}
