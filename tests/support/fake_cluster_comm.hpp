#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sph/comm/comm.hpp"

namespace sph {
namespace test {

// Shared in-process state for a small cluster of FakeComm ranks.  Every rank
// is expected to run on its own thread; all waits use a condition variable.
class FakeCluster {
public:
    explicit FakeCluster(int size)
        : size_(size),
          barrier_arrived_(0),
          barrier_generation_(0) {
        if (size_ <= 0) {
            throw std::invalid_argument("FakeCluster size must be positive");
        }
        sum_.values.assign(static_cast<std::size_t>(size_), Real(0));
        max_.values.assign(static_cast<std::size_t>(size_), Real(0));
        bcast_.values.assign(static_cast<std::size_t>(size_), Real(0));
        gather_.parts.assign(static_cast<std::size_t>(size_),
                             std::vector<unsigned char>());
    }

    int size() const { return size_; }

    void barrier(int rank) {
        validate_rank(rank);
        std::unique_lock<std::mutex> lock(mutex_);
        const int generation = barrier_generation_;
        ++barrier_arrived_;
        if (barrier_arrived_ == size_) {
            barrier_arrived_ = 0;
            ++barrier_generation_;
            condition_.notify_all();
        } else {
            condition_.wait(lock, [this, generation] {
                return barrier_generation_ > generation;
            });
        }
    }

    Real allreduce_sum(int rank, Real value) {
        return reduce(rank, value, sum_, ReduceSum);
    }

    Real allreduce_max(int rank, Real value) {
        return reduce(rank, value, max_, ReduceMax);
    }

    void bcast(int rank, Real& value) {
        validate_rank(rank);
        std::unique_lock<std::mutex> lock(mutex_);
        const int generation = bcast_.generation;
        if (rank == 0) {
            bcast_.values[0] = value;
        }
        ++bcast_.arrived;
        if (bcast_.arrived == size_) {
            const Real result = bcast_.values[0];
            bcast_.results[generation] = result;
            bcast_.arrived = 0;
            ++bcast_.generation;
            condition_.notify_all();
            value = result;
            return;
        }
        condition_.wait(lock, [this, generation] {
            return bcast_.generation > generation;
        });
        value = bcast_.results[generation];
    }

    // Concatenate each rank's payload in rank order and return the combined
    // buffer on rank 0 only.  Zero-byte payloads participate in the rendezvous.
    std::vector<unsigned char> gather_bytes(int rank, const void* data,
                                            sph::Size bytes) {
        validate_rank(rank);
        if (bytes > 0 && data == nullptr) {
            throw std::invalid_argument(
                "FakeCluster::gather_bytes received null data");
        }
        std::vector<unsigned char> payload;
        if (bytes > 0) {
            const unsigned char* first =
                static_cast<const unsigned char*>(data);
            payload.assign(first, first + bytes);
        }

        std::unique_lock<std::mutex> lock(mutex_);
        const int generation = gather_.generation;
        gather_.parts[static_cast<std::size_t>(rank)] = std::move(payload);
        ++gather_.arrived;
        if (gather_.arrived == size_) {
            std::vector<unsigned char> combined;
            sph::Size total = 0;
            for (int r = 0; r < size_; ++r) {
                total += gather_.parts[static_cast<std::size_t>(r)].size();
            }
            combined.reserve(total);
            for (int r = 0; r < size_; ++r) {
                const std::vector<unsigned char>& part =
                    gather_.parts[static_cast<std::size_t>(r)];
                combined.insert(combined.end(), part.begin(), part.end());
            }
            gather_.results[generation] = std::move(combined);
            gather_.parts.assign(static_cast<std::size_t>(size_),
                                 std::vector<unsigned char>());
            gather_.arrived = 0;
            ++gather_.generation;
            condition_.notify_all();
        } else {
            condition_.wait(lock, [this, generation] {
                return gather_.generation > generation;
            });
        }
        if (rank != 0) return std::vector<unsigned char>();
        return gather_.results[generation];
    }

    // Matching is by (source, destination, tag).  Send and receive byte counts
    // may differ; the smaller count is copied.  A zero-byte message still
    // performs the rendezvous handshake.
    void send_recv(int rank,
                   const void* send_data, int send_count, int dest, int send_tag,
                   void* recv_data, int recv_count, int source, int recv_tag) {
        validate_rank(rank);
        validate_rank(dest);
        validate_rank(source);
        if (send_count < 0 || recv_count < 0) {
            throw std::invalid_argument("message byte count must be non-negative");
        }
        if (send_count > 0 && send_data == nullptr) {
            throw std::invalid_argument("send_data is null for a non-empty message");
        }
        if (recv_count > 0 && recv_data == nullptr) {
            throw std::invalid_argument("recv_data is null for a non-empty receive");
        }

        std::vector<unsigned char> payload;
        if (send_count > 0) {
            const unsigned char* first =
                static_cast<const unsigned char*>(send_data);
            payload.assign(first, first + send_count);
        }

        std::unique_lock<std::mutex> lock(mutex_);
        const MessageKey send_key = {rank, dest, send_tag};
        auto receive_it = pending_receives_.find(send_key);
        if (receive_it != pending_receives_.end() &&
            !receive_it->second.empty()) {
            std::shared_ptr<ReceiveRequest> request = receive_it->second.front();
            const int count = std::min(send_count, request->count);
            if (count > 0) {
                std::memcpy(request->data, payload.data(),
                            static_cast<std::size_t>(count));
            }
            request->done = true;
            receive_it->second.pop_front();
            condition_.notify_all();
        } else {
            SendRequest send;
            send.bytes.swap(payload);
            send.count = send_count;
            pending_sends_[send_key].push_back(std::move(send));
        }

        const MessageKey receive_key = {source, rank, recv_tag};
        auto send_it = pending_sends_.find(receive_key);
        if (send_it != pending_sends_.end() && !send_it->second.empty()) {
            SendRequest& message = send_it->second.front();
            const int count = std::min(message.count, recv_count);
            if (count > 0) {
                std::memcpy(recv_data, message.bytes.data(),
                            static_cast<std::size_t>(count));
            }
            send_it->second.pop_front();
            return;
        }

        std::shared_ptr<ReceiveRequest> request(new ReceiveRequest());
        request->data = recv_data;
        request->count = recv_count;
        request->done = false;
        pending_receives_[receive_key].push_back(request);
        condition_.wait(lock, [request] { return request->done; });
    }

private:
    enum ReduceOperation { ReduceSum, ReduceMax };

    struct MessageKey {
        int source;
        int dest;
        int tag;

        bool operator<(const MessageKey& other) const {
            if (source != other.source) return source < other.source;
            if (dest != other.dest) return dest < other.dest;
            return tag < other.tag;
        }
    };

    struct SendRequest {
        std::vector<unsigned char> bytes;
        int count;
    };

    struct ReceiveRequest {
        void* data;
        int count;
        bool done;
    };

    struct ReduceState {
        ReduceState() : arrived(0), generation(0) {}
        std::vector<Real> values;
        std::map<int, Real> results;
        int arrived;
        int generation;
    };

    struct GatherState {
        GatherState() : arrived(0), generation(0) {}
        std::vector<std::vector<unsigned char> > parts;
        std::map<int, std::vector<unsigned char> > results;
        int arrived;
        int generation;
    };

    void validate_rank(int rank) const {
        if (rank < 0 || rank >= size_) {
            throw std::out_of_range("FakeCluster rank is out of range");
        }
    }

    Real reduce(int rank, Real value, ReduceState& state,
                ReduceOperation operation) {
        validate_rank(rank);
        std::unique_lock<std::mutex> lock(mutex_);
        const int generation = state.generation;
        state.values[static_cast<std::size_t>(rank)] = value;
        ++state.arrived;
        if (state.arrived == size_) {
            Real result = state.values[0];
            for (int i = 1; i < size_; ++i) {
                const Real other = state.values[static_cast<std::size_t>(i)];
                if (operation == ReduceSum) {
                    result += other;
                } else if (other > result) {
                    result = other;
                }
            }
            state.results[generation] = result;
            state.arrived = 0;
            ++state.generation;
            condition_.notify_all();
            return result;
        }
        condition_.wait(lock, [&state, generation] {
            return state.generation > generation;
        });
        return state.results[generation];
    }

    int size_;
    mutable std::mutex mutex_;
    mutable std::condition_variable condition_;

    int barrier_arrived_;
    int barrier_generation_;

    ReduceState sum_;
    ReduceState max_;
    ReduceState bcast_;
    GatherState gather_;

    std::map<MessageKey, std::deque<SendRequest> > pending_sends_;
    std::map<MessageKey, std::deque<std::shared_ptr<ReceiveRequest> > > pending_receives_;
};

class FakeComm final : public sph::comm::Comm {
public:
    FakeComm(std::shared_ptr<FakeCluster> cluster, int rank)
        : cluster_(std::move(cluster)), rank_(rank) {
        if (!cluster_) {
            throw std::invalid_argument("FakeComm requires a FakeCluster");
        }
        if (rank_ < 0 || rank_ >= cluster_->size()) {
            throw std::out_of_range("FakeComm rank is out of range");
        }
    }

    // Non-owning convenience overload for stack-allocated clusters.  The
    // cluster must outlive this communicator.
    FakeComm(FakeCluster& cluster, int rank)
        : FakeComm(std::shared_ptr<FakeCluster>(
                       &cluster, [](FakeCluster*) {}),
                   rank) {}

    int rank() const override { return rank_; }
    int size() const override { return cluster_->size(); }

    void barrier() const override { cluster_->barrier(rank_); }

    void abort(int code) const override {
        throw std::runtime_error("FakeComm::abort(" + std::to_string(code) + ")");
    }

    Real allreduce_sum(Real value) const override {
        return cluster_->allreduce_sum(rank_, value);
    }

    Real allreduce_max(Real value) const override {
        return cluster_->allreduce_max(rank_, value);
    }

    void bcast(Real& value) const override {
        cluster_->bcast(rank_, value);
    }

    void send_recv(const void* send_data, int send_count, int dest,
                   int send_tag, void* recv_data, int recv_count,
                   int source, int recv_tag) const override {
        cluster_->send_recv(rank_, send_data, send_count, dest, send_tag,
                            recv_data, recv_count, source, recv_tag);
    }

    std::vector<unsigned char> gather_bytes(const void* data,
                                            sph::Size bytes) const override {
        return cluster_->gather_bytes(rank_, data, bytes);
    }

private:
    std::shared_ptr<FakeCluster> cluster_;
    int rank_;
};

} // namespace test
} // namespace sph
