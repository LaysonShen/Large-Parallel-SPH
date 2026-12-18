#pragma once

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "sph/core/types.hpp"

namespace sph {
namespace backend {

// Cheap handle with reference semantics, mirroring Kokkos::View.  A const
// handle still gives mutable access to the underlying storage, which is what
// device lambdas (whose operator() is const) rely on.
template <class T>
class ArrayView {
public:
    ArrayView() : data_(std::make_shared<std::vector<T>>()) {}
    explicit ArrayView(Size n) : data_(std::make_shared<std::vector<T>>(n)) {}

    T& operator[](Size i) const { return (*data_)[i]; }
    T& operator()(Size i) const { return (*data_)[i]; }

    Size size() const { return data_->size(); }
    bool empty() const { return data_->empty(); }

    T* data() const { return data_->data(); }
    typename std::vector<T>::iterator begin() const { return data_->begin(); }
    typename std::vector<T>::iterator end() const { return data_->end(); }

    void resize(Size n) const { data_->resize(n); }

    std::vector<T>& vector() { return *data_; }
    const std::vector<T>& vector() const { return *data_; }

private:
    std::shared_ptr<std::vector<T>> data_;
};

// Host-only reference backend: views are shared handles over std::vector,
// loops are plain loops.
struct SerialBackend {
    static const char* name() { return "serial"; }

    template <class T> using View = ArrayView<T>;
    template <class T> using HostView = std::vector<T>;

    template <class T> static View<T> make_view(Size n) { return View<T>(n); }

    template <class T> static void resize(View<T>& v, Size n) { v.resize(n); }

    template <class T> static void fill(View<T>& v, const T& value) {
        std::fill(v.begin(), v.end(), value);
    }

    template <class T> static HostView<T> make_host(Size n) { return HostView<T>(n); }

    template <class T> static void copy_to_host(HostView<T>& host, const View<T>& device) {
        host = device.vector();
    }

    template <class T> static void copy_from_host(View<T>& device, const HostView<T>& host) {
        device.vector() = host;
    }

    template <class T> static T& host_at(HostView<T>& host, Size i) { return host[i]; }
    template <class T> static const T& host_at(const HostView<T>& host, Size i) { return host[i]; }

    template <class F> static void for_each(Size n, const F& f) {
        for (Size i = 0; i < n; ++i) f(i);
    }

    template <class T, class F> static T sum(Size n, const F& f) {
        T total = T(0);
        for (Size i = 0; i < n; ++i) total += f(i);
        return total;
    }

    template <class T, class F> static T max(Size n, const F& f) {
        T best = std::numeric_limits<T>::lowest();
        for (Size i = 0; i < n; ++i) {
            const T value = f(i);
            if (value > best) best = value;
        }
        return best;
    }

    template <class T> static T atomic_fetch_add(const View<T>& v, Size i, const T& value) {
        const T old = v[i];
        v[i] += value;
        return old;
    }
};

} // namespace backend
} // namespace sph

