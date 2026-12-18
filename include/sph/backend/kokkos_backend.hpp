#pragma once

#include <limits>

#include <Kokkos_Core.hpp>

#include "sph/core/types.hpp"

namespace sph {
namespace backend {

// Kokkos backend: the solver's Backend contract mapped onto Kokkos views,
// parallel loops, reductions and atomics.  Algorithms never call Kokkos
// directly, they only use this type.
struct KokkosBackend {
    using execution_space = Kokkos::DefaultExecutionSpace;
    using memory_space = execution_space::memory_space;

    static const char* name() { return "kokkos"; }

    template <class T> using View = Kokkos::View<T*, memory_space>;
    template <class T> using HostView = Kokkos::View<T*, Kokkos::HostSpace>;

    template <class T> static View<T> make_view(Size n) { return View<T>("sph", n); }

    template <class T> static void resize(View<T>& v, Size n) { Kokkos::resize(v, n); }

    template <class T> static void fill(View<T>& v, const T& value) {
        Kokkos::deep_copy(v, value);
    }

    template <class T> static HostView<T> make_host(Size n) {
        return HostView<T>("sph_host", n);
    }

    template <class T> static void copy_to_host(HostView<T>& host, const View<T>& device) {
        Kokkos::deep_copy(host, device);
    }

    template <class T> static void copy_from_host(View<T>& device, const HostView<T>& host) {
        Kokkos::deep_copy(device, host);
    }

    template <class T> static T& host_at(HostView<T>& host, Size i) { return host(i); }
    template <class T> static const T& host_at(const HostView<T>& host, Size i) { return host(i); }

    template <class F> static void for_each(Size n, const F& f) {
        Kokkos::parallel_for("sph_for", n, f);
    }

    template <class T, class F> static T sum(Size n, const F& f) {
        T total = T(0);
        Kokkos::parallel_reduce("sph_sum", n,
            KOKKOS_LAMBDA(Size i, T& acc) { acc += f(i); }, total);
        return total;
    }

    template <class T, class F> static T max(Size n, const F& f) {
        T best = std::numeric_limits<T>::lowest();
        if (n == 0) return best;
        Kokkos::parallel_reduce("sph_max", n,
            KOKKOS_LAMBDA(Size i, T& acc) {
                const T value = f(i);
                if (value > acc) acc = value;
            },
            Kokkos::Max<T>(best));
        return best;
    }

    template <class T> SPH_HD static T atomic_fetch_add(const View<T>& v, Size i, const T& value) {
        return Kokkos::atomic_fetch_add(&v(i), value);
    }
};

} // namespace backend
} // namespace sph


