#pragma once

#include "sph/core/types.hpp"

namespace sph {
namespace backend {

// RAII bridge between device views and host code.
//
//   HostBuffer<Backend, T> buffer(device_view, write_back);
//
// The contents are copied to the host on construction and, when write_back is
// true, copied back on destruction.  The device view is referenced, not
// copied, so serial backends observe writes in the original container.
template <class Backend, class T>
class HostBuffer {
public:
    using DeviceView = typename Backend::template View<T>;
    using HostView = typename Backend::template HostView<T>;

    explicit HostBuffer(DeviceView& device, bool write_back = true, bool load = true)
        : device_(&device),
          host_(Backend::template make_host<T>(device.size())),
          write_back_(write_back) {
        if (load) Backend::template copy_to_host<T>(host_, *device_);
    }

    ~HostBuffer() {
        if (write_back_) Backend::template copy_from_host<T>(*device_, host_);
    }

    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    HostView& host() { return host_; }
    const HostView& host() const { return host_; }

    T& operator[](Size i) { return Backend::template host_at<T>(host_, i); }
    const T& operator[](Size i) const { return Backend::template host_at<T>(host_, i); }

    Size size() const { return device_->size(); }

private:
    DeviceView* device_;
    HostView host_;
    bool write_back_;
};

// Host-side staging vector used to build initial conditions before uploading.
template <class Backend, class T>
class HostVector {
public:
    using HostView = typename Backend::template HostView<T>;

    explicit HostVector(Size n) : data(Backend::template make_host<T>(n)) {}

    T& operator[](Size i) { return Backend::template host_at<T>(data, i); }
    const T& operator[](Size i) const { return Backend::template host_at<T>(data, i); }

    Size size() const { return data.size(); }

    HostView data;
};

template <class Backend, class T>
void upload(typename Backend::template View<T>& device, const HostVector<Backend, T>& host) {
    Backend::template copy_from_host<T>(device, host.data);
}

} // namespace backend
} // namespace sph
