#pragma once

#include <cmath>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace neighbor {

// Uniform-grid cell list with a counting-sort particle ordering.
//
// build() runs on the host and uses only the Backend contract; for_neighbors()
// is device-callable and is meant to be called from inside backend kernels.
template <class Backend>
class CellList {
public:
    using IndexView = typename Backend::template View<Index>;
    using Vec3View = typename Backend::template View<Vec3>;

    CellList()
        : n_(0), dims_(), cell_size_(Real(1)), domain_(), starts_(), sorted_() {}

    void build(const Vec3View& positions, Size n, const Domain& domain, Real cell_size) {
        n_ = n;
        domain_ = domain;
        cell_size_ = cell_size > Real(0) ? cell_size : Real(1);

        const Vec3 ext = domain.extent();
        dims_.x = grid_dimension(ext.x);
        dims_.y = grid_dimension(ext.y);
        dims_.z = grid_dimension(ext.z);

        const Size ncells = cell_count();
        starts_ = Backend::template make_view<Index>(ncells + 1);
        Backend::fill(starts_, Index(0));
        sorted_ = Backend::template make_view<Index>(n);
        if (n == 0) return;

        IndexView counts = Backend::template make_view<Index>(ncells);
        Backend::fill(counts, Index(0));

        const CellList self = *this;
        const Vec3View pos = positions;

        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            const Index c = self.flat(self.cell_coord(pos(i)));
            Backend::template atomic_fetch_add<Index>(counts, Size(c), Index(1));
        });

        // Exclusive prefix sum on the host (cheap: one small array per step).
        backend::HostVector<Backend, Index> hstarts(ncells + 1);
        {
            backend::HostBuffer<Backend, Index> hcounts(counts, false);
            Index acc = 0;
            for (Size c = 0; c < ncells; ++c) {
                hstarts[c] = acc;
                acc += hcounts[c];
            }
            hstarts[ncells] = acc;
        }
        backend::upload(starts_, hstarts);

        // Scatter particles into their cell slots with atomic cursors.
        IndexView cursor = Backend::template make_view<Index>(ncells);
        {
            backend::HostBuffer<Backend, Index> hcur(cursor, true, false);
            for (Size c = 0; c < ncells; ++c) hcur[c] = hstarts[c];
        }

        const IndexView sorted = sorted_;
        Backend::for_each(n, SPH_DEVICE_LAMBDA(Size i) {
            const Index c = self.flat(self.cell_coord(pos(i)));
            const Index slot =
                Backend::template atomic_fetch_add<Index>(cursor, Size(c), Index(1));
            sorted(Size(slot)) = Index(i);
        });
    }

    // Iterate over all candidate neighbours of particle i (excluding i).
    // Candidates are not distance-filtered; the caller applies the kernel
    // support test.
    template <class F>
    SPH_HD void for_neighbors(Size i, const Vec3& position, const F& f) const {
        if (!starts_.size()) return;

        const Vec3i base = cell_coord(position);
        Index visited[27];
        int nvisited = 0;

        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int cx = base.x + dx;
                    int cy = base.y + dy;
                    int cz = base.z + dz;

                    if (domain_.is_periodic(0)) cx = positive_mod(cx, dims_.x);
                    else if (cx < 0 || cx >= dims_.x) continue;

                    if (domain_.is_periodic(1)) cy = positive_mod(cy, dims_.y);
                    else if (cy < 0 || cy >= dims_.y) continue;

                    if (domain_.is_periodic(2)) cz = positive_mod(cz, dims_.z);
                    else if (cz < 0 || cz >= dims_.z) continue;

                    const Index c = flat(cx, cy, cz);

                    bool seen = false;
                    for (int q = 0; q < nvisited; ++q) {
                        if (visited[q] == c) { seen = true; break; }
                    }
                    if (seen) continue;
                    visited[nvisited++] = c;

                    const Index begin = starts_(c);
                    const Index end = starts_(c + 1);
                    for (Index k = begin; k < end; ++k) {
                        const Index j = sorted_(k);
                        if (j != Index(i)) f(j);
                    }
                }
            }
        }
    }

    Size size() const { return n_; }
    Vec3i dimensions() const { return dims_; }
    Real cell_size() const { return cell_size_; }
    const Domain& domain() const { return domain_; }
    const IndexView& starts() const { return starts_; }
    const IndexView& sorted() const { return sorted_; }

private:
    SPH_HD int grid_dimension(Real length) const {
        if (length <= Real(0)) return 1;
        int d = floor_to_int(length / cell_size_);
        return d < 1 ? 1 : d;
    }

    Size cell_count() const {
        return Size(dims_.x) * Size(dims_.y) * Size(dims_.z);
    }

    SPH_HD Vec3i cell_coord(const Vec3& p) const {
        const Vec3 q = domain_.wrap(p);
        const Vec3 rel = q - domain_.lower;
        int cx = to_cell(rel.x, dims_.x);
        int cy = to_cell(rel.y, dims_.y);
        int cz = to_cell(rel.z, dims_.z);
        if (domain_.is_periodic(0)) cx = positive_mod(cx, dims_.x);
        if (domain_.is_periodic(1)) cy = positive_mod(cy, dims_.y);
        if (domain_.is_periodic(2)) cz = positive_mod(cz, dims_.z);
        return Vec3i(cx, cy, cz);
    }

    SPH_HD static int floor_to_int(Real x) {
        int i = int(x);
        if (Real(i) > x) --i;
        return i;
    }

    SPH_HD int to_cell(Real x, int dim) const {
        if (dim <= 1) return 0;
        int c = floor_to_int(x / cell_size_);
        if (c < 0) c = 0;
        if (c >= dim) c = dim - 1;
        return c;
    }

    SPH_HD Index flat(int cx, int cy, int cz) const {
        return Index(cx + dims_.x * (cy + dims_.y * cz));
    }

    SPH_HD Index flat(const Vec3i& c) const { return flat(c.x, c.y, c.z); }

    SPH_HD static int positive_mod(int a, int b) {
        if (b <= 1) return 0;
        const int r = a % b;
        return r < 0 ? r + b : r;
    }

    Size n_;
    Vec3i dims_;
    Real cell_size_;
    Domain domain_;
    IndexView starts_;
    IndexView sorted_;
};

// Host snapshot of a CellList for host-side algorithms (for example the
// implicit viscous matrix assembly).  It performs the same 3x3x3 traversal.
class HostCellList {
public:
    HostCellList() : n_(0), dims_(), cell_size_(Real(1)), domain_() {}

    template <class Backend>
    explicit HostCellList(const CellList<Backend>& cells)
        : n_(cells.size()), dims_(cells.dimensions()),
          cell_size_(cells.cell_size()), domain_(cells.domain()) {
        typename CellList<Backend>::IndexView starts_view = cells.starts();
        typename CellList<Backend>::IndexView sorted_view = cells.sorted();
        backend::HostBuffer<Backend, Index> starts(starts_view, false);
        backend::HostBuffer<Backend, Index> sorted(sorted_view, false);
        starts_.resize(starts.size());
        sorted_.resize(sorted.size());
        for (Size i = 0; i < starts.size(); ++i) starts_[i] = starts[i];
        for (Size i = 0; i < sorted.size(); ++i) sorted_[i] = sorted[i];
    }

    template <class F>
    void for_neighbors(Size i, const Vec3& position, const F& f) const {
        if (starts_.empty()) return;
        const Vec3i base = cell_coord(position);
        Index visited[27];
        int nvisited = 0;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int cx = base.x + dx;
                    int cy = base.y + dy;
                    int cz = base.z + dz;
                    if (domain_.is_periodic(0)) cx = positive_mod(cx, dims_.x);
                    else if (cx < 0 || cx >= dims_.x) continue;
                    if (domain_.is_periodic(1)) cy = positive_mod(cy, dims_.y);
                    else if (cy < 0 || cy >= dims_.y) continue;
                    if (domain_.is_periodic(2)) cz = positive_mod(cz, dims_.z);
                    else if (cz < 0 || cz >= dims_.z) continue;
                    const Index c = flat(cx, cy, cz);
                    bool seen = false;
                    for (int q = 0; q < nvisited; ++q) {
                        if (visited[q] == c) { seen = true; break; }
                    }
                    if (seen) continue;
                    visited[nvisited++] = c;
                    const Index begin = starts_[static_cast<std::size_t>(c)];
                    const Index end = starts_[static_cast<std::size_t>(c + 1)];
                    for (Index k = begin; k < end; ++k) {
                        const Index j = sorted_[static_cast<std::size_t>(k)];
                        if (j != Index(i)) f(j);
                    }
                }
            }
        }
    }

private:
    Vec3i cell_coord(const Vec3& p) const {
        const Vec3 q = domain_.wrap(p);
        const Vec3 rel = q - domain_.lower;
        int cx = to_cell(rel.x, dims_.x);
        int cy = to_cell(rel.y, dims_.y);
        int cz = to_cell(rel.z, dims_.z);
        if (domain_.is_periodic(0)) cx = positive_mod(cx, dims_.x);
        if (domain_.is_periodic(1)) cy = positive_mod(cy, dims_.y);
        if (domain_.is_periodic(2)) cz = positive_mod(cz, dims_.z);
        return Vec3i(cx, cy, cz);
    }
    static int floor_to_int(Real x) {
        int i = int(x);
        if (Real(i) > x) --i;
        return i;
    }
    int to_cell(Real x, int dim) const {
        if (dim <= 1) return 0;
        int c = floor_to_int(x / cell_size_);
        if (c < 0) c = 0;
        if (c >= dim) c = dim - 1;
        return c;
    }
    Index flat(int cx, int cy, int cz) const {
        return Index(cx + dims_.x * (cy + dims_.y * cz));
    }
    static int positive_mod(int a, int b) {
        if (b <= 1) return 0;
        const int r = a % b;
        return r < 0 ? r + b : r;
    }

    Size n_;
    Vec3i dims_;
    Real cell_size_;
    Domain domain_;
    std::vector<Index> starts_;
    std::vector<Index> sorted_;
};
} // namespace neighbor
} // namespace sph
