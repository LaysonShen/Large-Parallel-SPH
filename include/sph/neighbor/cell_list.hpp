#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "sph/backend/host_buffer.hpp"
#include "sph/core/domain.hpp"
#include "sph/core/macros.hpp"
#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace neighbor {

// Cell list with an optional variable-smoothing-length mode.
//
// The uniform path keeps the original single-grid behaviour.  When a
// smoothing-length view is supplied, particles are grouped into up to eight
// logarithmic h-bins; each bin has its own uniform grid sized by that bin's
// largest h.  A neighbour query visits every bin, expanding the search radius
// by the bin's support.  Fine particles therefore pay only a few coarse-bin
// cells, while coarse particles pay many fine-bin cells but are themselves
// few and usually far from the dense wall region.
template <class Backend>
class CellList {
public:
    using IndexView = typename Backend::template View<Index>;
    using Vec3View = typename Backend::template View<Vec3>;
    using RealView = typename Backend::template View<Real>;
    static const int MaxBins = 8;

    CellList()
        : n_(0), dims_(), cell_size_(Real(1)), domain_(), starts_(), sorted_(),
          n_bins_(0), smoothing_() {}

    void build(const Vec3View& positions, Size n, const Domain& domain,
               Real cell_size) {
        clear_hierarchical();
        build_uniform(positions, n, domain, cell_size);
    }

    void build(const Vec3View& positions, const RealView& smoothing, Size n,
               const Domain& domain, Real cell_size) {
        clear_hierarchical();
        n_ = n;
        domain_ = domain;
        cell_size_ = cell_size > Real(0) ? cell_size : Real(1);
        if (n == 0 || smoothing.size() != n) {
            build_uniform(positions, n, domain, cell_size);
            return;
        }

        Vec3View pos_view = positions;
        RealView h_view = smoothing;
        backend::HostBuffer<Backend, Vec3> host_positions(pos_view, false);
        backend::HostBuffer<Backend, Real> host_h(h_view, false);
        Real h_min = host_h[0];
        Real h_max = host_h[0];
        for (Size i = 1; i < n; ++i) {
            h_min = std::min(h_min, host_h[i]);
            h_max = std::max(h_max, host_h[i]);
        }
        if (!(h_min > Real(0))) h_min = Real(1e-12);
        if (h_max <= Real(1.5) * h_min) {
            build_uniform(positions, n, domain, cell_size);
            return;
        }

        const Real ratio = h_max / h_min;
        int bins = static_cast<int>(std::ceil(std::log(ratio) / std::log(Real(2))));
        bins = std::max(1, std::min(MaxBins, bins));
        std::vector<std::vector<Index> > members(static_cast<Size>(bins));
        for (Size i = 0; i < n; ++i) {
            int b = static_cast<int>(
                std::floor(std::log(host_h[i] / h_min) / std::log(Real(2))));
            if (b < 0) b = 0;
            if (b >= bins) b = bins - 1;
            members[static_cast<Size>(b)].push_back(Index(i));
        }

        smoothing_ = smoothing;
        n_bins_ = bins;
        for (int b = 0; b < bins; ++b) {
            std::vector<Index>& list = members[static_cast<Size>(b)];
            if (list.empty()) continue;
            Real bin_h = host_h[static_cast<Size>(list[0])];
            for (Size q = 1; q < list.size(); ++q) {
                bin_h = std::max(bin_h, host_h[static_cast<Size>(list[q])]);
            }
            const Real bin_cell = Real(2) * std::max(bin_h, h_min);
            const Vec3 ext = domain.extent();
            Vec3i dims(grid_dimension(ext.x / bin_cell),
                       grid_dimension(ext.y / bin_cell),
                       grid_dimension(ext.z / bin_cell));
            const Size ncells = static_cast<Size>(dims.x) *
                                static_cast<Size>(dims.y) *
                                static_cast<Size>(dims.z);
            std::vector<Index> counts(ncells, Index(0));
            for (Size q = 0; q < list.size(); ++q) {
                const Index particle = list[q];
                const Vec3i c = cell_coord(host_positions[static_cast<Size>(particle)],
                                           domain, dims, bin_cell);
                ++counts[static_cast<Size>(flat(c.x, c.y, c.z, dims))];
            }
            std::vector<Index> starts(ncells + 1, Index(0));
            for (Size c = 0; c < ncells; ++c) {
                starts[c + 1] = starts[c] + counts[c];
            }
            std::vector<Index> cursor = starts;
            std::vector<Index> sorted(list.size(), Index(0));
            for (Size q = 0; q < list.size(); ++q) {
                const Index particle = list[q];
                const Vec3i c = cell_coord(host_positions[static_cast<Size>(particle)],
                                           domain, dims, bin_cell);
                const Size cell = static_cast<Size>(flat(c.x, c.y, c.z, dims));
                sorted[static_cast<Size>(cursor[cell]++)] = particle;
            }

            bin_dims_[b] = dims;
            bin_cell_size_[b] = bin_cell;
            bin_max_h_[b] = bin_h;
            bin_starts_[b] = Backend::template make_view<Index>(ncells + 1);
            bin_sorted_[b] = Backend::template make_view<Index>(list.size());
            backend::HostVector<Backend, Index> hstarts(ncells + 1);
            backend::HostVector<Backend, Index> hsorted(list.size());
            for (Size c = 0; c <= ncells; ++c) hstarts[c] = starts[c];
            for (Size q = 0; q < list.size(); ++q) hsorted[q] = sorted[q];
            backend::upload(bin_starts_[b], hstarts);
            backend::upload(bin_sorted_[b], hsorted);
        }
    }

    // Iterate over all candidate neighbours of particle i (excluding i).
    // Candidates are not distance-filtered; the caller applies the kernel
    // support test.
    template <class F>
    SPH_HD void for_neighbors(Size i, const Vec3& position, const F& f) const {
        if (n_bins_ > 0 && smoothing_.size() == n_) {
            const Real h_i = smoothing_(i);
            for (int b = 0; b < n_bins_; ++b) {
                if (!bin_starts_[b].size()) continue;
                const Real support = h_i + bin_max_h_[b];
                const Real cell = bin_cell_size_[b];
                int radius = static_cast<int>(support / cell);
                if (Real(radius) * cell < support) ++radius;
                if (radius < 0) continue;
                const Vec3i base = cell_coord(position, domain_, bin_dims_[b], cell);
                int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
                axis_range(base.x, radius, bin_dims_[b].x, domain_.is_periodic(0), x0, x1);
                axis_range(base.y, radius, bin_dims_[b].y, domain_.is_periodic(1), y0, y1);
                axis_range(base.z, radius, bin_dims_[b].z, domain_.is_periodic(2), z0, z1);
                for (int cz = z0; cz <= z1; ++cz) {
                    const int z = domain_.is_periodic(2) ? positive_mod(cz, bin_dims_[b].z) : cz;
                    for (int cy = y0; cy <= y1; ++cy) {
                        const int y = domain_.is_periodic(1) ? positive_mod(cy, bin_dims_[b].y) : cy;
                        for (int cx = x0; cx <= x1; ++cx) {
                            const int x = domain_.is_periodic(0) ? positive_mod(cx, bin_dims_[b].x) : cx;
                            const Index c = flat(x, y, z, bin_dims_[b]);
                            const Index begin = bin_starts_[b](c);
                            const Index end = bin_starts_[b](c + 1);
                            for (Index k = begin; k < end; ++k) {
                                const Index j = bin_sorted_[b](k);
                                if (j != Index(i)) f(j);
                            }
                        }
                    }
                }
            }
            return;
        }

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
                    const Index c = flat(cx, cy, cz, dims_);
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
    int n_bins() const { return n_bins_; }
    const RealView& smoothing() const { return smoothing_; }
    const IndexView& bin_starts(int b) const { return bin_starts_[b]; }
    const IndexView& bin_sorted(int b) const { return bin_sorted_[b]; }
    Vec3i bin_dimensions(int b) const { return bin_dims_[b]; }
    Real bin_cell_size(int b) const { return bin_cell_size_[b]; }
    Real bin_max_h(int b) const { return bin_max_h_[b]; }

private:
    void clear_hierarchical() {
        n_bins_ = 0;
        smoothing_ = RealView();
        for (int b = 0; b < MaxBins; ++b) {
            bin_starts_[b] = IndexView();
            bin_sorted_[b] = IndexView();
            bin_dims_[b] = Vec3i();
            bin_cell_size_[b] = Real(0);
            bin_max_h_[b] = Real(0);
        }
    }

    void build_uniform(const Vec3View& positions, Size n, const Domain& domain,
                       Real cell_size) {
        n_ = n;
        domain_ = domain;
        cell_size_ = cell_size > Real(0) ? cell_size : Real(1);
        const Vec3 ext = domain.extent();
        dims_.x = grid_dimension(ext.x);
        dims_.y = grid_dimension(ext.y);
        dims_.z = grid_dimension(ext.z);
        const Size ncells = static_cast<Size>(dims_.x) *
                            static_cast<Size>(dims_.y) *
                            static_cast<Size>(dims_.z);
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

    SPH_HD static int grid_dimension(Real length) {
        const int n = static_cast<int>(length);
        return n > 1 ? n : 1;
    }

    SPH_HD void axis_range(int base, int radius, int dim, bool periodic,
                           int& lo, int& hi) const {
        if (dim <= 1) { lo = 0; hi = 0; return; }
        if (periodic) {
            if (2 * radius + 1 >= dim) { lo = 0; hi = dim - 1; }
            else { lo = base - radius; hi = base + radius; }
        } else {
            lo = base - radius < 0 ? 0 : base - radius;
            hi = base + radius >= dim ? dim - 1 : base + radius;
        }
    }

    SPH_HD Vec3i cell_coord(const Vec3& p) const {
        return cell_coord(p, domain_, dims_, cell_size_);
    }

    SPH_HD static Vec3i cell_coord(const Vec3& p, const Domain& domain,
                                  const Vec3i& dims, Real cell_size) {
        const Vec3 q = domain.wrap(p);
        const Vec3 rel = q - domain.lower;
        int cx = to_cell(rel.x, dims.x, cell_size);
        int cy = to_cell(rel.y, dims.y, cell_size);
        int cz = to_cell(rel.z, dims.z, cell_size);
        if (domain.is_periodic(0)) cx = positive_mod(cx, dims.x);
        if (domain.is_periodic(1)) cy = positive_mod(cy, dims.y);
        if (domain.is_periodic(2)) cz = positive_mod(cz, dims.z);
        return Vec3i(cx, cy, cz);
    }

    SPH_HD static int to_cell(Real x, int dim, Real cell_size) {
        if (dim <= 1) return 0;
        int c = floor_to_int(x / cell_size);
        if (c < 0) c = 0;
        if (c >= dim) c = dim - 1;
        return c;
    }

    SPH_HD static int floor_to_int(Real x) {
        int i = int(x);
        if (Real(i) > x) --i;
        return i;
    }

    SPH_HD Index flat(const Vec3i& c) const { return flat(c.x, c.y, c.z, dims_); }

    SPH_HD static Index flat(int cx, int cy, int cz, const Vec3i& dims) {
        return Index(cx + dims.x * (cy + dims.y * cz));
    }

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

    int n_bins_;
    RealView smoothing_;
    IndexView bin_starts_[MaxBins];
    IndexView bin_sorted_[MaxBins];
    Vec3i bin_dims_[MaxBins];
    Real bin_cell_size_[MaxBins];
    Real bin_max_h_[MaxBins];
};

// Host snapshot of a CellList for host-side algorithms.
class HostCellList {
public:
    static const int MaxBins = 8;
    HostCellList()
        : n_(0), dims_(), cell_size_(Real(1)), domain_(), n_bins_(0) {}

    template <class Backend>
    explicit HostCellList(const CellList<Backend>& cells)
        : n_(cells.size()), dims_(cells.dimensions()),
          cell_size_(cells.cell_size()), domain_(cells.domain()),
          n_bins_(cells.n_bins()) {
        using IndexView = typename CellList<Backend>::IndexView;
        IndexView starts_view = cells.starts();
        IndexView sorted_view = cells.sorted();
        backend::HostBuffer<Backend, Index> starts(starts_view, false);
        backend::HostBuffer<Backend, Index> sorted(sorted_view, false);
        starts_.resize(starts.size());
        sorted_.resize(sorted.size());
        for (Size i = 0; i < starts.size(); ++i) starts_[i] = starts[i];
        for (Size i = 0; i < sorted.size(); ++i) sorted_[i] = sorted[i];

        if (n_bins_ > 0) {
            auto smoothing_view = cells.smoothing();
            backend::HostBuffer<Backend, Real> smoothing(smoothing_view, false);
            smoothing_.resize(smoothing.size());
            for (Size i = 0; i < smoothing.size(); ++i) smoothing_[i] = smoothing[i];
            for (int b = 0; b < n_bins_; ++b) {
                IndexView bs = cells.bin_starts(b);
                IndexView bj = cells.bin_sorted(b);
                backend::HostBuffer<Backend, Index> hstarts(bs, false);
                backend::HostBuffer<Backend, Index> hsorted(bj, false);
                bin_starts_[b].resize(hstarts.size());
                bin_sorted_[b].resize(hsorted.size());
                for (Size i = 0; i < hstarts.size(); ++i) bin_starts_[b][i] = hstarts[i];
                for (Size i = 0; i < hsorted.size(); ++i) bin_sorted_[b][i] = hsorted[i];
                bin_dims_[b] = cells.bin_dimensions(b);
                bin_cell_size_[b] = cells.bin_cell_size(b);
                bin_max_h_[b] = cells.bin_max_h(b);
            }
        }
    }

    template <class F>
    void for_neighbors(Size i, const Vec3& position, const F& f) const {
        if (n_bins_ > 0 && smoothing_.size() == n_) {
            const Real h_i = smoothing_[i];
            for (int b = 0; b < n_bins_; ++b) {
                if (bin_starts_[b].empty()) continue;
                const Real support = h_i + bin_max_h_[b];
                const Real cell = bin_cell_size_[b];
                int radius = static_cast<int>(support / cell);
                if (Real(radius) * cell < support) ++radius;
                if (radius < 0) continue;
                const Vec3i base = cell_coord(position, bin_dims_[b], cell);
                int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
                axis_range(base.x, radius, bin_dims_[b].x, domain_.is_periodic(0), x0, x1);
                axis_range(base.y, radius, bin_dims_[b].y, domain_.is_periodic(1), y0, y1);
                axis_range(base.z, radius, bin_dims_[b].z, domain_.is_periodic(2), z0, z1);
                for (int cz = z0; cz <= z1; ++cz) {
                    const int z = domain_.is_periodic(2) ? positive_mod(cz, bin_dims_[b].z) : cz;
                    for (int cy = y0; cy <= y1; ++cy) {
                        const int y = domain_.is_periodic(1) ? positive_mod(cy, bin_dims_[b].y) : cy;
                        for (int cx = x0; cx <= x1; ++cx) {
                            const int x = domain_.is_periodic(0) ? positive_mod(cx, bin_dims_[b].x) : cx;
                            const Index c = flat(x, y, z, bin_dims_[b]);
                            const Index begin = bin_starts_[b][static_cast<std::size_t>(c)];
                            const Index end = bin_starts_[b][static_cast<std::size_t>(c + 1)];
                            for (Index k = begin; k < end; ++k) {
                                const Index j = bin_sorted_[b][static_cast<std::size_t>(k)];
                                if (j != Index(i)) f(j);
                            }
                        }
                    }
                }
            }
            return;
        }
        if (starts_.empty()) return;
        const Vec3i base = cell_coord(position, dims_, cell_size_);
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
                    const Index c = flat(cx, cy, cz, dims_);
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
    Vec3i cell_coord(const Vec3& p, const Vec3i& dims, Real cell) const {
        const Vec3 q = domain_.wrap(p);
        const Vec3 rel = q - domain_.lower;
        int cx = to_cell(rel.x, dims.x, cell);
        int cy = to_cell(rel.y, dims.y, cell);
        int cz = to_cell(rel.z, dims.z, cell);
        if (domain_.is_periodic(0)) cx = positive_mod(cx, dims.x);
        if (domain_.is_periodic(1)) cy = positive_mod(cy, dims.y);
        if (domain_.is_periodic(2)) cz = positive_mod(cz, dims.z);
        return Vec3i(cx, cy, cz);
    }
    static int floor_to_int(Real x) {
        int i = int(x);
        if (Real(i) > x) --i;
        return i;
    }
    static int to_cell(Real x, int dim, Real cell) {
        if (dim <= 1) return 0;
        int c = floor_to_int(x / cell);
        if (c < 0) c = 0;
        if (c >= dim) c = dim - 1;
        return c;
    }
    static Index flat(int cx, int cy, int cz, const Vec3i& dims) {
        return Index(cx + dims.x * (cy + dims.y * cz));
    }
    static void axis_range(int base, int radius, int dim, bool periodic,
                           int& lo, int& hi) {
        if (dim <= 1) { lo = 0; hi = 0; return; }
        if (periodic) {
            if (2 * radius + 1 >= dim) { lo = 0; hi = dim - 1; }
            else { lo = base - radius; hi = base + radius; }
        } else {
            lo = base - radius < 0 ? 0 : base - radius;
            hi = base + radius >= dim ? dim - 1 : base + radius;
        }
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
    int n_bins_;
    std::vector<Real> smoothing_;
    std::vector<Index> bin_starts_[MaxBins];
    std::vector<Index> bin_sorted_[MaxBins];
    Vec3i bin_dims_[MaxBins];
    Real bin_cell_size_[MaxBins];
    Real bin_max_h_[MaxBins];
};

} // namespace neighbor
} // namespace sph
