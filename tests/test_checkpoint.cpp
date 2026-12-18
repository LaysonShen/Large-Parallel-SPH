#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/data/particle_set.hpp"
#include "sph/io/checkpoint.hpp"

namespace checkpoint_test {

using B = sph::backend::SerialBackend;
using sph::Index;
using sph::ParticleSet;
using sph::Real;
using sph::Size;
using sph::Vec3;
using sph::io::CheckpointMetadata;
using sph::io::read_checkpoint;
using sph::io::write_checkpoint;

int failures = 0;

} // namespace checkpoint_test

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << __FILE__ << ':' << __LINE__                          \
                      << " CHECK failed: " #cond "\n";                        \
            ++::checkpoint_test::failures;                                   \
        }                                                                    \
    } while (0)

namespace checkpoint_test {

template <class F>
void expect_runtime_error(const F& f, const char* what, int line) {
    bool thrown = false;
    try {
        f();
    } catch (const std::runtime_error&) {
        thrown = true;
    } catch (...) {
    }
    if (!thrown) {
        std::cerr << "expected std::runtime_error: " << what << " (line " << line << ")\n";
        ++failures;
    }
}

} // namespace checkpoint_test

#define EXPECT_THROW(expr, what)                                             \
    ::checkpoint_test::expect_runtime_error([&]() { expr; }, what, __LINE__)

namespace checkpoint_test {

bool nearly_equal(Real a, Real b) {
    const Real scale = Real(1) + std::fabs(a) + std::fabs(b);
    return std::fabs(a - b) <= Real(1e-12) * scale;
}

bool vec_equal(const Vec3& a, const Vec3& b) {
    return nearly_equal(a.x, b.x) && nearly_equal(a.y, b.y) && nearly_equal(a.z, b.z);
}

bool metadata_equal(const CheckpointMetadata& a, const CheckpointMetadata& b) {
    return a.magic == b.magic && a.version == b.version && a.step == b.step &&
           nearly_equal(a.dt, b.dt) && a.rank == b.rank && a.rank_count == b.rank_count &&
           nearly_equal(a.slab_lower, b.slab_lower) &&
           nearly_equal(a.slab_upper, b.slab_upper) && a.periodic == b.periodic &&
           a.particle_count == b.particle_count;
}

void fill_particle(ParticleSet<B>& particles, Size i, Real base) {
    particles.position[i] = Vec3(base, base + Real(0.25), base + Real(0.5));
    particles.velocity[i] = Vec3(-base, base * Real(2), base + Real(1));
    particles.acceleration[i] = Vec3(base * Real(3), -base, base / Real(2));
    particles.mass[i] = Real(1) + base;
    particles.density[i] = Real(1000) + base;
    particles.pressure[i] = Real(10) * base;
    particles.material[i] = static_cast<Index>(static_cast<int>(base) % 2);
}

bool particle_equal(const ParticleSet<B>& a, Size i, const ParticleSet<B>& b, Size j) {
    return vec_equal(a.position[i], b.position[j]) && vec_equal(a.velocity[i], b.velocity[j]) &&
           vec_equal(a.acceleration[i], b.acceleration[j]) &&
           nearly_equal(a.mass[i], b.mass[j]) && nearly_equal(a.density[i], b.density[j]) &&
           nearly_equal(a.pressure[i], b.pressure[j]) && a.material[i] == b.material[j];
}

std::vector<unsigned char> read_file_bytes(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(in),
                                     std::istreambuf_iterator<char>());
}

void write_file_bytes(const std::string& path, const std::vector<unsigned char>& bytes) {
    std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
}

void test_roundtrip() {
    const std::string path = "test_checkpoint_roundtrip.bin";
    ParticleSet<B> particles;
    particles.resize(3);
    for (Size i = 0; i < particles.size(); ++i) fill_particle(particles, i, Real(10 * (i + 1)));

    CheckpointMetadata metadata;
    metadata.step = 42;
    metadata.dt = Real(0.0005);
    metadata.rank = 2;
    metadata.rank_count = 5;
    metadata.slab_lower = Real(-0.25);
    metadata.slab_upper = Real(1.75);
    metadata.periodic = true;
    metadata.particle_count = 3;

    write_checkpoint(path, particles, metadata);

    CheckpointMetadata restored_metadata;
    ParticleSet<B> restored = read_checkpoint<B>(path, restored_metadata);

    CHECK(restored.size() == 3);
    CHECK(restored.local_size() == 3);
    CHECK(metadata_equal(metadata, restored_metadata));
    for (Size i = 0; i < 3; ++i) CHECK(particle_equal(particles, i, restored, i));

    std::remove(path.c_str());
}

void test_empty() {
    const std::string path = "test_checkpoint_empty.bin";
    ParticleSet<B> particles;
    particles.resize(0);

    CheckpointMetadata metadata;
    metadata.step = 7;
    metadata.dt = Real(0.01);
    metadata.particle_count = 0;

    write_checkpoint(path, particles, metadata);

    CheckpointMetadata restored_metadata;
    ParticleSet<B> restored = read_checkpoint<B>(path, restored_metadata);

    CHECK(restored.size() == 0);
    CHECK(restored.local_size() == 0);
    CHECK(metadata_equal(metadata, restored_metadata));

    std::remove(path.c_str());
}

void test_ghost_prefix_truncation() {
    const std::string path = "test_checkpoint_ghost.bin";
    ParticleSet<B> particles;
    particles.resize(6);
    for (Size i = 0; i < particles.size(); ++i) fill_particle(particles, i, Real(100 * (i + 1)));
    particles.set_local_count(4);

    CheckpointMetadata metadata;
    metadata.rank = 1;
    metadata.rank_count = 3;
    metadata.particle_count = 4;

    write_checkpoint(path, particles, metadata);

    CheckpointMetadata restored_metadata;
    ParticleSet<B> restored = read_checkpoint<B>(path, restored_metadata);

    CHECK(restored.size() == 4);
    CHECK(restored.local_size() == 4);
    CHECK(restored_metadata.particle_count == 4);
    for (Size i = 0; i < 4; ++i) CHECK(particle_equal(particles, i, restored, i));
    // Ghost entries 4 and 5 must not have been persisted.
    CHECK(!vec_equal(restored.position[3], particles.position[4]));

    std::remove(path.c_str());
}

void test_rejections() {
    const std::string good_path = "test_checkpoint_good.bin";
    const std::string bad_path = "test_checkpoint_bad.bin";

    ParticleSet<B> particles;
    particles.resize(2);
    for (Size i = 0; i < particles.size(); ++i) fill_particle(particles, i, Real(5 * (i + 1)));

    CheckpointMetadata metadata;
    metadata.particle_count = 2;
    write_checkpoint(good_path, particles, metadata);
    const std::vector<unsigned char> good = read_file_bytes(good_path);

    // Truncated payload.
    std::vector<unsigned char> truncated(good.begin(), good.begin() + good.size() / 2);
    write_file_bytes(bad_path, truncated);
    {
        CheckpointMetadata m;
        EXPECT_THROW(read_checkpoint<B>(bad_path, m), "truncated payload");
    }

    // Corrupt magic.
    std::vector<unsigned char> corrupt_magic = good;
    corrupt_magic[0] = 'X';
    write_file_bytes(bad_path, corrupt_magic);
    {
        CheckpointMetadata m;
        EXPECT_THROW(read_checkpoint<B>(bad_path, m), "corrupt magic");
    }

    // Wrong version (version field follows the 8-byte magic).
    std::vector<unsigned char> wrong_version = good;
    const std::uint32_t bad_version = 0xDEADBEEFu;
    std::memcpy(&wrong_version[8], &bad_version, sizeof(bad_version));
    write_file_bytes(bad_path, wrong_version);
    {
        CheckpointMetadata m;
        EXPECT_THROW(read_checkpoint<B>(bad_path, m), "wrong version");
    }

    // Corrupt particle count (header offset 53) that cannot match the payload.
    std::vector<unsigned char> wrong_count = good;
    const std::uint64_t huge_count = 0xFFFFFFFFu;
    std::memcpy(&wrong_count[53], &huge_count, sizeof(huge_count));
    write_file_bytes(bad_path, wrong_count);
    {
        CheckpointMetadata m;
        EXPECT_THROW(read_checkpoint<B>(bad_path, m), "corrupt particle count");
    }

    std::remove(good_path.c_str());
    std::remove(bad_path.c_str());
}

} // namespace checkpoint_test

int main() {
    checkpoint_test::test_roundtrip();
    checkpoint_test::test_empty();
    checkpoint_test::test_ghost_prefix_truncation();
    checkpoint_test::test_rejections();

    if (checkpoint_test::failures != 0) {
        std::cerr << checkpoint_test::failures << " checkpoint checks failed\n";
        return 1;
    }
    std::cout << "checkpoint checks passed\n";
    return 0;
}
