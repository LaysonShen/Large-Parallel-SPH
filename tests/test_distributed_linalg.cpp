#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#include "fake_cluster_comm.hpp"
#include "sph/sph.hpp"

namespace {

using sph::Index;
using sph::Real;
using sph::Size;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

Real exact_solution(Size global, Size n) {
    const Real pi = Real(3.14159265358979323846);
    return std::sin(pi * static_cast<Real>(global + 1) /
                    static_cast<Real>(n + 1));
}

sph::linalg::DistributedCsrMatrix make_laplacian(int rank, int ranks, Size n) {
    const sph::linalg::RowPartition partition =
        sph::linalg::RowPartition::uniform(n, ranks);
    sph::linalg::DistributedCsrMatrix matrix;
    matrix.partition = partition;
    matrix.rank = rank;
    for (Size global = partition.offsets[static_cast<std::size_t>(rank)];
         global < partition.offsets[static_cast<std::size_t>(rank) + 1];
         ++global) {
        std::vector<Index> columns;
        std::vector<Real> values;
        if (global > 0) {
            columns.push_back(static_cast<Index>(global - 1));
            values.push_back(Real(-1));
        }
        columns.push_back(static_cast<Index>(global));
        values.push_back(Real(2));
        if (global + 1 < n) {
            columns.push_back(static_cast<Index>(global + 1));
            values.push_back(Real(-1));
        }
        matrix.add_row(columns, values);
    }
    return matrix;
}

void test_distributed_cg() {
    const int ranks = 3;
    const Size n = 60;
    sph::test::FakeCluster cluster(ranks);
    std::vector<std::vector<Real> > gathered(static_cast<std::size_t>(ranks));
    std::vector<sph::linalg::SolverResult> results(
        static_cast<std::size_t>(ranks));
    std::vector<std::vector<Real> > bicg_gathered(
        static_cast<std::size_t>(ranks));
    std::vector<sph::linalg::SolverResult> bicg_results(
        static_cast<std::size_t>(ranks));
    std::vector<std::thread> threads;
    for (int rank = 0; rank < ranks; ++rank) {
        threads.push_back(std::thread([&, rank] {
            sph::test::FakeComm comm(cluster, rank);
            sph::linalg::DistributedCsrMatrix matrix =
                make_laplacian(rank, ranks, n);
            matrix.setup_exchange(comm);
            std::vector<Real> rhs(matrix.local_rows, Real(0));
            for (Size local = 0; local < matrix.local_rows; ++local) {
                const Size global =
                    matrix.partition.local_to_global(rank, local);
                const Real left = global > 0 ? exact_solution(global - 1, n)
                                             : Real(0);
                const Real right = global + 1 < n
                                       ? exact_solution(global + 1, n)
                                       : Real(0);
                rhs[local] = Real(2) * exact_solution(global, n) - left - right;
            }
            std::vector<Real> solution;
            sph::linalg::SolverOptions options;
            options.relative_tolerance = Real(1e-12);
            options.max_iterations = 500;
            results[static_cast<std::size_t>(rank)] =
                sph::linalg::distributed_cg(matrix, rhs, solution, comm, options);
            gathered[static_cast<std::size_t>(rank)] = solution;

            std::vector<Real> bicg_solution;
            bicg_results[static_cast<std::size_t>(rank)] =
                sph::linalg::distributed_bicgstab(
                    matrix, rhs, bicg_solution, comm, options);
            bicg_gathered[static_cast<std::size_t>(rank)] = bicg_solution;
        }));
    }
    for (Size i = 0; i < threads.size(); ++i) threads[i].join();

    for (int rank = 0; rank < ranks; ++rank) {
        check(results[static_cast<std::size_t>(rank)].converged,
              "distributed CG converged");
    }
    Real max_error = Real(0);
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& values = gathered[static_cast<std::size_t>(rank)];
        const Size offset =
            sph::linalg::RowPartition::uniform(n, ranks).offsets[
                static_cast<std::size_t>(rank)];
        for (Size i = 0; i < values.size(); ++i) {
            const Real error = std::fabs(values[i] - exact_solution(offset + i, n));
            if (error > max_error) max_error = error;
        }
    }
    check(max_error < Real(1e-8), "distributed CG matches the exact solution");

    for (int rank = 0; rank < ranks; ++rank) {
        check(bicg_results[static_cast<std::size_t>(rank)].converged,
              "distributed BiCGSTAB converged");
    }
    Real bicg_max_error = Real(0);
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& values = bicg_gathered[static_cast<std::size_t>(rank)];
        const Size offset =
            sph::linalg::RowPartition::uniform(n, ranks).offsets[
                static_cast<std::size_t>(rank)];
        for (Size i = 0; i < values.size(); ++i) {
            const Real error =
                std::fabs(values[i] - exact_solution(offset + i, n));
            if (error > bicg_max_error) bicg_max_error = error;
        }
    }
    check(bicg_max_error < Real(1e-8),
          "distributed BiCGSTAB matches the exact solution");
}

} // namespace

int main() {
    test_distributed_cg();
    if (failures != 0) {
        std::cerr << failures << " distributed linear algebra checks failed\n";
        return 1;
    }
    std::cout << "distributed linear algebra checks passed\n";
    return 0;
}
