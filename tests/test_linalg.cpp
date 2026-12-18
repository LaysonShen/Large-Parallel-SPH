#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/linalg/iterative_solver.hpp"
#include "sph/linalg/sparse_matrix.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

sph::Real exact_value(int i, int j, int n) {
    const sph::Real pi = sph::Real(3.14159265358979323846);
    return std::sin(pi * static_cast<sph::Real>(i) / static_cast<sph::Real>(n - 1)) *
           std::sin(pi * static_cast<sph::Real>(j) / static_cast<sph::Real>(n - 1));
}

void test_poisson_cg() {
    const int n = 24;
    const sph::Index size = n * n;
    sph::linalg::SparseMatrixBuilder builder(size, size);
    std::vector<sph::Real> exact(static_cast<sph::Size>(size), sph::Real(0));
    std::vector<sph::Real> rhs(static_cast<sph::Size>(size), sph::Real(0));

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const sph::Index row = static_cast<sph::Index>(j * n + i);
            exact[static_cast<sph::Size>(row)] = exact_value(i, j, n);
            if (i == 0 || i == n - 1 || j == 0 || j == n - 1) {
                builder.add(row, row, sph::Real(1));
                rhs[static_cast<sph::Size>(row)] = exact[static_cast<sph::Size>(row)];
            } else {
                builder.add(row, row, sph::Real(4));
                if (i > 1) builder.add(row, row - 1, sph::Real(-1));
                if (i < n - 2) builder.add(row, row + 1, sph::Real(-1));
                if (j > 1) builder.add(row, row - n, sph::Real(-1));
                if (j < n - 2) builder.add(row, row + n, sph::Real(-1));
            }
        }
    }

    const Eigen::SparseMatrix<sph::Real> matrix = builder.compressed();
    // Interior forcing from the known exact solution.
    const Eigen::VectorXd expected =
        Eigen::Map<const Eigen::VectorXd>(exact.data(), static_cast<Eigen::Index>(exact.size()));
    const Eigen::VectorXd b = matrix * expected;
    for (sph::Size i = 0; i < rhs.size(); ++i) {
        rhs[i] = b[static_cast<Eigen::Index>(i)];
    }

    std::vector<sph::Real> solution;
    sph::linalg::SolverOptions options;
    options.relative_tolerance = sph::Real(1e-12);
    options.max_iterations = 2000;
    const sph::linalg::SolverResult result = sph::linalg::solve_sparse(
        matrix, rhs, solution, sph::linalg::SolverKind::ConjugateGradient, options);

    check(result.converged, "CG converged");
    check(result.iterations > 0, "CG reported iterations");
    check(sph::linalg::residual_norm(matrix, solution, rhs) < sph::Real(1e-8),
          "CG residual is small");

    sph::Real max_error = sph::Real(0);
    for (sph::Size i = 0; i < exact.size(); ++i) {
        const sph::Real error = std::fabs(solution[i] - exact[i]);
        if (error > max_error) max_error = error;
    }
    check(max_error < sph::Real(1e-8), "CG matches the exact solution");
}

void test_nonsymmetric_bicgstab() {
    const int n = 20;
    const sph::Index size = n * n;
    sph::linalg::SparseMatrixBuilder builder(size, size);
    std::vector<sph::Real> exact(static_cast<sph::Size>(size), sph::Real(0));

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const sph::Index row = static_cast<sph::Index>(j * n + i);
            exact[static_cast<sph::Size>(row)] = exact_value(i, j, n);
            if (i == 0 || i == n - 1 || j == 0 || j == n - 1) {
                builder.add(row, row, sph::Real(1));
            } else {
                builder.add(row, row, sph::Real(4));
                builder.add(row, row - 1, sph::Real(-1.2));
                builder.add(row, row + 1, sph::Real(-0.8));
                builder.add(row, row - n, sph::Real(-1.1));
                builder.add(row, row + n, sph::Real(-0.9));
            }
        }
    }

    const Eigen::SparseMatrix<sph::Real> matrix = builder.compressed();
    const Eigen::VectorXd expected =
        Eigen::Map<const Eigen::VectorXd>(exact.data(), static_cast<Eigen::Index>(exact.size()));
    const Eigen::VectorXd b_eigen = matrix * expected;
    std::vector<sph::Real> rhs(static_cast<sph::Size>(size));
    for (sph::Size i = 0; i < rhs.size(); ++i) {
        rhs[i] = b_eigen[static_cast<Eigen::Index>(i)];
    }

    std::vector<sph::Real> solution;
    sph::linalg::SolverOptions options;
    options.relative_tolerance = sph::Real(1e-12);
    options.max_iterations = 3000;
    const sph::linalg::SolverResult result = sph::linalg::solve_sparse(
        matrix, rhs, solution, sph::linalg::SolverKind::BiCGSTAB, options);

    check(result.converged, "BiCGSTAB converged");
    check(sph::linalg::residual_norm(matrix, solution, rhs) < sph::Real(1e-8),
          "BiCGSTAB residual is small");

    sph::Real max_error = sph::Real(0);
    for (sph::Size i = 0; i < exact.size(); ++i) {
        const sph::Real error = std::fabs(solution[i] - exact[i]);
        if (error > max_error) max_error = error;
    }
    check(max_error < sph::Real(1e-8), "BiCGSTAB matches the exact solution");
}

void test_builder_and_validation() {
    sph::linalg::SparseMatrixBuilder builder(2, 2);
    builder.add(0, 0, sph::Real(1));
    builder.add(0, 0, sph::Real(2));
    builder.add(1, 1, sph::Real(5));
    const Eigen::SparseMatrix<sph::Real> matrix = builder.compressed();
    check(matrix.coeff(0, 0) == sph::Real(3), "duplicate triplets are summed");
    check(matrix.coeff(1, 1) == sph::Real(5), "diagonal entry is preserved");

    bool threw = false;
    try {
        builder.add(2, 0, sph::Real(1));
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw, "out-of-range entry is rejected");

    threw = false;
    try {
        sph::linalg::SparseMatrixBuilder invalid(-1, 2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "negative dimensions are rejected");
}

void test_zero_rhs() {
    sph::linalg::SparseMatrixBuilder builder(3, 3);
    for (int i = 0; i < 3; ++i) builder.add(i, i, sph::Real(2));
    const Eigen::SparseMatrix<sph::Real> matrix = builder.compressed();
    const std::vector<sph::Real> rhs(3, sph::Real(0));
    std::vector<sph::Real> solution;
    const sph::linalg::SolverResult result = sph::linalg::solve_sparse(
        matrix, rhs, solution, sph::linalg::SolverKind::ConjugateGradient);
    check(result.converged, "zero RHS converges");
    check(solution.size() == 3, "zero RHS returns a full solution");
    for (sph::Size i = 0; i < solution.size(); ++i) {
        check(solution[i] == sph::Real(0), "zero RHS gives zero solution");
    }
}

} // namespace

int main() {
#if !defined(SPH_HAS_EIGEN)
    std::cerr << "Eigen is required for sph-linalg-tests\n";
    return 1;
#else
    test_poisson_cg();
    test_nonsymmetric_bicgstab();
    test_builder_and_validation();
    test_zero_rhs();

    if (failures != 0) {
        std::cerr << failures << " linear algebra checks failed\n";
        return 1;
    }
    std::cout << "linear algebra checks passed\n";
    return 0;
#endif
}
