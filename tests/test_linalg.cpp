#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "sph/backend/serial_backend.hpp"
#include "sph/core/types.hpp"
#include "sph/linalg/iterative_solver.hpp"
#include "sph/linalg/csr_matrix.hpp"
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

    std::vector<sph::Real> amg_solution;
    const sph::linalg::SolverResult amg = sph::linalg::solve_sparse(
        matrix, rhs, amg_solution, sph::linalg::SolverKind::ConjugateGradient,
        sph::linalg::PreconditionerKind::Amg, options);
    check(amg.converged, "AMG-CG converged");
    check(sph::linalg::residual_norm(matrix, amg_solution, rhs) <
              sph::Real(1e-8),
          "AMG-CG residual is small");

    std::vector<sph::Real> sor_solution;
    sph::linalg::SolverOptions sor_options;
    sor_options.relative_tolerance = sph::Real(1e-8);
    sor_options.max_iterations = 5000;
    const sph::linalg::SolverResult sor = sph::linalg::sor_solve(
        matrix, rhs, sor_solution, sph::Real(1.5), sor_options);
    check(sor.converged, "SOR converged");
    check(sph::linalg::residual_norm(matrix, sor_solution, rhs) <
              sph::Real(1e-6),
          "SOR residual is small");
    sph::Real sor_error = sph::Real(0);
    for (sph::Size i = 0; i < exact.size(); ++i) {
        const sph::Real error = std::fabs(sor_solution[i] - exact[i]);
        if (error > sor_error) sor_error = error;
    }
    check(sor_error < sph::Real(1e-4), "SOR matches the exact solution");

    std::vector<sph::Real> rb_solution;
    const sph::linalg::SolverResult rb = sph::linalg::red_black_sor_solve(
        matrix, rhs, rb_solution, sph::Real(1.5), sor_options);
    check(rb.converged, "red-black SOR converged");
    check(sph::linalg::residual_norm(matrix, rb_solution, rhs) <
              sph::Real(1e-6),
          "red-black SOR residual is small");
    sph::Real rb_error = sph::Real(0);
    for (sph::Size i = 0; i < exact.size(); ++i) {
        const sph::Real error = std::fabs(rb_solution[i] - exact[i]);
        if (error > rb_error) rb_error = error;
    }
    check(rb_error < sph::Real(1e-4),
          "red-black SOR matches the exact solution");

    sph::linalg::SolverOptions absolute_options;
    absolute_options.relative_tolerance = sph::Real(0);
    absolute_options.absolute_tolerance = sph::Real(1e-6);
    absolute_options.max_iterations = 5000;
    std::vector<sph::Real> absolute_solution;
    const sph::linalg::SolverResult absolute_result =
        sph::linalg::sor_solve(matrix, rhs, absolute_solution,
                              sph::Real(1.5), absolute_options);
    check(absolute_result.converged,
          "SOR honors the absolute residual criterion");
    check(sph::linalg::residual_norm(matrix, absolute_solution, rhs) <=
              sph::Real(1e-6),
          "SOR stops at the requested absolute residual");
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

    std::vector<sph::Real> gmres_solution;
    const sph::linalg::SolverResult gmres = sph::linalg::solve_sparse(
        matrix, rhs, gmres_solution, sph::linalg::SolverKind::Gmres,
        sph::linalg::PreconditionerKind::Jacobi, options);
    check(gmres.converged, "GMRES converged");
    check(sph::linalg::residual_norm(matrix, gmres_solution, rhs) <
              sph::Real(1e-8),
          "GMRES residual is small");

    std::vector<sph::Real> ilu_solution;
    const sph::linalg::SolverResult ilu = sph::linalg::solve_sparse(
        matrix, rhs, ilu_solution, sph::linalg::SolverKind::BiCGSTAB,
        sph::linalg::PreconditionerKind::Ilu, options);
    check(ilu.converged, "ILU-preconditioned BiCGSTAB converged");
    check(sph::linalg::residual_norm(matrix, ilu_solution, rhs) <
              sph::Real(1e-8),
          "ILU-preconditioned BiCGSTAB residual is small");

    std::vector<sph::Real> ssor_solution;
    const sph::linalg::SolverResult ssor = sph::linalg::solve_sparse(
        matrix, rhs, ssor_solution, sph::linalg::SolverKind::BiCGSTAB,
        sph::linalg::PreconditionerKind::Ssor, options);
    check(ssor.converged, "SSOR-preconditioned BiCGSTAB converged");
    check(sph::linalg::residual_norm(matrix, ssor_solution, rhs) <
              sph::Real(1e-8),
          "SSOR-preconditioned BiCGSTAB residual is small");

    std::vector<sph::Real> ilu0_solution;
    const sph::linalg::SolverResult ilu0 = sph::linalg::solve_sparse(
        matrix, rhs, ilu0_solution, sph::linalg::SolverKind::BiCGSTAB,
        sph::linalg::PreconditionerKind::IluZero, options);
    check(ilu0.converged, "ILU(0)-preconditioned BiCGSTAB converged");
    check(sph::linalg::residual_norm(matrix, ilu0_solution, rhs) <
              sph::Real(1e-8),
          "ILU(0)-preconditioned BiCGSTAB residual is small");

    std::vector<sph::Real> amg_solution;
    const sph::linalg::SolverResult amg = sph::linalg::solve_sparse(
        matrix, rhs, amg_solution, sph::linalg::SolverKind::BiCGSTAB,
        sph::linalg::PreconditionerKind::Amg, options);
    check(amg.converged, "AMG-BiCGSTAB converged");
    check(sph::linalg::residual_norm(matrix, amg_solution, rhs) <
              sph::Real(1e-8),
          "AMG-BiCGSTAB residual is small");
}

void test_ilu0_rejects_missing_diagonal() {
    sph::linalg::SparseMatrixBuilder builder(2, 2);
    builder.add(0, 1, sph::Real(1));
    builder.add(1, 0, sph::Real(1));
    const Eigen::SparseMatrix<sph::Real> matrix = builder.compressed();
    const std::vector<sph::Real> rhs(2, sph::Real(1));
    std::vector<sph::Real> solution;
    bool threw = false;
    try {
        sph::linalg::solve_sparse(
            matrix, rhs, solution, sph::linalg::SolverKind::BiCGSTAB,
            sph::linalg::PreconditionerKind::IluZero);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "ILU(0) rejects a matrix without a diagonal");
}

void test_ssor_smoother() {
    const int n = 10;
    sph::linalg::SparseMatrixBuilder builder(n, n);
    for (int i = 0; i < n; ++i) {
        builder.add(i, i, sph::Real(2));
        if (i > 0) builder.add(i, i - 1, sph::Real(-1));
        if (i < n - 1) builder.add(i, i + 1, sph::Real(-1));
    }
    const Eigen::SparseMatrix<sph::Real> matrix = builder.compressed();
    sph::linalg::SsorSmoother smoother(sph::Real(1));
    smoother.compute(matrix);
    const std::vector<sph::Real> rhs(n, sph::Real(1));
    const std::vector<sph::Real> solution = smoother.apply(rhs);
    check(solution.size() == rhs.size(), "SSOR preserves the vector size");
    for (sph::Size i = 0; i < solution.size(); ++i) {
        check(std::isfinite(solution[i]), "SSOR output is finite");
    }
    const std::vector<sph::Real> zero(n, sph::Real(0));
    const sph::Real before =
        sph::linalg::residual_norm(matrix, zero, rhs);
    const sph::Real after =
        sph::linalg::residual_norm(matrix, solution, rhs);
    check(after < before, "one SSOR sweep reduces the residual");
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

void test_csr_matrix() {
    using Backend = sph::backend::SerialBackend;
    sph::linalg::SparseMatrixBuilder builder(3, 4);
    builder.add(0, 1, sph::Real(2));
    builder.add(0, 3, sph::Real(3));
    builder.add(2, 0, sph::Real(4));
    builder.add(2, 1, sph::Real(5));
    builder.add(2, 2, sph::Real(6));
    builder.add(2, 1, sph::Real(7));

    const sph::linalg::CsrMatrix<Backend> matrix =
        sph::linalg::CsrMatrix<Backend>::from_builder(builder);
    check(matrix.rows() == 3, "CSR row count");
    check(matrix.columns() == 4, "CSR column count");
    check(matrix.nonzeros() == 5, "CSR duplicate entries are merged");
    check(matrix.row_offsets()[0] == 0 && matrix.row_offsets()[1] == 2 &&
              matrix.row_offsets()[2] == 2 && matrix.row_offsets()[3] == 5,
          "CSR row offsets include an empty row");
    check(matrix.column_indices()[2] == 0 &&
              matrix.column_indices()[3] == 1 &&
              matrix.column_indices()[4] == 2,
          "CSR columns are sorted per row");
    check(matrix.values()[3] == sph::Real(12),
          "CSR duplicate values are summed");

    auto x = Backend::make_view<sph::Real>(4);
    x[0] = sph::Real(1);
    x[1] = sph::Real(2);
    x[2] = sph::Real(3);
    x[3] = sph::Real(4);
    auto y = Backend::make_view<sph::Real>(3);
    matrix.multiply(x, y);
    check(y[0] == sph::Real(16), "CSR multiply row 0");
    check(y[1] == sph::Real(0), "CSR multiply empty row");
    check(y[2] == sph::Real(46), "CSR multiply row 2");

    auto short_x = Backend::make_view<sph::Real>(3);
    bool rejected = false;
    try {
        matrix.multiply(short_x, y);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "CSR multiply rejects a short input");

    rejected = false;
    try {
        sph::linalg::CsrMatrix<Backend> bad(
            2, 2, std::vector<sph::Index>{0, 1}, std::vector<sph::Index>{0},
            std::vector<sph::Real>{1});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "CSR constructor rejects inconsistent offsets");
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
    test_ssor_smoother();
    test_ilu0_rejects_missing_diagonal();
    test_zero_rhs();
    test_csr_matrix();

    if (failures != 0) {
        std::cerr << failures << " linear algebra checks failed\n";
        return 1;
    }
    std::cout << "linear algebra checks passed\n";
    return 0;
#endif
}
