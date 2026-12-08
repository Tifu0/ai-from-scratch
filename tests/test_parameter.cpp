#include "ai/parameter.hpp"
#include "test_utils.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

template <typename ExceptionType, typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        threw = true;
    }
    AI_CHECK_MSG(threw, message);
}

void test_default_construction() {
    ai::Parameter param;
    AI_CHECK_MSG(param.empty(), "default parameter should be empty");
    AI_CHECK_MSG(param.rows() == 0, "default parameter rows should be 0");
    AI_CHECK_MSG(param.cols() == 0, "default parameter cols should be 0");
    AI_CHECK_MSG(param.size() == 0, "default parameter size should be 0");
    AI_CHECK_MSG(param.shapes_match(), "default parameter shapes should match");
}

void test_sized_construction() {
    ai::Parameter param(3, 4);
    AI_CHECK_MSG(!param.empty(), "sized parameter should not be empty");
    AI_CHECK_MSG(param.rows() == 3, "sized parameter rows mismatch");
    AI_CHECK_MSG(param.cols() == 4, "sized parameter cols mismatch");
    AI_CHECK_MSG(param.size() == 12, "sized parameter size mismatch");
    AI_CHECK_MSG(param.shapes_match(), "sized parameter shapes should match");
    AI_CHECK_MSG(param.data.isZero(0.0f), "sized parameter data should be zero");
    AI_CHECK_MSG(param.grad.isZero(0.0f), "sized parameter grad should be zero");
}

void test_initial_data_construction() {
    Eigen::MatrixXf init(2, 3);
    init << 1.5f, -2.0f, 3.25f,
            0.0f,  4.0f, -1.25f;

    ai::Parameter param(init);
    AI_CHECK_MSG(!param.empty(), "initial_data parameter should not be empty");
    AI_CHECK_MSG(param.rows() == 2, "initial_data rows mismatch");
    AI_CHECK_MSG(param.cols() == 3, "initial_data cols mismatch");
    AI_CHECK_MSG(param.shapes_match(), "initial_data shapes should match");
    AI_CHECK_MSG(param.data.isApprox(init, 1e-6f), "initial_data values mismatch");
    AI_CHECK_MSG(param.grad.isZero(0.0f), "initial_data grad should be zero");
}

void test_zero_grad_and_accumulate() {
    ai::Parameter param(2, 2);

    Eigen::MatrixXf g1(2, 2);
    g1 << 1.0f, -2.0f,
          0.5f,  3.5f;

    Eigen::MatrixXf g2(2, 2);
    g2 << -0.5f, 4.0f,
           1.5f, -1.5f;

    param.accumulate_grad(g1);
    param.accumulate_grad(g2);

    Eigen::MatrixXf expected = g1 + g2;
    AI_CHECK_MSG(param.grad.isApprox(expected, 1e-6f), "accumulated grad mismatch");

    // Accumulate an Eigen expression directly without constructing a temporary MatrixXf.
    param.accumulate_grad(g1 + g2);
    AI_CHECK_MSG(param.grad.isApprox(2.0f * expected, 1e-6f),
          "expression accumulate_grad mismatch");

    // Accumulate a matrix product via accumulate_grad_noalias.
    Eigen::MatrixXf a(3, 2);
    a << 1.0f, -0.5f,
         2.0f,  1.5f,
        -1.0f,  0.5f;
    Eigen::MatrixXf b(3, 2);
    b << 0.5f,  1.0f,
        -1.0f,  2.0f,
         1.5f, -0.5f;
    param.zero_grad();
    param.accumulate_grad_noalias(a.transpose() * b);
    const Eigen::MatrixXf expected_prod = a.transpose() * b;
    AI_CHECK_MSG(param.grad.isApprox(expected_prod, 1e-6f),
          "accumulate_grad_noalias GEMM mismatch");

    // Accumulate a rowwise/colwise reduction expression (1 x 2).
    ai::Parameter bias_param(1, 2);
    bias_param.accumulate_grad_noalias(a.colwise().sum());
    const Eigen::MatrixXf expected_colsum = a.colwise().sum();
    AI_CHECK_MSG(bias_param.grad.isApprox(expected_colsum, 1e-6f),
          "accumulate_grad_noalias colwise sum mismatch");

    param.zero_grad();
    AI_CHECK_MSG(param.grad.isZero(0.0f), "zero_grad should clear grad");
    AI_CHECK_MSG(param.shapes_match(), "zero_grad should preserve shape match");

    // Simulate an external shape mismatch on grad and verify zero_grad repairs it.
    param.grad = Eigen::MatrixXf::Ones(1, 1);
    AI_CHECK_MSG(!param.shapes_match(), "external resize should break shape match");
    param.zero_grad();
    AI_CHECK_MSG(param.shapes_match(), "zero_grad should repair mismatched grad shape");
    AI_CHECK_MSG(param.grad.isZero(0.0f), "repaired grad should be zero");
}

void test_error_handling() {
    expect_throws<std::invalid_argument>(
        []() { ai::Parameter(0, 4); }, "zero rows must throw");
    expect_throws<std::invalid_argument>(
        []() { ai::Parameter(3, -1); }, "negative cols must throw");
    expect_throws<std::invalid_argument>(
        []() { ai::Parameter(Eigen::MatrixXf{}); }, "empty matrix must throw");

    ai::Parameter empty_param;
    Eigen::MatrixXf delta = Eigen::MatrixXf::Ones(2, 2);
    expect_throws<std::invalid_argument>(
        [&]() { empty_param.accumulate_grad(delta); }, "accumulating on empty param must throw");

    ai::Parameter param(2, 3);
    Eigen::MatrixXf wrong_delta = Eigen::MatrixXf::Ones(3, 2);
    expect_throws<std::invalid_argument>(
        [&]() { param.accumulate_grad(wrong_delta); }, "delta shape mismatch must throw");

    param.grad = Eigen::MatrixXf::Zero(1, 1);
    Eigen::MatrixXf right_delta = Eigen::MatrixXf::Ones(2, 3);
    expect_throws<std::logic_error>(
        [&]() { param.accumulate_grad(right_delta); }, "broken internal shape invariant must throw");
    expect_throws<std::invalid_argument>(
        [&]() { empty_param.accumulate_grad_noalias(delta); },
        "accumulate_grad_noalias on empty param must throw");
    expect_throws<std::invalid_argument>(
        [&]() {
            ai::Parameter p(2, 3);
            p.accumulate_grad_noalias(wrong_delta);
        },
        "accumulate_grad_noalias delta shape mismatch must throw");
    expect_throws<std::logic_error>(
        [&]() { param.accumulate_grad_noalias(right_delta); },
        "accumulate_grad_noalias broken internal shape invariant must throw");
}

}  // namespace

int main() {
    test_default_construction();
    test_sized_construction();
    test_initial_data_construction();
    test_zero_grad_and_accumulate();
    test_error_handling();

    std::cout << "Parameter tests passed.\n";
    return 0;
}
