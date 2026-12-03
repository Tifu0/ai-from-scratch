#include "ai/parameter.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "Test assertion failed: " << message << '\n';
        std::abort();
    }
}

template <typename ExceptionType, typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        threw = true;
    }
    check(threw, message);
}

void test_default_construction() {
    ai::Parameter param;
    check(param.empty(), "default parameter should be empty");
    check(param.rows() == 0, "default parameter rows should be 0");
    check(param.cols() == 0, "default parameter cols should be 0");
    check(param.size() == 0, "default parameter size should be 0");
    check(param.shapes_match(), "default parameter shapes should match");
}

void test_sized_construction() {
    ai::Parameter param(3, 4);
    check(!param.empty(), "sized parameter should not be empty");
    check(param.rows() == 3, "sized parameter rows mismatch");
    check(param.cols() == 4, "sized parameter cols mismatch");
    check(param.size() == 12, "sized parameter size mismatch");
    check(param.shapes_match(), "sized parameter shapes should match");
    check(param.data.isZero(0.0f), "sized parameter data should be zero");
    check(param.grad.isZero(0.0f), "sized parameter grad should be zero");
}

void test_initial_data_construction() {
    Eigen::MatrixXf init(2, 3);
    init << 1.5f, -2.0f, 3.25f,
            0.0f,  4.0f, -1.25f;

    ai::Parameter param(init);
    check(!param.empty(), "initial_data parameter should not be empty");
    check(param.rows() == 2, "initial_data rows mismatch");
    check(param.cols() == 3, "initial_data cols mismatch");
    check(param.shapes_match(), "initial_data shapes should match");
    check(param.data.isApprox(init, 1e-6f), "initial_data values mismatch");
    check(param.grad.isZero(0.0f), "initial_data grad should be zero");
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
    check(param.grad.isApprox(expected, 1e-6f), "accumulated grad mismatch");

    param.zero_grad();
    check(param.grad.isZero(0.0f), "zero_grad should clear grad");
    check(param.shapes_match(), "zero_grad should preserve shape match");

    // Simulate an external shape mismatch on grad and verify zero_grad repairs it.
    param.grad = Eigen::MatrixXf::Ones(1, 1);
    check(!param.shapes_match(), "external resize should break shape match");
    param.zero_grad();
    check(param.shapes_match(), "zero_grad should repair mismatched grad shape");
    check(param.grad.isZero(0.0f), "repaired grad should be zero");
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
