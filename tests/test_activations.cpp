#include "ai/activations.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

template <typename ActivationT>
constexpr bool check_activation_traits() {
    static_assert(std::is_base_of_v<ai::Module, ActivationT>,
                  "Activation must inherit from ai::Module");
    static_assert(std::is_default_constructible_v<ActivationT>,
                  "Activation must be default-constructible");
    static_assert(!std::is_copy_constructible_v<ActivationT>,
                  "Activation must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<ActivationT>,
                  "Activation must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<ActivationT>,
                  "Activation must not be move-constructible");
    static_assert(!std::is_move_assignable_v<ActivationT>,
                  "Activation must not be move-assignable");
    return true;
}

static_assert(check_activation_traits<ai::ReLU>());
static_assert(check_activation_traits<ai::Sigmoid>());
static_assert(check_activation_traits<ai::Tanh>());
static_assert(check_activation_traits<ai::Identity>());
static_assert(check_activation_traits<ai::LeakyReLU>());
static_assert(check_activation_traits<ai::ELU>());
static_assert(check_activation_traits<ai::SiLU>());
static_assert(check_activation_traits<ai::GELU>());

ai::Tensor make_tensor_from_matrix(const Eigen::MatrixXf& mat) {
    ai::Tensor t(ai::TensorShape(
        {static_cast<std::size_t>(mat.rows()), static_cast<std::size_t>(mat.cols())}));
    t.as_row_major_matrix(mat.rows(), mat.cols()) = mat;
    return t;
}

template <typename ActivationT>
void check_polymorphism_and_stateless_params(const char* name) {
    std::unique_ptr<ai::Module> mod = std::make_unique<ActivationT>();
    AI_CHECK_MSG(mod->parameters().empty(), name);
    mod->zero_grad();
    AI_CHECK_MSG(mod->is_training(), "Module should default to training mode");
}

void test_polymorphism_and_parameters() {
    check_polymorphism_and_stateless_params<ai::ReLU>("ReLU parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::Sigmoid>("Sigmoid parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::Tanh>("Tanh parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::Identity>("Identity parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::LeakyReLU>("LeakyReLU parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::ELU>("ELU parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::SiLU>("SiLU parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::GELU>("GELU parameters() must be empty");
}

void test_constructors_and_getters() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    ai::LeakyReLU leaky_default;
    AI_CHECK_MSG(ai::test::approx_equal(leaky_default.negative_slope(), 0.01f, 1e-7f, 0.0f),
                 "LeakyReLU default negative_slope must be 0.01f");
    ai::LeakyReLU leaky_zero(0.0f);
    AI_CHECK_MSG(ai::test::approx_equal(leaky_zero.negative_slope(), 0.0f, 1e-7f, 0.0f),
                 "LeakyReLU negative_slope == 0.0f must be accepted");
    ai::LeakyReLU leaky_custom(0.2f);
    AI_CHECK_MSG(ai::test::approx_equal(leaky_custom.negative_slope(), 0.2f, 1e-7f, 0.0f),
                 "LeakyReLU custom negative_slope mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::LeakyReLU(-0.01f); },
        "LeakyReLU negative_slope < 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [nan]() { ai::LeakyReLU{nan}; },
        "LeakyReLU NaN negative_slope must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [inf]() { ai::LeakyReLU{inf}; },
        "LeakyReLU +Inf negative_slope must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [inf]() { ai::LeakyReLU{-inf}; },
        "LeakyReLU -Inf negative_slope must throw std::invalid_argument");

    ai::ELU elu_default;
    AI_CHECK_MSG(ai::test::approx_equal(elu_default.alpha(), 1.0f, 1e-7f, 0.0f),
                 "ELU default alpha must be 1.0f");
    ai::ELU elu_custom(1.5f);
    AI_CHECK_MSG(ai::test::approx_equal(elu_custom.alpha(), 1.5f, 1e-7f, 0.0f),
                 "ELU custom alpha mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::ELU(0.0f); },
        "ELU alpha == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::ELU(-1.0f); },
        "ELU alpha < 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [nan]() { ai::ELU{nan}; },
        "ELU NaN alpha must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [inf]() { ai::ELU{inf}; },
        "ELU +Inf alpha must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [inf]() { ai::ELU{-inf}; },
        "ELU -Inf alpha must throw std::invalid_argument");

    ai::GELU gelu_default;
    AI_CHECK_MSG(gelu_default.approximation() == ai::GeluApproximation::Exact,
                 "GELU default approximation must be Exact");
    ai::GELU gelu_tanh(ai::GeluApproximation::Tanh);
    AI_CHECK_MSG(gelu_tanh.approximation() == ai::GeluApproximation::Tanh,
                 "GELU Tanh approximation getter mismatch");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::GELU(static_cast<ai::GeluApproximation>(99)); },
        "GELU invalid approximation enum must throw std::invalid_argument");
}

void test_relu_exact_values() {
    ai::ReLU relu;

    const ai::Tensor x_single(ai::TensorShape({1, 3}), std::vector<float>{-2.5f, 0.0f, 3.5f});
    const ai::Tensor expected_y_single(ai::TensorShape({1, 3}), std::vector<float>{0.0f, 0.0f, 3.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(relu.forward(x_single), expected_y_single, 1e-6f, 0.0f),
                 "ReLU single-sample forward mismatch");

    const ai::Tensor dy_single(ai::TensorShape({1, 3}), std::vector<float>{4.0f, 5.0f, -1.5f});
    const ai::Tensor expected_dx_single(ai::TensorShape({1, 3}), std::vector<float>{0.0f, 0.0f, -1.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(relu.backward(dy_single), expected_dx_single, 1e-6f, 0.0f),
                 "ReLU single-sample backward mismatch");

    const ai::Tensor x_batch(ai::TensorShape({2, 2}), std::vector<float>{-1.0f, 2.0f, 0.5f, -0.25f});
    const ai::Tensor expected_y_batch(ai::TensorShape({2, 2}), std::vector<float>{0.0f, 2.0f, 0.5f, 0.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(relu.forward(x_batch), expected_y_batch, 1e-6f, 0.0f),
                 "ReLU multi-sample forward mismatch");

    const ai::Tensor dy_batch(ai::TensorShape({2, 2}), std::vector<float>{2.0f, -3.0f, 1.5f, 4.0f});
    const ai::Tensor expected_dx_batch(ai::TensorShape({2, 2}), std::vector<float>{0.0f, -3.0f, 1.5f, 0.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(relu.backward(dy_batch), expected_dx_batch, 1e-6f, 0.0f),
                 "ReLU multi-sample backward mismatch");
}

void test_sigmoid_exact_values_and_stability() {
    ai::Sigmoid sigmoid;

    Eigen::MatrixXf x_single(1, 3);
    x_single << -1.0f, 0.0f, 2.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        expected_y_single(0, c) = 1.0f / (1.0f + std::exp(-x_single(0, c)));
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     sigmoid.forward(make_tensor_from_matrix(x_single)),
                     make_tensor_from_matrix(expected_y_single),
                     1e-6f,
                     1e-6f),
                 "Sigmoid single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 2.0f, -4.0f, 1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float y = expected_y_single(0, c);
        expected_dx_single(0, c) = dy_single(0, c) * y * (1.0f - y);
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     sigmoid.backward(make_tensor_from_matrix(dy_single)),
                     make_tensor_from_matrix(expected_dx_single),
                     1e-6f,
                     1e-6f),
                 "Sigmoid single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -2.0f, 0.5f,
                1.0f, -0.5f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            expected_y_batch(r, c) = 1.0f / (1.0f + std::exp(-x_batch(r, c)));
        }
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     sigmoid.forward(make_tensor_from_matrix(x_batch)),
                     make_tensor_from_matrix(expected_y_batch),
                     1e-6f,
                     1e-6f),
                 "Sigmoid multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << -1.0f, 2.0f,
                 0.5f, -1.5f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            const float y = expected_y_batch(r, c);
            expected_dx_batch(r, c) = dy_batch(r, c) * y * (1.0f - y);
        }
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     sigmoid.backward(make_tensor_from_matrix(dy_batch)),
                     make_tensor_from_matrix(expected_dx_batch),
                     1e-6f,
                     1e-6f),
                 "Sigmoid multi-sample backward mismatch");

    const ai::Tensor x_extreme(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1000.0f, 0.0f, 1000.0f, -500.0f, -80.0f, 500.0f});
    const ai::Tensor y_extreme = sigmoid.forward(x_extreme);
    for (std::size_t i = 0; i < y_extreme.numel(); ++i) {
        const float v = y_extreme.data()[i];
        AI_CHECK_MSG(std::isfinite(v), "Sigmoid extreme forward output must be finite");
        AI_CHECK_MSG(v >= 0.0f && v <= 1.0f, "Sigmoid output must stay in [0, 1]");
    }
    const auto y_ext_mat = y_extreme.flatten_last_dim();
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 0), 0.0f, 1e-7f, 0.0f),
                 "Sigmoid(-1000) must be 0");
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 1), 0.5f, 1e-6f, 0.0f),
                 "Sigmoid(0) must be 0.5");
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 2), 1.0f, 1e-7f, 0.0f),
                 "Sigmoid(+1000) must be 1");

    const ai::Tensor dx_extreme = sigmoid.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    for (std::size_t i = 0; i < dx_extreme.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(dx_extreme.data()[i]),
                     "Sigmoid extreme backward output must be finite");
    }
    const auto dx_ext_mat = dx_extreme.flatten_last_dim();
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 0), 0.0f, 1e-7f, 0.0f),
                 "Sigmoid backward at -1000 must be 0");
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 1), 0.25f, 1e-6f, 0.0f),
                 "Sigmoid backward at 0 must be 0.25");
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 2), 0.0f, 1e-7f, 0.0f),
                 "Sigmoid backward at +1000 must be 0");
}

void test_tanh_exact_values() {
    ai::Tanh tanh_act;

    Eigen::MatrixXf x_single(1, 3);
    x_single << -1.5f, 0.0f, 1.25f;
    Eigen::MatrixXf expected_y_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        expected_y_single(0, c) = std::tanh(x_single(0, c));
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     tanh_act.forward(make_tensor_from_matrix(x_single)),
                     make_tensor_from_matrix(expected_y_single),
                     1e-6f,
                     1e-6f),
                 "Tanh single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 1.0f, -2.0f, 0.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float y = expected_y_single(0, c);
        expected_dx_single(0, c) = dy_single(0, c) * (1.0f - y * y);
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     tanh_act.backward(make_tensor_from_matrix(dy_single)),
                     make_tensor_from_matrix(expected_dx_single),
                     1e-6f,
                     1e-6f),
                 "Tanh single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -0.75f,  0.5f,
                2.0f,  -2.5f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            expected_y_batch(r, c) = std::tanh(x_batch(r, c));
        }
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     tanh_act.forward(make_tensor_from_matrix(x_batch)),
                     make_tensor_from_matrix(expected_y_batch),
                     1e-6f,
                     1e-6f),
                 "Tanh multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << 0.25f, -1.5f,
                2.0f,   0.75f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            const float y = expected_y_batch(r, c);
            expected_dx_batch(r, c) = dy_batch(r, c) * (1.0f - y * y);
        }
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     tanh_act.backward(make_tensor_from_matrix(dy_batch)),
                     make_tensor_from_matrix(expected_dx_batch),
                     1e-6f,
                     1e-6f),
                 "Tanh multi-sample backward mismatch");
}

void test_identity_exact_values() {
    ai::Identity identity;

    const ai::Tensor x_single(ai::TensorShape({1, 3}), std::vector<float>{-3.25f, 0.0f, 7.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(identity.forward(x_single), x_single, 0.0f, 0.0f),
                 "Identity single-sample forward mismatch");

    const ai::Tensor dy_single(ai::TensorShape({1, 3}), std::vector<float>{1.5f, -2.25f, 0.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(identity.backward(dy_single), dy_single, 0.0f, 0.0f),
                 "Identity single-sample backward mismatch");

    const ai::Tensor x_batch(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -2.0f, 3.0f, -4.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(identity.forward(x_batch), x_batch, 0.0f, 0.0f),
                 "Identity multi-sample forward mismatch");

    const ai::Tensor dy_batch(ai::TensorShape({2, 2}), std::vector<float>{0.5f, 1.5f, -2.5f, 3.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(identity.backward(dy_batch), dy_batch, 0.0f, 0.0f),
                 "Identity multi-sample backward mismatch");
}

void test_leaky_relu_exact_values() {
    ai::LeakyReLU leaky(0.2f);

    const ai::Tensor x_single(ai::TensorShape({1, 3}), std::vector<float>{-2.5f, 0.0f, 3.0f});
    const ai::Tensor expected_y_single(ai::TensorShape({1, 3}), std::vector<float>{-0.5f, 0.0f, 3.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(leaky.forward(x_single), expected_y_single, 1e-6f, 0.0f),
                 "LeakyReLU single-sample forward mismatch");

    const ai::Tensor dy_single(ai::TensorShape({1, 3}), std::vector<float>{4.0f, 5.0f, -1.5f});
    const ai::Tensor expected_dx_single(ai::TensorShape({1, 3}), std::vector<float>{0.8f, 1.0f, -1.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(leaky.backward(dy_single), expected_dx_single, 1e-6f, 0.0f),
                 "LeakyReLU single-sample backward mismatch");

    const ai::Tensor x_batch(ai::TensorShape({2, 2}), std::vector<float>{-1.0f, 2.0f, 0.5f, -3.0f});
    const ai::Tensor expected_y_batch(ai::TensorShape({2, 2}), std::vector<float>{-0.2f, 2.0f, 0.5f, -0.6f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(leaky.forward(x_batch), expected_y_batch, 1e-6f, 0.0f),
                 "LeakyReLU multi-sample forward mismatch");

    const ai::Tensor dy_batch(ai::TensorShape({2, 2}), std::vector<float>{2.0f, -3.0f, 1.5f, 5.0f});
    const ai::Tensor expected_dx_batch(ai::TensorShape({2, 2}), std::vector<float>{0.4f, -3.0f, 1.5f, 1.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(leaky.backward(dy_batch), expected_dx_batch, 1e-6f, 0.0f),
                 "LeakyReLU multi-sample backward mismatch");
}

void test_elu_exact_values_and_stability() {
    constexpr float kAlpha = 1.5f;
    ai::ELU elu(kAlpha);

    const ai::Tensor x_single(ai::TensorShape({1, 3}), std::vector<float>{-1.0f, 0.0f, 2.0f});
    const ai::Tensor expected_y_single(
        ai::TensorShape({1, 3}),
        std::vector<float>{kAlpha * (std::exp(-1.0f) - 1.0f), 0.0f, 2.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(elu.forward(x_single), expected_y_single, 1e-6f, 1e-6f),
                 "ELU single-sample forward mismatch");

    const ai::Tensor dy_single(ai::TensorShape({1, 3}), std::vector<float>{2.0f, -3.0f, 1.5f});
    const ai::Tensor expected_dx_single(
        ai::TensorShape({1, 3}),
        std::vector<float>{
            2.0f * (expected_y_single.data()[0] + kAlpha), -3.0f * kAlpha, 1.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(elu.backward(dy_single), expected_dx_single, 1e-6f, 1e-6f),
                 "ELU single-sample backward mismatch");

    const ai::Tensor x_batch(ai::TensorShape({2, 2}), std::vector<float>{-2.0f, 0.5f, 1.5f, -0.5f});
    const ai::Tensor expected_y_batch(
        ai::TensorShape({2, 2}),
        std::vector<float>{
            kAlpha * (std::exp(-2.0f) - 1.0f), 0.5f,
            1.5f, kAlpha * (std::exp(-0.5f) - 1.0f)});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(elu.forward(x_batch), expected_y_batch, 1e-6f, 1e-6f),
                 "ELU multi-sample forward mismatch");

    const ai::Tensor dy_batch(ai::TensorShape({2, 2}), std::vector<float>{-1.0f, 2.0f, 0.5f, -4.0f});
    const ai::Tensor expected_dx_batch(
        ai::TensorShape({2, 2}),
        std::vector<float>{
            -1.0f * (expected_y_batch.data()[0] + kAlpha), 2.0f,
             0.5f, -4.0f * (expected_y_batch.data()[3] + kAlpha)});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(elu.backward(dy_batch), expected_dx_batch, 1e-6f, 1e-6f),
                 "ELU multi-sample backward mismatch");

    const ai::Tensor x_extreme(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1000.0f, 0.0f, 1000.0f, -500.0f, -50.0f, 500.0f});
    const ai::Tensor y_extreme = elu.forward(x_extreme);
    for (std::size_t i = 0; i < y_extreme.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(y_extreme.data()[i]),
                     "ELU extreme forward output must be finite");
    }
    const auto y_ext_mat = y_extreme.flatten_last_dim();
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 0), -kAlpha, 1e-6f, 0.0f),
                 "ELU(-1000) must equal -alpha");
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 2), 1000.0f, 1e-5f, 1e-6f),
                 "ELU(+1000) must equal 1000");

    const ai::Tensor dx_extreme = elu.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    for (std::size_t i = 0; i < dx_extreme.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(dx_extreme.data()[i]),
                     "ELU extreme backward output must be finite");
    }
    const auto dx_ext_mat = dx_extreme.flatten_last_dim();
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 0), 0.0f, 1e-6f, 0.0f),
                 "ELU backward at -1000 must be 0");
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 1), kAlpha, 1e-6f, 0.0f),
                 "ELU backward at 0 must be alpha");
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 2), 1.0f, 1e-6f, 0.0f),
                 "ELU backward at +1000 must be 1");

    // Near-zero negative precision: exp(x) - 1 cancels near 0^- whereas expm1 preserves it.
    const ai::Tensor x_near_zero(ai::TensorShape({1, 3}), std::vector<float>{-1e-8f, -1e-7f, -1e-10f});
    const ai::Tensor y_near_zero = elu.forward(x_near_zero);
    for (std::size_t c = 0; c < x_near_zero.numel(); ++c) {
        const float expected = static_cast<float>(
            static_cast<double>(kAlpha) * std::expm1(static_cast<double>(x_near_zero.data()[c])));
        AI_CHECK_MSG(ai::test::approx_equal(y_near_zero.data()[c], expected, 1e-15f, 1e-6f),
                     "ELU near 0^- must match double expm1 precision without cancellation");
    }
}

void test_silu_exact_values_and_stability() {
    ai::SiLU silu;

    auto ref_sigmoid = [](float x) {
        return x >= 0.0f ? 1.0f / (1.0f + std::exp(-x))
                         : std::exp(x) / (1.0f + std::exp(x));
    };

    Eigen::MatrixXf x_single(1, 3);
    x_single << -1.5f, 0.0f, 2.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 2.0f, -3.0f, 1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float x = x_single(0, c);
        const float s = ref_sigmoid(x);
        expected_y_single(0, c) = x * s;
        expected_dx_single(0, c) = dy_single(0, c) * (s + x * s * (1.0f - s));
    }

    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     silu.forward(make_tensor_from_matrix(x_single)),
                     make_tensor_from_matrix(expected_y_single),
                     1e-6f,
                     1e-6f),
                 "SiLU single-sample forward mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     silu.backward(make_tensor_from_matrix(dy_single)),
                     make_tensor_from_matrix(expected_dx_single),
                     1e-6f,
                     1e-6f),
                 "SiLU single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -2.0f, 0.5f,
                1.25f, -0.75f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << -1.0f, 2.0f,
                 0.5f, -1.5f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            const float x = x_batch(r, c);
            const float s = ref_sigmoid(x);
            expected_y_batch(r, c) = x * s;
            expected_dx_batch(r, c) = dy_batch(r, c) * (s + x * s * (1.0f - s));
        }
    }

    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     silu.forward(make_tensor_from_matrix(x_batch)),
                     make_tensor_from_matrix(expected_y_batch),
                     1e-6f,
                     1e-6f),
                 "SiLU multi-sample forward mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     silu.backward(make_tensor_from_matrix(dy_batch)),
                     make_tensor_from_matrix(expected_dx_batch),
                     1e-6f,
                     1e-6f),
                 "SiLU multi-sample backward mismatch");

    const ai::Tensor x_extreme(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1000.0f, 0.0f, 1000.0f, -500.0f, -80.0f, 500.0f});
    const ai::Tensor y_extreme = silu.forward(x_extreme);
    for (std::size_t i = 0; i < y_extreme.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(y_extreme.data()[i]),
                     "SiLU extreme forward output must be finite");
    }
    const auto y_ext_mat = y_extreme.flatten_last_dim();
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 0), 0.0f, 1e-7f, 0.0f),
                 "SiLU(-1000) must be 0");
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 1), 0.0f, 1e-7f, 0.0f),
                 "SiLU(0) must be 0");
    AI_CHECK_MSG(ai::test::approx_equal(y_ext_mat(0, 2), 1000.0f, 1e-5f, 1e-6f),
                 "SiLU(+1000) must be 1000");

    const ai::Tensor dx_extreme = silu.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    for (std::size_t i = 0; i < dx_extreme.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(dx_extreme.data()[i]),
                     "SiLU extreme backward output must be finite");
    }
    const auto dx_ext_mat = dx_extreme.flatten_last_dim();
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 0), 0.0f, 1e-7f, 0.0f),
                 "SiLU backward at -1000 must be 0");
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 1), 0.5f, 1e-6f, 0.0f),
                 "SiLU backward at 0 must be 0.5");
    AI_CHECK_MSG(ai::test::approx_equal(dx_ext_mat(0, 2), 1.0f, 1e-6f, 0.0f),
                 "SiLU backward at +1000 must be 1");
}

void test_gelu_exact_values_and_stability() {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kCoeff = 0.044715;

    // Exact mode
    {
        ai::GELU gelu(ai::GeluApproximation::Exact);

        Eigen::MatrixXf x_batch(2, 3);
        x_batch << -1.5f, 0.0f, 1.25f,
                   -0.4f, 2.0f, -2.5f;
        Eigen::MatrixXf dy_batch(2, 3);
        dy_batch << 1.0f, -2.0f, 0.5f,
                    1.5f, -0.75f, 2.25f;

        Eigen::MatrixXf expected_y(2, 3);
        Eigen::MatrixXf expected_dx(2, 3);
        for (Eigen::Index r = 0; r < 2; ++r) {
            for (Eigen::Index c = 0; c < 3; ++c) {
                const double x = static_cast<double>(x_batch(r, c));
                const double cdf = 0.5 * (1.0 + std::erf(x * kInvSqrt2));
                const double pdf = kInvSqrt2Pi * std::exp(-0.5 * x * x);
                expected_y(r, c) = static_cast<float>(x * cdf);
                expected_dx(r, c) = static_cast<float>(
                    static_cast<double>(dy_batch(r, c)) * (cdf + x * pdf));
            }
        }

        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         gelu.forward(make_tensor_from_matrix(x_batch)),
                         make_tensor_from_matrix(expected_y),
                         1e-6f,
                         1e-6f),
                     "GELU(Exact) forward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         gelu.backward(make_tensor_from_matrix(dy_batch)),
                         make_tensor_from_matrix(expected_dx),
                         1e-6f,
                         1e-6f),
                     "GELU(Exact) backward mismatch");

        const ai::Tensor x_extreme(ai::TensorShape({1, 3}), std::vector<float>{-1000.0f, 0.0f, 1000.0f});
        const ai::Tensor y_extreme = gelu.forward(x_extreme);
        for (std::size_t c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(y_extreme.data()[c]),
                         "GELU(Exact) extreme forward output must be finite");
        }
        AI_CHECK_MSG(ai::test::approx_equal(y_extreme.data()[0], 0.0f, 1e-6f, 0.0f),
                     "GELU(Exact)(-1000) must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(y_extreme.data()[2], 1000.0f, 1e-5f, 1e-6f),
                     "GELU(Exact)(+1000) must be 1000");

        const ai::Tensor dx_extreme = gelu.backward(ai::Tensor(ai::TensorShape({1, 3}), 1.0f));
        for (std::size_t c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme.data()[c]),
                         "GELU(Exact) extreme backward output must be finite");
        }
        AI_CHECK_MSG(ai::test::approx_equal(dx_extreme.data()[0], 0.0f, 1e-6f, 0.0f),
                     "GELU(Exact) backward at -1000 must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(dx_extreme.data()[1], 0.5f, 1e-6f, 0.0f),
                     "GELU(Exact) backward at 0 must be 0.5");
        AI_CHECK_MSG(ai::test::approx_equal(dx_extreme.data()[2], 1.0f, 1e-6f, 0.0f),
                     "GELU(Exact) backward at +1000 must be 1");
    }

    // Tanh approximate mode
    {
        ai::GELU gelu(ai::GeluApproximation::Tanh);

        Eigen::MatrixXf x_batch(2, 3);
        x_batch << -1.5f, 0.0f, 1.25f,
                   -0.4f, 2.0f, -2.5f;
        Eigen::MatrixXf dy_batch(2, 3);
        dy_batch << 1.0f, -2.0f, 0.5f,
                    1.5f, -0.75f, 2.25f;

        Eigen::MatrixXf expected_y(2, 3);
        Eigen::MatrixXf expected_dx(2, 3);
        for (Eigen::Index r = 0; r < 2; ++r) {
            for (Eigen::Index c = 0; c < 3; ++c) {
                const double x = static_cast<double>(x_batch(r, c));
                const double u = kSqrt2OverPi * (x + kCoeff * x * x * x);
                const double t = std::tanh(u);
                const double du_dx = kSqrt2OverPi * (1.0 + 3.0 * kCoeff * x * x);
                const double deriv = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx;
                expected_y(r, c) = static_cast<float>(0.5 * x * (1.0 + t));
                expected_dx(r, c) = static_cast<float>(
                    static_cast<double>(dy_batch(r, c)) * deriv);
            }
        }

        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         gelu.forward(make_tensor_from_matrix(x_batch)),
                         make_tensor_from_matrix(expected_y),
                         1e-6f,
                         1e-6f),
                     "GELU(Tanh) forward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         gelu.backward(make_tensor_from_matrix(dy_batch)),
                         make_tensor_from_matrix(expected_dx),
                         1e-6f,
                         1e-6f),
                     "GELU(Tanh) backward mismatch");

        const ai::Tensor x_extreme(ai::TensorShape({1, 3}), std::vector<float>{-1000.0f, 0.0f, 1000.0f});
        const ai::Tensor y_extreme = gelu.forward(x_extreme);
        for (std::size_t c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(y_extreme.data()[c]),
                         "GELU(Tanh) extreme forward output must be finite");
        }
        AI_CHECK_MSG(ai::test::approx_equal(y_extreme.data()[0], 0.0f, 1e-6f, 0.0f),
                     "GELU(Tanh)(-1000) must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(y_extreme.data()[2], 1000.0f, 1e-5f, 1e-6f),
                     "GELU(Tanh)(+1000) must be 1000");

        const ai::Tensor dx_extreme = gelu.backward(ai::Tensor(ai::TensorShape({1, 3}), 1.0f));
        for (std::size_t c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme.data()[c]),
                         "GELU(Tanh) extreme backward output must be finite");
        }
        AI_CHECK_MSG(ai::test::approx_equal(dx_extreme.data()[0], 0.0f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at -1000 must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(dx_extreme.data()[1], 0.5f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at 0 must be 0.5");
        AI_CHECK_MSG(ai::test::approx_equal(dx_extreme.data()[2], 1.0f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at +1000 must be 1");

        // Extreme magnitude 0 * Inf guard: |x| = 1e20f / 1e30f overflows x^2 to +Inf.
        const ai::Tensor x_huge(ai::TensorShape({1, 4}), std::vector<float>{-1e30f, -1e20f, 1e20f, 1e30f});
        const ai::Tensor dy_huge(ai::TensorShape({1, 4}), std::vector<float>{2.5f, -3.0f, 1.5f, -4.0f});
        static_cast<void>(gelu.forward(x_huge));
        const ai::Tensor dx_huge = gelu.backward(dy_huge);
        for (std::size_t c = 0; c < 4; ++c) {
            AI_CHECK_MSG(std::isfinite(dx_huge.data()[c]),
                         "GELU(Tanh) backward at |x| >= 1e20 must remain finite (no 0 * Inf NaN)");
        }
        AI_CHECK_MSG(ai::test::approx_equal(dx_huge.data()[0], 0.0f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at -1e30 must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(dx_huge.data()[1], 0.0f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at -1e20 must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(dx_huge.data()[2], 1.5f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at +1e20 must equal dy");
        AI_CHECK_MSG(ai::test::approx_equal(dx_huge.data()[3], -4.0f, 1e-6f, 0.0f),
                     "GELU(Tanh) backward at +1e30 must equal dy");
    }
}

void test_nan_and_inf_policy() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    auto verify_nan_propagation = [&](ai::Module& mod, const char* name, bool backward_depends_on_x = true) {
        const ai::Tensor x_nan(ai::TensorShape({1, 2}), std::vector<float>{nan, 0.5f});
        const ai::Tensor y_nan = mod.forward(x_nan);
        AI_CHECK_MSG(std::isnan(y_nan.data()[0]) && std::isfinite(y_nan.data()[1]), name);

        const ai::Tensor dy_valid(ai::TensorShape({1, 2}), 1.0f);
        const ai::Tensor dx_from_xnan = mod.backward(dy_valid);
        if (backward_depends_on_x) {
            AI_CHECK_MSG(std::isnan(dx_from_xnan.data()[0]) && std::isfinite(dx_from_xnan.data()[1]), name);
        } else {
            AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_from_xnan, dy_valid, 0.0f, 0.0f), name);
        }

        const ai::Tensor x_fin(ai::TensorShape({1, 2}), std::vector<float>{0.5f, -0.5f});
        static_cast<void>(mod.forward(x_fin));
        const ai::Tensor dy_nan(ai::TensorShape({1, 2}), std::vector<float>{nan, 1.0f});
        const ai::Tensor dx_from_dynan = mod.backward(dy_nan);
        AI_CHECK_MSG(std::isnan(dx_from_dynan.data()[0]) && std::isfinite(dx_from_dynan.data()[1]), name);
    };

    ai::ReLU relu;
    ai::Sigmoid sigmoid;
    ai::Tanh tanh_act;
    ai::Identity identity;
    ai::LeakyReLU leaky(0.2f);
    ai::ELU elu(1.0f);
    ai::SiLU silu;
    ai::GELU gelu_exact(ai::GeluApproximation::Exact);
    ai::GELU gelu_tanh(ai::GeluApproximation::Tanh);

    verify_nan_propagation(relu, "ReLU must propagate NaN");
    verify_nan_propagation(sigmoid, "Sigmoid must propagate NaN");
    verify_nan_propagation(tanh_act, "Tanh must propagate NaN");
    verify_nan_propagation(identity, "Identity must propagate NaN", false);
    verify_nan_propagation(leaky, "LeakyReLU must propagate NaN");
    verify_nan_propagation(elu, "ELU must propagate NaN");
    verify_nan_propagation(silu, "SiLU must propagate NaN");
    verify_nan_propagation(gelu_exact, "GELU(Exact) must propagate NaN");
    verify_nan_propagation(gelu_tanh, "GELU(Tanh) must propagate NaN");

    // Documented +/-Inf behavior
    const ai::Tensor x_inf(ai::TensorShape({1, 2}), std::vector<float>{-inf, inf});
    const ai::Tensor y_relu = relu.forward(x_inf);
    AI_CHECK_MSG(y_relu.data()[0] == 0.0f && std::isinf(y_relu.data()[1]) && y_relu.data()[1] > 0.0f,
                 "ReLU +/-Inf limits mismatch");
    const ai::Tensor y_sig = sigmoid.forward(x_inf);
    AI_CHECK_MSG(y_sig.data()[0] == 0.0f && y_sig.data()[1] == 1.0f,
                 "Sigmoid +/-Inf limits mismatch");
    const ai::Tensor y_tanh = tanh_act.forward(x_inf);
    AI_CHECK_MSG(y_tanh.data()[0] == -1.0f && y_tanh.data()[1] == 1.0f,
                 "Tanh +/-Inf limits mismatch");
    const ai::Tensor y_elu = elu.forward(x_inf);
    AI_CHECK_MSG(ai::test::approx_equal(y_elu.data()[0], -1.0f, 1e-6f, 0.0f) &&
                     std::isinf(y_elu.data()[1]) && y_elu.data()[1] > 0.0f,
                 "ELU +/-Inf limits mismatch");
    const ai::Tensor y_silu = silu.forward(x_inf);
    AI_CHECK_MSG(std::isnan(y_silu.data()[0]) && std::isinf(y_silu.data()[1]) && y_silu.data()[1] > 0.0f,
                 "SiLU(-Inf) yields IEEE 0*-Inf NaN and SiLU(+Inf) yields +Inf");
}

template <typename ActivationT>
void check_dynamic_shape_transitions(ActivationT& act) {
    const ai::Tensor x1(ai::TensorShape({1, 4}), 0.5f);
    const ai::Tensor y1 = act.forward(x1);
    AI_CHECK_MSG(y1.shape() == ai::TensorShape({1, 4}), "Dynamic shape step 1 forward mismatch");
    const ai::Tensor dx1 = act.backward(ai::Tensor(ai::TensorShape({1, 4}), 1.0f));
    AI_CHECK_MSG(dx1.shape() == ai::TensorShape({1, 4}), "Dynamic shape step 1 backward mismatch");

    const ai::Tensor x2(ai::TensorShape({3, 2}), -0.4f);
    const ai::Tensor y2 = act.forward(x2);
    AI_CHECK_MSG(y2.shape() == ai::TensorShape({3, 2}), "Dynamic shape step 2 forward mismatch");
    const ai::Tensor dx2 = act.backward(ai::Tensor(ai::TensorShape({3, 2}), 1.0f));
    AI_CHECK_MSG(dx2.shape() == ai::TensorShape({3, 2}), "Dynamic shape step 2 backward mismatch");

    const ai::Tensor x3(ai::TensorShape({2, 3, 5}), 0.8f);
    const ai::Tensor y3 = act.forward(x3);
    AI_CHECK_MSG(y3.shape() == ai::TensorShape({2, 3, 5}), "Dynamic 3D shape step forward mismatch");
    const ai::Tensor dx3 = act.backward(ai::Tensor(ai::TensorShape({2, 3, 5}), 1.0f));
    AI_CHECK_MSG(dx3.shape() == ai::TensorShape({2, 3, 5}), "Dynamic 3D shape step backward mismatch");

    ai::Tensor x4_base(ai::TensorShape({2, 2, 1, 3}));
    for (std::size_t i = 0; i < x4_base.numel(); ++i) {
        x4_base.data()[i] = static_cast<float>(i) * 0.25f - 1.25f;
    }
    const ai::Tensor x4_perm = x4_base.permute({1, 0, 2, 3});
    AI_CHECK_MSG(!x4_perm.is_contiguous(), "Permuted 4D tensor must be non-contiguous");
    const ai::Tensor y4_perm = act.forward(x4_perm);
    AI_CHECK_MSG(y4_perm.shape() == ai::TensorShape({2, 2, 1, 3}),
                 "Dynamic 4D shape step forward mismatch");
    const ai::Tensor dx4_perm = act.backward(ai::Tensor(ai::TensorShape({2, 2, 1, 3}), 0.75f));
    AI_CHECK_MSG(dx4_perm.shape() == ai::TensorShape({2, 2, 1, 3}),
                 "Dynamic 4D shape step backward mismatch");

    const ai::Tensor y4_contig = act.forward(x4_perm.contiguous());
    const ai::Tensor dx4_contig = act.backward(ai::Tensor(ai::TensorShape({2, 2, 1, 3}), 0.75f));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y4_perm, y4_contig, 1e-6f, 0.0f),
                 "Non-contiguous 4D forward must match contiguous forward");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx4_perm, dx4_contig, 1e-6f, 0.0f),
                 "Non-contiguous 4D backward must match contiguous backward");
}

template <typename ActivationT>
void check_dynamic_shape_transitions() {
    ActivationT act;
    check_dynamic_shape_transitions(act);
}

void test_dynamic_shape_transitions() {
    check_dynamic_shape_transitions<ai::ReLU>();
    check_dynamic_shape_transitions<ai::Sigmoid>();
    check_dynamic_shape_transitions<ai::Tanh>();
    check_dynamic_shape_transitions<ai::Identity>();
    check_dynamic_shape_transitions<ai::LeakyReLU>();
    check_dynamic_shape_transitions<ai::ELU>();
    check_dynamic_shape_transitions<ai::SiLU>();
    ai::GELU gelu_exact(ai::GeluApproximation::Exact);
    ai::GELU gelu_tanh(ai::GeluApproximation::Tanh);
    check_dynamic_shape_transitions(gelu_exact);
    check_dynamic_shape_transitions(gelu_tanh);
}

template <typename ActivationT>
void check_finite_diff_instance(ActivationT& act, ai::Tensor x, const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    ai::Tensor upstream(x.shape());
    const std::vector<float> up_vals = {
        0.50f, -0.40f,  0.30f,  0.15f,
       -0.25f,  0.60f, -0.35f,  0.45f,
        0.40f,  0.20f, -0.55f, -0.10f};
    for (std::size_t i = 0; i < upstream.numel(); ++i) {
        upstream.data()[i] = up_vals[i % up_vals.size()];
    }

    const ai::Tensor y = act.forward(x);
    AI_CHECK_MSG(y.shape() == x.shape(), "finite-difference forward shape mismatch");
    const ai::Tensor analytic_dx = act.backward(upstream);

    ai::test::check_finite_diff(
        x,
        analytic_dx,
        [&]() { return ai::test::weighted_loss(act.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        label);
}

template <typename ActivationT>
void check_finite_diff_for(const ai::Tensor& x, const char* label) {
    ActivationT act;
    check_finite_diff_instance(act, x, label);
}

void test_finite_difference_gradients() {
    // Avoid x == 0.0f for ReLU and LeakyReLU within +/- kEps.
    const ai::Tensor x_piecewise_2d(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            0.40f, -0.30f,  0.25f,  0.10f,
           -0.20f,  0.55f, -0.15f,  0.35f,
            0.30f,  0.15f, -0.45f, -0.25f});
    const ai::Tensor x_smooth_2d(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            0.40f,  0.00f,  0.25f, -0.80f,
           -0.20f,  0.55f, -0.15f,  0.35f,
            1.10f, -1.25f,  0.00f, -0.25f});

    const ai::Tensor x_piecewise_3d = x_piecewise_2d.reshape(ai::TensorShape({2, 2, 3}));
    const ai::Tensor x_smooth_3d = x_smooth_2d.reshape(ai::TensorShape({2, 2, 3}));

    for (const auto& [xp, xs] : std::vector<std::pair<ai::Tensor, ai::Tensor>>{
             {x_piecewise_2d, x_smooth_2d}, {x_piecewise_3d, x_smooth_3d}}) {
        check_finite_diff_for<ai::ReLU>(xp, "finite-difference mismatch for ReLU");
        check_finite_diff_for<ai::Sigmoid>(xs, "finite-difference mismatch for Sigmoid");
        check_finite_diff_for<ai::Tanh>(xs, "finite-difference mismatch for Tanh");
        check_finite_diff_for<ai::Identity>(xs, "finite-difference mismatch for Identity");

        ai::LeakyReLU leaky(0.15f);
        check_finite_diff_instance(leaky, xp, "finite-difference mismatch for LeakyReLU");

        check_finite_diff_for<ai::ELU>(xs, "finite-difference mismatch for ELU(alpha=1)");
        ai::ELU elu_scaled(1.25f);
        check_finite_diff_instance(elu_scaled, xp, "finite-difference mismatch for ELU(alpha=1.25)");

        check_finite_diff_for<ai::SiLU>(xs, "finite-difference mismatch for SiLU");

        ai::GELU gelu_exact(ai::GeluApproximation::Exact);
        ai::GELU gelu_tanh(ai::GeluApproximation::Tanh);
        check_finite_diff_instance(gelu_exact, xs, "finite-difference mismatch for GELU(Exact)");
        check_finite_diff_instance(gelu_tanh, xs, "finite-difference mismatch for GELU(Tanh)");
    }
}

template <typename ActivationT>
void check_errors_for() {
    ActivationT act;

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() before forward() must throw std::logic_error");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.forward(ai::Tensor{})); },
        "forward() with empty tensor must throw std::invalid_argument");

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() after failed forward() must still throw std::logic_error");

    const ai::Tensor valid_x(ai::TensorShape({2, 3}), 1.0f);
    const ai::Tensor valid_y = act.forward(valid_x);
    AI_CHECK_MSG(valid_y.shape() == ai::TensorShape({2, 3}),
                 "valid forward() shape mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.forward(ai::Tensor{})); },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    const ai::Tensor valid_dx = act.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK_MSG(valid_dx.shape() == ai::TensorShape({2, 3}),
                 "cached state must survive failed forward()");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.backward(ai::Tensor{})); },
        "backward() with empty tensor must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({3, 3}), 1.0f))); },
        "backward() row mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({2, 4}), 1.0f))); },
        "backward() col mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({1, 2, 3}), 1.0f))); },
        "backward() rank mismatch must throw std::invalid_argument");
}

void test_error_handling() {
    check_errors_for<ai::ReLU>();
    check_errors_for<ai::Sigmoid>();
    check_errors_for<ai::Tanh>();
    check_errors_for<ai::Identity>();
    check_errors_for<ai::LeakyReLU>();
    check_errors_for<ai::ELU>();
    check_errors_for<ai::SiLU>();
    check_errors_for<ai::GELU>();
}

template <typename ActivationT>
void check_no_grad_for() {
    ActivationT act;
    const ai::Tensor x1(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1.5f, 0.0f, 1.5f, 2.0f, -0.5f, 0.25f});

    ai::Tensor y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = act.forward(x1);
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "Activation::backward() must throw std::logic_error after NoGradGuard-only forward()");

    const ai::Tensor y_grad = act.forward(x1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_no_grad, y_grad, 0.0f, 0.0f),
                 "Activation::forward() under NoGradGuard must match grad-enabled output");

    const ai::Tensor x2(ai::TensorShape({3, 4}), 0.5f);
    {
        ai::NoGradGuard guard;
        const ai::Tensor y2 = act.forward(x2);
        AI_CHECK_MSG(y2.shape() == ai::TensorShape({3, 4}),
                     "NoGradGuard forward output shape mismatch");
    }

    const ai::Tensor dx1 = act.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK_MSG(dx1.shape() == ai::TensorShape({2, 3}),
                 "Activation prior cache must stay intact after NoGradGuard forward()");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(act.backward(ai::Tensor(ai::TensorShape({3, 4}), 1.0f))); },
        "Activation::backward() must reject x2 shape since NoGradGuard did not overwrite cache");
}

void test_no_grad_guard_skips_cache_mutation() {
    check_no_grad_for<ai::ReLU>();
    check_no_grad_for<ai::Sigmoid>();
    check_no_grad_for<ai::Tanh>();
    check_no_grad_for<ai::Identity>();
    check_no_grad_for<ai::LeakyReLU>();
    check_no_grad_for<ai::ELU>();
    check_no_grad_for<ai::SiLU>();
    check_no_grad_for<ai::GELU>();
}

}  // namespace

int main() {
    test_polymorphism_and_parameters();
    test_constructors_and_getters();
    test_relu_exact_values();
    test_sigmoid_exact_values_and_stability();
    test_tanh_exact_values();
    test_identity_exact_values();
    test_leaky_relu_exact_values();
    test_elu_exact_values_and_stability();
    test_silu_exact_values_and_stability();
    test_gelu_exact_values_and_stability();
    test_nan_and_inf_policy();
    test_dynamic_shape_transitions();
    test_finite_difference_gradients();
    test_error_handling();
    test_no_grad_guard_skips_cache_mutation();

    std::cout << "Activation tests passed.\n";
    return 0;
}
