#include "ai/activations.hpp"
#include "test_utils.hpp"

#include <algorithm>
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

bool approx_equal(float a, float b, float abs_tol, float rel_tol) {
    const float diff = std::abs(a - b);
    const float scale = std::max(std::abs(a), std::abs(b));
    return diff <= abs_tol || diff <= rel_tol * scale;
}

float weighted_loss(const Eigen::MatrixXf& output, const Eigen::MatrixXf& weights) {
    return (output.array() * weights.array()).sum();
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
    AI_CHECK_MSG(approx_equal(leaky_default.negative_slope(), 0.01f, 1e-7f, 0.0f),
          "LeakyReLU default negative_slope must be 0.01f");
    ai::LeakyReLU leaky_zero(0.0f);
    AI_CHECK_MSG(approx_equal(leaky_zero.negative_slope(), 0.0f, 1e-7f, 0.0f),
          "LeakyReLU negative_slope == 0.0f must be accepted");
    ai::LeakyReLU leaky_custom(0.2f);
    AI_CHECK_MSG(approx_equal(leaky_custom.negative_slope(), 0.2f, 1e-7f, 0.0f),
          "LeakyReLU custom negative_slope mismatch");

    expect_throws<std::invalid_argument>(
        []() { ai::LeakyReLU(-0.01f); },
        "LeakyReLU negative_slope < 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [nan]() { ai::LeakyReLU{nan}; },
        "LeakyReLU NaN negative_slope must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [inf]() { ai::LeakyReLU{inf}; },
        "LeakyReLU +Inf negative_slope must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [inf]() { ai::LeakyReLU{-inf}; },
        "LeakyReLU -Inf negative_slope must throw std::invalid_argument");

    ai::ELU elu_default;
    AI_CHECK_MSG(approx_equal(elu_default.alpha(), 1.0f, 1e-7f, 0.0f),
          "ELU default alpha must be 1.0f");
    ai::ELU elu_custom(1.5f);
    AI_CHECK_MSG(approx_equal(elu_custom.alpha(), 1.5f, 1e-7f, 0.0f),
          "ELU custom alpha mismatch");

    expect_throws<std::invalid_argument>(
        []() { ai::ELU(0.0f); },
        "ELU alpha == 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::ELU(-1.0f); },
        "ELU alpha < 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [nan]() { ai::ELU{nan}; },
        "ELU NaN alpha must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [inf]() { ai::ELU{inf}; },
        "ELU +Inf alpha must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [inf]() { ai::ELU{-inf}; },
        "ELU -Inf alpha must throw std::invalid_argument");

    ai::GELU gelu_default;
    AI_CHECK_MSG(gelu_default.approximation() == ai::GeluApproximation::Exact,
          "GELU default approximation must be Exact");
    ai::GELU gelu_tanh(ai::GeluApproximation::Tanh);
    AI_CHECK_MSG(gelu_tanh.approximation() == ai::GeluApproximation::Tanh,
          "GELU Tanh approximation getter mismatch");
    expect_throws<std::invalid_argument>(
        []() { ai::GELU(static_cast<ai::GeluApproximation>(99)); },
        "GELU invalid approximation enum must throw std::invalid_argument");
}

void test_relu_exact_values() {
    ai::ReLU relu;

    Eigen::MatrixXf x_single(1, 3);
    x_single << -2.5f, 0.0f, 3.5f;
    Eigen::MatrixXf expected_y_single(1, 3);
    expected_y_single << 0.0f, 0.0f, 3.5f;

    const Eigen::MatrixXf y_single = relu.forward(x_single);
    AI_CHECK_MSG(y_single.isApprox(expected_y_single, 1e-6f),
          "ReLU single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 4.0f, 5.0f, -1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    expected_dx_single << 0.0f, 0.0f, -1.5f;

    const Eigen::MatrixXf dx_single = relu.backward(dy_single);
    AI_CHECK_MSG(dx_single.isApprox(expected_dx_single, 1e-6f),
          "ReLU single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -1.0f,  2.0f,
                0.5f, -0.25f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    expected_y_batch << 0.0f, 2.0f,
                        0.5f, 0.0f;

    const Eigen::MatrixXf y_batch = relu.forward(x_batch);
    AI_CHECK_MSG(y_batch.isApprox(expected_y_batch, 1e-6f),
          "ReLU multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << 2.0f, -3.0f,
                1.5f,  4.0f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    expected_dx_batch << 0.0f, -3.0f,
                         1.5f,  0.0f;

    const Eigen::MatrixXf dx_batch = relu.backward(dy_batch);
    AI_CHECK_MSG(dx_batch.isApprox(expected_dx_batch, 1e-6f),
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

    const Eigen::MatrixXf y_single = sigmoid.forward(x_single);
    AI_CHECK_MSG(y_single.isApprox(expected_y_single, 1e-6f),
          "Sigmoid single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 2.0f, -4.0f, 1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float y = expected_y_single(0, c);
        expected_dx_single(0, c) = dy_single(0, c) * y * (1.0f - y);
    }

    const Eigen::MatrixXf dx_single = sigmoid.backward(dy_single);
    AI_CHECK_MSG(dx_single.isApprox(expected_dx_single, 1e-6f),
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

    const Eigen::MatrixXf y_batch = sigmoid.forward(x_batch);
    AI_CHECK_MSG(y_batch.isApprox(expected_y_batch, 1e-6f),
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

    const Eigen::MatrixXf dx_batch = sigmoid.backward(dy_batch);
    AI_CHECK_MSG(dx_batch.isApprox(expected_dx_batch, 1e-6f),
          "Sigmoid multi-sample backward mismatch");

    Eigen::MatrixXf x_extreme(2, 3);
    x_extreme << -1000.0f, 0.0f, 1000.0f,
                 -500.0f, -80.0f, 500.0f;
    const Eigen::MatrixXf y_extreme = sigmoid.forward(x_extreme);
    for (Eigen::Index r = 0; r < y_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < y_extreme.cols(); ++c) {
            const float v = y_extreme(r, c);
            AI_CHECK_MSG(std::isfinite(v), "Sigmoid extreme forward output must be finite");
            AI_CHECK_MSG(v >= 0.0f && v <= 1.0f, "Sigmoid output must stay in [0, 1]");
        }
    }
    AI_CHECK_MSG(approx_equal(y_extreme(0, 0), 0.0f, 1e-7f, 0.0f),
          "Sigmoid(-1000) must be 0");
    AI_CHECK_MSG(approx_equal(y_extreme(0, 1), 0.5f, 1e-6f, 0.0f),
          "Sigmoid(0) must be 0.5");
    AI_CHECK_MSG(approx_equal(y_extreme(0, 2), 1.0f, 1e-7f, 0.0f),
          "Sigmoid(+1000) must be 1");

    const Eigen::MatrixXf dy_extreme = Eigen::MatrixXf::Ones(2, 3);
    const Eigen::MatrixXf dx_extreme = sigmoid.backward(dy_extreme);
    for (Eigen::Index r = 0; r < dx_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < dx_extreme.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme(r, c)),
                  "Sigmoid extreme backward output must be finite");
        }
    }
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 0), 0.0f, 1e-7f, 0.0f),
          "Sigmoid backward at -1000 must be 0");
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 1), 0.25f, 1e-6f, 0.0f),
          "Sigmoid backward at 0 must be 0.25");
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 2), 0.0f, 1e-7f, 0.0f),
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

    const Eigen::MatrixXf y_single = tanh_act.forward(x_single);
    AI_CHECK_MSG(y_single.isApprox(expected_y_single, 1e-6f),
          "Tanh single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 1.0f, -2.0f, 0.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float y = expected_y_single(0, c);
        expected_dx_single(0, c) = dy_single(0, c) * (1.0f - y * y);
    }

    const Eigen::MatrixXf dx_single = tanh_act.backward(dy_single);
    AI_CHECK_MSG(dx_single.isApprox(expected_dx_single, 1e-6f),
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

    const Eigen::MatrixXf y_batch = tanh_act.forward(x_batch);
    AI_CHECK_MSG(y_batch.isApprox(expected_y_batch, 1e-6f),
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

    const Eigen::MatrixXf dx_batch = tanh_act.backward(dy_batch);
    AI_CHECK_MSG(dx_batch.isApprox(expected_dx_batch, 1e-6f),
          "Tanh multi-sample backward mismatch");
}

void test_identity_exact_values() {
    ai::Identity identity;

    Eigen::MatrixXf x_single(1, 3);
    x_single << -3.25f, 0.0f, 7.5f;
    const Eigen::MatrixXf y_single = identity.forward(x_single);
    AI_CHECK_MSG(y_single.isApprox(x_single, 0.0f),
          "Identity single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 1.5f, -2.25f, 0.5f;
    const Eigen::MatrixXf dx_single = identity.backward(dy_single);
    AI_CHECK_MSG(dx_single.isApprox(dy_single, 0.0f),
          "Identity single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << 1.0f, -2.0f,
               3.0f, -4.0f;
    const Eigen::MatrixXf y_batch = identity.forward(x_batch);
    AI_CHECK_MSG(y_batch.isApprox(x_batch, 0.0f),
          "Identity multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << 0.5f, 1.5f,
               -2.5f, 3.5f;
    const Eigen::MatrixXf dx_batch = identity.backward(dy_batch);
    AI_CHECK_MSG(dx_batch.isApprox(dy_batch, 0.0f),
          "Identity multi-sample backward mismatch");
}

void test_leaky_relu_exact_values() {
    ai::LeakyReLU leaky(0.2f);

    Eigen::MatrixXf x_single(1, 3);
    x_single << -2.5f, 0.0f, 3.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    expected_y_single << -0.5f, 0.0f, 3.0f;
    AI_CHECK_MSG(leaky.forward(x_single).isApprox(expected_y_single, 1e-6f),
          "LeakyReLU single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 4.0f, 5.0f, -1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    expected_dx_single << 0.8f, 1.0f, -1.5f;
    AI_CHECK_MSG(leaky.backward(dy_single).isApprox(expected_dx_single, 1e-6f),
          "LeakyReLU single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -1.0f, 2.0f,
                0.5f, -3.0f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    expected_y_batch << -0.2f, 2.0f,
                         0.5f, -0.6f;
    AI_CHECK_MSG(leaky.forward(x_batch).isApprox(expected_y_batch, 1e-6f),
          "LeakyReLU multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << 2.0f, -3.0f,
                1.5f,  5.0f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    expected_dx_batch << 0.4f, -3.0f,
                         1.5f,  1.0f;
    AI_CHECK_MSG(leaky.backward(dy_batch).isApprox(expected_dx_batch, 1e-6f),
          "LeakyReLU multi-sample backward mismatch");
}

void test_elu_exact_values_and_stability() {
    constexpr float kAlpha = 1.5f;
    ai::ELU elu(kAlpha);

    Eigen::MatrixXf x_single(1, 3);
    x_single << -1.0f, 0.0f, 2.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    expected_y_single << kAlpha * (std::exp(-1.0f) - 1.0f), 0.0f, 2.0f;
    AI_CHECK_MSG(elu.forward(x_single).isApprox(expected_y_single, 1e-6f),
          "ELU single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 2.0f, -3.0f, 1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    expected_dx_single << 2.0f * (expected_y_single(0, 0) + kAlpha), -3.0f * kAlpha, 1.5f;
    AI_CHECK_MSG(elu.backward(dy_single).isApprox(expected_dx_single, 1e-6f),
          "ELU single-sample backward mismatch");

    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -2.0f, 0.5f,
                1.5f, -0.5f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    expected_y_batch << kAlpha * (std::exp(-2.0f) - 1.0f), 0.5f,
                        1.5f, kAlpha * (std::exp(-0.5f) - 1.0f);
    AI_CHECK_MSG(elu.forward(x_batch).isApprox(expected_y_batch, 1e-6f),
          "ELU multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << -1.0f, 2.0f,
                 0.5f, -4.0f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    expected_dx_batch << -1.0f * (expected_y_batch(0, 0) + kAlpha), 2.0f,
                          0.5f, -4.0f * (expected_y_batch(1, 1) + kAlpha);
    AI_CHECK_MSG(elu.backward(dy_batch).isApprox(expected_dx_batch, 1e-6f),
          "ELU multi-sample backward mismatch");

    Eigen::MatrixXf x_extreme(2, 3);
    x_extreme << -1000.0f, 0.0f, 1000.0f,
                 -500.0f, -50.0f, 500.0f;
    const Eigen::MatrixXf y_extreme = elu.forward(x_extreme);
    for (Eigen::Index r = 0; r < y_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < y_extreme.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(y_extreme(r, c)),
                  "ELU extreme forward output must be finite");
        }
    }
    AI_CHECK_MSG(approx_equal(y_extreme(0, 0), -kAlpha, 1e-6f, 0.0f),
          "ELU(-1000) must equal -alpha");
    AI_CHECK_MSG(approx_equal(y_extreme(0, 2), 1000.0f, 1e-5f, 1e-6f),
          "ELU(+1000) must equal 1000");

    const Eigen::MatrixXf dx_extreme = elu.backward(Eigen::MatrixXf::Ones(2, 3));
    for (Eigen::Index r = 0; r < dx_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < dx_extreme.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme(r, c)),
                  "ELU extreme backward output must be finite");
        }
    }
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 0), 0.0f, 1e-6f, 0.0f),
          "ELU backward at -1000 must be 0");
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 1), kAlpha, 1e-6f, 0.0f),
          "ELU backward at 0 must be alpha");
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 2), 1.0f, 1e-6f, 0.0f),
          "ELU backward at +1000 must be 1");

    // Near-zero negative precision (AUD-013): exp(x) - 1 cancels near 0^- whereas expm1 preserves it.
    Eigen::MatrixXf x_near_zero(1, 3);
    x_near_zero << -1e-8f, -1e-7f, -1e-10f;
    const Eigen::MatrixXf y_near_zero = elu.forward(x_near_zero);
    for (Eigen::Index c = 0; c < x_near_zero.cols(); ++c) {
        const float expected = static_cast<float>(
            static_cast<double>(kAlpha) * std::expm1(static_cast<double>(x_near_zero(0, c))));
        AI_CHECK_MSG(approx_equal(y_near_zero(0, c), expected, 1e-15f, 1e-6f),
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

    AI_CHECK_MSG(silu.forward(x_single).isApprox(expected_y_single, 1e-6f),
          "SiLU single-sample forward mismatch");
    AI_CHECK_MSG(silu.backward(dy_single).isApprox(expected_dx_single, 1e-6f),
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

    AI_CHECK_MSG(silu.forward(x_batch).isApprox(expected_y_batch, 1e-6f),
          "SiLU multi-sample forward mismatch");
    AI_CHECK_MSG(silu.backward(dy_batch).isApprox(expected_dx_batch, 1e-6f),
          "SiLU multi-sample backward mismatch");

    Eigen::MatrixXf x_extreme(2, 3);
    x_extreme << -1000.0f, 0.0f, 1000.0f,
                 -500.0f, -80.0f, 500.0f;
    const Eigen::MatrixXf y_extreme = silu.forward(x_extreme);
    for (Eigen::Index r = 0; r < y_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < y_extreme.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(y_extreme(r, c)),
                  "SiLU extreme forward output must be finite");
        }
    }
    AI_CHECK_MSG(approx_equal(y_extreme(0, 0), 0.0f, 1e-7f, 0.0f),
          "SiLU(-1000) must be 0");
    AI_CHECK_MSG(approx_equal(y_extreme(0, 1), 0.0f, 1e-7f, 0.0f),
          "SiLU(0) must be 0");
    AI_CHECK_MSG(approx_equal(y_extreme(0, 2), 1000.0f, 1e-5f, 1e-6f),
          "SiLU(+1000) must be 1000");

    const Eigen::MatrixXf dx_extreme = silu.backward(Eigen::MatrixXf::Ones(2, 3));
    for (Eigen::Index r = 0; r < dx_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < dx_extreme.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme(r, c)),
                  "SiLU extreme backward output must be finite");
        }
    }
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 0), 0.0f, 1e-7f, 0.0f),
          "SiLU backward at -1000 must be 0");
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 1), 0.5f, 1e-6f, 0.0f),
          "SiLU backward at 0 must be 0.5");
    AI_CHECK_MSG(approx_equal(dx_extreme(0, 2), 1.0f, 1e-6f, 0.0f),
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

        AI_CHECK_MSG(gelu.forward(x_batch).isApprox(expected_y, 1e-6f),
              "GELU(Exact) forward mismatch");
        AI_CHECK_MSG(gelu.backward(dy_batch).isApprox(expected_dx, 1e-6f),
              "GELU(Exact) backward mismatch");

        Eigen::MatrixXf x_extreme(1, 3);
        x_extreme << -1000.0f, 0.0f, 1000.0f;
        const Eigen::MatrixXf y_extreme = gelu.forward(x_extreme);
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(y_extreme(0, c)),
                  "GELU(Exact) extreme forward output must be finite");
        }
        AI_CHECK_MSG(approx_equal(y_extreme(0, 0), 0.0f, 1e-6f, 0.0f),
              "GELU(Exact)(-1000) must be 0");
        AI_CHECK_MSG(approx_equal(y_extreme(0, 2), 1000.0f, 1e-5f, 1e-6f),
              "GELU(Exact)(+1000) must be 1000");

        const Eigen::MatrixXf dx_extreme = gelu.backward(Eigen::MatrixXf::Ones(1, 3));
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme(0, c)),
                  "GELU(Exact) extreme backward output must be finite");
        }
        AI_CHECK_MSG(approx_equal(dx_extreme(0, 0), 0.0f, 1e-6f, 0.0f),
              "GELU(Exact) backward at -1000 must be 0");
        AI_CHECK_MSG(approx_equal(dx_extreme(0, 1), 0.5f, 1e-6f, 0.0f),
              "GELU(Exact) backward at 0 must be 0.5");
        AI_CHECK_MSG(approx_equal(dx_extreme(0, 2), 1.0f, 1e-6f, 0.0f),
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

        AI_CHECK_MSG(gelu.forward(x_batch).isApprox(expected_y, 1e-6f),
              "GELU(Tanh) forward mismatch");
        AI_CHECK_MSG(gelu.backward(dy_batch).isApprox(expected_dx, 1e-6f),
              "GELU(Tanh) backward mismatch");

        Eigen::MatrixXf x_extreme(1, 3);
        x_extreme << -1000.0f, 0.0f, 1000.0f;
        const Eigen::MatrixXf y_extreme = gelu.forward(x_extreme);
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(y_extreme(0, c)),
                  "GELU(Tanh) extreme forward output must be finite");
        }
        AI_CHECK_MSG(approx_equal(y_extreme(0, 0), 0.0f, 1e-6f, 0.0f),
              "GELU(Tanh)(-1000) must be 0");
        AI_CHECK_MSG(approx_equal(y_extreme(0, 2), 1000.0f, 1e-5f, 1e-6f),
              "GELU(Tanh)(+1000) must be 1000");

        const Eigen::MatrixXf dx_extreme = gelu.backward(Eigen::MatrixXf::Ones(1, 3));
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isfinite(dx_extreme(0, c)),
                  "GELU(Tanh) extreme backward output must be finite");
        }
        AI_CHECK_MSG(approx_equal(dx_extreme(0, 0), 0.0f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at -1000 must be 0");
        AI_CHECK_MSG(approx_equal(dx_extreme(0, 1), 0.5f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at 0 must be 0.5");
        AI_CHECK_MSG(approx_equal(dx_extreme(0, 2), 1.0f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at +1000 must be 1");

        // Extreme magnitude 0 * Inf guard (AUD-013): |x| = 1e20f / 1e30f overflows x^2 to +Inf.
        Eigen::MatrixXf x_huge(1, 4);
        x_huge << -1e30f, -1e20f, 1e20f, 1e30f;
        Eigen::MatrixXf dy_huge(1, 4);
        dy_huge << 2.5f, -3.0f, 1.5f, -4.0f;
        (void)gelu.forward(x_huge);
        const Eigen::MatrixXf dx_huge = gelu.backward(dy_huge);
        for (Eigen::Index c = 0; c < dx_huge.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(dx_huge(0, c)),
                  "GELU(Tanh) backward at |x| >= 1e20 must remain finite (no 0 * Inf NaN)");
        }
        AI_CHECK_MSG(approx_equal(dx_huge(0, 0), 0.0f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at -1e30 must be 0");
        AI_CHECK_MSG(approx_equal(dx_huge(0, 1), 0.0f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at -1e20 must be 0");
        AI_CHECK_MSG(approx_equal(dx_huge(0, 2), 1.5f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at +1e20 must equal dy");
        AI_CHECK_MSG(approx_equal(dx_huge(0, 3), -4.0f, 1e-6f, 0.0f),
              "GELU(Tanh) backward at +1e30 must equal dy");
    }
}

void test_nan_and_inf_policy() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    auto verify_nan_propagation = [&](ai::Module& mod, const char* name, bool backward_depends_on_x = true) {
        Eigen::MatrixXf x_nan(1, 2);
        x_nan << nan, 0.5f;
        const Eigen::MatrixXf y_nan = mod.forward(x_nan);
        AI_CHECK_MSG(std::isnan(y_nan(0, 0)) && std::isfinite(y_nan(0, 1)), name);

        Eigen::MatrixXf dy_valid = Eigen::MatrixXf::Ones(1, 2);
        const Eigen::MatrixXf dx_from_xnan = mod.backward(dy_valid);
        if (backward_depends_on_x) {
            AI_CHECK_MSG(std::isnan(dx_from_xnan(0, 0)) && std::isfinite(dx_from_xnan(0, 1)), name);
        } else {
            AI_CHECK_MSG(dx_from_xnan.isApprox(dy_valid, 0.0f), name);
        }

        Eigen::MatrixXf x_fin(1, 2);
        x_fin << 0.5f, -0.5f;
        (void)mod.forward(x_fin);
        Eigen::MatrixXf dy_nan(1, 2);
        dy_nan << nan, 1.0f;
        const Eigen::MatrixXf dx_from_dynan = mod.backward(dy_nan);
        AI_CHECK_MSG(std::isnan(dx_from_dynan(0, 0)) && std::isfinite(dx_from_dynan(0, 1)), name);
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
    Eigen::MatrixXf x_inf(1, 2);
    x_inf << -inf, inf;
    const Eigen::MatrixXf y_relu = relu.forward(x_inf);
    AI_CHECK_MSG(y_relu(0, 0) == 0.0f && std::isinf(y_relu(0, 1)) && y_relu(0, 1) > 0.0f,
          "ReLU +/-Inf limits mismatch");
    const Eigen::MatrixXf y_sig = sigmoid.forward(x_inf);
    AI_CHECK_MSG(y_sig(0, 0) == 0.0f && y_sig(0, 1) == 1.0f,
          "Sigmoid +/-Inf limits mismatch");
    const Eigen::MatrixXf y_tanh = tanh_act.forward(x_inf);
    AI_CHECK_MSG(y_tanh(0, 0) == -1.0f && y_tanh(0, 1) == 1.0f,
          "Tanh +/-Inf limits mismatch");
    const Eigen::MatrixXf y_elu = elu.forward(x_inf);
    AI_CHECK_MSG(approx_equal(y_elu(0, 0), -1.0f, 1e-6f, 0.0f) &&
              std::isinf(y_elu(0, 1)) && y_elu(0, 1) > 0.0f,
          "ELU +/-Inf limits mismatch");
    const Eigen::MatrixXf y_silu = silu.forward(x_inf);
    AI_CHECK_MSG(std::isnan(y_silu(0, 0)) && std::isinf(y_silu(0, 1)) && y_silu(0, 1) > 0.0f,
          "SiLU(-Inf) yields IEEE 0*-Inf NaN and SiLU(+Inf) yields +Inf");
}

template <typename ActivationT>
void check_dynamic_shape_transitions(ActivationT& act) {
    const Eigen::MatrixXf x1 = Eigen::MatrixXf::Constant(1, 4, 0.5f);
    const Eigen::MatrixXf y1 = act.forward(x1);
    AI_CHECK_MSG(y1.rows() == 1 && y1.cols() == 4, "Dynamic shape step 1 forward mismatch");
    const Eigen::MatrixXf dx1 = act.backward(Eigen::MatrixXf::Ones(1, 4));
    AI_CHECK_MSG(dx1.rows() == 1 && dx1.cols() == 4, "Dynamic shape step 1 backward mismatch");

    const Eigen::MatrixXf x2 = Eigen::MatrixXf::Constant(3, 2, -0.4f);
    const Eigen::MatrixXf y2 = act.forward(x2);
    AI_CHECK_MSG(y2.rows() == 3 && y2.cols() == 2, "Dynamic shape step 2 forward mismatch");
    const Eigen::MatrixXf dx2 = act.backward(Eigen::MatrixXf::Ones(3, 2));
    AI_CHECK_MSG(dx2.rows() == 3 && dx2.cols() == 2, "Dynamic shape step 2 backward mismatch");

    const Eigen::MatrixXf x3 = Eigen::MatrixXf::Constant(2, 5, 0.8f);
    const Eigen::MatrixXf y3 = act.forward(x3);
    AI_CHECK_MSG(y3.rows() == 2 && y3.cols() == 5, "Dynamic shape step 3 forward mismatch");
    const Eigen::MatrixXf dx3 = act.backward(Eigen::MatrixXf::Ones(2, 5));
    AI_CHECK_MSG(dx3.rows() == 2 && dx3.cols() == 5, "Dynamic shape step 3 backward mismatch");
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
void check_finite_diff_instance(ActivationT& act, const Eigen::MatrixXf& x, const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    Eigen::MatrixXf upstream(x.rows(), x.cols());
    upstream <<  0.50f, -0.40f,  0.30f,  0.15f,
                -0.25f,  0.60f, -0.35f,  0.45f,
                 0.40f,  0.20f, -0.55f, -0.10f;

    const Eigen::MatrixXf y = act.forward(x);
    AI_CHECK_MSG(y.rows() == x.rows() && y.cols() == x.cols(),
          "finite-difference forward shape mismatch");
    const Eigen::MatrixXf analytic_dx = act.backward(upstream);

    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            Eigen::MatrixXf x_plus = x;
            Eigen::MatrixXf x_minus = x;
            x_plus(r, c) += kEps;
            x_minus(r, c) -= kEps;
            const float l_plus = weighted_loss(act.forward(x_plus), upstream);
            const float l_minus = weighted_loss(act.forward(x_minus), upstream);
            const float num_grad = (l_plus - l_minus) / (2.0f * kEps);
            AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol), label);
        }
    }
}

template <typename ActivationT>
void check_finite_diff_for(const Eigen::MatrixXf& x, const char* label) {
    ActivationT act;
    check_finite_diff_instance(act, x, label);
}

void test_finite_difference_gradients() {
    // Avoid x == 0.0f for ReLU and LeakyReLU within +/- kEps.
    Eigen::MatrixXf x_piecewise(3, 4);
    x_piecewise <<  0.40f, -0.30f,  0.25f,  0.10f,
                   -0.20f,  0.55f, -0.15f,  0.35f,
                    0.30f,  0.15f, -0.45f, -0.25f;

    Eigen::MatrixXf x_smooth(3, 4);
    x_smooth <<  0.40f,  0.00f,  0.25f, -0.80f,
                -0.20f,  0.55f, -0.15f,  0.35f,
                 1.10f, -1.25f,  0.00f, -0.25f;

    check_finite_diff_for<ai::ReLU>(x_piecewise, "finite-difference mismatch for ReLU");
    check_finite_diff_for<ai::Sigmoid>(x_smooth, "finite-difference mismatch for Sigmoid");
    check_finite_diff_for<ai::Tanh>(x_smooth, "finite-difference mismatch for Tanh");
    check_finite_diff_for<ai::Identity>(x_smooth, "finite-difference mismatch for Identity");

    ai::LeakyReLU leaky(0.15f);
    check_finite_diff_instance(leaky, x_piecewise, "finite-difference mismatch for LeakyReLU");

    check_finite_diff_for<ai::ELU>(x_smooth, "finite-difference mismatch for ELU(alpha=1)");
    ai::ELU elu_scaled(1.25f);
    check_finite_diff_instance(elu_scaled, x_piecewise, "finite-difference mismatch for ELU(alpha=1.25)");

    check_finite_diff_for<ai::SiLU>(x_smooth, "finite-difference mismatch for SiLU");

    ai::GELU gelu_exact(ai::GeluApproximation::Exact);
    ai::GELU gelu_tanh(ai::GeluApproximation::Tanh);
    check_finite_diff_instance(gelu_exact, x_smooth, "finite-difference mismatch for GELU(Exact)");
    check_finite_diff_instance(gelu_tanh, x_smooth, "finite-difference mismatch for GELU(Tanh)");
}

template <typename ActivationT>
void check_errors_for() {
    ActivationT act;

    expect_throws<std::logic_error>(
        [&]() { act.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() before forward() must throw std::logic_error");

    expect_throws<std::invalid_argument>(
        [&]() { act.forward(Eigen::MatrixXf(0, 3)); },
        "forward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { act.forward(Eigen::MatrixXf(2, 0)); },
        "forward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { act.forward(Eigen::MatrixXf(0, 0)); },
        "forward() with 0x0 matrix must throw std::invalid_argument");

    expect_throws<std::logic_error>(
        [&]() { act.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() after failed forward() must still throw std::logic_error");

    const Eigen::MatrixXf valid_x = Eigen::MatrixXf::Ones(2, 3);
    const Eigen::MatrixXf valid_y = act.forward(valid_x);
    AI_CHECK_MSG(valid_y.rows() == 2 && valid_y.cols() == 3,
          "valid forward() shape mismatch");

    expect_throws<std::invalid_argument>(
        [&]() { act.forward(Eigen::MatrixXf(0, 3)); },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    const Eigen::MatrixXf valid_dx = act.backward(Eigen::MatrixXf::Ones(2, 3));
    AI_CHECK_MSG(valid_dx.rows() == 2 && valid_dx.cols() == 3,
          "cached state must survive failed forward()");

    expect_throws<std::invalid_argument>(
        [&]() { act.backward(Eigen::MatrixXf(0, 3)); },
        "backward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { act.backward(Eigen::MatrixXf(2, 0)); },
        "backward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { act.backward(Eigen::MatrixXf::Ones(3, 3)); },
        "backward() row mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { act.backward(Eigen::MatrixXf::Ones(2, 4)); },
        "backward() col mismatch must throw std::invalid_argument");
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
    Eigen::MatrixXf x1(2, 3);
    x1 << -1.5f, 0.0f, 1.5f,
           2.0f, -0.5f, 0.25f;

    Eigen::MatrixXf y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = act.forward(x1);
    }
    expect_throws<std::logic_error>(
        [&]() { (void)act.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "Activation::backward() must throw std::logic_error after NoGradGuard-only forward()");

    const Eigen::MatrixXf y_grad = act.forward(x1);
    AI_CHECK_MSG(y_no_grad.isApprox(y_grad, 0.0f),
          "Activation::forward() under NoGradGuard must match grad-enabled output");

    Eigen::MatrixXf x2 = Eigen::MatrixXf::Constant(3, 4, 0.5f);
    {
        ai::NoGradGuard guard;
        const Eigen::MatrixXf y2 = act.forward(x2);
        AI_CHECK_MSG(y2.rows() == 3 && y2.cols() == 4, "NoGradGuard forward output shape mismatch");
    }

    const Eigen::MatrixXf dx1 = act.backward(Eigen::MatrixXf::Ones(2, 3));
    AI_CHECK_MSG(dx1.rows() == 2 && dx1.cols() == 3,
          "Activation prior cache must stay intact after NoGradGuard forward()");
    expect_throws<std::invalid_argument>(
        [&]() { (void)act.backward(Eigen::MatrixXf::Ones(3, 4)); },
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
