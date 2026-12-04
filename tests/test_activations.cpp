#include "ai/activations.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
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
    check(mod->parameters().empty(), name);
    mod->zero_grad();
    check(mod->is_training(), "Module should default to training mode");

    const Eigen::MatrixXf x = Eigen::MatrixXf::Constant(2, 3, 0.5f);
    const Eigen::MatrixXf y = mod->forward(x);
    check(y.rows() == 2 && y.cols() == 3, "Polymorphic forward() shape mismatch");
    const Eigen::MatrixXf dx = mod->backward(Eigen::MatrixXf::Ones(2, 3));
    check(dx.rows() == 2 && dx.cols() == 3, "Polymorphic backward() shape mismatch");
}

void test_polymorphism_and_parameters() {
    check_polymorphism_and_stateless_params<ai::ReLU>("ReLU parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::Sigmoid>("Sigmoid parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::Tanh>("Tanh parameters() must be empty");
    check_polymorphism_and_stateless_params<ai::Identity>("Identity parameters() must be empty");
}

void test_relu_exact_values() {
    ai::ReLU relu;

    // Single-sample (B = 1) including negative, zero, and positive entries.
    Eigen::MatrixXf x_single(1, 3);
    x_single << -2.5f, 0.0f, 3.5f;
    Eigen::MatrixXf expected_y_single(1, 3);
    expected_y_single << 0.0f, 0.0f, 3.5f;

    const Eigen::MatrixXf y_single = relu.forward(x_single);
    check(y_single.isApprox(expected_y_single, 1e-6f),
          "ReLU single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 4.0f, 5.0f, -1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    expected_dx_single << 0.0f, 0.0f, -1.5f;

    const Eigen::MatrixXf dx_single = relu.backward(dy_single);
    check(dx_single.isApprox(expected_dx_single, 1e-6f),
          "ReLU single-sample backward mismatch");

    // Multi-sample (B = 2) with changed shape.
    Eigen::MatrixXf x_batch(2, 2);
    x_batch << -1.0f,  2.0f,
                0.5f, -0.25f;
    Eigen::MatrixXf expected_y_batch(2, 2);
    expected_y_batch << 0.0f, 2.0f,
                        0.5f, 0.0f;

    const Eigen::MatrixXf y_batch = relu.forward(x_batch);
    check(y_batch.isApprox(expected_y_batch, 1e-6f),
          "ReLU multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << 2.0f, -3.0f,
                1.5f,  4.0f;
    Eigen::MatrixXf expected_dx_batch(2, 2);
    expected_dx_batch << 0.0f, -3.0f,
                         1.5f,  0.0f;

    const Eigen::MatrixXf dx_batch = relu.backward(dy_batch);
    check(dx_batch.isApprox(expected_dx_batch, 1e-6f),
          "ReLU multi-sample backward mismatch");
}

void test_sigmoid_exact_values_and_stability() {
    ai::Sigmoid sigmoid;

    // Single-sample (B = 1)
    Eigen::MatrixXf x_single(1, 3);
    x_single << -1.0f, 0.0f, 2.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        expected_y_single(0, c) = 1.0f / (1.0f + std::exp(-x_single(0, c)));
    }

    const Eigen::MatrixXf y_single = sigmoid.forward(x_single);
    check(y_single.isApprox(expected_y_single, 1e-6f),
          "Sigmoid single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 2.0f, -4.0f, 1.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float y = expected_y_single(0, c);
        expected_dx_single(0, c) = dy_single(0, c) * y * (1.0f - y);
    }

    const Eigen::MatrixXf dx_single = sigmoid.backward(dy_single);
    check(dx_single.isApprox(expected_dx_single, 1e-6f),
          "Sigmoid single-sample backward mismatch");

    // Multi-sample (B = 2)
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
    check(y_batch.isApprox(expected_y_batch, 1e-6f),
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
    check(dx_batch.isApprox(expected_dx_batch, 1e-6f),
          "Sigmoid multi-sample backward mismatch");

    // Extreme values numerical stability check (-1000.0f and +1000.0f without NaN/Inf)
    Eigen::MatrixXf x_extreme(2, 3);
    x_extreme << -1000.0f, 0.0f, 1000.0f,
                 -500.0f, -80.0f, 500.0f;
    const Eigen::MatrixXf y_extreme = sigmoid.forward(x_extreme);
    for (Eigen::Index r = 0; r < y_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < y_extreme.cols(); ++c) {
            const float v = y_extreme(r, c);
            check(std::isfinite(v), "Sigmoid extreme forward output must be finite");
            check(v >= 0.0f && v <= 1.0f, "Sigmoid output must stay in [0, 1]");
        }
    }
    check(approx_equal(y_extreme(0, 0), 0.0f, 1e-7f, 0.0f),
          "Sigmoid(-1000) must be 0");
    check(approx_equal(y_extreme(0, 1), 0.5f, 1e-6f, 0.0f),
          "Sigmoid(0) must be 0.5");
    check(approx_equal(y_extreme(0, 2), 1.0f, 1e-7f, 0.0f),
          "Sigmoid(+1000) must be 1");

    const Eigen::MatrixXf dy_extreme = Eigen::MatrixXf::Ones(2, 3);
    const Eigen::MatrixXf dx_extreme = sigmoid.backward(dy_extreme);
    for (Eigen::Index r = 0; r < dx_extreme.rows(); ++r) {
        for (Eigen::Index c = 0; c < dx_extreme.cols(); ++c) {
            check(std::isfinite(dx_extreme(r, c)),
                  "Sigmoid extreme backward output must be finite");
        }
    }
    check(approx_equal(dx_extreme(0, 0), 0.0f, 1e-7f, 0.0f),
          "Sigmoid backward at -1000 must be 0");
    check(approx_equal(dx_extreme(0, 1), 0.25f, 1e-6f, 0.0f),
          "Sigmoid backward at 0 must be 0.25");
    check(approx_equal(dx_extreme(0, 2), 0.0f, 1e-7f, 0.0f),
          "Sigmoid backward at +1000 must be 0");
}

void test_tanh_exact_values() {
    ai::Tanh tanh_act;

    // Single-sample (B = 1)
    Eigen::MatrixXf x_single(1, 3);
    x_single << -1.5f, 0.0f, 1.25f;
    Eigen::MatrixXf expected_y_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        expected_y_single(0, c) = std::tanh(x_single(0, c));
    }

    const Eigen::MatrixXf y_single = tanh_act.forward(x_single);
    check(y_single.isApprox(expected_y_single, 1e-6f),
          "Tanh single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 1.0f, -2.0f, 0.5f;
    Eigen::MatrixXf expected_dx_single(1, 3);
    for (Eigen::Index c = 0; c < 3; ++c) {
        const float y = expected_y_single(0, c);
        expected_dx_single(0, c) = dy_single(0, c) * (1.0f - y * y);
    }

    const Eigen::MatrixXf dx_single = tanh_act.backward(dy_single);
    check(dx_single.isApprox(expected_dx_single, 1e-6f),
          "Tanh single-sample backward mismatch");

    // Multi-sample (B = 2)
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
    check(y_batch.isApprox(expected_y_batch, 1e-6f),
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
    check(dx_batch.isApprox(expected_dx_batch, 1e-6f),
          "Tanh multi-sample backward mismatch");
}

void test_identity_exact_values() {
    ai::Identity identity;

    // Single-sample (B = 1)
    Eigen::MatrixXf x_single(1, 3);
    x_single << -3.25f, 0.0f, 7.5f;
    const Eigen::MatrixXf y_single = identity.forward(x_single);
    check(y_single.isApprox(x_single, 0.0f),
          "Identity single-sample forward mismatch");

    Eigen::MatrixXf dy_single(1, 3);
    dy_single << 1.5f, -2.25f, 0.5f;
    const Eigen::MatrixXf dx_single = identity.backward(dy_single);
    check(dx_single.isApprox(dy_single, 0.0f),
          "Identity single-sample backward mismatch");

    // Multi-sample (B = 2)
    Eigen::MatrixXf x_batch(2, 2);
    x_batch << 1.0f, -2.0f,
               3.0f, -4.0f;
    const Eigen::MatrixXf y_batch = identity.forward(x_batch);
    check(y_batch.isApprox(x_batch, 0.0f),
          "Identity multi-sample forward mismatch");

    Eigen::MatrixXf dy_batch(2, 2);
    dy_batch << 0.5f, 1.5f,
               -2.5f, 3.5f;
    const Eigen::MatrixXf dx_batch = identity.backward(dy_batch);
    check(dx_batch.isApprox(dy_batch, 0.0f),
          "Identity multi-sample backward mismatch");
}

template <typename ActivationT>
void check_dynamic_shape_transitions() {
    ActivationT act;

    const Eigen::MatrixXf x1 = Eigen::MatrixXf::Constant(1, 4, 0.5f);
    const Eigen::MatrixXf y1 = act.forward(x1);
    check(y1.rows() == 1 && y1.cols() == 4, "Dynamic shape step 1 forward mismatch");
    const Eigen::MatrixXf dx1 = act.backward(Eigen::MatrixXf::Ones(1, 4));
    check(dx1.rows() == 1 && dx1.cols() == 4, "Dynamic shape step 1 backward mismatch");

    const Eigen::MatrixXf x2 = Eigen::MatrixXf::Constant(3, 2, -0.4f);
    const Eigen::MatrixXf y2 = act.forward(x2);
    check(y2.rows() == 3 && y2.cols() == 2, "Dynamic shape step 2 forward mismatch");
    const Eigen::MatrixXf dx2 = act.backward(Eigen::MatrixXf::Ones(3, 2));
    check(dx2.rows() == 3 && dx2.cols() == 2, "Dynamic shape step 2 backward mismatch");

    const Eigen::MatrixXf x3 = Eigen::MatrixXf::Constant(2, 5, 0.8f);
    const Eigen::MatrixXf y3 = act.forward(x3);
    check(y3.rows() == 2 && y3.cols() == 5, "Dynamic shape step 3 forward mismatch");
    const Eigen::MatrixXf dx3 = act.backward(Eigen::MatrixXf::Ones(2, 5));
    check(dx3.rows() == 2 && dx3.cols() == 5, "Dynamic shape step 3 backward mismatch");
}

void test_dynamic_shape_transitions() {
    check_dynamic_shape_transitions<ai::ReLU>();
    check_dynamic_shape_transitions<ai::Sigmoid>();
    check_dynamic_shape_transitions<ai::Tanh>();
    check_dynamic_shape_transitions<ai::Identity>();
}

template <typename ActivationT>
void check_finite_diff_for(const Eigen::MatrixXf& x, const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    ActivationT act;
    Eigen::MatrixXf upstream(x.rows(), x.cols());
    upstream <<  0.50f, -0.40f,  0.30f,  0.15f,
                -0.25f,  0.60f, -0.35f,  0.45f,
                 0.40f,  0.20f, -0.55f, -0.10f;

    const Eigen::MatrixXf y = act.forward(x);
    check(y.rows() == x.rows() && y.cols() == x.cols(),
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
            check(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol), label);
        }
    }
}

void test_finite_difference_gradients() {
    // Avoid x == 0.0f for ReLU within +/- kEps.
    Eigen::MatrixXf x_relu(3, 4);
    x_relu <<  0.40f, -0.30f,  0.25f,  0.10f,
              -0.20f,  0.55f, -0.15f,  0.35f,
               0.30f,  0.15f, -0.45f, -0.25f;

    Eigen::MatrixXf x_smooth(3, 4);
    x_smooth <<  0.40f,  0.00f,  0.25f, -0.80f,
                -0.20f,  0.55f, -0.15f,  0.35f,
                 1.10f, -1.25f,  0.00f, -0.25f;

    check_finite_diff_for<ai::ReLU>(x_relu, "finite-difference mismatch for ReLU");
    check_finite_diff_for<ai::Sigmoid>(x_smooth, "finite-difference mismatch for Sigmoid");
    check_finite_diff_for<ai::Tanh>(x_smooth, "finite-difference mismatch for Tanh");
    check_finite_diff_for<ai::Identity>(x_smooth, "finite-difference mismatch for Identity");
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
    check(valid_y.rows() == 2 && valid_y.cols() == 3,
          "valid forward() shape mismatch");

    expect_throws<std::invalid_argument>(
        [&]() { act.forward(Eigen::MatrixXf(0, 3)); },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    // Previous valid cached state (2, 3) should still work if invalid forward() threw.
    const Eigen::MatrixXf valid_dx = act.backward(Eigen::MatrixXf::Ones(2, 3));
    check(valid_dx.rows() == 2 && valid_dx.cols() == 3,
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
}

}  // namespace

int main() {
    test_polymorphism_and_parameters();
    test_relu_exact_values();
    test_sigmoid_exact_values_and_stability();
    test_tanh_exact_values();
    test_identity_exact_values();
    test_dynamic_shape_transitions();
    test_finite_difference_gradients();
    test_error_handling();

    std::cout << "Activation tests passed.\n";
    return 0;
}
