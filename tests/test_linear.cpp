#include "ai/linear.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::Linear>,
              "ai::Linear must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::Linear>,
              "ai::Linear must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Linear>,
              "ai::Linear must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Linear>,
              "ai::Linear must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Linear>,
              "ai::Linear must not be move-assignable");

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

void check_init_variance(ai::InitStrategy strategy,
                         Eigen::Index in_features,
                         Eigen::Index out_features,
                         double expected_var,
                         const char* mean_msg,
                         const char* var_msg) {
    ai::Linear layer(in_features, out_features, strategy, 777U);
    const Eigen::MatrixXd weights = layer.weight().data.cast<double>();
    const double mean = weights.mean();
    const double var = (weights.array() - mean).square().mean();
    AI_CHECK_MSG(std::abs(mean) < 0.02, mean_msg);
    AI_CHECK_MSG(std::abs(var - expected_var) / expected_var < 0.15, var_msg);
}

void check_matrix_finite_diff(ai::Linear& layer,
                              const Eigen::MatrixXf& x,
                              const Eigen::MatrixXf& upstream,
                              Eigen::MatrixXf& target_param,
                              const Eigen::MatrixXf& analytic_grad,
                              float eps,
                              float abs_tol,
                              float rel_tol,
                              const char* message) {
    for (Eigen::Index r = 0; r < target_param.rows(); ++r) {
        for (Eigen::Index c = 0; c < target_param.cols(); ++c) {
            const float orig = target_param(r, c);
            target_param(r, c) = orig + eps;
            const float l_plus = weighted_loss(layer.forward(x), upstream);
            target_param(r, c) = orig - eps;
            const float l_minus = weighted_loss(layer.forward(x), upstream);
            target_param(r, c) = orig;
            const float num_grad = (l_plus - l_minus) / (2.0f * eps);
            AI_CHECK_MSG(approx_equal(analytic_grad(r, c), num_grad, abs_tol, rel_tol),
                  message);
        }
    }
}

void test_shapes_parameters_and_polymorphism() {
    auto linear_with_bias = std::make_unique<ai::Linear>(
        4, 3, ai::InitStrategy::He, 42U, true);
    ai::Linear* raw_with_bias = linear_with_bias.get();
    std::unique_ptr<ai::Module> mod_with_bias = std::move(linear_with_bias);

    AI_CHECK_MSG(raw_with_bias->in_features() == 4, "in_features() mismatch");
    AI_CHECK_MSG(raw_with_bias->out_features() == 3, "out_features() mismatch");
    AI_CHECK_MSG(raw_with_bias->has_bias(), "has_bias() should be true");
    AI_CHECK_MSG(raw_with_bias->weight().rows() == 3 && raw_with_bias->weight().cols() == 4,
          "weight shape must be (D_out, D_in)");
    AI_CHECK_MSG(raw_with_bias->bias().rows() == 1 && raw_with_bias->bias().cols() == 3,
          "bias shape must be (1, D_out)");
    AI_CHECK_MSG(raw_with_bias->bias().data.isZero(0.0f),
          "bias must be initialized to zero");

    const std::vector<ai::Parameter*> params_bias = mod_with_bias->parameters();
    AI_CHECK_MSG(params_bias.size() == 2, "parameters() with bias must return 2 entries");
    AI_CHECK_MSG(params_bias[0] == &raw_with_bias->weight(),
          "parameters()[0] must point to weight_");
    AI_CHECK_MSG(params_bias[1] == &raw_with_bias->bias(),
          "parameters()[1] must point to bias_");

    auto linear_no_bias = std::make_unique<ai::Linear>(
        5, 2, ai::InitStrategy::Xavier, 99U, false);
    ai::Linear* raw_no_bias = linear_no_bias.get();
    std::unique_ptr<ai::Module> mod_no_bias = std::move(linear_no_bias);

    AI_CHECK_MSG(!raw_no_bias->has_bias(), "has_bias() should be false");
    AI_CHECK_MSG(raw_no_bias->weight().rows() == 2 && raw_no_bias->weight().cols() == 5,
          "weight shape without bias must be (D_out, D_in)");
    AI_CHECK_MSG(raw_no_bias->bias().empty(),
          "bias() must be empty when use_bias is false");

    const std::vector<ai::Parameter*> params_no_bias = mod_no_bias->parameters();
    AI_CHECK_MSG(params_no_bias.size() == 1, "parameters() without bias must return 1 entry");
    AI_CHECK_MSG(params_no_bias[0] == &raw_no_bias->weight(),
          "parameters()[0] without bias must point to weight_");
}

void test_initialization_reproducibility_and_variance() {
    ai::Linear he_a(8, 6, ai::InitStrategy::He, 1234U);
    ai::Linear he_b(8, 6, ai::InitStrategy::He, 1234U);
    ai::Linear he_c(8, 6, ai::InitStrategy::He, 5678U);

    AI_CHECK_MSG(he_a.weight().data.isApprox(he_b.weight().data, 0.0f),
          "identical seeds must produce identical weights");
    AI_CHECK_MSG(!he_a.weight().data.isApprox(he_c.weight().data, 1e-6f),
          "different seeds must produce distinct weights");

    constexpr Eigen::Index kIn = 512;
    constexpr Eigen::Index kOut = 256;

    check_init_variance(
        ai::InitStrategy::He,
        kIn,
        kOut,
        2.0 / static_cast<double>(kIn),
        "He weight mean should be close to zero",
        "He empirical variance must match 2 / D_in");

    check_init_variance(
        ai::InitStrategy::Xavier,
        kIn,
        kOut,
        2.0 / static_cast<double>(kIn + kOut),
        "Xavier weight mean should be close to zero",
        "Xavier empirical variance must match 2 / (D_in + D_out)");
}

void test_batched_forward_backward_and_accumulation() {
    ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 1U, true);
    std::vector<ai::Parameter*> params = layer.parameters();

    Eigen::MatrixXf w(3, 2);
    w << 1.0f, -2.0f,
         0.5f,  3.0f,
        -1.5f,  0.0f;
    Eigen::MatrixXf b(1, 3);
    b << 0.25f, -0.5f, 1.0f;

    params[0]->data = w;
    params[1]->data = b;

    // Single-sample (B = 1) forward check.
    Eigen::MatrixXf x_single(1, 2);
    x_single << 2.0f, 1.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    expected_y_single << 0.25f, 3.5f, -2.0f;
    const Eigen::MatrixXf y_single = layer.forward(x_single);
    AI_CHECK_MSG(y_single.isApprox(expected_y_single, 1e-6f),
          "single-sample forward output mismatch");

    // Multi-sample (B = 2) forward and backward check.
    Eigen::MatrixXf x1(2, 2);
    x1 << 2.0f,  1.0f,
         -1.0f,  4.0f;

    // Y1 = X1 * W^T + 1_B * b
    Eigen::MatrixXf expected_y1(2, 3);
    expected_y1 <<  0.25f,  3.5f, -2.0f,
                   -8.75f, 11.0f,  2.5f;

    const Eigen::MatrixXf y1 = layer.forward(x1);
    AI_CHECK_MSG(y1.rows() == 2 && y1.cols() == 3, "forward output shape mismatch");
    AI_CHECK_MSG(y1.isApprox(expected_y1, 1e-6f), "batched forward output mismatch");

    Eigen::MatrixXf dy1(2, 3);
    dy1 << 1.0f, -1.0f, 2.0f,
           0.5f,  2.0f, -1.0f;

    const Eigen::MatrixXf expected_dx1 = dy1 * w;
    const Eigen::MatrixXf expected_dw1 = dy1.transpose() * x1;
    const Eigen::MatrixXf expected_db1 = dy1.colwise().sum();

    const Eigen::MatrixXf dx1 = layer.backward(dy1);
    AI_CHECK_MSG(dx1.isApprox(expected_dx1, 1e-6f), "batched backward dx mismatch");
    AI_CHECK_MSG(layer.weight().grad.isApprox(expected_dw1, 1e-6f),
          "backward weight grad mismatch");
    AI_CHECK_MSG(layer.bias().grad.isApprox(expected_db1, 1e-6f),
          "backward bias grad mismatch");

    // Second forward/backward with a different batch size (B = 3) without zero_grad().
    Eigen::MatrixXf x2(3, 2);
    x2 << 0.5f, -1.0f,
          1.5f,  2.0f,
         -2.0f,  0.5f;
    const Eigen::MatrixXf y2 = layer.forward(x2);
    AI_CHECK_MSG(y2.rows() == 3 && y2.cols() == 3,
          "consecutive forward with varying batch size failed");

    Eigen::MatrixXf dy2(3, 3);
    dy2 << -1.0f, 0.5f,  1.0f,
            2.0f, 1.0f, -0.5f,
            0.0f, -1.5f, 2.5f;
    const Eigen::MatrixXf dx2 = layer.backward(dy2);
    AI_CHECK_MSG(dx2.isApprox(dy2 * w, 1e-6f),
          "second batched backward dx mismatch");

    const Eigen::MatrixXf expected_dw_total = expected_dw1 + dy2.transpose() * x2;
    const Eigen::MatrixXf expected_db_total = expected_db1 + dy2.colwise().sum();
    AI_CHECK_MSG(layer.weight().grad.isApprox(expected_dw_total, 1e-5f),
          "accumulated weight grad across calls mismatch");
    AI_CHECK_MSG(layer.bias().grad.isApprox(expected_db_total, 1e-5f),
          "accumulated bias grad across calls mismatch");

    // Third forward/backward call (B = 1) without zero_grad() verifying multi-step accumulation.
    Eigen::MatrixXf x3(1, 2);
    x3 << -1.5f, 2.5f;
    const Eigen::MatrixXf y3 = layer.forward(x3);
    AI_CHECK_MSG(y3.rows() == 1 && y3.cols() == 3,
          "third consecutive forward with varying batch size failed");

    Eigen::MatrixXf dy3(1, 3);
    dy3 << 0.75f, -1.25f, 0.5f;
    const Eigen::MatrixXf dx3 = layer.backward(dy3);
    AI_CHECK_MSG(dx3.isApprox(dy3 * w, 1e-6f),
          "third batched backward dx mismatch");

    const Eigen::MatrixXf expected_dw_3 = expected_dw_total + dy3.transpose() * x3;
    const Eigen::MatrixXf expected_db_3 = expected_db_total + dy3.colwise().sum();
    AI_CHECK_MSG(layer.weight().grad.isApprox(expected_dw_3, 1e-5f),
          "multi-step accumulated weight grad after 3 calls mismatch");
    AI_CHECK_MSG(layer.bias().grad.isApprox(expected_db_3, 1e-5f),
          "multi-step accumulated bias grad after 3 calls mismatch");

    layer.zero_grad();
    AI_CHECK_MSG(layer.weight().grad.isZero(0.0f), "zero_grad must zero weight grad");
    AI_CHECK_MSG(layer.bias().grad.isZero(0.0f), "zero_grad must zero bias grad");

    // Verify forward/backward when bias is disabled.
    ai::Linear no_bias_layer(2, 3, ai::InitStrategy::He, 7U, false);
    no_bias_layer.parameters()[0]->data = w;
    const Eigen::MatrixXf y_nb = no_bias_layer.forward(x1);
    AI_CHECK_MSG(y_nb.isApprox(x1 * w.transpose(), 1e-6f),
          "no-bias forward output mismatch");
    const Eigen::MatrixXf dx_nb = no_bias_layer.backward(dy1);
    AI_CHECK_MSG(dx_nb.isApprox(expected_dx1, 1e-6f),
          "no-bias backward dx mismatch");
    AI_CHECK_MSG(no_bias_layer.weight().grad.isApprox(expected_dw1, 1e-6f),
          "no-bias backward weight grad mismatch");
}

void run_finite_difference_check(bool use_bias) {
    constexpr Eigen::Index kBatch = 3;
    constexpr Eigen::Index kIn = 4;
    constexpr Eigen::Index kOut = 3;
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    ai::Linear layer(kIn, kOut, ai::InitStrategy::Xavier, 2026U, use_bias);
    std::vector<ai::Parameter*> params = layer.parameters();

    if (use_bias) {
        Eigen::MatrixXf b(1, kOut);
        b << 0.15f, -0.25f, 0.35f;
        params[1]->data = b;
    }

    Eigen::MatrixXf x(kBatch, kIn);
    x <<  0.40f, -0.30f,  0.25f,  0.10f,
         -0.20f,  0.55f, -0.15f,  0.35f,
          0.30f,  0.15f, -0.45f, -0.25f;

    Eigen::MatrixXf upstream(kBatch, kOut);
    upstream <<  0.50f, -0.40f,  0.30f,
                -0.25f,  0.60f, -0.35f,
                 0.45f,  0.20f, -0.55f;

    layer.zero_grad();
    const Eigen::MatrixXf y = layer.forward(x);
    AI_CHECK_MSG(y.rows() == kBatch && y.cols() == kOut,
          "finite-difference forward shape mismatch");
    const Eigen::MatrixXf analytic_dx = layer.backward(upstream);
    const Eigen::MatrixXf analytic_dw = layer.weight().grad;
    const Eigen::MatrixXf analytic_db = use_bias ? layer.bias().grad : Eigen::MatrixXf{};

    // Check dX via central finite differences.
    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            Eigen::MatrixXf x_plus = x;
            Eigen::MatrixXf x_minus = x;
            x_plus(r, c) += kEps;
            x_minus(r, c) -= kEps;
            const float l_plus = weighted_loss(layer.forward(x_plus), upstream);
            const float l_minus = weighted_loss(layer.forward(x_minus), upstream);
            const float num_grad = (l_plus - l_minus) / (2.0f * kEps);
            AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol),
                  "finite-difference mismatch for dX");
        }
    }

    check_matrix_finite_diff(
        layer, x, upstream, params[0]->data, analytic_dw,
        kEps, kAbsTol, kRelTol, "finite-difference mismatch for dW");

    if (use_bias) {
        check_matrix_finite_diff(
            layer, x, upstream, params[1]->data, analytic_db,
            kEps, kAbsTol, kRelTol, "finite-difference mismatch for db");
    }
}

void test_finite_difference_gradients() {
    run_finite_difference_check(true);
    run_finite_difference_check(false);
}

void test_error_handling() {
    expect_throws<std::invalid_argument>(
        []() { ai::Linear(0, 4, ai::InitStrategy::He, 1U); },
        "in_features == 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Linear(-2, 4, ai::InitStrategy::He, 1U); },
        "in_features < 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Linear(4, 0, ai::InitStrategy::Xavier, 1U); },
        "out_features == 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Linear(4, -3, ai::InitStrategy::Xavier, 1U); },
        "out_features < 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Linear(4, 3, static_cast<ai::InitStrategy>(99), 1U); },
        "Invalid InitStrategy must throw std::invalid_argument");

    ai::Linear layer(3, 2, ai::InitStrategy::He, 11U);

    expect_throws<std::logic_error>(
        [&]() { layer.backward(Eigen::MatrixXf::Ones(1, 2)); },
        "backward() before forward() must throw std::logic_error");

    expect_throws<std::invalid_argument>(
        [&]() { layer.forward(Eigen::MatrixXf(0, 3)); },
        "empty batch in forward() must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { layer.forward(Eigen::MatrixXf::Ones(2, 4)); },
        "mismatched input.cols() in forward() must throw std::invalid_argument");

    const Eigen::MatrixXf valid_x = Eigen::MatrixXf::Ones(2, 3);
    const Eigen::MatrixXf valid_y = layer.forward(valid_x);
    AI_CHECK_MSG(valid_y.rows() == 2 && valid_y.cols() == 2,
          "valid forward before backward shape checks failed");

    expect_throws<std::invalid_argument>(
        [&]() { layer.backward(Eigen::MatrixXf(0, 2)); },
        "empty grad_output in backward() must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { layer.backward(Eigen::MatrixXf::Ones(3, 2)); },
        "grad_output row mismatch in backward() must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { layer.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "grad_output col mismatch in backward() must throw std::invalid_argument");
}

}  // namespace

void test_backward_atomicity_on_corrupted_parameters() {
    // 1. Corrupted bias_.grad shape mismatch must leave weight_.grad untouched.
    {
        ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 31U, true);
        std::vector<ai::Parameter*> params = layer.parameters();
        const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(2, 2);
        const Eigen::MatrixXf dy = Eigen::MatrixXf::Constant(2, 3, 0.5f);
        (void)layer.forward(x);
        (void)layer.backward(dy);

        const Eigen::MatrixXf saved_weight_grad = layer.weight().grad;
        params[1]->grad = Eigen::MatrixXf::Ones(2, 2);  // Corrupt bias grad shape.

        expect_throws<std::logic_error>(
            [&]() { (void)layer.backward(dy); },
            "backward() with mismatched bias_.grad shape must throw std::logic_error");
        AI_CHECK_MSG(layer.weight().grad.isApprox(saved_weight_grad, 0.0f),
              "weight_.grad must remain untouched when bias_.grad shape is corrupted");
    }

    // 2. Resized bias_ (data + grad matching each other, wrong shape for Linear) must be atomic.
    {
        ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 37U, true);
        std::vector<ai::Parameter*> params = layer.parameters();
        const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(2, 2);
        const Eigen::MatrixXf dy = Eigen::MatrixXf::Constant(2, 3, 0.5f);
        (void)layer.forward(x);
        (void)layer.backward(dy);

        const Eigen::MatrixXf saved_weight_grad = layer.weight().grad;
        params[1]->data = Eigen::MatrixXf::Zero(2, 3);
        params[1]->grad = Eigen::MatrixXf::Zero(2, 3);

        expect_throws<std::logic_error>(
            [&]() { (void)layer.backward(dy); },
            "backward() with wrong bias_ dimensions must throw std::logic_error");
        AI_CHECK_MSG(layer.weight().grad.isApprox(saved_weight_grad, 0.0f),
              "weight_.grad must remain untouched when bias_ dimensions are corrupted");
    }

    // 3. Corrupted weight_.grad shape mismatch must leave bias_.grad untouched.
    {
        ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 41U, true);
        std::vector<ai::Parameter*> params = layer.parameters();
        const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(2, 2);
        const Eigen::MatrixXf dy = Eigen::MatrixXf::Constant(2, 3, 0.5f);
        (void)layer.forward(x);
        (void)layer.backward(dy);

        const Eigen::MatrixXf saved_bias_grad = layer.bias().grad;
        params[0]->grad = Eigen::MatrixXf::Ones(1, 1);  // Corrupt weight grad shape.

        expect_throws<std::logic_error>(
            [&]() { (void)layer.backward(dy); },
            "backward() with mismatched weight_.grad shape must throw std::logic_error");
        AI_CHECK_MSG(layer.bias().grad.isApprox(saved_bias_grad, 0.0f),
              "bias_.grad must remain untouched when weight_.grad shape is corrupted");
    }
}

void test_no_grad_guard_skips_cache_mutation() {
    ai::Linear fresh(3, 2, ai::InitStrategy::Xavier, 77U, true);
    Eigen::MatrixXf x1(2, 3);
    x1 << 1.0f, -2.0f, 0.5f,
          0.0f,  1.5f, -1.0f;

    Eigen::MatrixXf y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = fresh.forward(x1);
    }
    expect_throws<std::logic_error>(
        [&]() { (void)fresh.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "Linear::backward() must throw std::logic_error when forward() ran only under NoGradGuard");

    const Eigen::MatrixXf y_grad = fresh.forward(x1);
    AI_CHECK_MSG(y_no_grad.isApprox(y_grad, 0.0f),
          "Linear::forward() under NoGradGuard must match grad-enabled output bitwise");

    Eigen::MatrixXf x2(4, 3);
    x2.setOnes();
    {
        ai::NoGradGuard guard;
        const Eigen::MatrixXf y2 = fresh.forward(x2);
        AI_CHECK_MSG(y2.rows() == 4 && y2.cols() == 2, "Linear::forward() shape under NoGradGuard");
    }

    // Prior cache from x1 (2x3) must remain intact after NoGradGuard forward(x2).
    const Eigen::MatrixXf dx1 = fresh.backward(Eigen::MatrixXf::Ones(2, 2));
    AI_CHECK_MSG(dx1.rows() == 2 && dx1.cols() == 3,
          "Linear prior cache must remain intact after NoGradGuard forward()");
    expect_throws<std::invalid_argument>(
        [&]() { (void)fresh.backward(Eigen::MatrixXf::Ones(4, 2)); },
        "Linear::backward() must reject x2 shape since NoGradGuard did not overwrite cache");
}

int main() {
    test_shapes_parameters_and_polymorphism();
    test_initialization_reproducibility_and_variance();
    test_batched_forward_backward_and_accumulation();
    test_finite_difference_gradients();
    test_error_handling();
    test_backward_atomicity_on_corrupted_parameters();
    test_no_grad_guard_skips_cache_mutation();

    std::cout << "Linear tests passed.\n";
    return 0;
}
