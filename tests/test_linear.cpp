#include "ai/linear.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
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

ai::Tensor make_tensor_from_matrix(const Eigen::MatrixXf& mat) {
    ai::Tensor t(ai::TensorShape(
        {static_cast<std::size_t>(mat.rows()), static_cast<std::size_t>(mat.cols())}));
    auto dst = t.as_row_major_matrix(mat.rows(), mat.cols());
    dst = mat;
    return t;
}

void check_init_variance(ai::InitStrategy strategy,
                         Eigen::Index in_features,
                         Eigen::Index out_features,
                         double expected_var,
                         const char* mean_msg,
                         const char* var_msg) {
    ai::Linear layer(in_features, out_features, strategy, 777U);
    const Eigen::Index n = static_cast<Eigen::Index>(layer.weight().numel());
    const auto weights =
        Eigen::Map<const Eigen::ArrayXf>(layer.weight().data.data(), n).cast<double>();
    const double mean = weights.mean();
    const double var = (weights - mean).square().mean();
    AI_CHECK_MSG(std::abs(mean) < 0.02, mean_msg);
    AI_CHECK_MSG(std::abs(var - expected_var) / expected_var < 0.15, var_msg);
}

void test_shapes_parameters_and_polymorphism() {
    auto linear_with_bias =
        std::make_unique<ai::Linear>(4, 3, ai::InitStrategy::He, 42U, true);
    ai::Linear* raw_with_bias = linear_with_bias.get();
    std::unique_ptr<ai::Module> mod_with_bias = std::move(linear_with_bias);

    AI_CHECK_MSG(raw_with_bias->in_features() == 4, "in_features() mismatch");
    AI_CHECK_MSG(raw_with_bias->out_features() == 3, "out_features() mismatch");
    AI_CHECK_MSG(raw_with_bias->has_bias(), "has_bias() should be true");
    AI_CHECK_MSG(raw_with_bias->weight().shape() == ai::TensorShape({3, 4}),
                 "weight shape must be (D_out, D_in)");
    AI_CHECK_MSG(raw_with_bias->bias().shape() == ai::TensorShape({3}),
                 "bias shape must be 1D (D_out)");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     raw_with_bias->bias().data,
                     ai::Tensor(ai::TensorShape({3}), 0.0f),
                     0.0f,
                     0.0f),
                 "bias must be initialized to zero");

    const std::vector<ai::Parameter*> params_bias = mod_with_bias->parameters();
    AI_CHECK_MSG(params_bias.size() == 2, "parameters() with bias must return 2 entries");
    AI_CHECK_MSG(params_bias[0] == &raw_with_bias->weight(),
                 "parameters()[0] must point to weight_");
    AI_CHECK_MSG(params_bias[1] == &raw_with_bias->bias(),
                 "parameters()[1] must point to bias_");

    auto linear_no_bias =
        std::make_unique<ai::Linear>(5, 2, ai::InitStrategy::Xavier, 99U, false);
    ai::Linear* raw_no_bias = linear_no_bias.get();
    std::unique_ptr<ai::Module> mod_no_bias = std::move(linear_no_bias);

    AI_CHECK_MSG(!raw_no_bias->has_bias(), "has_bias() should be false");
    AI_CHECK_MSG(raw_no_bias->weight().shape() == ai::TensorShape({2, 5}),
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

    AI_CHECK_MSG(ai::test::tensors_approx_equal(he_a.weight().data, he_b.weight().data, 0.0f, 0.0f),
                 "identical seeds must produce identical weights");
    AI_CHECK_MSG(!ai::test::tensors_approx_equal(he_a.weight().data, he_c.weight().data, 1e-6f, 0.0f),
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
    const ai::Tensor b_tensor(ai::TensorShape({3}), std::vector<float>{0.25f, -0.5f, 1.0f});

    params[0]->data = make_tensor_from_matrix(w);
    params[1]->data = b_tensor;

    // Single-sample (B = 1) forward check.
    Eigen::MatrixXf x_single(1, 2);
    x_single << 2.0f, 1.0f;
    Eigen::MatrixXf expected_y_single(1, 3);
    expected_y_single << 0.25f, 3.5f, -2.0f;
    const ai::Tensor y_single = layer.forward(make_tensor_from_matrix(x_single));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     y_single, make_tensor_from_matrix(expected_y_single), 1e-6f, 0.0f),
                 "single-sample forward output mismatch");

    // Multi-sample (B = 2) forward and backward check.
    Eigen::MatrixXf x1(2, 2);
    x1 << 2.0f,  1.0f,
         -1.0f,  4.0f;

    Eigen::MatrixXf expected_y1(2, 3);
    expected_y1 <<  0.25f,  3.5f, -2.0f,
                   -8.75f, 11.0f,  2.5f;

    const ai::Tensor x1_t = make_tensor_from_matrix(x1);
    const ai::Tensor y1 = layer.forward(x1_t);
    AI_CHECK_MSG(y1.shape() == ai::TensorShape({2, 3}), "forward output shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     y1, make_tensor_from_matrix(expected_y1), 1e-6f, 0.0f),
                 "batched forward output mismatch");

    Eigen::MatrixXf dy1(2, 3);
    dy1 << 1.0f, -1.0f, 2.0f,
           0.5f,  2.0f, -1.0f;

    const Eigen::MatrixXf expected_dx1 = dy1 * w;
    const Eigen::MatrixXf expected_dw1 = dy1.transpose() * x1;
    const Eigen::RowVectorXf expected_db1 = dy1.colwise().sum();
    ai::Tensor expected_db1_t(ai::TensorShape({3}));
    Eigen::Map<Eigen::RowVectorXf>(expected_db1_t.data(), 3) = expected_db1;

    const ai::Tensor dx1 = layer.backward(make_tensor_from_matrix(dy1));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     dx1, make_tensor_from_matrix(expected_dx1), 1e-6f, 0.0f),
                 "batched backward dx mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.weight().grad, make_tensor_from_matrix(expected_dw1), 1e-6f, 0.0f),
                 "backward weight grad mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.bias().grad, expected_db1_t, 1e-6f, 0.0f),
                 "backward bias grad mismatch");

    // Second forward/backward with a different batch size (B = 3) without zero_grad().
    Eigen::MatrixXf x2(3, 2);
    x2 << 0.5f, -1.0f,
          1.5f,  2.0f,
         -2.0f,  0.5f;
    const ai::Tensor y2 = layer.forward(make_tensor_from_matrix(x2));
    AI_CHECK_MSG(y2.shape() == ai::TensorShape({3, 3}),
                 "consecutive forward with varying batch size failed");

    Eigen::MatrixXf dy2(3, 3);
    dy2 << -1.0f, 0.5f,  1.0f,
            2.0f, 1.0f, -0.5f,
            0.0f, -1.5f, 2.5f;
    const ai::Tensor dx2 = layer.backward(make_tensor_from_matrix(dy2));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     dx2, make_tensor_from_matrix(dy2 * w), 1e-6f, 0.0f),
                 "second batched backward dx mismatch");

    const Eigen::MatrixXf expected_dw_total = expected_dw1 + dy2.transpose() * x2;
    const Eigen::RowVectorXf expected_db_total = expected_db1 + dy2.colwise().sum();
    ai::Tensor expected_db_total_t(ai::TensorShape({3}));
    Eigen::Map<Eigen::RowVectorXf>(expected_db_total_t.data(), 3) = expected_db_total;
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.weight().grad, make_tensor_from_matrix(expected_dw_total), 1e-5f, 0.0f),
                 "accumulated weight grad across calls mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.bias().grad, expected_db_total_t, 1e-5f, 0.0f),
                 "accumulated bias grad across calls mismatch");

    // Third forward/backward call (B = 1) without zero_grad().
    Eigen::MatrixXf x3(1, 2);
    x3 << -1.5f, 2.5f;
    const ai::Tensor y3 = layer.forward(make_tensor_from_matrix(x3));
    AI_CHECK_MSG(y3.shape() == ai::TensorShape({1, 3}),
                 "third consecutive forward with varying batch size failed");

    Eigen::MatrixXf dy3(1, 3);
    dy3 << 0.75f, -1.25f, 0.5f;
    const ai::Tensor dx3 = layer.backward(make_tensor_from_matrix(dy3));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     dx3, make_tensor_from_matrix(dy3 * w), 1e-6f, 0.0f),
                 "third batched backward dx mismatch");

    const Eigen::MatrixXf expected_dw_3 = expected_dw_total + dy3.transpose() * x3;
    const Eigen::RowVectorXf expected_db_3 = expected_db_total + dy3.colwise().sum();
    ai::Tensor expected_db_3_t(ai::TensorShape({3}));
    Eigen::Map<Eigen::RowVectorXf>(expected_db_3_t.data(), 3) = expected_db_3;
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.weight().grad, make_tensor_from_matrix(expected_dw_3), 1e-5f, 0.0f),
                 "multi-step accumulated weight grad after 3 calls mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.bias().grad, expected_db_3_t, 1e-5f, 0.0f),
                 "multi-step accumulated bias grad after 3 calls mismatch");

    layer.zero_grad();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.weight().grad, ai::Tensor(ai::TensorShape({3, 2}), 0.0f), 0.0f, 0.0f),
                 "zero_grad must zero weight grad");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     layer.bias().grad, ai::Tensor(ai::TensorShape({3}), 0.0f), 0.0f, 0.0f),
                 "zero_grad must zero bias grad");

    // Verify 4D non-contiguous input produces identical flattened computation to 2D.
    ai::Tensor x4d(ai::TensorShape({2, 2, 1, 2}),
                   std::vector<float>{2.0f, 1.0f, -1.0f, 4.0f, 0.5f, -1.0f, 1.5f, 2.0f});
    const ai::Tensor x4d_perm = x4d.permute({1, 0, 2, 3});  // non-contiguous (2, 2, 1, 2)
    AI_CHECK_MSG(!x4d_perm.is_contiguous(), "permuted 4D tensor must be non-contiguous");
    const ai::Tensor y4d_perm = layer.forward(x4d_perm);
    const ai::Tensor y4d_contig = layer.forward(x4d_perm.contiguous());
    AI_CHECK_MSG(y4d_perm.shape() == ai::TensorShape({2, 2, 1, 3}),
                 "4D Linear forward shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y4d_perm, y4d_contig, 1e-6f, 0.0f),
                 "non-contiguous 4D forward must match contiguous forward");
    const ai::Tensor dy4d = ai::Tensor(ai::TensorShape({2, 1, 2, 3}), 0.25f).permute({0, 2, 1, 3});
    const ai::Tensor dx4d_perm = layer.backward(dy4d);
    AI_CHECK_MSG(dx4d_perm.shape() == ai::TensorShape({2, 2, 1, 2}),
                 "4D Linear backward shape mismatch");

    // Verify forward/backward when bias is disabled.
    ai::Linear no_bias_layer(2, 3, ai::InitStrategy::He, 7U, false);
    no_bias_layer.parameters()[0]->data = make_tensor_from_matrix(w);
    const ai::Tensor y_nb = no_bias_layer.forward(x1_t);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     y_nb, make_tensor_from_matrix(x1 * w.transpose()), 1e-6f, 0.0f),
                 "no-bias forward output mismatch");
    const ai::Tensor dx_nb = no_bias_layer.backward(make_tensor_from_matrix(dy1));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     dx_nb, make_tensor_from_matrix(expected_dx1), 1e-6f, 0.0f),
                 "no-bias backward dx mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     no_bias_layer.weight().grad,
                     make_tensor_from_matrix(expected_dw1),
                     1e-6f,
                     0.0f),
                 "no-bias backward weight grad mismatch");
}

void run_finite_difference_check(const ai::TensorShape& input_shape, bool use_bias) {
    constexpr Eigen::Index kIn = 4;
    constexpr Eigen::Index kOut = 3;
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    ai::Linear layer(kIn, kOut, ai::InitStrategy::Xavier, 2026U, use_bias);
    std::vector<ai::Parameter*> params = layer.parameters();

    if (use_bias) {
        params[1]->data = ai::Tensor(ai::TensorShape({3}), std::vector<float>{0.15f, -0.25f, 0.35f});
    }

    ai::Tensor x(input_shape);
    const std::vector<float> x_vals = {
        0.40f, -0.30f,  0.25f,  0.10f,
       -0.20f,  0.55f, -0.15f,  0.35f,
        0.30f,  0.15f, -0.45f, -0.25f,
       -0.35f,  0.22f,  0.48f, -0.18f};
    for (std::size_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = x_vals[i % x_vals.size()];
    }

    std::array<std::size_t, ai::kMaxTensorRank> out_dims{};
    for (std::size_t a = 0; a + 1 < input_shape.rank(); ++a) {
        out_dims[a] = input_shape[a];
    }
    out_dims[input_shape.rank() - 1] = static_cast<std::size_t>(kOut);
    const ai::TensorShape out_shape(
        std::span<const std::size_t>(out_dims.data(), input_shape.rank()));

    ai::Tensor upstream(out_shape);
    const std::vector<float> up_vals = {
        0.50f, -0.40f,  0.30f,
       -0.25f,  0.60f, -0.35f,
        0.45f,  0.20f, -0.55f,
       -0.30f,  0.35f,  0.42f};
    for (std::size_t i = 0; i < upstream.numel(); ++i) {
        upstream.data()[i] = up_vals[i % up_vals.size()];
    }

    layer.zero_grad();
    const ai::Tensor y = layer.forward(x);
    AI_CHECK_MSG(y.shape() == out_shape, "finite-difference forward shape mismatch");
    const ai::Tensor analytic_dx = layer.backward(upstream);
    const ai::Tensor analytic_dw = layer.weight().grad.clone();
    const ai::Tensor analytic_db = use_bias ? layer.bias().grad.clone() : ai::Tensor{};

    ai::test::check_finite_diff(
        x,
        analytic_dx,
        [&]() { return ai::test::weighted_loss(layer.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "finite-difference mismatch for dX");

    ai::test::check_finite_diff(
        params[0]->data,
        analytic_dw,
        [&]() { return ai::test::weighted_loss(layer.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "finite-difference mismatch for dW");

    if (use_bias) {
        ai::test::check_finite_diff(
            params[1]->data,
            analytic_db,
            [&]() { return ai::test::weighted_loss(layer.forward(x), upstream); },
            kEps,
            kAbsTol,
            kRelTol,
            "finite-difference mismatch for db");
    }
}

void test_finite_difference_gradients() {
    run_finite_difference_check(ai::TensorShape({3, 4}), true);
    run_finite_difference_check(ai::TensorShape({3, 4}), false);
    run_finite_difference_check(ai::TensorShape({2, 3, 4}), true);
    run_finite_difference_check(ai::TensorShape({2, 3, 4}), false);
}

void test_error_handling() {
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Linear(0, 4, ai::InitStrategy::He, 1U); },
        "in_features == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Linear(-2, 4, ai::InitStrategy::He, 1U); },
        "in_features < 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Linear(4, 0, ai::InitStrategy::Xavier, 1U); },
        "out_features == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Linear(4, -3, ai::InitStrategy::Xavier, 1U); },
        "out_features < 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Linear(4, 3, static_cast<ai::InitStrategy>(99), 1U); },
        "Invalid InitStrategy must throw std::invalid_argument");

    ai::Linear layer(3, 2, ai::InitStrategy::He, 11U);

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(layer.backward(ai::Tensor(ai::TensorShape({1, 2}), 1.0f))); },
        "backward() before forward() must throw std::logic_error");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(layer.forward(ai::Tensor{})); },
        "empty tensor in forward() must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(layer.forward(ai::Tensor(ai::TensorShape({3}), 1.0f))); },
        "rank < 2 tensor in forward() must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(layer.forward(ai::Tensor(ai::TensorShape({2, 4}), 1.0f))); },
        "mismatched last dimension in forward() must throw std::invalid_argument");

    const ai::Tensor valid_x(ai::TensorShape({2, 3}), 1.0f);
    const ai::Tensor valid_y = layer.forward(valid_x);
    AI_CHECK_MSG(valid_y.shape() == ai::TensorShape({2, 2}),
                 "valid forward before backward shape checks failed");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(layer.backward(ai::Tensor{})); },
        "empty grad_output in backward() must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(layer.backward(ai::Tensor(ai::TensorShape({3, 2}), 1.0f))); },
        "grad_output batch mismatch in backward() must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(layer.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "grad_output feature mismatch in backward() must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(layer.backward(ai::Tensor(ai::TensorShape({1, 2, 2}), 1.0f)));
        },
        "grad_output rank mismatch in backward() must throw std::invalid_argument");
}

void test_backward_atomicity_on_corrupted_parameters() {
    // 1. Corrupted bias_.grad shape mismatch must leave weight_.grad untouched.
    {
        ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 31U, true);
        std::vector<ai::Parameter*> params = layer.parameters();
        const ai::Tensor x(ai::TensorShape({2, 2}), 1.0f);
        const ai::Tensor dy(ai::TensorShape({2, 3}), 0.5f);
        static_cast<void>(layer.forward(x));
        static_cast<void>(layer.backward(dy));

        const ai::Tensor saved_weight_grad = layer.weight().grad.clone();
        params[1]->grad = ai::Tensor(ai::TensorShape({2, 2}), 1.0f);

        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(layer.backward(dy)); },
            "backward() with mismatched bias_.grad shape must throw std::logic_error");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(layer.weight().grad, saved_weight_grad, 0.0f, 0.0f),
            "weight_.grad must remain untouched when bias_.grad shape is corrupted");
    }

    // 2. Resized bias_ (data + grad matching each other, wrong shape for Linear) must be atomic.
    {
        ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 37U, true);
        std::vector<ai::Parameter*> params = layer.parameters();
        const ai::Tensor x(ai::TensorShape({2, 2}), 1.0f);
        const ai::Tensor dy(ai::TensorShape({2, 3}), 0.5f);
        static_cast<void>(layer.forward(x));
        static_cast<void>(layer.backward(dy));

        const ai::Tensor saved_weight_grad = layer.weight().grad.clone();
        params[1]->data = ai::Tensor(ai::TensorShape({2, 3}), 0.0f);
        params[1]->grad = ai::Tensor(ai::TensorShape({2, 3}), 0.0f);

        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(layer.backward(dy)); },
            "backward() with wrong bias_ dimensions must throw std::logic_error");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(layer.weight().grad, saved_weight_grad, 0.0f, 0.0f),
            "weight_.grad must remain untouched when bias_ dimensions are corrupted");
    }

    // 3. Corrupted weight_.grad shape mismatch must leave bias_.grad untouched.
    {
        ai::Linear layer(2, 3, ai::InitStrategy::Xavier, 41U, true);
        std::vector<ai::Parameter*> params = layer.parameters();
        const ai::Tensor x(ai::TensorShape({2, 2}), 1.0f);
        const ai::Tensor dy(ai::TensorShape({2, 3}), 0.5f);
        static_cast<void>(layer.forward(x));
        static_cast<void>(layer.backward(dy));

        const ai::Tensor saved_bias_grad = layer.bias().grad.clone();
        params[0]->grad = ai::Tensor(ai::TensorShape({1, 1}), 1.0f);

        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(layer.backward(dy)); },
            "backward() with mismatched weight_.grad shape must throw std::logic_error");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(layer.bias().grad, saved_bias_grad, 0.0f, 0.0f),
            "bias_.grad must remain untouched when weight_.grad shape is corrupted");
    }
}

void test_no_grad_guard_skips_cache_mutation() {
    ai::Linear fresh(3, 2, ai::InitStrategy::Xavier, 77U, true);
    const ai::Tensor x1(ai::TensorShape({2, 3}),
                        std::vector<float>{1.0f, -2.0f, 0.5f, 0.0f, 1.5f, -1.0f});

    ai::Tensor y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = fresh.forward(x1);
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(fresh.backward(ai::Tensor(ai::TensorShape({2, 2}), 1.0f))); },
        "Linear::backward() must throw std::logic_error when forward() ran only under NoGradGuard");

    const ai::Tensor y_grad = fresh.forward(x1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_no_grad, y_grad, 0.0f, 0.0f),
                 "Linear::forward() under NoGradGuard must match grad-enabled output bitwise");

    const ai::Tensor x2(ai::TensorShape({4, 3}), 1.0f);
    {
        ai::NoGradGuard guard;
        const ai::Tensor y2 = fresh.forward(x2);
        AI_CHECK_MSG(y2.shape() == ai::TensorShape({4, 2}),
                     "Linear::forward() shape under NoGradGuard");
    }

    // Prior cache from x1 (2x3) must remain intact after NoGradGuard forward(x2).
    const ai::Tensor dx1 = fresh.backward(ai::Tensor(ai::TensorShape({2, 2}), 1.0f));
    AI_CHECK_MSG(dx1.shape() == ai::TensorShape({2, 3}),
                 "Linear prior cache must remain intact after NoGradGuard forward()");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(fresh.backward(ai::Tensor(ai::TensorShape({4, 2}), 1.0f))); },
        "Linear::backward() must reject x2 shape since NoGradGuard did not overwrite cache");
}

}  // namespace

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
