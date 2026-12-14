#include "ai/softmax.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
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

template <typename ModuleT>
constexpr bool check_module_traits() {
    static_assert(std::is_base_of_v<ai::Module, ModuleT>,
                  "ModuleT must inherit from ai::Module");
    static_assert(std::is_default_constructible_v<ModuleT>,
                  "ModuleT must be default-constructible");
    static_assert(!std::is_copy_constructible_v<ModuleT>,
                  "ModuleT must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<ModuleT>,
                  "ModuleT must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<ModuleT>,
                  "ModuleT must not be move-constructible");
    static_assert(!std::is_move_assignable_v<ModuleT>,
                  "ModuleT must not be move-assignable");
    return true;
}

static_assert(check_module_traits<ai::Softmax>());
static_assert(check_module_traits<ai::LogSoftmax>());

ai::Tensor make_tensor_from_matrix(const Eigen::MatrixXf& mat) {
    ai::Tensor t(ai::TensorShape(
        {static_cast<std::size_t>(mat.rows()), static_cast<std::size_t>(mat.cols())}));
    t.as_row_major_matrix(mat.rows(), mat.cols()) = mat;
    return t;
}

void check_all_finite(const ai::Tensor& t, const char* message) {
    const ai::Tensor tc = t.contiguous();
    for (std::size_t i = 0; i < tc.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(tc.data()[i]), message);
    }
}

void test_polymorphism_and_parameters() {
    std::unique_ptr<ai::Module> sm = std::make_unique<ai::Softmax>();
    AI_CHECK_MSG(sm->parameters().empty(), "Softmax parameters() must be empty");
    sm->zero_grad();
    AI_CHECK_MSG(sm->is_training(), "Softmax must default to training mode");

    std::unique_ptr<ai::Module> lsm = std::make_unique<ai::LogSoftmax>();
    AI_CHECK_MSG(lsm->parameters().empty(), "LogSoftmax parameters() must be empty");
    lsm->zero_grad();
    AI_CHECK_MSG(lsm->is_training(), "LogSoftmax must default to training mode");
}

void test_softmax_exact_values_and_row_sums() {
    ai::Softmax softmax;

    // Single class (C = 1)
    const ai::Tensor x_c1(ai::TensorShape({2, 1}), std::vector<float>{-3.5f, 4.2f});
    const ai::Tensor p_c1 = softmax.forward(x_c1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p_c1, ai::Tensor(ai::TensorShape({2, 1}), 1.0f), 1e-6f, 0.0f),
                 "Softmax with C = 1 must output 1.0f");
    const ai::Tensor dy_c1(ai::TensorShape({2, 1}), std::vector<float>{2.5f, -1.5f});
    const ai::Tensor dx_c1 = softmax.backward(dy_c1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_c1, ai::Tensor(ai::TensorShape({2, 1}), 0.0f), 1e-6f, 0.0f),
                 "Softmax backward with C = 1 must be zero");

    // Single sample (B = 1)
    const ai::Tensor x_single(ai::TensorShape({1, 3}), std::vector<float>{1.0f, 2.0f, 3.0f});
    const float e0 = std::exp(-2.0f);
    const float e1 = std::exp(-1.0f);
    const float e2 = 1.0f;
    const float sum_single = e0 + e1 + e2;
    const ai::Tensor expected_single(
        ai::TensorShape({1, 3}),
        std::vector<float>{e0 / sum_single, e1 / sum_single, e2 / sum_single});

    const ai::Tensor p_single = softmax.forward(x_single);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p_single, expected_single, 1e-6f, 0.0f),
                 "Softmax single-sample forward mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(p_single.flatten_last_dim().row(0).sum(), 1.0f, 1e-6f, 0.0f),
                 "Softmax single-sample row sum must equal 1.0f");

    // Multi-sample (B = 2)
    const ai::Tensor x_batch(
        ai::TensorShape({2, 4}),
        std::vector<float>{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 3.0f, 3.0f, 3.0f});
    const ai::Tensor p_batch = softmax.forward(x_batch);
    AI_CHECK_MSG(p_batch.shape() == ai::TensorShape({2, 4}),
                 "Softmax multi-sample output shape mismatch");
    const auto p_batch_mat = p_batch.flatten_last_dim();
    for (Eigen::Index r = 0; r < p_batch_mat.rows(); ++r) {
        AI_CHECK_MSG(ai::test::approx_equal(p_batch_mat.row(r).sum(), 1.0f, 1e-6f, 0.0f),
                     "Softmax multi-sample row sum must equal 1.0f");
    }
    AI_CHECK_MSG(p_batch_mat.row(1).isApprox(Eigen::RowVector4f::Constant(0.25f), 1e-6f),
                 "Softmax of uniform row must be uniform 1/C");

    const ai::Tensor dy_batch(
        ai::TensorShape({2, 4}),
        std::vector<float>{1.0f, -2.0f, 0.5f, 3.0f, 2.0f, 2.0f, 2.0f, 2.0f});
    const ai::Tensor dx_batch = softmax.backward(dy_batch);
    // Uniform upstream gradient across equal probabilities cancels out to zero.
    AI_CHECK_MSG(dx_batch.flatten_last_dim().row(1).isZero(1e-6f),
                 "Softmax backward for constant dy row must be zero");
}

void test_log_softmax_exact_values_and_consistency() {
    ai::Softmax softmax;
    ai::LogSoftmax log_softmax;

    // Single class (C = 1)
    const ai::Tensor x_c1(ai::TensorShape({2, 1}), std::vector<float>{-3.5f, 4.2f});
    const ai::Tensor y_c1 = log_softmax.forward(x_c1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_c1, ai::Tensor(ai::TensorShape({2, 1}), 0.0f), 1e-6f, 0.0f),
                 "LogSoftmax with C = 1 must output 0.0f");
    const ai::Tensor dy_c1(ai::TensorShape({2, 1}), std::vector<float>{2.5f, -1.5f});
    const ai::Tensor dx_c1 = log_softmax.backward(dy_c1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_c1, ai::Tensor(ai::TensorShape({2, 1}), 0.0f), 1e-6f, 0.0f),
                 "LogSoftmax backward with C = 1 must be zero");

    // Multi-sample (B = 2)
    const ai::Tensor x_batch(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1.5f, 0.25f, 2.0f, 0.5f, 0.5f, 0.5f});

    const ai::Tensor p_batch = softmax.forward(x_batch);
    const ai::Tensor y_batch = log_softmax.forward(x_batch);
    const auto y_mat = y_batch.flatten_last_dim();
    AI_CHECK_MSG(y_mat.isApprox(p_batch.flatten_last_dim().array().log().matrix(), 1e-6f),
                 "LogSoftmax must match log(Softmax)");

    for (Eigen::Index r = 0; r < y_mat.rows(); ++r) {
        const float exp_sum = y_mat.row(r).array().exp().sum();
        AI_CHECK_MSG(ai::test::approx_equal(exp_sum, 1.0f, 1e-6f, 0.0f),
                     "exp(LogSoftmax) row sum must equal 1.0f");
        for (Eigen::Index c = 0; c < y_mat.cols(); ++c) {
            AI_CHECK_MSG(y_mat(r, c) <= 1e-6f,
                         "LogSoftmax entries must be <= 0.0f");
        }
    }

    const float expected_uniform = -std::log(3.0f);
    AI_CHECK_MSG(y_mat.row(1).isApprox(Eigen::RowVector3f::Constant(expected_uniform), 1e-6f),
                 "LogSoftmax of uniform row must equal -log(C)");
}

void test_shift_invariance_and_extreme_stability() {
    ai::Softmax softmax;
    ai::LogSoftmax log_softmax;

    // Use dyadic values so +/- 1e4f shifts preserve exact relative offsets in float32.
    Eigen::MatrixXf base_m(2, 3);
    base_m << -1.5f,  0.25f, 2.0f,
               1.0f, -0.5f,  0.0f;

    Eigen::MatrixXf shifted_pos_m = base_m;
    shifted_pos_m.row(0).array() += 1e4f;
    shifted_pos_m.row(1).array() -= 1e4f;

    Eigen::MatrixXf shifted_neg_m = base_m.array() - 1e4f;

    const ai::Tensor base = make_tensor_from_matrix(base_m);
    const ai::Tensor shifted_pos = make_tensor_from_matrix(shifted_pos_m);
    const ai::Tensor shifted_neg = make_tensor_from_matrix(shifted_neg_m);

    const ai::Tensor p_base = softmax.forward(base);
    const ai::Tensor p_pos = softmax.forward(shifted_pos);
    const ai::Tensor p_neg = softmax.forward(shifted_neg);
    check_all_finite(p_pos, "Softmax with +/-1e4f shift must be finite");
    check_all_finite(p_neg, "Softmax with -1e4f shift must be finite");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p_pos, p_base, 1e-5f, 1e-5f),
                 "Softmax must be invariant to large positive/negative row shifts");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p_neg, p_base, 1e-5f, 1e-5f),
                 "Softmax must be invariant to large negative row shifts");

    const ai::Tensor lsm_base = log_softmax.forward(base);
    const ai::Tensor lsm_pos = log_softmax.forward(shifted_pos);
    const ai::Tensor lsm_neg = log_softmax.forward(shifted_neg);
    check_all_finite(lsm_pos, "LogSoftmax with +/-1e4f shift must be finite");
    check_all_finite(lsm_neg, "LogSoftmax with -1e4f shift must be finite");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(lsm_pos, lsm_base, 1e-5f, 1e-5f),
                 "LogSoftmax must be invariant to large positive/negative row shifts");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(lsm_neg, lsm_base, 1e-5f, 1e-5f),
                 "LogSoftmax must be invariant to large negative row shifts");

    // Mixed huge spread inside the same row (-1e4f alongside +1e4f).
    const ai::Tensor x_extreme(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1e4f, 1e4f, 1e4f - 1.0f, -1e4f, -1e4f - 2.0f, -1e4f + 0.5f});

    const ai::Tensor p_ext = softmax.forward(x_extreme);
    check_all_finite(p_ext, "Softmax on extreme spread must be finite");
    const auto p_ext_mat = p_ext.flatten_last_dim();
    for (Eigen::Index r = 0; r < p_ext_mat.rows(); ++r) {
        AI_CHECK_MSG(ai::test::approx_equal(p_ext_mat.row(r).sum(), 1.0f, 1e-6f, 0.0f),
                     "Softmax extreme row sum must equal 1.0f");
    }
    const ai::Tensor dx_sm_ext = softmax.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    check_all_finite(dx_sm_ext, "Softmax backward on extreme spread must be finite");

    const ai::Tensor lsm_ext = log_softmax.forward(x_extreme);
    check_all_finite(lsm_ext, "LogSoftmax on extreme spread must be finite");
    const auto lsm_ext_mat = lsm_ext.flatten_last_dim();
    for (Eigen::Index r = 0; r < lsm_ext_mat.rows(); ++r) {
        AI_CHECK_MSG(ai::test::approx_equal(lsm_ext_mat.row(r).array().exp().sum(), 1.0f, 1e-6f, 0.0f),
                     "exp(LogSoftmax) extreme row sum must equal 1.0f");
    }
    const ai::Tensor dx_lsm_ext = log_softmax.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    check_all_finite(dx_lsm_ext, "LogSoftmax backward on extreme spread must be finite");
}

template <typename ModuleT>
void check_dynamic_shape_transitions() {
    ModuleT mod;

    const ai::Tensor x1(ai::TensorShape({1, 4}), 0.5f);
    const ai::Tensor y1 = mod.forward(x1);
    AI_CHECK_MSG(y1.shape() == ai::TensorShape({1, 4}), "Dynamic shape step 1 forward mismatch");
    const ai::Tensor dx1 = mod.backward(ai::Tensor(ai::TensorShape({1, 4}), 1.0f));
    AI_CHECK_MSG(dx1.shape() == ai::TensorShape({1, 4}), "Dynamic shape step 1 backward mismatch");

    const ai::Tensor x2(ai::TensorShape({3, 2}), -0.4f);
    const ai::Tensor y2 = mod.forward(x2);
    AI_CHECK_MSG(y2.shape() == ai::TensorShape({3, 2}), "Dynamic shape step 2 forward mismatch");
    const ai::Tensor dx2 = mod.backward(ai::Tensor(ai::TensorShape({3, 2}), 1.0f));
    AI_CHECK_MSG(dx2.shape() == ai::TensorShape({3, 2}), "Dynamic shape step 2 backward mismatch");

    const ai::Tensor x3(ai::TensorShape({2, 3, 5}), 0.8f);
    const ai::Tensor y3 = mod.forward(x3);
    AI_CHECK_MSG(y3.shape() == ai::TensorShape({2, 3, 5}), "Dynamic 3D shape step forward mismatch");
    const ai::Tensor dx3 = mod.backward(ai::Tensor(ai::TensorShape({2, 3, 5}), 1.0f));
    AI_CHECK_MSG(dx3.shape() == ai::TensorShape({2, 3, 5}), "Dynamic 3D shape step backward mismatch");

    // Non-contiguous 4D input must yield matching output and preserve logical shape.
    const ai::Tensor x4_base(
        ai::TensorShape({2, 2, 1, 3}),
        std::vector<float>{0.1f, -0.3f, 0.7f, 1.2f, -0.5f, 0.4f,
                           -0.8f, 0.2f, 0.9f, -1.1f, 0.6f, -0.2f});
    const ai::Tensor x4_perm = x4_base.permute({1, 0, 2, 3});
    AI_CHECK_MSG(!x4_perm.is_contiguous(), "permuted 4D input must be non-contiguous");
    const ai::Tensor y4_perm = mod.forward(x4_perm);
    const ai::Tensor y4_contig = mod.forward(x4_perm.contiguous());
    AI_CHECK_MSG(y4_perm.shape() == ai::TensorShape({2, 2, 1, 3}),
                 "Dynamic 4D shape step forward mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y4_perm, y4_contig, 1e-6f, 0.0f),
                 "Non-contiguous 4D Softmax/LogSoftmax forward must match contiguous forward");
    const ai::Tensor dx4 = mod.backward(ai::Tensor(ai::TensorShape({2, 2, 1, 3}), 1.0f));
    AI_CHECK_MSG(dx4.shape() == ai::TensorShape({2, 2, 1, 3}),
                 "Dynamic 4D shape step backward mismatch");
}

void test_dynamic_shape_transitions() {
    check_dynamic_shape_transitions<ai::Softmax>();
    check_dynamic_shape_transitions<ai::LogSoftmax>();
}

template <typename ModuleT>
void check_finite_diff_for(ai::Tensor x,
                           const ai::Tensor& upstream,
                           const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    ModuleT mod;
    const ai::Tensor y = mod.forward(x);
    AI_CHECK_MSG(y.shape() == x.shape(), "finite-difference forward shape mismatch");
    const ai::Tensor analytic_dx = mod.backward(upstream);

    ai::test::check_finite_diff(
        x,
        analytic_dx,
        [&]() { return ai::test::weighted_loss(mod.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        label);
}

void test_finite_difference_gradients() {
    // C = 1 checks
    const ai::Tensor x_c1(ai::TensorShape({2, 1}), std::vector<float>{-1.25f, 2.50f});
    const ai::Tensor u_c1(ai::TensorShape({2, 1}), std::vector<float>{0.75f, -0.45f});
    check_finite_diff_for<ai::Softmax>(
        x_c1, u_c1, "finite-difference mismatch for Softmax (C=1)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_c1, u_c1, "finite-difference mismatch for LogSoftmax (C=1)");

    // B = 1 checks
    const ai::Tensor x_single(ai::TensorShape({1, 4}), std::vector<float>{0.40f, -0.35f, 1.15f, -0.80f});
    const ai::Tensor u_single(ai::TensorShape({1, 4}), std::vector<float>{0.50f, -0.40f, 0.85f, -0.25f});
    check_finite_diff_for<ai::Softmax>(
        x_single, u_single, "finite-difference mismatch for Softmax (B=1)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_single, u_single, "finite-difference mismatch for LogSoftmax (B=1)");

    // B > 1 2D checks
    const ai::Tensor x_batch(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            0.40f, -0.30f, 0.95f, -0.20f,
           -0.50f,  0.85f, -0.15f, 0.35f,
            1.10f, -1.25f,  0.00f, 0.65f});
    const ai::Tensor u_batch(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            0.50f, -0.40f,  0.30f,  0.15f,
           -0.25f,  0.60f, -0.35f,  0.45f,
            0.40f,  0.20f, -0.55f, -0.10f});
    check_finite_diff_for<ai::Softmax>(
        x_batch, u_batch, "finite-difference mismatch for Softmax (B>1)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_batch, u_batch, "finite-difference mismatch for LogSoftmax (B>1)");

    // 3D (B, T, C) checks
    const ai::Tensor x_3d(
        ai::TensorShape({2, 3, 4}),
        std::vector<float>{
            0.40f, -0.30f,  0.95f, -0.20f,
           -0.50f,  0.85f, -0.15f,  0.35f,
            1.10f, -1.25f,  0.00f,  0.65f,
           -0.75f,  0.20f,  0.60f, -0.45f,
            0.15f, -0.90f,  1.05f,  0.30f,
           -0.25f,  0.55f, -0.65f,  0.80f});
    const ai::Tensor u_3d(
        ai::TensorShape({2, 3, 4}),
        std::vector<float>{
            0.50f, -0.40f,  0.30f,  0.15f,
           -0.25f,  0.60f, -0.35f,  0.45f,
            0.40f,  0.20f, -0.55f, -0.10f,
           -0.30f,  0.70f, -0.20f,  0.50f,
            0.10f, -0.45f,  0.65f, -0.35f,
            0.80f, -0.15f,  0.25f, -0.60f});
    check_finite_diff_for<ai::Softmax>(
        x_3d, u_3d, "finite-difference mismatch for Softmax (3D)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_3d, u_3d, "finite-difference mismatch for LogSoftmax (3D)");
}

template <typename ModuleT>
void check_errors_for() {
    ModuleT mod;

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() before forward() must throw std::logic_error");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.forward(ai::Tensor{})); },
        "forward() with empty tensor must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.forward(ai::Tensor(ai::TensorShape({3}), 1.0f))); },
        "forward() with rank < 2 must throw std::invalid_argument");

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() after failed forward() must still throw std::logic_error");

    const ai::Tensor valid_x(ai::TensorShape({2, 3}), 1.0f);
    const ai::Tensor valid_y = mod.forward(valid_x);
    AI_CHECK_MSG(valid_y.shape() == ai::TensorShape({2, 3}),
                 "valid forward() shape mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.forward(ai::Tensor{})); },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    const ai::Tensor valid_dx = mod.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK_MSG(valid_dx.shape() == ai::TensorShape({2, 3}),
                 "cached state must survive failed forward()");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor{})); },
        "backward() with empty tensor must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({3, 3}), 1.0f))); },
        "backward() row mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({2, 4}), 1.0f))); },
        "backward() col mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({1, 2, 3}), 1.0f))); },
        "backward() rank mismatch must throw std::invalid_argument");
}

void test_nan_and_inf_policy() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    auto check_module = [&](ai::Module& mod, const char* label) {
        // NaN in row 0 must poison row 0 while leaving row 1 finite.
        const ai::Tensor x_nan(
            ai::TensorShape({2, 3}),
            std::vector<float>{5.0f, nan, -1.0f, 0.2f, 0.8f, -0.4f});
        const ai::Tensor y_nan = mod.forward(x_nan);
        const auto y_nan_mat = y_nan.flatten_last_dim();
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(y_nan_mat(0, c)), label);
            AI_CHECK_MSG(std::isfinite(y_nan_mat(1, c)), label);
        }
        const ai::Tensor dx_nan = mod.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
        const auto dx_nan_mat = dx_nan.flatten_last_dim();
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(dx_nan_mat(0, c)), label);
            AI_CHECK_MSG(std::isfinite(dx_nan_mat(1, c)), label);
        }

        // +Inf in row 0 triggers Inf - Inf -> NaN while row 1 remains finite.
        const ai::Tensor x_inf(
            ai::TensorShape({2, 3}),
            std::vector<float>{1.0f, inf, -2.0f, 0.1f, 0.2f, 0.3f});
        const ai::Tensor y_inf = mod.forward(x_inf);
        const auto y_inf_mat = y_inf.flatten_last_dim();
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(y_inf_mat(0, c)), label);
            AI_CHECK_MSG(std::isfinite(y_inf_mat(1, c)), label);
        }
    };

    ai::Softmax sm;
    ai::LogSoftmax lsm;
    check_module(sm, "Softmax NaN/Inf policy mismatch");
    check_module(lsm, "LogSoftmax NaN/Inf policy mismatch");
}

void test_error_handling() {
    check_errors_for<ai::Softmax>();
    check_errors_for<ai::LogSoftmax>();
}

template <typename ModuleT>
void check_no_grad_for() {
    ModuleT mod;
    const ai::Tensor x1(
        ai::TensorShape({2, 3}),
        std::vector<float>{1.0f, 2.0f, -1.0f, 0.5f, -0.5f, 3.0f});

    ai::Tensor y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = mod.forward(x1);
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() must throw std::logic_error after NoGradGuard-only forward()");

    const ai::Tensor y_grad = mod.forward(x1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_no_grad, y_grad, 0.0f, 0.0f),
                 "forward() under NoGradGuard must match grad-enabled output");

    const ai::Tensor x2(ai::TensorShape({3, 4}), 0.0f);
    {
        ai::NoGradGuard guard;
        const ai::Tensor y2 = mod.forward(x2);
        AI_CHECK_MSG(y2.shape() == ai::TensorShape({3, 4}),
                     "NoGradGuard forward output shape mismatch");
    }

    const ai::Tensor dx1 = mod.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK_MSG(dx1.shape() == ai::TensorShape({2, 3}),
                 "prior cache must remain intact after NoGradGuard forward()");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mod.backward(ai::Tensor(ai::TensorShape({3, 4}), 1.0f))); },
        "backward() must reject x2 shape since NoGradGuard did not overwrite cache");
}

void test_no_grad_guard_skips_cache_mutation() {
    check_no_grad_for<ai::Softmax>();
    check_no_grad_for<ai::LogSoftmax>();
}

}  // namespace

int main() {
    test_polymorphism_and_parameters();
    test_softmax_exact_values_and_row_sums();
    test_log_softmax_exact_values_and_consistency();
    test_shift_invariance_and_extreme_stability();
    test_dynamic_shape_transitions();
    test_finite_difference_gradients();
    test_nan_and_inf_policy();
    test_error_handling();
    test_no_grad_guard_skips_cache_mutation();

    std::cout << "Softmax tests passed.\n";
    return 0;
}
