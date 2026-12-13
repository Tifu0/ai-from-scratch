#include "ai/softmax.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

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

void check_all_finite(const Eigen::MatrixXf& m, const char* message) {
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
        for (Eigen::Index c = 0; c < m.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(m(r, c)), message);
        }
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
    Eigen::MatrixXf x_c1(2, 1);
    x_c1 << -3.5f, 4.2f;
    const Eigen::MatrixXf p_c1 = softmax.forward(x_c1);
    AI_CHECK_MSG(p_c1.isApprox(Eigen::MatrixXf::Ones(2, 1), 1e-6f),
          "Softmax with C = 1 must output 1.0f");
    Eigen::MatrixXf dy_c1(2, 1);
    dy_c1 << 2.5f, -1.5f;
    const Eigen::MatrixXf dx_c1 = softmax.backward(dy_c1);
    AI_CHECK_MSG(dx_c1.isZero(1e-6f), "Softmax backward with C = 1 must be zero");

    // Single sample (B = 1)
    Eigen::MatrixXf x_single(1, 3);
    x_single << 1.0f, 2.0f, 3.0f;
    const float e0 = std::exp(-2.0f);
    const float e1 = std::exp(-1.0f);
    const float e2 = 1.0f;
    const float sum_single = e0 + e1 + e2;
    Eigen::MatrixXf expected_single(1, 3);
    expected_single << e0 / sum_single, e1 / sum_single, e2 / sum_single;

    const Eigen::MatrixXf p_single = softmax.forward(x_single);
    AI_CHECK_MSG(p_single.isApprox(expected_single, 1e-6f),
          "Softmax single-sample forward mismatch");
    AI_CHECK_MSG(approx_equal(p_single.row(0).sum(), 1.0f, 1e-6f, 0.0f),
          "Softmax single-sample row sum must equal 1.0f");

    // Multi-sample (B = 2)
    Eigen::MatrixXf x_batch(2, 4);
    x_batch << -1.0f, 0.0f, 1.0f, 2.0f,
                3.0f, 3.0f, 3.0f, 3.0f;
    const Eigen::MatrixXf p_batch = softmax.forward(x_batch);
    AI_CHECK_MSG(p_batch.rows() == 2 && p_batch.cols() == 4,
          "Softmax multi-sample output shape mismatch");
    for (Eigen::Index r = 0; r < p_batch.rows(); ++r) {
        AI_CHECK_MSG(approx_equal(p_batch.row(r).sum(), 1.0f, 1e-6f, 0.0f),
              "Softmax multi-sample row sum must equal 1.0f");
    }
    AI_CHECK_MSG(p_batch.row(1).isApprox(Eigen::RowVector4f::Constant(0.25f), 1e-6f),
          "Softmax of uniform row must be uniform 1/C");

    Eigen::MatrixXf dy_batch(2, 4);
    dy_batch << 1.0f, -2.0f, 0.5f, 3.0f,
                2.0f,  2.0f, 2.0f, 2.0f;
    const Eigen::MatrixXf dx_batch = softmax.backward(dy_batch);
    // Uniform upstream gradient across equal probabilities cancels out to zero.
    AI_CHECK_MSG(dx_batch.row(1).isZero(1e-6f),
          "Softmax backward for constant dy row must be zero");
}

void test_log_softmax_exact_values_and_consistency() {
    ai::Softmax softmax;
    ai::LogSoftmax log_softmax;

    // Single class (C = 1)
    Eigen::MatrixXf x_c1(2, 1);
    x_c1 << -3.5f, 4.2f;
    const Eigen::MatrixXf y_c1 = log_softmax.forward(x_c1);
    AI_CHECK_MSG(y_c1.isZero(1e-6f), "LogSoftmax with C = 1 must output 0.0f");
    Eigen::MatrixXf dy_c1(2, 1);
    dy_c1 << 2.5f, -1.5f;
    const Eigen::MatrixXf dx_c1 = log_softmax.backward(dy_c1);
    AI_CHECK_MSG(dx_c1.isZero(1e-6f), "LogSoftmax backward with C = 1 must be zero");

    // Multi-sample (B = 2)
    Eigen::MatrixXf x_batch(2, 3);
    x_batch << -1.5f, 0.25f, 2.0f,
                0.5f, 0.5f,  0.5f;

    const Eigen::MatrixXf p_batch = softmax.forward(x_batch);
    const Eigen::MatrixXf y_batch = log_softmax.forward(x_batch);
    AI_CHECK_MSG(y_batch.isApprox(p_batch.array().log().matrix(), 1e-6f),
          "LogSoftmax must match log(Softmax)");

    for (Eigen::Index r = 0; r < y_batch.rows(); ++r) {
        const float exp_sum = y_batch.row(r).array().exp().sum();
        AI_CHECK_MSG(approx_equal(exp_sum, 1.0f, 1e-6f, 0.0f),
              "exp(LogSoftmax) row sum must equal 1.0f");
        for (Eigen::Index c = 0; c < y_batch.cols(); ++c) {
            AI_CHECK_MSG(y_batch(r, c) <= 1e-6f,
                  "LogSoftmax entries must be <= 0.0f");
        }
    }

    const float expected_uniform = -std::log(3.0f);
    AI_CHECK_MSG(y_batch.row(1).isApprox(
              Eigen::RowVector3f::Constant(expected_uniform), 1e-6f),
          "LogSoftmax of uniform row must equal -log(C)");
}

void test_shift_invariance_and_extreme_stability() {
    ai::Softmax softmax;
    ai::LogSoftmax log_softmax;

    // Use dyadic values so +/- 1e4f shifts preserve exact relative offsets in float32.
    Eigen::MatrixXf base(2, 3);
    base << -1.5f,  0.25f, 2.0f,
             1.0f, -0.5f,  0.0f;

    Eigen::MatrixXf shifted_pos = base;
    shifted_pos.row(0).array() += 1e4f;
    shifted_pos.row(1).array() -= 1e4f;

    Eigen::MatrixXf shifted_neg = base.array() - 1e4f;

    const Eigen::MatrixXf p_base = softmax.forward(base);
    const Eigen::MatrixXf p_pos = softmax.forward(shifted_pos);
    const Eigen::MatrixXf p_neg = softmax.forward(shifted_neg);
    check_all_finite(p_pos, "Softmax with +/-1e4f shift must be finite");
    check_all_finite(p_neg, "Softmax with -1e4f shift must be finite");
    AI_CHECK_MSG(p_pos.isApprox(p_base, 1e-5f),
          "Softmax must be invariant to large positive/negative row shifts");
    AI_CHECK_MSG(p_neg.isApprox(p_base, 1e-5f),
          "Softmax must be invariant to large negative row shifts");

    const Eigen::MatrixXf lsm_base = log_softmax.forward(base);
    const Eigen::MatrixXf lsm_pos = log_softmax.forward(shifted_pos);
    const Eigen::MatrixXf lsm_neg = log_softmax.forward(shifted_neg);
    check_all_finite(lsm_pos, "LogSoftmax with +/-1e4f shift must be finite");
    check_all_finite(lsm_neg, "LogSoftmax with -1e4f shift must be finite");
    AI_CHECK_MSG(lsm_pos.isApprox(lsm_base, 1e-5f),
          "LogSoftmax must be invariant to large positive/negative row shifts");
    AI_CHECK_MSG(lsm_neg.isApprox(lsm_base, 1e-5f),
          "LogSoftmax must be invariant to large negative row shifts");

    // Mixed huge spread inside the same row (-1e4f alongside +1e4f).
    Eigen::MatrixXf x_extreme(2, 3);
    x_extreme << -1e4f, 1e4f, 1e4f - 1.0f,
                 -1e4f, -1e4f - 2.0f, -1e4f + 0.5f;

    const Eigen::MatrixXf p_ext = softmax.forward(x_extreme);
    check_all_finite(p_ext, "Softmax on extreme spread must be finite");
    for (Eigen::Index r = 0; r < p_ext.rows(); ++r) {
        AI_CHECK_MSG(approx_equal(p_ext.row(r).sum(), 1.0f, 1e-6f, 0.0f),
              "Softmax extreme row sum must equal 1.0f");
    }
    const Eigen::MatrixXf dx_sm_ext = softmax.backward(Eigen::MatrixXf::Ones(2, 3));
    check_all_finite(dx_sm_ext, "Softmax backward on extreme spread must be finite");

    const Eigen::MatrixXf lsm_ext = log_softmax.forward(x_extreme);
    check_all_finite(lsm_ext, "LogSoftmax on extreme spread must be finite");
    for (Eigen::Index r = 0; r < lsm_ext.rows(); ++r) {
        AI_CHECK_MSG(approx_equal(lsm_ext.row(r).array().exp().sum(), 1.0f, 1e-6f, 0.0f),
              "exp(LogSoftmax) extreme row sum must equal 1.0f");
    }
    const Eigen::MatrixXf dx_lsm_ext = log_softmax.backward(Eigen::MatrixXf::Ones(2, 3));
    check_all_finite(dx_lsm_ext, "LogSoftmax backward on extreme spread must be finite");
}

template <typename ModuleT>
void check_dynamic_shape_transitions() {
    ModuleT mod;

    const Eigen::MatrixXf x1 = Eigen::MatrixXf::Constant(1, 4, 0.5f);
    const Eigen::MatrixXf y1 = mod.forward(x1);
    AI_CHECK_MSG(y1.rows() == 1 && y1.cols() == 4, "Dynamic shape step 1 forward mismatch");
    const Eigen::MatrixXf dx1 = mod.backward(Eigen::MatrixXf::Ones(1, 4));
    AI_CHECK_MSG(dx1.rows() == 1 && dx1.cols() == 4, "Dynamic shape step 1 backward mismatch");

    const Eigen::MatrixXf x2 = Eigen::MatrixXf::Constant(3, 2, -0.4f);
    const Eigen::MatrixXf y2 = mod.forward(x2);
    AI_CHECK_MSG(y2.rows() == 3 && y2.cols() == 2, "Dynamic shape step 2 forward mismatch");
    const Eigen::MatrixXf dx2 = mod.backward(Eigen::MatrixXf::Ones(3, 2));
    AI_CHECK_MSG(dx2.rows() == 3 && dx2.cols() == 2, "Dynamic shape step 2 backward mismatch");

    const Eigen::MatrixXf x3 = Eigen::MatrixXf::Constant(2, 5, 0.8f);
    const Eigen::MatrixXf y3 = mod.forward(x3);
    AI_CHECK_MSG(y3.rows() == 2 && y3.cols() == 5, "Dynamic shape step 3 forward mismatch");
    const Eigen::MatrixXf dx3 = mod.backward(Eigen::MatrixXf::Ones(2, 5));
    AI_CHECK_MSG(dx3.rows() == 2 && dx3.cols() == 5, "Dynamic shape step 3 backward mismatch");
}

void test_dynamic_shape_transitions() {
    check_dynamic_shape_transitions<ai::Softmax>();
    check_dynamic_shape_transitions<ai::LogSoftmax>();
}

template <typename ModuleT>
void check_finite_diff_for(const Eigen::MatrixXf& x,
                           const Eigen::MatrixXf& upstream,
                           const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    ModuleT mod;
    const Eigen::MatrixXf y = mod.forward(x);
    AI_CHECK_MSG(y.rows() == x.rows() && y.cols() == x.cols(),
          "finite-difference forward shape mismatch");
    const Eigen::MatrixXf analytic_dx = mod.backward(upstream);

    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            Eigen::MatrixXf x_plus = x;
            Eigen::MatrixXf x_minus = x;
            x_plus(r, c) += kEps;
            x_minus(r, c) -= kEps;
            const float l_plus = weighted_loss(mod.forward(x_plus), upstream);
            const float l_minus = weighted_loss(mod.forward(x_minus), upstream);
            const float num_grad = (l_plus - l_minus) / (2.0f * kEps);
            AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol), label);
        }
    }
}

void test_finite_difference_gradients() {
    // C = 1 checks
    Eigen::MatrixXf x_c1(2, 1);
    x_c1 << -1.25f, 2.50f;
    Eigen::MatrixXf u_c1(2, 1);
    u_c1 << 0.75f, -0.45f;
    check_finite_diff_for<ai::Softmax>(
        x_c1, u_c1, "finite-difference mismatch for Softmax (C=1)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_c1, u_c1, "finite-difference mismatch for LogSoftmax (C=1)");

    // B = 1 checks
    Eigen::MatrixXf x_single(1, 4);
    x_single << 0.40f, -0.35f, 1.15f, -0.80f;
    Eigen::MatrixXf u_single(1, 4);
    u_single << 0.50f, -0.40f, 0.85f, -0.25f;

    check_finite_diff_for<ai::Softmax>(
        x_single, u_single, "finite-difference mismatch for Softmax (B=1)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_single, u_single, "finite-difference mismatch for LogSoftmax (B=1)");

    // B > 1 checks
    Eigen::MatrixXf x_batch(3, 4);
    x_batch <<  0.40f, -0.30f,  0.95f, -0.20f,
               -0.50f,  0.85f, -0.15f,  0.35f,
                1.10f, -1.25f,  0.00f,  0.65f;
    Eigen::MatrixXf u_batch(3, 4);
    u_batch <<  0.50f, -0.40f,  0.30f,  0.15f,
               -0.25f,  0.60f, -0.35f,  0.45f,
                0.40f,  0.20f, -0.55f, -0.10f;

    check_finite_diff_for<ai::Softmax>(
        x_batch, u_batch, "finite-difference mismatch for Softmax (B>1)");
    check_finite_diff_for<ai::LogSoftmax>(
        x_batch, u_batch, "finite-difference mismatch for LogSoftmax (B>1)");
}

template <typename ModuleT>
void check_errors_for() {
    ModuleT mod;

    expect_throws<std::logic_error>(
        [&]() { mod.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() before forward() must throw std::logic_error");

    expect_throws<std::invalid_argument>(
        [&]() { mod.forward(Eigen::MatrixXf(0, 3)); },
        "forward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { mod.forward(Eigen::MatrixXf(2, 0)); },
        "forward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { mod.forward(Eigen::MatrixXf(0, 0)); },
        "forward() with 0x0 matrix must throw std::invalid_argument");

    expect_throws<std::logic_error>(
        [&]() { mod.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() after failed forward() must still throw std::logic_error");

    const Eigen::MatrixXf valid_x = Eigen::MatrixXf::Ones(2, 3);
    const Eigen::MatrixXf valid_y = mod.forward(valid_x);
    AI_CHECK_MSG(valid_y.rows() == 2 && valid_y.cols() == 3,
          "valid forward() shape mismatch");

    expect_throws<std::invalid_argument>(
        [&]() { mod.forward(Eigen::MatrixXf(0, 3)); },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    const Eigen::MatrixXf valid_dx = mod.backward(Eigen::MatrixXf::Ones(2, 3));
    AI_CHECK_MSG(valid_dx.rows() == 2 && valid_dx.cols() == 3,
          "cached state must survive failed forward()");

    expect_throws<std::invalid_argument>(
        [&]() { mod.backward(Eigen::MatrixXf(0, 3)); },
        "backward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { mod.backward(Eigen::MatrixXf(2, 0)); },
        "backward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { mod.backward(Eigen::MatrixXf::Ones(3, 3)); },
        "backward() row mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { mod.backward(Eigen::MatrixXf::Ones(2, 4)); },
        "backward() col mismatch must throw std::invalid_argument");
}

void test_nan_and_inf_policy() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    auto check_module = [&](ai::Module& mod, const char* label) {
        // NaN in row 0 (first and non-first column) must poison row 0 while leaving row 1 finite.
        Eigen::MatrixXf x_nan(2, 3);
        x_nan << 5.0f, nan, -1.0f,
                 0.2f, 0.8f, -0.4f;
        const Eigen::MatrixXf y_nan = mod.forward(x_nan);
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(y_nan(0, c)), label);
            AI_CHECK_MSG(std::isfinite(y_nan(1, c)), label);
        }
        const Eigen::MatrixXf dx_nan = mod.backward(Eigen::MatrixXf::Ones(2, 3));
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(dx_nan(0, c)), label);
            AI_CHECK_MSG(std::isfinite(dx_nan(1, c)), label);
        }

        // +Inf in row 0 triggers Inf - Inf -> NaN while row 1 remains finite.
        Eigen::MatrixXf x_inf(2, 3);
        x_inf << 1.0f, inf, -2.0f,
                 0.1f, 0.2f, 0.3f;
        const Eigen::MatrixXf y_inf = mod.forward(x_inf);
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(y_inf(0, c)), label);
            AI_CHECK_MSG(std::isfinite(y_inf(1, c)), label);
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
    Eigen::MatrixXf x1(2, 3);
    x1 << 1.0f, 2.0f, -1.0f,
          0.5f, -0.5f, 3.0f;

    Eigen::MatrixXf y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = mod.forward(x1);
    }
    expect_throws<std::logic_error>(
        [&]() { (void)mod.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() must throw std::logic_error after NoGradGuard-only forward()");

    const Eigen::MatrixXf y_grad = mod.forward(x1);
    AI_CHECK_MSG(y_no_grad.isApprox(y_grad, 0.0f),
          "forward() under NoGradGuard must match grad-enabled output");

    Eigen::MatrixXf x2 = Eigen::MatrixXf::Zero(3, 4);
    {
        ai::NoGradGuard guard;
        const Eigen::MatrixXf y2 = mod.forward(x2);
        AI_CHECK_MSG(y2.rows() == 3 && y2.cols() == 4, "NoGradGuard forward output shape mismatch");
    }

    const Eigen::MatrixXf dx1 = mod.backward(Eigen::MatrixXf::Ones(2, 3));
    AI_CHECK_MSG(dx1.rows() == 2 && dx1.cols() == 3,
          "prior cache must remain intact after NoGradGuard forward()");
    expect_throws<std::invalid_argument>(
        [&]() { (void)mod.backward(Eigen::MatrixXf::Ones(3, 4)); },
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
