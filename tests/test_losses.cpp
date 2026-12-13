#include "ai/losses.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/module.hpp"
#include "ai/sequential.hpp"
#include "ai/softmax.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

template <typename LossT>
constexpr bool check_loss_traits() {
    static_assert(!std::is_base_of_v<ai::Module, LossT>,
                  "Loss classes must not inherit from ai::Module");
    static_assert(std::is_default_constructible_v<LossT>,
                  "Loss classes must be default-constructible");
    static_assert(std::is_constructible_v<LossT, ai::Reduction>,
                  "Loss classes must be constructible from ai::Reduction");
    static_assert(!std::is_copy_constructible_v<LossT>,
                  "Loss classes must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<LossT>,
                  "Loss classes must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<LossT>,
                  "Loss classes must not be move-constructible");
    static_assert(!std::is_move_assignable_v<LossT>,
                  "Loss classes must not be move-assignable");
    return true;
}

static_assert(check_loss_traits<ai::NLLLoss>());
static_assert(check_loss_traits<ai::CrossEntropyLoss>());
static_assert(check_loss_traits<ai::MSELoss>());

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

void check_all_finite(const Eigen::MatrixXf& m, const char* message) {
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
        for (Eigen::Index c = 0; c < m.cols(); ++c) {
            AI_CHECK_MSG(std::isfinite(m(r, c)), message);
        }
    }
}

void test_reduction_defaults_and_accessors() {
    ai::NLLLoss nll_default;
    ai::NLLLoss nll_sum(ai::Reduction::Sum);
    AI_CHECK_MSG(nll_default.reduction() == ai::Reduction::Mean,
          "NLLLoss default reduction must be Mean");
    AI_CHECK_MSG(nll_sum.reduction() == ai::Reduction::Sum,
          "NLLLoss explicit Sum reduction mismatch");

    ai::CrossEntropyLoss ce_default;
    ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);
    AI_CHECK_MSG(ce_default.reduction() == ai::Reduction::Mean,
          "CrossEntropyLoss default reduction must be Mean");
    AI_CHECK_MSG(ce_sum.reduction() == ai::Reduction::Sum,
          "CrossEntropyLoss explicit Sum reduction mismatch");

    ai::MSELoss mse_default;
    ai::MSELoss mse_sum(ai::Reduction::Sum);
    AI_CHECK_MSG(mse_default.reduction() == ai::Reduction::Mean,
          "MSELoss default reduction must be Mean");
    AI_CHECK_MSG(mse_sum.reduction() == ai::Reduction::Sum,
          "MSELoss explicit Sum reduction mismatch");
}

void test_nll_loss_exact_values() {
    // C = 1, B = 2
    {
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        Eigen::MatrixXf lp(2, 1);
        lp << -0.5f, -1.5f;
        Eigen::VectorXi targets(2);
        targets << 0, 0;

        AI_CHECK_MSG(approx_equal(nll_mean.forward(lp, targets), 1.0f, 1e-6f, 0.0f),
              "NLLLoss Mean C=1 forward mismatch");
        AI_CHECK_MSG(approx_equal(nll_sum.forward(lp, targets), 2.0f, 1e-6f, 0.0f),
              "NLLLoss Sum C=1 forward mismatch");

        Eigen::MatrixXf expected_mean_grad(2, 1);
        expected_mean_grad << -0.5f, -0.5f;
        Eigen::MatrixXf expected_sum_grad(2, 1);
        expected_sum_grad << -1.0f, -1.0f;

        AI_CHECK_MSG(nll_mean.backward().isApprox(expected_mean_grad, 1e-6f),
              "NLLLoss Mean C=1 backward mismatch");
        AI_CHECK_MSG(nll_sum.backward().isApprox(expected_sum_grad, 1e-6f),
              "NLLLoss Sum C=1 backward mismatch");
    }

    // B = 1, C = 3
    {
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        Eigen::MatrixXf lp(1, 3);
        lp << -2.0f, -0.5f, -1.25f;
        Eigen::VectorXi targets(1);
        targets << 1;

        AI_CHECK_MSG(approx_equal(nll_mean.forward(lp, targets), 0.5f, 1e-6f, 0.0f),
              "NLLLoss Mean B=1 forward mismatch");
        AI_CHECK_MSG(approx_equal(nll_sum.forward(lp, targets), 0.5f, 1e-6f, 0.0f),
              "NLLLoss Sum B=1 forward mismatch");

        Eigen::MatrixXf expected_grad(1, 3);
        expected_grad << 0.0f, -1.0f, 0.0f;
        AI_CHECK_MSG(nll_mean.backward().isApprox(expected_grad, 1e-6f),
              "NLLLoss Mean B=1 backward mismatch");
        AI_CHECK_MSG(nll_sum.backward().isApprox(expected_grad, 1e-6f),
              "NLLLoss Sum B=1 backward mismatch");
    }

    // B = 3, C = 4
    {
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        Eigen::MatrixXf lp(3, 4);
        lp << -1.2f, -0.3f, -2.1f, -1.5f,
              -0.8f, -1.7f, -0.4f, -2.5f,
              -2.0f, -1.1f, -1.6f, -0.6f;
        Eigen::VectorXi targets(3);
        targets << 1, 2, 3;

        const float expected_sum = 0.3f + 0.4f + 0.6f;
        const float expected_mean = expected_sum / 3.0f;
        AI_CHECK_MSG(approx_equal(nll_mean.forward(lp, targets), expected_mean, 1e-6f, 0.0f),
              "NLLLoss Mean B>1 forward mismatch");
        AI_CHECK_MSG(approx_equal(nll_sum.forward(lp, targets), expected_sum, 1e-6f, 0.0f),
              "NLLLoss Sum B>1 forward mismatch");

        Eigen::MatrixXf expected_mean_grad = Eigen::MatrixXf::Zero(3, 4);
        expected_mean_grad(0, 1) = -1.0f / 3.0f;
        expected_mean_grad(1, 2) = -1.0f / 3.0f;
        expected_mean_grad(2, 3) = -1.0f / 3.0f;
        Eigen::MatrixXf expected_sum_grad = Eigen::MatrixXf::Zero(3, 4);
        expected_sum_grad(0, 1) = -1.0f;
        expected_sum_grad(1, 2) = -1.0f;
        expected_sum_grad(2, 3) = -1.0f;

        AI_CHECK_MSG(nll_mean.backward().isApprox(expected_mean_grad, 1e-6f),
              "NLLLoss Mean B>1 backward mismatch");
        AI_CHECK_MSG(nll_sum.backward().isApprox(expected_sum_grad, 1e-6f),
              "NLLLoss Sum B>1 backward mismatch");
    }
}

void test_cross_entropy_exact_values_and_equivalence() {
    // C = 1, B = 2
    {
        ai::CrossEntropyLoss ce_mean(ai::Reduction::Mean);
        ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);
        Eigen::MatrixXf logits(2, 1);
        logits << 3.2f, -1.7f;
        Eigen::VectorXi targets(2);
        targets << 0, 0;

        AI_CHECK_MSG(approx_equal(ce_mean.forward(logits, targets), 0.0f, 1e-6f, 0.0f),
              "CrossEntropyLoss Mean C=1 forward must be 0");
        AI_CHECK_MSG(approx_equal(ce_sum.forward(logits, targets), 0.0f, 1e-6f, 0.0f),
              "CrossEntropyLoss Sum C=1 forward must be 0");
        AI_CHECK_MSG(ce_mean.backward().isZero(1e-6f),
              "CrossEntropyLoss Mean C=1 backward must be 0");
        AI_CHECK_MSG(ce_sum.backward().isZero(1e-6f),
              "CrossEntropyLoss Sum C=1 backward must be 0");
    }

    // B = 1, C = 3 exact analytical check
    {
        ai::CrossEntropyLoss ce_mean(ai::Reduction::Mean);
        ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);
        Eigen::MatrixXf logits(1, 3);
        logits << 1.0f, 2.0f, 3.0f;
        Eigen::VectorXi targets(1);
        targets << 1;

        const float e0 = std::exp(-2.0f);
        const float e1 = std::exp(-1.0f);
        const float e2 = 1.0f;
        const float sum_e = e0 + e1 + e2;
        const float expected_loss = -std::log(e1 / sum_e);

        AI_CHECK_MSG(approx_equal(ce_mean.forward(logits, targets), expected_loss, 1e-6f, 1e-6f),
              "CrossEntropyLoss Mean B=1 forward mismatch");
        AI_CHECK_MSG(approx_equal(ce_sum.forward(logits, targets), expected_loss, 1e-6f, 1e-6f),
              "CrossEntropyLoss Sum B=1 forward mismatch");

        Eigen::MatrixXf expected_grad(1, 3);
        expected_grad << e0 / sum_e, (e1 / sum_e) - 1.0f, e2 / sum_e;
        AI_CHECK_MSG(ce_mean.backward().isApprox(expected_grad, 1e-6f),
              "CrossEntropyLoss Mean B=1 backward mismatch");
        AI_CHECK_MSG(ce_sum.backward().isApprox(expected_grad, 1e-6f),
              "CrossEntropyLoss Sum B=1 backward mismatch");
    }

    // B > 1 exact equivalence with manual LogSoftmax + NLLLoss
    {
        Eigen::MatrixXf logits(3, 4);
        logits <<  0.5f, -1.2f,  2.1f,  0.0f,
                  -0.7f,  1.4f, -0.3f,  0.9f,
                   1.1f,  1.1f,  1.1f,  1.1f;
        Eigen::VectorXi targets(3);
        targets << 2, 1, 0;

        for (ai::Reduction red : {ai::Reduction::Mean, ai::Reduction::Sum}) {
            ai::LogSoftmax manual_lsm;
            ai::NLLLoss manual_nll(red);
            const Eigen::MatrixXf log_probs = manual_lsm.forward(logits);
            const float manual_loss = manual_nll.forward(log_probs, targets);
            const Eigen::MatrixXf manual_grad = manual_lsm.backward(manual_nll.backward());

            ai::CrossEntropyLoss ce(red);
            const float ce_loss = ce.forward(logits, targets);
            const Eigen::MatrixXf ce_grad = ce.backward();

            AI_CHECK_MSG(approx_equal(ce_loss, manual_loss, 1e-6f, 1e-6f),
                  "CrossEntropyLoss forward must match LogSoftmax + NLLLoss");
            AI_CHECK_MSG(ce_grad.isApprox(manual_grad, 1e-6f),
                  "CrossEntropyLoss backward must match LogSoftmax + NLLLoss");
        }
    }
}

void test_cross_entropy_stability_and_shift_invariance() {
    // Dyadic relative offsets so +/- 1e4f shifts stay exact in float32.
    Eigen::MatrixXf base(2, 3);
    base << -1.5f,  0.25f, 2.0f,
             1.0f, -0.5f,  0.0f;
    Eigen::VectorXi targets(2);
    targets << 2, 0;

    Eigen::MatrixXf shifted_pos = base;
    shifted_pos.row(0).array() += 1e4f;
    shifted_pos.row(1).array() += 1e4f;

    Eigen::MatrixXf shifted_neg = base;
    shifted_neg.row(0).array() -= 1e4f;
    shifted_neg.row(1).array() -= 1e4f;

    Eigen::MatrixXf shifted_mixed = base;
    shifted_mixed.row(0).array() += 1e4f;
    shifted_mixed.row(1).array() -= 1e4f;

    ai::CrossEntropyLoss ce(ai::Reduction::Mean);
    const float loss_base = ce.forward(base, targets);
    const Eigen::MatrixXf grad_base = ce.backward();

    const float loss_pos = ce.forward(shifted_pos, targets);
    const Eigen::MatrixXf grad_pos = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_pos), "CrossEntropyLoss +1e4f shift loss must be finite");
    check_all_finite(grad_pos, "CrossEntropyLoss +1e4f shift grad must be finite");
    AI_CHECK_MSG(approx_equal(loss_pos, loss_base, 1e-5f, 1e-5f),
          "CrossEntropyLoss must be invariant to +1e4f row shift");
    AI_CHECK_MSG(grad_pos.isApprox(grad_base, 1e-5f),
          "CrossEntropyLoss gradient must be invariant to +1e4f row shift");

    const float loss_neg = ce.forward(shifted_neg, targets);
    const Eigen::MatrixXf grad_neg = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_neg), "CrossEntropyLoss -1e4f shift loss must be finite");
    check_all_finite(grad_neg, "CrossEntropyLoss -1e4f shift grad must be finite");
    AI_CHECK_MSG(approx_equal(loss_neg, loss_base, 1e-5f, 1e-5f),
          "CrossEntropyLoss must be invariant to -1e4f row shift");
    AI_CHECK_MSG(grad_neg.isApprox(grad_base, 1e-5f),
          "CrossEntropyLoss gradient must be invariant to -1e4f row shift");

    const float loss_mixed = ce.forward(shifted_mixed, targets);
    const Eigen::MatrixXf grad_mixed = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_mixed), "CrossEntropyLoss mixed shift loss must be finite");
    check_all_finite(grad_mixed, "CrossEntropyLoss mixed shift grad must be finite");
    AI_CHECK_MSG(approx_equal(loss_mixed, loss_base, 1e-5f, 1e-5f),
          "CrossEntropyLoss must be invariant to mixed +/-1e4f row shifts");
    AI_CHECK_MSG(grad_mixed.isApprox(grad_base, 1e-5f),
          "CrossEntropyLoss gradient must be invariant to mixed +/-1e4f row shifts");

    // Extreme spread within the same row (-1e4f alongside +1e4f).
    Eigen::MatrixXf extreme(2, 3);
    extreme << -1e4f, 1e4f, 1e4f - 1.0f,
               -1e4f, -1e4f - 2.0f, -1e4f + 0.5f;
    Eigen::VectorXi extreme_targets(2);
    extreme_targets << 1, 2;
    const float loss_ext = ce.forward(extreme, extreme_targets);
    const Eigen::MatrixXf grad_ext = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_ext), "CrossEntropyLoss extreme spread loss must be finite");
    check_all_finite(grad_ext, "CrossEntropyLoss extreme spread grad must be finite");
}

void test_mse_loss_exact_values() {
    // B = 1, D = 1
    {
        ai::MSELoss mse_mean(ai::Reduction::Mean);
        ai::MSELoss mse_sum(ai::Reduction::Sum);
        Eigen::MatrixXf pred(1, 1);
        pred << 3.5f;
        Eigen::MatrixXf target(1, 1);
        target << 1.5f;

        AI_CHECK_MSG(approx_equal(mse_mean.forward(pred, target), 4.0f, 1e-6f, 0.0f),
              "MSELoss Mean 1x1 forward mismatch");
        AI_CHECK_MSG(approx_equal(mse_sum.forward(pred, target), 4.0f, 1e-6f, 0.0f),
              "MSELoss Sum 1x1 forward mismatch");

        Eigen::MatrixXf expected_grad(1, 1);
        expected_grad << 4.0f;
        AI_CHECK_MSG(mse_mean.backward().isApprox(expected_grad, 1e-6f),
              "MSELoss Mean 1x1 backward mismatch");
        AI_CHECK_MSG(mse_sum.backward().isApprox(expected_grad, 1e-6f),
              "MSELoss Sum 1x1 backward mismatch");
    }

    // B = 2, D = 3
    {
        ai::MSELoss mse_mean(ai::Reduction::Mean);
        ai::MSELoss mse_sum(ai::Reduction::Sum);
        Eigen::MatrixXf pred(2, 3);
        pred << 1.0f, -2.0f, 0.5f,
                3.0f,  1.5f, -1.0f;
        Eigen::MatrixXf target(2, 3);
        target << 0.0f, -1.0f,  1.5f,
                  1.0f,  1.5f, -3.0f;

        // diff = [[1, -1, -1], [2, 0, 2]] -> sq sum = 1+1+1+4+0+4 = 11
        const float expected_sum = 11.0f;
        const float expected_mean = 11.0f / 6.0f;
        AI_CHECK_MSG(approx_equal(mse_mean.forward(pred, target), expected_mean, 1e-6f, 0.0f),
              "MSELoss Mean B>1 forward mismatch");
        AI_CHECK_MSG(approx_equal(mse_sum.forward(pred, target), expected_sum, 1e-6f, 0.0f),
              "MSELoss Sum B>1 forward mismatch");

        const Eigen::MatrixXf diff = pred - target;
        const Eigen::MatrixXf expected_sum_grad = 2.0f * diff;
        const Eigen::MatrixXf expected_mean_grad = (2.0f / 6.0f) * diff;
        AI_CHECK_MSG(mse_mean.backward().isApprox(expected_mean_grad, 1e-6f),
              "MSELoss Mean B>1 backward mismatch");
        AI_CHECK_MSG(mse_sum.backward().isApprox(expected_sum_grad, 1e-6f),
              "MSELoss Sum B>1 backward mismatch");
    }
}

void test_double_accumulation_precision_and_nan_inf() {
    // 1. Large-batch float32 summation drift test (AUD-014):
    // 2^24 + 9999 * 1.0 stalls at 2^24 in float32 accumulation, but is exact in double.
    {
        constexpr Eigen::Index kBatch = 10000;
        Eigen::MatrixXf log_probs = Eigen::MatrixXf::Constant(kBatch, 2, -1.0f);
        log_probs(0, 0) = -16777216.0f;  // -(2^24)
        const Eigen::VectorXi targets = Eigen::VectorXi::Zero(kBatch);

        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        const float sum_loss = nll_sum.forward(log_probs, targets);
        const float mean_loss = nll_mean.forward(log_probs, targets);
        AI_CHECK_MSG(approx_equal(sum_loss, 16787215.0f, 0.5f, 0.0f),
              "NLLLoss Sum must accumulate in double without float32 cancellation");
        AI_CHECK_MSG(approx_equal(mean_loss, 1678.7215f, 1e-3f, 0.0f),
              "NLLLoss Mean must accumulate in double without float32 cancellation");

        Eigen::MatrixXf pred = Eigen::MatrixXf::Constant(kBatch, 1, 1.0f);
        pred(0, 0) = 4096.0f;  // 4096^2 = 2^24
        const Eigen::MatrixXf mse_targets = Eigen::MatrixXf::Zero(kBatch, 1);

        ai::MSELoss mse_sum(ai::Reduction::Sum);
        ai::MSELoss mse_mean(ai::Reduction::Mean);
        const float mse_sum_loss = mse_sum.forward(pred, mse_targets);
        const float mse_mean_loss = mse_mean.forward(pred, mse_targets);
        AI_CHECK_MSG(approx_equal(mse_sum_loss, 16787215.0f, 0.5f, 0.0f),
              "MSELoss Sum must accumulate in double without float32 cancellation");
        AI_CHECK_MSG(approx_equal(mse_mean_loss, 1678.7215f, 1e-3f, 0.0f),
              "MSELoss Mean must accumulate in double without float32 cancellation");
    }

    // 2. Documented NaN / +/-Inf propagation policy (AUD-013).
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();

        ai::NLLLoss nll(ai::Reduction::Mean);
        Eigen::MatrixXf lp(2, 3);
        lp << -1.0f, nan, -2.0f,
              -0.5f, -1.5f, -2.5f;
        Eigen::VectorXi t_unselected(2);
        t_unselected << 0, 1;
        AI_CHECK_MSG(std::isfinite(nll.forward(lp, t_unselected)),
              "NLLLoss with NaN in unselected column must remain finite");

        Eigen::VectorXi t_selected(2);
        t_selected << 1, 0;
        AI_CHECK_MSG(std::isnan(nll.forward(lp, t_selected)),
              "NLLLoss with NaN at selected target must propagate NaN");

        lp(0, 1) = -inf;
        AI_CHECK_MSG(std::isinf(nll.forward(lp, t_selected)) && nll.forward(lp, t_selected) > 0.0f,
              "NLLLoss with -Inf at selected target must propagate +Inf");

        ai::CrossEntropyLoss ce(ai::Reduction::Mean);
        Eigen::MatrixXf ce_logits(2, 3);
        ce_logits << 1.0f, nan, -1.0f,
                     0.2f, 0.3f, 0.4f;
        AI_CHECK_MSG(std::isnan(ce.forward(ce_logits, t_unselected)),
              "CrossEntropyLoss with NaN logit in row must propagate NaN");
        const Eigen::MatrixXf ce_grad = ce.backward();
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(ce_grad(0, c)) && std::isfinite(ce_grad(1, c)),
                  "CrossEntropyLoss NaN gradient must stay isolated to NaN row");
        }

        ce_logits(0, 1) = inf;
        AI_CHECK_MSG(std::isnan(ce.forward(ce_logits, t_unselected)),
              "CrossEntropyLoss with +Inf logit must yield NaN via LogSoftmax Inf-Inf");

        ai::MSELoss mse(ai::Reduction::Mean);
        Eigen::MatrixXf mse_p(1, 2);
        mse_p << nan, 1.0f;
        Eigen::MatrixXf mse_t = Eigen::MatrixXf::Zero(1, 2);
        AI_CHECK_MSG(std::isnan(mse.forward(mse_p, mse_t)),
              "MSELoss with NaN prediction must propagate NaN");
        AI_CHECK_MSG(std::isnan(mse.backward()(0, 0)),
              "MSELoss backward with NaN prediction must propagate NaN");

        mse_p(0, 0) = -inf;
        AI_CHECK_MSG(std::isinf(mse.forward(mse_p, mse_t)) && mse.forward(mse_p, mse_t) > 0.0f,
              "MSELoss with +/-Inf must propagate +Inf");
    }
}

void test_dynamic_shape_transitions() {
    ai::NLLLoss nll;
    ai::CrossEntropyLoss ce;
    ai::MSELoss mse;

    struct ShapeStep {
        Eigen::Index rows;
        Eigen::Index cols;
    };
    const std::vector<ShapeStep> steps = {{1, 4}, {3, 2}, {2, 5}, {1, 1}};

    for (const ShapeStep& s : steps) {
        const Eigen::MatrixXf x = Eigen::MatrixXf::Constant(s.rows, s.cols, 0.25f);
        const Eigen::MatrixXf log_probs =
            Eigen::MatrixXf::Constant(s.rows, s.cols, -std::log(static_cast<float>(s.cols)));
        const Eigen::MatrixXf mse_targets = Eigen::MatrixXf::Constant(s.rows, s.cols, -0.5f);
        Eigen::VectorXi cls_targets(s.rows);
        for (Eigen::Index r = 0; r < s.rows; ++r) {
            cls_targets(r) = static_cast<int>(r % s.cols);
        }

        (void)nll.forward(log_probs, cls_targets);
        const Eigen::MatrixXf g_nll = nll.backward();
        AI_CHECK_MSG(g_nll.rows() == s.rows && g_nll.cols() == s.cols,
              "NLLLoss dynamic backward shape mismatch");

        (void)ce.forward(x, cls_targets);
        const Eigen::MatrixXf g_ce = ce.backward();
        AI_CHECK_MSG(g_ce.rows() == s.rows && g_ce.cols() == s.cols,
              "CrossEntropyLoss dynamic backward shape mismatch");

        (void)mse.forward(x, mse_targets);
        const Eigen::MatrixXf g_mse = mse.backward();
        AI_CHECK_MSG(g_mse.rows() == s.rows && g_mse.cols() == s.cols,
              "MSELoss dynamic backward shape mismatch");
    }
}

template <typename LossT>
void check_classification_error_handling() {
    const auto bad_reduction = static_cast<ai::Reduction>(99);
    expect_throws<std::invalid_argument>(
        [&]() { LossT bad(bad_reduction); },
        "Invalid Reduction enum must throw std::invalid_argument");

    LossT loss(ai::Reduction::Mean);

    expect_throws<std::logic_error>(
        [&]() { (void)loss.backward(); },
        "backward() before forward() must throw std::logic_error");

    Eigen::VectorXi valid_targets(2);
    valid_targets << 0, 1;

    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf(0, 3), Eigen::VectorXi(0)); },
        "forward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf(2, 0), valid_targets); },
        "forward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf(0, 0), Eigen::VectorXi(0)); },
        "forward() with 0x0 matrix must throw std::invalid_argument");

    Eigen::VectorXi wrong_size_targets(3);
    wrong_size_targets << 0, 1, 0;
    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf::Zero(2, 3), wrong_size_targets); },
        "forward() with targets.size() != rows must throw std::invalid_argument");

    Eigen::VectorXi neg_targets(2);
    neg_targets << 0, -1;
    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf::Zero(2, 3), neg_targets); },
        "forward() with negative target index must throw std::invalid_argument");

    Eigen::VectorXi oob_targets(2);
    oob_targets << 0, 3;
    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf::Zero(2, 3), oob_targets); },
        "forward() with target index >= C must throw std::invalid_argument");

    expect_throws<std::logic_error>(
        [&]() { (void)loss.backward(); },
        "backward() after failed forward() must still throw std::logic_error");

    // Valid forward followed by failed forward with different matrix shape & invalid targets.
    Eigen::MatrixXf valid_x(2, 3);
    valid_x << -1.0f, -0.5f, -2.0f,
               -0.8f, -1.2f, -0.3f;
    (void)loss.forward(valid_x, valid_targets);
    const Eigen::MatrixXf expected_grad = loss.backward();

    Eigen::VectorXi bad_new_targets(3);
    bad_new_targets << 0, 1, 4;
    expect_throws<std::invalid_argument>(
        [&]() { (void)loss.forward(Eigen::MatrixXf::Ones(3, 4), bad_new_targets); },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    const Eigen::MatrixXf survived_grad = loss.backward();
    AI_CHECK_MSG(survived_grad.rows() == 2 && survived_grad.cols() == 3,
          "cached state shape must survive failed forward()");
    AI_CHECK_MSG(survived_grad.isApprox(expected_grad, 1e-6f),
          "cached gradient must survive failed forward()");
}

void test_error_handling() {
    check_classification_error_handling<ai::NLLLoss>();
    check_classification_error_handling<ai::CrossEntropyLoss>();

    const auto bad_reduction = static_cast<ai::Reduction>(-1);
    expect_throws<std::invalid_argument>(
        [&]() { ai::MSELoss bad(bad_reduction); },
        "MSELoss with invalid Reduction enum must throw std::invalid_argument");

    ai::MSELoss mse(ai::Reduction::Mean);
    expect_throws<std::logic_error>(
        [&]() { (void)mse.backward(); },
        "MSELoss::backward() before forward() must throw std::logic_error");

    expect_throws<std::invalid_argument>(
        [&]() { (void)mse.forward(Eigen::MatrixXf(0, 3), Eigen::MatrixXf(0, 3)); },
        "MSELoss::forward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)mse.forward(Eigen::MatrixXf(2, 0), Eigen::MatrixXf(2, 0)); },
        "MSELoss::forward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)mse.forward(Eigen::MatrixXf::Zero(2, 3), Eigen::MatrixXf::Zero(3, 3)); },
        "MSELoss::forward() row mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)mse.forward(Eigen::MatrixXf::Zero(2, 3), Eigen::MatrixXf::Zero(2, 4)); },
        "MSELoss::forward() col mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)mse.forward(Eigen::MatrixXf::Zero(2, 3), Eigen::MatrixXf(0, 0)); },
        "MSELoss::forward() empty target mismatch must throw std::invalid_argument");

    expect_throws<std::logic_error>(
        [&]() { (void)mse.backward(); },
        "MSELoss::backward() after failed forward() must still throw std::logic_error");

    Eigen::MatrixXf pred(2, 2);
    pred << 1.0f, 2.0f, 3.0f, 4.0f;
    Eigen::MatrixXf target(2, 2);
    target << 0.5f, 1.0f, 2.5f, 3.0f;
    (void)mse.forward(pred, target);
    const Eigen::MatrixXf expected_grad = mse.backward();

    expect_throws<std::invalid_argument>(
        [&]() { (void)mse.forward(Eigen::MatrixXf::Ones(3, 2), Eigen::MatrixXf::Ones(2, 2)); },
        "MSELoss invalid forward() after valid forward() must throw std::invalid_argument");

    const Eigen::MatrixXf survived_grad = mse.backward();
    AI_CHECK_MSG(survived_grad.isApprox(expected_grad, 1e-6f),
          "MSELoss cached gradient must survive failed forward()");
}

template <typename LossT, typename TargetT>
void check_loss_finite_diff(const Eigen::MatrixXf& x,
                            const TargetT& targets,
                            ai::Reduction reduction,
                            const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-4f;
    constexpr float kRelTol = 1e-3f;

    LossT loss(reduction);
    (void)loss.forward(x, targets);
    const Eigen::MatrixXf analytic_dx = loss.backward();
    AI_CHECK_MSG(analytic_dx.rows() == x.rows() && analytic_dx.cols() == x.cols(), label);

    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            Eigen::MatrixXf x_plus = x;
            Eigen::MatrixXf x_minus = x;
            x_plus(r, c) += kEps;
            x_minus(r, c) -= kEps;

            LossT probe(reduction);
            const float l_plus = probe.forward(x_plus, targets);
            const float l_minus = probe.forward(x_minus, targets);
            const float num_grad = (l_plus - l_minus) / (2.0f * kEps);
            AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol), label);
        }
    }
}

void test_finite_difference_gradients() {
    Eigen::MatrixXf x_single(1, 4);
    x_single << -0.70f, 0.35f, -1.25f, 0.90f;
    Eigen::VectorXi t_single(1);
    t_single << 2;

    Eigen::MatrixXf x_batch(3, 4);
    x_batch << -0.80f,  0.45f, -1.10f,  0.20f,
                0.55f, -0.95f,  0.15f, -0.35f,
               -1.20f,  0.70f,  0.00f, -0.60f;
    Eigen::VectorXi t_batch(3);
    t_batch << 1, 3, 0;

    Eigen::MatrixXf mse_t_single(1, 4);
    mse_t_single << -0.20f, 0.80f, -0.50f, 0.10f;
    Eigen::MatrixXf mse_t_batch(3, 4);
    mse_t_batch <<  0.10f, -0.30f,  0.40f, -0.50f,
                   -0.25f,  0.60f, -0.15f,  0.30f,
                    0.75f, -0.40f,  0.20f, -0.10f;

    for (ai::Reduction red : {ai::Reduction::Mean, ai::Reduction::Sum}) {
        check_loss_finite_diff<ai::NLLLoss>(
            x_single, t_single, red, "NLLLoss finite-diff mismatch (B=1)");
        check_loss_finite_diff<ai::NLLLoss>(
            x_batch, t_batch, red, "NLLLoss finite-diff mismatch (B>1)");

        check_loss_finite_diff<ai::CrossEntropyLoss>(
            x_single, t_single, red, "CrossEntropyLoss finite-diff mismatch (B=1)");
        check_loss_finite_diff<ai::CrossEntropyLoss>(
            x_batch, t_batch, red, "CrossEntropyLoss finite-diff mismatch (B>1)");

        check_loss_finite_diff<ai::MSELoss>(
            x_single, mse_t_single, red, "MSELoss finite-diff mismatch (B=1)");
        check_loss_finite_diff<ai::MSELoss>(
            x_batch, mse_t_batch, red, "MSELoss finite-diff mismatch (B>1)");
    }
}

void check_param_finite_diff_with_ce(ai::Sequential& net,
                                     ai::CrossEntropyLoss& ce,
                                     const Eigen::MatrixXf& x,
                                     const Eigen::VectorXi& targets,
                                     ai::Parameter& param,
                                     const Eigen::MatrixXf& analytic_grad,
                                     float eps,
                                     float abs_tol,
                                     float rel_tol,
                                     const char* message) {
    for (Eigen::Index r = 0; r < param.rows(); ++r) {
        for (Eigen::Index c = 0; c < param.cols(); ++c) {
            const float orig = param.data(r, c);
            param.data(r, c) = orig + eps;
            const float l_plus = ce.forward(net.forward(x), targets);
            param.data(r, c) = orig - eps;
            const float l_minus = ce.forward(net.forward(x), targets);
            param.data(r, c) = orig;
            const float num_grad = (l_plus - l_minus) / (2.0f * eps);
            AI_CHECK_MSG(approx_equal(analytic_grad(r, c), num_grad, abs_tol, rel_tol),
                  message);
        }
    }
}

template <typename HiddenActivationT, typename... ActArgs>
void run_sequential_ce_finite_diff(ActArgs&&... act_args) {
    constexpr Eigen::Index kBatch = 3;
    constexpr Eigen::Index kIn = 3;
    constexpr Eigen::Index kHidden = 4;
    constexpr Eigen::Index kClasses = 3;
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 2e-4f;
    constexpr float kRelTol = 2e-3f;

    ai::Sequential net;
    auto& fc1 = net.add<ai::Linear>(kIn, kHidden, ai::InitStrategy::He, 111U, true);
    net.add<HiddenActivationT>(std::forward<ActArgs>(act_args)...);
    auto& fc2 = net.add<ai::Linear>(kHidden, kClasses, ai::InitStrategy::Xavier, 222U, true);
    ai::CrossEntropyLoss ce(ai::Reduction::Mean);

    std::vector<ai::Parameter*> params = net.parameters();
    AI_CHECK_MSG(params.size() == 4, "expected 4 parameters (W1, b1, W2, b2)");
    params[0]->data <<  0.60f, -0.40f,  0.35f,
                       -0.50f,  0.70f,  0.25f,
                        0.30f,  0.55f, -0.65f,
                       -0.45f, -0.35f,  0.80f;
    params[1]->data <<  0.40f, -0.35f,  0.30f, -0.25f;
    params[2]->data <<  0.50f, -0.30f,  0.40f,  0.20f,
                       -0.25f,  0.60f, -0.35f,  0.45f,
                        0.35f,  0.25f,  0.55f, -0.50f;
    params[3]->data << -0.20f, 0.15f, 0.35f;

    Eigen::MatrixXf x(kBatch, kIn);
    x <<  0.65f, -0.40f,  0.30f,
         -0.55f,  0.75f, -0.25f,
          0.45f,  0.35f, -0.60f;
    Eigen::VectorXi targets(kBatch);
    targets << 1, 2, 0;

    if constexpr (std::is_same_v<HiddenActivationT, ai::ReLU>) {
        const Eigen::MatrixXf hidden_pre = fc1.forward(x);
        AI_CHECK_MSG((hidden_pre.array().abs() > 0.05f).all(),
              "test setup requires ReLU pre-activations away from 0");
    }

    net.zero_grad();
    const Eigen::MatrixXf logits = net.forward(x);
    (void)ce.forward(logits, targets);
    const Eigen::MatrixXf d_logits = ce.backward();
    const Eigen::MatrixXf analytic_dx = net.backward(d_logits);

    const Eigen::MatrixXf analytic_dw1 = fc1.weight().grad;
    const Eigen::MatrixXf analytic_db1 = fc1.bias().grad;
    const Eigen::MatrixXf analytic_dw2 = fc2.weight().grad;
    const Eigen::MatrixXf analytic_db2 = fc2.bias().grad;

    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            Eigen::MatrixXf x_plus = x;
            Eigen::MatrixXf x_minus = x;
            x_plus(r, c) += kEps;
            x_minus(r, c) -= kEps;
            const float l_plus = ce.forward(net.forward(x_plus), targets);
            const float l_minus = ce.forward(net.forward(x_minus), targets);
            const float num_grad = (l_plus - l_minus) / (2.0f * kEps);
            AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol),
                  "Sequential + CrossEntropyLoss finite-diff mismatch for dX");
        }
    }

    check_param_finite_diff_with_ce(
        net, ce, x, targets, *params[0], analytic_dw1, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for W1");
    check_param_finite_diff_with_ce(
        net, ce, x, targets, *params[1], analytic_db1, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for b1");
    check_param_finite_diff_with_ce(
        net, ce, x, targets, *params[2], analytic_dw2, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for W2");
    check_param_finite_diff_with_ce(
        net, ce, x, targets, *params[3], analytic_db2, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for b2");
}

void test_end_to_end_sequential_integration() {
    run_sequential_ce_finite_diff<ai::ReLU>();
    run_sequential_ce_finite_diff<ai::GELU>(ai::GeluApproximation::Exact);

    // Synthetic gradient-descent loop with MSELoss: loss must decrease monotonically.
    {
        ai::Sequential net;
        net.add<ai::Linear>(3, 5, ai::InitStrategy::He, 42U, true);
        net.add<ai::Tanh>();
        net.add<ai::Linear>(5, 2, ai::InitStrategy::Xavier, 43U, true);
        ai::MSELoss mse(ai::Reduction::Mean);

        Eigen::MatrixXf x(4, 3);
        x <<  1.0f, -0.5f,  0.2f,
             -0.8f,  1.2f, -0.4f,
              0.3f,  0.7f,  1.1f,
             -1.1f, -0.2f,  0.9f;
        Eigen::MatrixXf targets(4, 2);
        targets <<  1.5f, -0.5f,
                   -1.0f,  1.0f,
                    0.5f,  0.5f,
                   -0.5f, -1.5f;

        constexpr float kLr = 0.05f;
        float prev_loss = 0.0f;
        for (int step = 0; step < 12; ++step) {
            net.zero_grad();
            const float loss = mse.forward(net.forward(x), targets);
            AI_CHECK_MSG(std::isfinite(loss), "MSE training loop loss must remain finite");
            if (step > 0) {
                AI_CHECK_MSG(loss < prev_loss,
                      "MSE training loop loss must decrease monotonically");
            }
            prev_loss = loss;
            (void)net.backward(mse.backward());
            for (ai::Parameter* param : net.parameters()) {
                param->data -= kLr * param->grad;
            }
        }
    }

    // Synthetic gradient-descent loop with CrossEntropyLoss: loss must decrease monotonically.
    {
        ai::Sequential net;
        net.add<ai::Linear>(3, 6, ai::InitStrategy::He, 77U, true);
        net.add<ai::GELU>(ai::GeluApproximation::Exact);
        net.add<ai::Linear>(6, 3, ai::InitStrategy::Xavier, 88U, true);
        ai::CrossEntropyLoss ce(ai::Reduction::Mean);

        Eigen::MatrixXf x(4, 3);
        x <<  1.2f, -0.8f,  0.1f,
             -1.0f,  1.1f, -0.3f,
              0.2f, -0.4f,  1.4f,
              0.9f,  0.6f, -0.7f;
        Eigen::VectorXi targets(4);
        targets << 0, 1, 2, 0;

        constexpr float kLr = 0.1f;
        float prev_loss = 0.0f;
        for (int step = 0; step < 12; ++step) {
            net.zero_grad();
            const float loss = ce.forward(net.forward(x), targets);
            AI_CHECK_MSG(std::isfinite(loss), "CrossEntropy training loop loss must remain finite");
            if (step > 0) {
                AI_CHECK_MSG(loss < prev_loss,
                      "CrossEntropy training loop loss must decrease monotonically");
            }
            prev_loss = loss;
            (void)net.backward(ce.backward());
            for (ai::Parameter* param : net.parameters()) {
                param->data -= kLr * param->grad;
            }
        }
    }
}

void test_ignore_index_and_label_smoothing() {
    // 1. NLLLoss with ignore_index: partial batch matches unmasked sub-batch,
    //    ignored rows have strictly 0 gradient.
    {
        ai::NLLLoss nll_masked(ai::Reduction::Mean, -100);
        ai::NLLLoss nll_sub(ai::Reduction::Mean);
        AI_CHECK_MSG(nll_masked.ignore_index() == std::optional<int>{-100},
              "NLLLoss ignore_index accessor mismatch");

        Eigen::MatrixXf lp(4, 3);
        lp << -0.5f, -1.2f, -2.0f,
              -3.0f, -0.2f, -1.8f,
              -0.9f, -1.1f, -0.4f,
              -1.5f, -0.7f, -2.2f;
        Eigen::VectorXi targets(4);
        targets << 1, -100, 2, -100;

        Eigen::MatrixXf lp_sub(2, 3);
        lp_sub.row(0) = lp.row(0);
        lp_sub.row(1) = lp.row(2);
        Eigen::VectorXi targets_sub(2);
        targets_sub << 1, 2;

        const float loss_masked = nll_masked.forward(lp, targets);
        const float loss_sub = nll_sub.forward(lp_sub, targets_sub);
        AI_CHECK_MSG(approx_equal(loss_masked, loss_sub, 1e-6f, 1e-6f),
              "NLLLoss masked Mean must match unmasked sub-batch Mean");

        const Eigen::MatrixXf g_masked = nll_masked.backward();
        const Eigen::MatrixXf g_sub = nll_sub.backward();
        AI_CHECK_MSG(g_masked.row(0).isApprox(g_sub.row(0), 1e-6f), "NLLLoss active row 0 grad");
        AI_CHECK_MSG(g_masked.row(1).isZero(0.0f), "NLLLoss ignored row 1 must have zero grad");
        AI_CHECK_MSG(g_masked.row(2).isApprox(g_sub.row(1), 1e-6f), "NLLLoss active row 2 grad");
        AI_CHECK_MSG(g_masked.row(3).isZero(0.0f), "NLLLoss ignored row 3 must have zero grad");

        // 100%-ignored batch -> loss 0, grad 0, no NaN under Mean and Sum.
        Eigen::VectorXi all_ignored = Eigen::VectorXi::Constant(4, -100);
        AI_CHECK_MSG(nll_masked.forward(lp, all_ignored) == 0.0f,
              "NLLLoss 100%-ignored Mean must return 0.0f");
        AI_CHECK_MSG(nll_masked.backward().isZero(0.0f),
              "NLLLoss 100%-ignored Mean backward must be all zeros");

        ai::NLLLoss nll_sum_masked(ai::Reduction::Sum, -100);
        AI_CHECK_MSG(nll_sum_masked.forward(lp, all_ignored) == 0.0f,
              "NLLLoss 100%-ignored Sum must return 0.0f");
        AI_CHECK_MSG(nll_sum_masked.backward().isZero(0.0f),
              "NLLLoss 100%-ignored Sum backward must be all zeros");
    }

    // 2. CrossEntropyLoss with ignore_index + label_smoothing:
    //    exact analytical values, C == 1, 100%-ignored, and finite-difference check.
    {
        ai::CrossEntropyLoss ce_smooth(ai::Reduction::Mean, -1, 0.1f);
        ai::CrossEntropyLoss ce_smooth_sub(ai::Reduction::Mean, std::nullopt, 0.1f);
        AI_CHECK_MSG(ce_smooth.ignore_index() == std::optional<int>{-1},
              "CrossEntropyLoss ignore_index accessor mismatch");
        AI_CHECK_MSG(approx_equal(ce_smooth.label_smoothing(), 0.1f, 1e-7f, 1e-6f),
              "CrossEntropyLoss label_smoothing accessor mismatch");

        Eigen::MatrixXf logits(3, 4);
        logits <<  1.2f, -0.3f,  0.5f, -1.1f,
                  -0.8f,  2.1f,  0.0f,  0.4f,
                   0.3f,  0.7f, -1.5f,  1.9f;
        Eigen::VectorXi targets(3);
        targets << 0, -1, 3;

        Eigen::MatrixXf logits_sub(2, 4);
        logits_sub.row(0) = logits.row(0);
        logits_sub.row(1) = logits.row(2);
        Eigen::VectorXi targets_sub(2);
        targets_sub << 0, 3;

        const float l_masked = ce_smooth.forward(logits, targets);
        const float l_sub = ce_smooth_sub.forward(logits_sub, targets_sub);
        AI_CHECK_MSG(approx_equal(l_masked, l_sub, 1e-6f, 1e-6f),
              "CrossEntropyLoss masked + smoothed Mean must match unmasked sub-batch");

        const Eigen::MatrixXf dx_masked = ce_smooth.backward();
        const Eigen::MatrixXf dx_sub = ce_smooth_sub.backward();
        AI_CHECK_MSG(dx_masked.row(0).isApprox(dx_sub.row(0), 1e-6f), "CE smoothed active row 0");
        AI_CHECK_MSG(dx_masked.row(1).isZero(0.0f), "CE smoothed ignored row 1 must be zero");
        AI_CHECK_MSG(dx_masked.row(2).isApprox(dx_sub.row(1), 1e-6f), "CE smoothed active row 2");

        // Central finite-difference check on CrossEntropyLoss with ignore_index + label_smoothing
        constexpr float kEps = 1e-3f;
        for (Eigen::Index r = 0; r < logits.rows(); ++r) {
            for (Eigen::Index c = 0; c < logits.cols(); ++c) {
                Eigen::MatrixXf lp = logits;
                Eigen::MatrixXf lm = logits;
                lp(r, c) += kEps;
                lm(r, c) -= kEps;
                const float num_grad =
                    (ce_smooth.forward(lp, targets) - ce_smooth.forward(lm, targets)) /
                    (2.0f * kEps);
                AI_CHECK_MSG(approx_equal(dx_masked(r, c), num_grad, 1e-4f, 1e-3f),
                      "CrossEntropyLoss(ignore_index + label_smoothing) finite-difference mismatch");
            }
        }

        // Sum reduction finite-difference check
        ai::CrossEntropyLoss ce_sum_smooth(ai::Reduction::Sum, -1, 0.2f);
        (void)ce_sum_smooth.forward(logits, targets);
        const Eigen::MatrixXf dx_sum = ce_sum_smooth.backward();
        AI_CHECK_MSG(dx_sum.row(1).isZero(0.0f), "CE Sum ignored row must be zero");
        for (Eigen::Index r = 0; r < logits.rows(); ++r) {
            for (Eigen::Index c = 0; c < logits.cols(); ++c) {
                Eigen::MatrixXf lp = logits;
                Eigen::MatrixXf lm = logits;
                lp(r, c) += kEps;
                lm(r, c) -= kEps;
                const float num_grad =
                    (ce_sum_smooth.forward(lp, targets) - ce_sum_smooth.forward(lm, targets)) /
                    (2.0f * kEps);
                AI_CHECK_MSG(approx_equal(dx_sum(r, c), num_grad, 2e-4f, 1e-3f),
                      "CrossEntropyLoss Sum (ignore_index + label_smoothing) finite-diff mismatch");
            }
        }

        // 100%-ignored batch with label_smoothing > 0 -> 0.0f and zero grad without NaN.
        Eigen::VectorXi all_ignored = Eigen::VectorXi::Constant(3, -1);
        AI_CHECK_MSG(ce_smooth.forward(logits, all_ignored) == 0.0f,
              "CE smoothed 100%-ignored Mean must return 0.0f");
        AI_CHECK_MSG(ce_smooth.backward().isZero(0.0f),
              "CE smoothed 100%-ignored Mean backward must be all zeros");

        // C = 1 with label_smoothing > 0 -> 0.0f and zero grad.
        Eigen::MatrixXf c1_logits(2, 1);
        c1_logits << 2.0f, -3.0f;
        Eigen::VectorXi c1_targets(2);
        c1_targets << 0, 0;
        AI_CHECK_MSG(ce_smooth.forward(c1_logits, c1_targets) == 0.0f,
              "CE smoothed C=1 loss must be 0.0f");
        AI_CHECK_MSG(ce_smooth.backward().isZero(0.0f),
              "CE smoothed C=1 backward must be 0.0f");
    }

    // 3. Invalid label_smoothing and invalid non-ignored target state preservation.
    {
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        expect_throws<std::invalid_argument>(
            []() { ai::CrossEntropyLoss ce(ai::Reduction::Mean, std::nullopt, -0.01f); },
            "negative label_smoothing must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            []() { ai::CrossEntropyLoss ce(ai::Reduction::Mean, std::nullopt, 1.0f); },
            "label_smoothing == 1.0 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::CrossEntropyLoss ce(ai::Reduction::Mean, std::nullopt, nan_val); },
            "NaN label_smoothing must throw std::invalid_argument");

        ai::CrossEntropyLoss ce(ai::Reduction::Mean, -100, 0.1f);
        Eigen::MatrixXf valid_logits(2, 2);
        valid_logits << 1.0f, 0.0f, 0.0f, 1.0f;
        Eigen::VectorXi valid_targets(2);
        valid_targets << 0, -100;
        const float expected_loss = ce.forward(valid_logits, valid_targets);
        const Eigen::MatrixXf expected_grad = ce.backward();

        Eigen::VectorXi bad_targets(2);
        bad_targets << -100, 2;  // 2 is out of range and != -100
        expect_throws<std::invalid_argument>(
            [&]() { (void)ce.forward(valid_logits, bad_targets); },
            "non-ignored out-of-range target must throw std::invalid_argument");
        AI_CHECK_MSG(ce.backward().isApprox(expected_grad, 1e-6f),
              "failed forward() must preserve prior CrossEntropyLoss state");
        (void)expected_loss;
    }
}

}  // namespace

int main() {
    test_reduction_defaults_and_accessors();
    test_nll_loss_exact_values();
    test_cross_entropy_exact_values_and_equivalence();
    test_cross_entropy_stability_and_shift_invariance();
    test_mse_loss_exact_values();
    test_double_accumulation_precision_and_nan_inf();
    test_dynamic_shape_transitions();
    test_error_handling();
    test_finite_difference_gradients();
    test_end_to_end_sequential_integration();
    test_ignore_index_and_label_smoothing();

    std::cout << "Loss tests passed.\n";
    return 0;
}
