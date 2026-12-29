#include "ai/losses.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/module.hpp"
#include "ai/sequential.hpp"
#include "ai/softmax.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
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
        const ai::Tensor lp(ai::TensorShape({2, 1}), std::vector<float>{-0.5f, -1.5f});
        const ai::IntTensor targets(ai::TensorShape({2}), std::vector<std::int32_t>{0, 0});

        AI_CHECK_MSG(ai::test::approx_equal(nll_mean.forward(lp, targets), 1.0f, 1e-6f, 0.0f),
                     "NLLLoss Mean C=1 forward mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(nll_sum.forward(lp, targets), 2.0f, 1e-6f, 0.0f),
                     "NLLLoss Sum C=1 forward mismatch");

        const ai::Tensor expected_mean_grad(ai::TensorShape({2, 1}), std::vector<float>{-0.5f, -0.5f});
        const ai::Tensor expected_sum_grad(ai::TensorShape({2, 1}), std::vector<float>{-1.0f, -1.0f});

        AI_CHECK_MSG(ai::test::tensors_approx_equal(nll_mean.backward(), expected_mean_grad, 1e-6f, 0.0f),
                     "NLLLoss Mean C=1 backward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(nll_sum.backward(), expected_sum_grad, 1e-6f, 0.0f),
                     "NLLLoss Sum C=1 backward mismatch");
    }

    // B = 1, C = 3
    {
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        const ai::Tensor lp(ai::TensorShape({1, 3}), std::vector<float>{-2.0f, -0.5f, -1.25f});
        const ai::IntTensor targets(ai::TensorShape({1}), std::vector<std::int32_t>{1});

        AI_CHECK_MSG(ai::test::approx_equal(nll_mean.forward(lp, targets), 0.5f, 1e-6f, 0.0f),
                     "NLLLoss Mean B=1 forward mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(nll_sum.forward(lp, targets), 0.5f, 1e-6f, 0.0f),
                     "NLLLoss Sum B=1 forward mismatch");

        const ai::Tensor expected_grad(ai::TensorShape({1, 3}), std::vector<float>{0.0f, -1.0f, 0.0f});
        AI_CHECK_MSG(ai::test::tensors_approx_equal(nll_mean.backward(), expected_grad, 1e-6f, 0.0f),
                     "NLLLoss Mean B=1 backward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(nll_sum.backward(), expected_grad, 1e-6f, 0.0f),
                     "NLLLoss Sum B=1 backward mismatch");
    }

    // B = 3, C = 4
    {
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        const ai::Tensor lp(
            ai::TensorShape({3, 4}),
            std::vector<float>{
                -1.2f, -0.3f, -2.1f, -1.5f,
                -0.8f, -1.7f, -0.4f, -2.5f,
                -2.0f, -1.1f, -1.6f, -0.6f});
        const ai::IntTensor targets(ai::TensorShape({3}), std::vector<std::int32_t>{1, 2, 3});

        const float expected_sum = 0.3f + 0.4f + 0.6f;
        const float expected_mean = expected_sum / 3.0f;
        AI_CHECK_MSG(ai::test::approx_equal(nll_mean.forward(lp, targets), expected_mean, 1e-6f, 0.0f),
                     "NLLLoss Mean B>1 forward mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(nll_sum.forward(lp, targets), expected_sum, 1e-6f, 0.0f),
                     "NLLLoss Sum B>1 forward mismatch");

        Eigen::MatrixXf expected_mean_grad = Eigen::MatrixXf::Zero(3, 4);
        expected_mean_grad(0, 1) = -1.0f / 3.0f;
        expected_mean_grad(1, 2) = -1.0f / 3.0f;
        expected_mean_grad(2, 3) = -1.0f / 3.0f;
        Eigen::MatrixXf expected_sum_grad = Eigen::MatrixXf::Zero(3, 4);
        expected_sum_grad(0, 1) = -1.0f;
        expected_sum_grad(1, 2) = -1.0f;
        expected_sum_grad(2, 3) = -1.0f;

        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         nll_mean.backward(), make_tensor_from_matrix(expected_mean_grad), 1e-6f, 0.0f),
                     "NLLLoss Mean B>1 backward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         nll_sum.backward(), make_tensor_from_matrix(expected_sum_grad), 1e-6f, 0.0f),
                     "NLLLoss Sum B>1 backward mismatch");
    }
}

void test_cross_entropy_exact_values_and_equivalence() {
    // C = 1, B = 2
    {
        ai::CrossEntropyLoss ce_mean(ai::Reduction::Mean);
        ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);
        const ai::Tensor logits(ai::TensorShape({2, 1}), std::vector<float>{3.2f, -1.7f});
        const ai::IntTensor targets(ai::TensorShape({2}), std::vector<std::int32_t>{0, 0});

        AI_CHECK_MSG(ai::test::approx_equal(ce_mean.forward(logits, targets), 0.0f, 1e-6f, 0.0f),
                     "CrossEntropyLoss Mean C=1 forward must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(ce_sum.forward(logits, targets), 0.0f, 1e-6f, 0.0f),
                     "CrossEntropyLoss Sum C=1 forward must be 0");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         ce_mean.backward(), ai::Tensor(ai::TensorShape({2, 1}), 0.0f), 1e-6f, 0.0f),
                     "CrossEntropyLoss Mean C=1 backward must be 0");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         ce_sum.backward(), ai::Tensor(ai::TensorShape({2, 1}), 0.0f), 1e-6f, 0.0f),
                     "CrossEntropyLoss Sum C=1 backward must be 0");
    }

    // B = 1, C = 3 exact analytical check
    {
        ai::CrossEntropyLoss ce_mean(ai::Reduction::Mean);
        ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);
        const ai::Tensor logits(ai::TensorShape({1, 3}), std::vector<float>{1.0f, 2.0f, 3.0f});
        const ai::IntTensor targets(ai::TensorShape({1}), std::vector<std::int32_t>{1});

        const float e0 = std::exp(-2.0f);
        const float e1 = std::exp(-1.0f);
        const float e2 = 1.0f;
        const float sum_e = e0 + e1 + e2;
        const float expected_loss = -std::log(e1 / sum_e);

        AI_CHECK_MSG(ai::test::approx_equal(ce_mean.forward(logits, targets), expected_loss, 1e-6f, 1e-6f),
                     "CrossEntropyLoss Mean B=1 forward mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ce_sum.forward(logits, targets), expected_loss, 1e-6f, 1e-6f),
                     "CrossEntropyLoss Sum B=1 forward mismatch");

        const ai::Tensor expected_grad(
            ai::TensorShape({1, 3}),
            std::vector<float>{e0 / sum_e, (e1 / sum_e) - 1.0f, e2 / sum_e});
        AI_CHECK_MSG(ai::test::tensors_approx_equal(ce_mean.backward(), expected_grad, 1e-6f, 1e-6f),
                     "CrossEntropyLoss Mean B=1 backward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(ce_sum.backward(), expected_grad, 1e-6f, 1e-6f),
                     "CrossEntropyLoss Sum B=1 backward mismatch");
    }

    // B > 1 and 3D equivalence with manual LogSoftmax + NLLLoss
    {
        const ai::Tensor logits(
            ai::TensorShape({3, 4}),
            std::vector<float>{
                 0.5f, -1.2f,  2.1f, 0.0f,
                -0.7f,  1.4f, -0.3f, 0.9f,
                 1.1f,  1.1f,  1.1f, 1.1f});
        const ai::IntTensor targets(ai::TensorShape({3}), std::vector<std::int32_t>{2, 1, 0});

        for (ai::Reduction red : {ai::Reduction::Mean, ai::Reduction::Sum}) {
            ai::LogSoftmax manual_lsm;
            ai::NLLLoss manual_nll(red);
            const ai::Tensor log_probs = manual_lsm.forward(logits);
            const float manual_loss = manual_nll.forward(log_probs, targets);
            const ai::Tensor manual_grad = manual_lsm.backward(manual_nll.backward());

            ai::CrossEntropyLoss ce(red);
            const float ce_loss = ce.forward(logits, targets);
            const ai::Tensor ce_grad = ce.backward();

            AI_CHECK_MSG(ai::test::approx_equal(ce_loss, manual_loss, 1e-6f, 1e-6f),
                         "CrossEntropyLoss forward must match LogSoftmax + NLLLoss");
            AI_CHECK_MSG(ai::test::tensors_approx_equal(ce_grad, manual_grad, 1e-6f, 1e-6f),
                         "CrossEntropyLoss backward must match LogSoftmax + NLLLoss");
        }
    }
}

void test_cross_entropy_stability_and_shift_invariance() {
    // Dyadic relative offsets so +/- 1e4f shifts stay exact in float32.
    Eigen::MatrixXf base_m(2, 3);
    base_m << -1.5f,  0.25f, 2.0f,
               1.0f, -0.5f,  0.0f;
    const ai::IntTensor targets(ai::TensorShape({2}), std::vector<std::int32_t>{2, 0});

    Eigen::MatrixXf shifted_pos_m = base_m;
    shifted_pos_m.row(0).array() += 1e4f;
    shifted_pos_m.row(1).array() += 1e4f;

    Eigen::MatrixXf shifted_neg_m = base_m;
    shifted_neg_m.row(0).array() -= 1e4f;
    shifted_neg_m.row(1).array() -= 1e4f;

    Eigen::MatrixXf shifted_mixed_m = base_m;
    shifted_mixed_m.row(0).array() += 1e4f;
    shifted_mixed_m.row(1).array() -= 1e4f;

    ai::CrossEntropyLoss ce(ai::Reduction::Mean);
    const float loss_base = ce.forward(make_tensor_from_matrix(base_m), targets);
    const ai::Tensor grad_base = ce.backward();

    const float loss_pos = ce.forward(make_tensor_from_matrix(shifted_pos_m), targets);
    const ai::Tensor grad_pos = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_pos), "CrossEntropyLoss +1e4f shift loss must be finite");
    check_all_finite(grad_pos, "CrossEntropyLoss +1e4f shift grad must be finite");
    AI_CHECK_MSG(ai::test::approx_equal(loss_pos, loss_base, 1e-5f, 1e-5f),
                 "CrossEntropyLoss must be invariant to +1e4f row shift");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(grad_pos, grad_base, 1e-5f, 1e-5f),
                 "CrossEntropyLoss gradient must be invariant to +1e4f row shift");

    const float loss_neg = ce.forward(make_tensor_from_matrix(shifted_neg_m), targets);
    const ai::Tensor grad_neg = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_neg), "CrossEntropyLoss -1e4f shift loss must be finite");
    check_all_finite(grad_neg, "CrossEntropyLoss -1e4f shift grad must be finite");
    AI_CHECK_MSG(ai::test::approx_equal(loss_neg, loss_base, 1e-5f, 1e-5f),
                 "CrossEntropyLoss must be invariant to -1e4f row shift");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(grad_neg, grad_base, 1e-5f, 1e-5f),
                 "CrossEntropyLoss gradient must be invariant to -1e4f row shift");

    const float loss_mixed = ce.forward(make_tensor_from_matrix(shifted_mixed_m), targets);
    const ai::Tensor grad_mixed = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_mixed), "CrossEntropyLoss mixed shift loss must be finite");
    check_all_finite(grad_mixed, "CrossEntropyLoss mixed shift grad must be finite");
    AI_CHECK_MSG(ai::test::approx_equal(loss_mixed, loss_base, 1e-5f, 1e-5f),
                 "CrossEntropyLoss must be invariant to mixed +/-1e4f row shifts");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(grad_mixed, grad_base, 1e-5f, 1e-5f),
                 "CrossEntropyLoss gradient must be invariant to mixed +/-1e4f row shifts");

    // Extreme spread within the same row (-1e4f alongside +1e4f).
    const ai::Tensor extreme(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1e4f, 1e4f, 1e4f - 1.0f, -1e4f, -1e4f - 2.0f, -1e4f + 0.5f});
    const ai::IntTensor extreme_targets(ai::TensorShape({2}), std::vector<std::int32_t>{1, 2});
    const float loss_ext = ce.forward(extreme, extreme_targets);
    const ai::Tensor grad_ext = ce.backward();
    AI_CHECK_MSG(std::isfinite(loss_ext), "CrossEntropyLoss extreme spread loss must be finite");
    check_all_finite(grad_ext, "CrossEntropyLoss extreme spread grad must be finite");
}

void test_mse_loss_exact_values() {
    // B = 1, D = 1
    {
        ai::MSELoss mse_mean(ai::Reduction::Mean);
        ai::MSELoss mse_sum(ai::Reduction::Sum);
        const ai::Tensor pred(ai::TensorShape({1, 1}), 3.5f);
        const ai::Tensor target(ai::TensorShape({1, 1}), 1.5f);

        AI_CHECK_MSG(ai::test::approx_equal(mse_mean.forward(pred, target), 4.0f, 1e-6f, 0.0f),
                     "MSELoss Mean 1x1 forward mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(mse_sum.forward(pred, target), 4.0f, 1e-6f, 0.0f),
                     "MSELoss Sum 1x1 forward mismatch");

        const ai::Tensor expected_grad(ai::TensorShape({1, 1}), 4.0f);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(mse_mean.backward(), expected_grad, 1e-6f, 0.0f),
                     "MSELoss Mean 1x1 backward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(mse_sum.backward(), expected_grad, 1e-6f, 0.0f),
                     "MSELoss Sum 1x1 backward mismatch");
    }

    // B = 2, D = 3
    {
        ai::MSELoss mse_mean(ai::Reduction::Mean);
        ai::MSELoss mse_sum(ai::Reduction::Sum);
        Eigen::MatrixXf pred_m(2, 3);
        pred_m << 1.0f, -2.0f, 0.5f,
                  3.0f,  1.5f, -1.0f;
        Eigen::MatrixXf target_m(2, 3);
        target_m << 0.0f, -1.0f,  1.5f,
                    1.0f,  1.5f, -3.0f;

        const ai::Tensor pred = make_tensor_from_matrix(pred_m);
        const ai::Tensor target = make_tensor_from_matrix(target_m);

        // diff = [[1, -1, -1], [2, 0, 2]] -> sq sum = 11
        const float expected_sum = 11.0f;
        const float expected_mean = 11.0f / 6.0f;
        AI_CHECK_MSG(ai::test::approx_equal(mse_mean.forward(pred, target), expected_mean, 1e-6f, 0.0f),
                     "MSELoss Mean B>1 forward mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(mse_sum.forward(pred, target), expected_sum, 1e-6f, 0.0f),
                     "MSELoss Sum B>1 forward mismatch");

        const Eigen::MatrixXf diff = pred_m - target_m;
        const ai::Tensor expected_sum_grad = make_tensor_from_matrix(2.0f * diff);
        const ai::Tensor expected_mean_grad = make_tensor_from_matrix((2.0f / 6.0f) * diff);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(mse_mean.backward(), expected_mean_grad, 1e-6f, 0.0f),
                     "MSELoss Mean B>1 backward mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(mse_sum.backward(), expected_sum_grad, 1e-6f, 0.0f),
                     "MSELoss Sum B>1 backward mismatch");
    }
}

void test_double_accumulation_precision_and_nan_inf() {
    // 1. Large-batch float32 summation drift test:
    // 2^24 + 9999 * 1.0 stalls at 2^24 in float32 accumulation, but is exact in double.
    {
        constexpr std::size_t kBatch = 10000;
        ai::Tensor log_probs(ai::TensorShape({kBatch, 2}), -1.0f);
        log_probs.data()[0] = -16777216.0f;  // -(2^24)
        const ai::IntTensor targets(ai::TensorShape({kBatch}), std::int32_t{0});

        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        const float sum_loss = nll_sum.forward(log_probs, targets);
        const float mean_loss = nll_mean.forward(log_probs, targets);
        AI_CHECK_MSG(ai::test::approx_equal(sum_loss, 16787215.0f, 0.5f, 0.0f),
                     "NLLLoss Sum must accumulate in double without float32 cancellation");
        AI_CHECK_MSG(ai::test::approx_equal(mean_loss, 1678.7215f, 1e-3f, 0.0f),
                     "NLLLoss Mean must accumulate in double without float32 cancellation");

        ai::Tensor pred(ai::TensorShape({kBatch, 1}), 1.0f);
        pred.data()[0] = 4096.0f;  // 4096^2 = 2^24
        const ai::Tensor mse_targets(ai::TensorShape({kBatch, 1}), 0.0f);

        ai::MSELoss mse_sum(ai::Reduction::Sum);
        ai::MSELoss mse_mean(ai::Reduction::Mean);
        const float mse_sum_loss = mse_sum.forward(pred, mse_targets);
        const float mse_mean_loss = mse_mean.forward(pred, mse_targets);
        AI_CHECK_MSG(ai::test::approx_equal(mse_sum_loss, 16787215.0f, 0.5f, 0.0f),
                     "MSELoss Sum must accumulate in double without float32 cancellation");
        AI_CHECK_MSG(ai::test::approx_equal(mse_mean_loss, 1678.7215f, 1e-3f, 0.0f),
                     "MSELoss Mean must accumulate in double without float32 cancellation");
    }

    // 2. Documented NaN / +/-Inf propagation policy.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();

        ai::NLLLoss nll(ai::Reduction::Mean);
        ai::Tensor lp(
            ai::TensorShape({2, 3}),
            std::vector<float>{-1.0f, nan, -2.0f, -0.5f, -1.5f, -2.5f});
        const ai::IntTensor t_unselected(ai::TensorShape({2}), std::vector<std::int32_t>{0, 1});
        AI_CHECK_MSG(std::isfinite(nll.forward(lp, t_unselected)),
                     "NLLLoss with NaN in unselected column must remain finite");

        const ai::IntTensor t_selected(ai::TensorShape({2}), std::vector<std::int32_t>{1, 0});
        AI_CHECK_MSG(std::isnan(nll.forward(lp, t_selected)),
                     "NLLLoss with NaN at selected target must propagate NaN");

        lp.data()[1] = -inf;
        AI_CHECK_MSG(std::isinf(nll.forward(lp, t_selected)) && nll.forward(lp, t_selected) > 0.0f,
                     "NLLLoss with -Inf at selected target must propagate +Inf");

        ai::CrossEntropyLoss ce(ai::Reduction::Mean);
        ai::Tensor ce_logits(
            ai::TensorShape({2, 3}),
            std::vector<float>{1.0f, nan, -1.0f, 0.2f, 0.3f, 0.4f});
        AI_CHECK_MSG(std::isnan(ce.forward(ce_logits, t_unselected)),
                     "CrossEntropyLoss with NaN logit in row must propagate NaN");
        const ai::Tensor ce_grad = ce.backward();
        const auto ce_grad_mat = ce_grad.flatten_last_dim();
        for (Eigen::Index c = 0; c < 3; ++c) {
            AI_CHECK_MSG(std::isnan(ce_grad_mat(0, c)) && std::isfinite(ce_grad_mat(1, c)),
                         "CrossEntropyLoss NaN gradient must stay isolated to NaN row");
        }

        ce_logits.data()[1] = inf;
        AI_CHECK_MSG(std::isnan(ce.forward(ce_logits, t_unselected)),
                     "CrossEntropyLoss with +Inf logit must yield NaN via LogSoftmax Inf-Inf");

        ai::MSELoss mse(ai::Reduction::Mean);
        ai::Tensor mse_p(ai::TensorShape({1, 2}), std::vector<float>{nan, 1.0f});
        const ai::Tensor mse_t(ai::TensorShape({1, 2}), 0.0f);
        AI_CHECK_MSG(std::isnan(mse.forward(mse_p, mse_t)),
                     "MSELoss with NaN prediction must propagate NaN");
        AI_CHECK_MSG(std::isnan(mse.backward().data()[0]),
                     "MSELoss backward with NaN prediction must propagate NaN");

        mse_p.data()[0] = -inf;
        AI_CHECK_MSG(std::isinf(mse.forward(mse_p, mse_t)) && mse.forward(mse_p, mse_t) > 0.0f,
                     "MSELoss with +/-Inf must propagate +Inf");
    }
}

void test_dynamic_shape_transitions() {
    ai::NLLLoss nll;
    ai::CrossEntropyLoss ce;
    ai::MSELoss mse;

    const std::vector<ai::TensorShape> steps = {
        ai::TensorShape({1, 4}),
        ai::TensorShape({3, 2}),
        ai::TensorShape({2, 5}),
        ai::TensorShape({1, 1}),
        ai::TensorShape({2, 3, 4}),
        ai::TensorShape({2, 2, 1, 3})};

    for (const ai::TensorShape& s : steps) {
        const std::size_t classes = s[s.rank() - 1];
        const ai::TensorShape lead_shape = [&]() {
            std::vector<std::size_t> dims;
            for (std::size_t a = 0; a + 1 < s.rank(); ++a) {
                dims.push_back(s[a]);
            }
            return ai::TensorShape(dims);
        }();

        const ai::Tensor x(s, 0.25f);
        const ai::Tensor log_probs(s, -std::log(static_cast<float>(classes)));
        const ai::Tensor mse_targets(s, -0.5f);
        ai::IntTensor cls_targets(lead_shape);
        for (std::size_t i = 0; i < cls_targets.numel(); ++i) {
            cls_targets.data()[i] = static_cast<std::int32_t>(i % classes);
        }

        static_cast<void>(nll.forward(log_probs, cls_targets));
        const ai::Tensor g_nll = nll.backward();
        AI_CHECK_MSG(g_nll.shape() == s, "NLLLoss dynamic backward shape mismatch");

        static_cast<void>(ce.forward(x, cls_targets));
        const ai::Tensor g_ce = ce.backward();
        AI_CHECK_MSG(g_ce.shape() == s, "CrossEntropyLoss dynamic backward shape mismatch");

        static_cast<void>(mse.forward(x, mse_targets));
        const ai::Tensor g_mse = mse.backward();
        AI_CHECK_MSG(g_mse.shape() == s, "MSELoss dynamic backward shape mismatch");
    }

    // Verify non-contiguous N-D inputs match contiguous computation.
    const ai::Tensor x3_base(
        ai::TensorShape({2, 3, 4}),
        std::vector<float>{
             0.2f, -0.5f,  1.1f, -0.3f,  0.8f,  0.1f, -0.9f,  0.4f,
            -0.4f,  0.7f,  0.0f,  1.2f, -1.1f,  0.3f,  0.6f, -0.2f,
             0.5f, -0.8f,  0.9f,  0.2f, -0.6f,  1.0f, -0.1f,  0.7f});
    const ai::IntTensor t2_base(
        ai::TensorShape({2, 3}),
        std::vector<std::int32_t>{1, 2, 0, 3, 1, 2});
    const ai::Tensor x3_perm = x3_base.permute({1, 0, 2});
    const ai::IntTensor t2_perm = t2_base.permute({1, 0});
    AI_CHECK_MSG(!x3_perm.is_contiguous() && !t2_perm.is_contiguous(),
                 "Permuted tensors must be non-contiguous");

    const float l_perm = ce.forward(x3_perm, t2_perm);
    const ai::Tensor g_perm = ce.backward();
    const float l_contig = ce.forward(x3_perm.contiguous(), t2_perm.contiguous());
    const ai::Tensor g_contig = ce.backward();
    AI_CHECK_MSG(ai::test::approx_equal(l_perm, l_contig, 1e-6f, 1e-6f),
                 "Non-contiguous 3D CrossEntropyLoss forward must match contiguous");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(g_perm, g_contig, 1e-6f, 0.0f),
                 "Non-contiguous 3D CrossEntropyLoss backward must match contiguous");
}

template <typename LossT>
void check_classification_error_handling() {
    const auto bad_reduction = static_cast<ai::Reduction>(99);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { LossT bad(bad_reduction); },
        "Invalid Reduction enum must throw std::invalid_argument");

    LossT loss(ai::Reduction::Mean);

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(loss.backward()); },
        "backward() before forward() must throw std::logic_error");

    const ai::IntTensor valid_targets(ai::TensorShape({2}), std::vector<std::int32_t>{0, 1});

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(loss.forward(ai::Tensor{}, ai::IntTensor{})); },
        "forward() with empty tensors must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(loss.forward(ai::Tensor(ai::TensorShape({3}), 0.0f), valid_targets));
        },
        "forward() with rank < 2 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(loss.forward(
                ai::Tensor(ai::TensorShape({2, 3}), 0.0f),
                ai::IntTensor(ai::TensorShape({2, 1}), std::vector<std::int32_t>{0, 1})));
        },
        "forward() with rank-mismatched targets must throw std::invalid_argument");

    const ai::IntTensor wrong_size_targets(ai::TensorShape({3}), std::vector<std::int32_t>{0, 1, 0});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                loss.forward(ai::Tensor(ai::TensorShape({2, 3}), 0.0f), wrong_size_targets));
        },
        "forward() with targets leading dim != logits leading dim must throw std::invalid_argument");

    const ai::IntTensor neg_targets(ai::TensorShape({2}), std::vector<std::int32_t>{0, -1});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(loss.forward(ai::Tensor(ai::TensorShape({2, 3}), 0.0f), neg_targets));
        },
        "forward() with negative target index must throw std::invalid_argument");

    const ai::IntTensor oob_targets(ai::TensorShape({2}), std::vector<std::int32_t>{0, 3});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(loss.forward(ai::Tensor(ai::TensorShape({2, 3}), 0.0f), oob_targets));
        },
        "forward() with target index >= C must throw std::invalid_argument");

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(loss.backward()); },
        "backward() after failed forward() must still throw std::logic_error");

    // Valid forward followed by failed forward with different tensor shape & invalid targets.
    const ai::Tensor valid_x(
        ai::TensorShape({2, 3}),
        std::vector<float>{-1.0f, -0.5f, -2.0f, -0.8f, -1.2f, -0.3f});
    static_cast<void>(loss.forward(valid_x, valid_targets));
    const ai::Tensor expected_grad = loss.backward();

    const ai::IntTensor bad_new_targets(ai::TensorShape({3}), std::vector<std::int32_t>{0, 1, 4});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                loss.forward(ai::Tensor(ai::TensorShape({3, 4}), 1.0f), bad_new_targets));
        },
        "invalid forward() after valid forward() must throw std::invalid_argument");

    const ai::Tensor survived_grad = loss.backward();
    AI_CHECK_MSG(survived_grad.shape() == ai::TensorShape({2, 3}),
                 "cached state shape must survive failed forward()");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(survived_grad, expected_grad, 1e-6f, 0.0f),
                 "cached gradient must survive failed forward()");
}

void test_error_handling() {
    check_classification_error_handling<ai::NLLLoss>();
    check_classification_error_handling<ai::CrossEntropyLoss>();

    const auto bad_reduction = static_cast<ai::Reduction>(255);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::MSELoss bad(bad_reduction); },
        "MSELoss with invalid Reduction enum must throw std::invalid_argument");

    ai::MSELoss mse(ai::Reduction::Mean);
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(mse.backward()); },
        "MSELoss::backward() before forward() must throw std::logic_error");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(mse.forward(ai::Tensor{}, ai::Tensor{})); },
        "MSELoss::forward() with empty tensors must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(mse.forward(
                ai::Tensor(ai::TensorShape({2, 3}), 0.0f),
                ai::Tensor(ai::TensorShape({3, 3}), 0.0f)));
        },
        "MSELoss::forward() row mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(mse.forward(
                ai::Tensor(ai::TensorShape({2, 3}), 0.0f),
                ai::Tensor(ai::TensorShape({2, 4}), 0.0f)));
        },
        "MSELoss::forward() col mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(mse.forward(
                ai::Tensor(ai::TensorShape({2, 3}), 0.0f),
                ai::Tensor{}));
        },
        "MSELoss::forward() empty target mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(mse.forward(
                ai::Tensor(ai::TensorShape({2, 2}), 0.0f),
                ai::Tensor(ai::TensorShape({1, 2, 2}), 0.0f)));
        },
        "MSELoss::forward() rank mismatch must throw std::invalid_argument");

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(mse.backward()); },
        "MSELoss::backward() after failed forward() must still throw std::logic_error");

    const ai::Tensor pred(ai::TensorShape({2, 2}), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    const ai::Tensor target(ai::TensorShape({2, 2}), std::vector<float>{0.5f, 1.0f, 2.5f, 3.0f});
    static_cast<void>(mse.forward(pred, target));
    const ai::Tensor expected_grad = mse.backward();

    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(mse.forward(
                ai::Tensor(ai::TensorShape({3, 2}), 1.0f),
                ai::Tensor(ai::TensorShape({2, 2}), 1.0f)));
        },
        "MSELoss invalid forward() after valid forward() must throw std::invalid_argument");

    const ai::Tensor survived_grad = mse.backward();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(survived_grad, expected_grad, 1e-6f, 0.0f),
                 "MSELoss cached gradient must survive failed forward()");
}

template <typename LossT, typename TargetT>
void check_loss_finite_diff(ai::Tensor x,
                            const TargetT& targets,
                            ai::Reduction reduction,
                            const char* label) {
    constexpr float kEps = 1e-3f;
    // Reduction::Sum accumulates loss ~5-10 in float32, where 1 ULP / (2 * eps) is ~2.4e-4 - 5e-4.
    const float abs_tol = (reduction == ai::Reduction::Sum) ? 6e-4f : 1e-4f;
    constexpr float kRelTol = 1e-3f;

    LossT loss(reduction);
    static_cast<void>(loss.forward(x, targets));
    const ai::Tensor analytic_dx = loss.backward();
    AI_CHECK_MSG(analytic_dx.shape() == x.shape(), label);

    ai::test::check_finite_diff(
        x,
        analytic_dx,
        [&]() {
            LossT probe(reduction);
            return probe.forward(x, targets);
        },
        kEps,
        abs_tol,
        kRelTol,
        label);
}

void test_finite_difference_gradients() {
    const ai::Tensor x_single(
        ai::TensorShape({1, 4}), std::vector<float>{-0.70f, 0.35f, -1.25f, 0.90f});
    const ai::IntTensor t_single(ai::TensorShape({1}), std::vector<std::int32_t>{2});

    const ai::Tensor x_batch(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            -0.80f,  0.45f, -1.10f,  0.20f,
             0.55f, -0.95f,  0.15f, -0.35f,
            -1.20f,  0.70f,  0.00f, -0.60f});
    const ai::IntTensor t_batch(ai::TensorShape({3}), std::vector<std::int32_t>{1, 3, 0});

    const ai::Tensor x_3d(
        ai::TensorShape({2, 3, 4}),
        std::vector<float>{
            -0.80f,  0.45f, -1.10f,  0.20f,
             0.55f, -0.95f,  0.15f, -0.35f,
            -1.20f,  0.70f,  0.00f, -0.60f,
             0.30f, -0.50f,  0.85f, -0.15f,
            -0.40f,  0.90f, -0.75f,  0.25f,
             0.65f, -0.10f,  0.50f, -0.90f});
    const ai::IntTensor t_3d(
        ai::TensorShape({2, 3}),
        std::vector<std::int32_t>{1, 3, 0, 2, 1, 3});

    const ai::Tensor mse_t_single(
        ai::TensorShape({1, 4}), std::vector<float>{-0.20f, 0.80f, -0.50f, 0.10f});
    const ai::Tensor mse_t_batch(
        ai::TensorShape({3, 4}),
        std::vector<float>{
             0.10f, -0.30f,  0.40f, -0.50f,
            -0.25f,  0.60f, -0.15f,  0.30f,
             0.75f, -0.40f,  0.20f, -0.10f});
    const ai::Tensor mse_t_3d =
        ai::Tensor(ai::TensorShape({2, 3, 4}), 0.15f);

    for (ai::Reduction red : {ai::Reduction::Mean, ai::Reduction::Sum}) {
        check_loss_finite_diff<ai::NLLLoss>(
            x_single, t_single, red, "NLLLoss finite-diff mismatch (B=1)");
        check_loss_finite_diff<ai::NLLLoss>(
            x_batch, t_batch, red, "NLLLoss finite-diff mismatch (B>1)");
        check_loss_finite_diff<ai::NLLLoss>(
            x_3d, t_3d, red, "NLLLoss finite-diff mismatch (3D)");

        check_loss_finite_diff<ai::CrossEntropyLoss>(
            x_single, t_single, red, "CrossEntropyLoss finite-diff mismatch (B=1)");
        check_loss_finite_diff<ai::CrossEntropyLoss>(
            x_batch, t_batch, red, "CrossEntropyLoss finite-diff mismatch (B>1)");
        check_loss_finite_diff<ai::CrossEntropyLoss>(
            x_3d, t_3d, red, "CrossEntropyLoss finite-diff mismatch (3D)");

        check_loss_finite_diff<ai::MSELoss>(
            x_single, mse_t_single, red, "MSELoss finite-diff mismatch (B=1)");
        check_loss_finite_diff<ai::MSELoss>(
            x_batch, mse_t_batch, red, "MSELoss finite-diff mismatch (B>1)");
        check_loss_finite_diff<ai::MSELoss>(
            x_3d, mse_t_3d, red, "MSELoss finite-diff mismatch (3D)");
    }
}

template <typename HiddenActivationT, typename... ActArgs>
void run_sequential_ce_finite_diff(const ai::TensorShape& input_shape,
                                   const ai::IntTensor& targets,
                                   ActArgs&&... act_args) {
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
    params[0]->data.copy_from(ai::Tensor(
        ai::TensorShape({kHidden, kIn}),
        std::vector<float>{
             0.60f, -0.40f,  0.35f,
            -0.50f,  0.70f,  0.25f,
             0.30f,  0.55f, -0.65f,
            -0.45f, -0.35f,  0.80f}));
    params[1]->data.copy_from(
        ai::Tensor(ai::TensorShape({kHidden}), std::vector<float>{0.40f, -0.35f, 0.30f, -0.25f}));
    params[2]->data.copy_from(ai::Tensor(
        ai::TensorShape({kClasses, kHidden}),
        std::vector<float>{
             0.50f, -0.30f,  0.40f,  0.20f,
            -0.25f,  0.60f, -0.35f,  0.45f,
             0.35f,  0.25f,  0.55f, -0.50f}));
    params[3]->data.copy_from(
        ai::Tensor(ai::TensorShape({kClasses}), std::vector<float>{-0.20f, 0.15f, 0.35f}));

    ai::Tensor x(input_shape);
    const std::vector<float> x_vals = {
        0.65f, -0.40f,  0.30f,
       -0.55f,  0.75f, -0.25f,
        0.45f,  0.35f, -0.60f,
       -0.50f,  0.65f,  0.20f};
    for (std::size_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = x_vals[i % x_vals.size()];
    }

    if constexpr (std::is_same_v<HiddenActivationT, ai::ReLU>) {
        const ai::Tensor hidden_pre = fc1.forward(x);
        for (std::size_t i = 0; i < hidden_pre.numel(); ++i) {
            AI_CHECK_MSG(std::abs(hidden_pre.data()[i]) > 0.05f,
                         "test setup requires ReLU pre-activations away from 0");
        }
    }

    net.zero_grad();
    const ai::Tensor logits = net.forward(x);
    static_cast<void>(ce.forward(logits, targets));
    const ai::Tensor d_logits = ce.backward();
    const ai::Tensor analytic_dx = net.backward(d_logits);

    const ai::Tensor analytic_dw1 = fc1.weight().grad.clone();
    const ai::Tensor analytic_db1 = fc1.bias().grad.clone();
    const ai::Tensor analytic_dw2 = fc2.weight().grad.clone();
    const ai::Tensor analytic_db2 = fc2.bias().grad.clone();

    auto eval_ce = [&]() { return ce.forward(net.forward(x), targets); };

    ai::test::check_finite_diff(
        x, analytic_dx, eval_ce, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for dX");
    ai::test::check_finite_diff(
        params[0]->data, analytic_dw1, eval_ce, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for W1");
    ai::test::check_finite_diff(
        params[1]->data, analytic_db1, eval_ce, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for b1");
    ai::test::check_finite_diff(
        params[2]->data, analytic_dw2, eval_ce, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for W2");
    ai::test::check_finite_diff(
        params[3]->data, analytic_db2, eval_ce, kEps, kAbsTol, kRelTol,
        "Sequential + CrossEntropyLoss finite-diff mismatch for b2");
}

void test_end_to_end_sequential_integration() {
    const ai::IntTensor targets_2d(ai::TensorShape({3}), std::vector<std::int32_t>{1, 2, 0});
    const ai::IntTensor targets_3d(ai::TensorShape({2, 2}), std::vector<std::int32_t>{1, 2, 0, 1});
    run_sequential_ce_finite_diff<ai::ReLU>(ai::TensorShape({3, 3}), targets_2d);
    run_sequential_ce_finite_diff<ai::GELU>(
        ai::TensorShape({2, 2, 3}), targets_3d, ai::GeluApproximation::Exact);

    // Synthetic gradient-descent loop with MSELoss: loss must decrease monotonically.
    {
        ai::Sequential net;
        net.add<ai::Linear>(3, 5, ai::InitStrategy::He, 42U, true);
        net.add<ai::Tanh>();
        net.add<ai::Linear>(5, 2, ai::InitStrategy::Xavier, 43U, true);
        ai::MSELoss mse(ai::Reduction::Mean);

        const ai::Tensor x(
            ai::TensorShape({4, 3}),
            std::vector<float>{
                 1.0f, -0.5f, 0.2f,
                -0.8f,  1.2f, -0.4f,
                 0.3f,  0.7f, 1.1f,
                -1.1f, -0.2f, 0.9f});
        const ai::Tensor targets(
            ai::TensorShape({4, 2}),
            std::vector<float>{1.5f, -0.5f, -1.0f, 1.0f, 0.5f, 0.5f, -0.5f, -1.5f});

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
            static_cast<void>(net.backward(mse.backward()));
            for (ai::Parameter* param : net.parameters()) {
                const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
                Eigen::Map<Eigen::ArrayXf>(param->data.data(), n) -=
                    kLr * Eigen::Map<const Eigen::ArrayXf>(param->grad.data(), n);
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

        const ai::Tensor x(
            ai::TensorShape({4, 3}),
            std::vector<float>{
                 1.2f, -0.8f,  0.1f,
                -1.0f,  1.1f, -0.3f,
                 0.2f, -0.4f,  1.4f,
                 0.9f,  0.6f, -0.7f});
        const ai::IntTensor targets(ai::TensorShape({4}), std::vector<std::int32_t>{0, 1, 2, 0});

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
            static_cast<void>(net.backward(ce.backward()));
            for (ai::Parameter* param : net.parameters()) {
                const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
                Eigen::Map<Eigen::ArrayXf>(param->data.data(), n) -=
                    kLr * Eigen::Map<const Eigen::ArrayXf>(param->grad.data(), n);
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
        AI_CHECK_MSG(nll_masked.ignore_index() == std::optional<std::int32_t>{-100},
                     "NLLLoss ignore_index accessor mismatch");

        const ai::Tensor lp(
            ai::TensorShape({4, 3}),
            std::vector<float>{
                -0.5f, -1.2f, -2.0f,
                -3.0f, -0.2f, -1.8f,
                -0.9f, -1.1f, -0.4f,
                -1.5f, -0.7f, -2.2f});
        const ai::IntTensor targets(
            ai::TensorShape({4}), std::vector<std::int32_t>{1, -100, 2, -100});

        const ai::Tensor lp_sub(
            ai::TensorShape({2, 3}),
            std::vector<float>{-0.5f, -1.2f, -2.0f, -0.9f, -1.1f, -0.4f});
        const ai::IntTensor targets_sub(ai::TensorShape({2}), std::vector<std::int32_t>{1, 2});

        const float loss_masked = nll_masked.forward(lp, targets);
        const float loss_sub = nll_sub.forward(lp_sub, targets_sub);
        AI_CHECK_MSG(ai::test::approx_equal(loss_masked, loss_sub, 1e-6f, 1e-6f),
                     "NLLLoss masked Mean must match unmasked sub-batch Mean");

        const ai::Tensor g_masked = nll_masked.backward();
        const ai::Tensor g_sub = nll_sub.backward();
        const auto gm = g_masked.flatten_last_dim();
        const auto gs = g_sub.flatten_last_dim();
        AI_CHECK_MSG(gm.row(0).isApprox(gs.row(0), 1e-6f), "NLLLoss active row 0 grad");
        AI_CHECK_MSG(gm.row(1).isZero(0.0f), "NLLLoss ignored row 1 must have zero grad");
        AI_CHECK_MSG(gm.row(2).isApprox(gs.row(1), 1e-6f), "NLLLoss active row 2 grad");
        AI_CHECK_MSG(gm.row(3).isZero(0.0f), "NLLLoss ignored row 3 must have zero grad");

        // 100%-ignored batch -> loss 0, grad 0, no NaN under Mean and Sum.
        const ai::IntTensor all_ignored(ai::TensorShape({4}), std::int32_t{-100});
        AI_CHECK_MSG(nll_masked.forward(lp, all_ignored) == 0.0f,
                     "NLLLoss 100%-ignored Mean must return 0.0f");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         nll_masked.backward(), ai::Tensor(ai::TensorShape({4, 3}), 0.0f), 0.0f, 0.0f),
                     "NLLLoss 100%-ignored Mean backward must be all zeros");

        ai::NLLLoss nll_sum_masked(ai::Reduction::Sum, -100);
        AI_CHECK_MSG(nll_sum_masked.forward(lp, all_ignored) == 0.0f,
                     "NLLLoss 100%-ignored Sum must return 0.0f");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         nll_sum_masked.backward(), ai::Tensor(ai::TensorShape({4, 3}), 0.0f), 0.0f, 0.0f),
                     "NLLLoss 100%-ignored Sum backward must be all zeros");
    }

    // 2. CrossEntropyLoss with ignore_index + label_smoothing (2D and 3D):
    {
        ai::CrossEntropyLoss ce_smooth(ai::Reduction::Mean, -1, 0.1f);
        ai::CrossEntropyLoss ce_smooth_sub(ai::Reduction::Mean, std::nullopt, 0.1f);
        AI_CHECK_MSG(ce_smooth.ignore_index() == std::optional<std::int32_t>{-1},
                     "CrossEntropyLoss ignore_index accessor mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ce_smooth.label_smoothing(), 0.1f, 1e-7f, 1e-6f),
                     "CrossEntropyLoss label_smoothing accessor mismatch");

        ai::Tensor logits(
            ai::TensorShape({3, 4}),
            std::vector<float>{
                 1.2f, -0.3f,  0.5f, -1.1f,
                -0.8f,  2.1f,  0.0f,  0.4f,
                 0.3f,  0.7f, -1.5f,  1.9f});
        const ai::IntTensor targets(ai::TensorShape({3}), std::vector<std::int32_t>{0, -1, 3});

        const ai::Tensor logits_sub(
            ai::TensorShape({2, 4}),
            std::vector<float>{
                1.2f, -0.3f,  0.5f, -1.1f,
                0.3f,  0.7f, -1.5f,  1.9f});
        const ai::IntTensor targets_sub(ai::TensorShape({2}), std::vector<std::int32_t>{0, 3});

        const float l_masked = ce_smooth.forward(logits, targets);
        const float l_sub = ce_smooth_sub.forward(logits_sub, targets_sub);
        AI_CHECK_MSG(ai::test::approx_equal(l_masked, l_sub, 1e-6f, 1e-6f),
                     "CrossEntropyLoss masked + smoothed Mean must match unmasked sub-batch");

        const ai::Tensor dx_masked = ce_smooth.backward();
        const ai::Tensor dx_sub = ce_smooth_sub.backward();
        const auto dxm = dx_masked.flatten_last_dim();
        const auto dxs = dx_sub.flatten_last_dim();
        AI_CHECK_MSG(dxm.row(0).isApprox(dxs.row(0), 1e-6f), "CE smoothed active row 0");
        AI_CHECK_MSG(dxm.row(1).isZero(0.0f), "CE smoothed ignored row 1 must be zero");
        AI_CHECK_MSG(dxm.row(2).isApprox(dxs.row(1), 1e-6f), "CE smoothed active row 2");

        ai::test::check_finite_diff(
            logits,
            dx_masked,
            [&]() { return ce_smooth.forward(logits, targets); },
            1e-3f,
            1e-4f,
            1e-3f,
            "CrossEntropyLoss(ignore_index + label_smoothing) finite-difference mismatch");

        // Sum reduction finite-difference check on 3D (B, T, C) with ignore_index + label_smoothing
        ai::Tensor logits_3d(
            ai::TensorShape({2, 2, 3}),
            std::vector<float>{
                 1.2f, -0.3f,  0.5f,
                -0.8f,  2.1f,  0.0f,
                 0.3f,  0.7f, -1.5f,
                -0.4f,  1.1f,  0.2f});
        const ai::IntTensor targets_3d(
            ai::TensorShape({2, 2}), std::vector<std::int32_t>{0, -1, 2, 1});
        ai::CrossEntropyLoss ce_sum_smooth(ai::Reduction::Sum, -1, 0.2f);
        static_cast<void>(ce_sum_smooth.forward(logits_3d, targets_3d));
        const ai::Tensor dx_sum = ce_sum_smooth.backward();
        const auto dx_sum_flat = dx_sum.flatten_last_dim();
        AI_CHECK_MSG(dx_sum_flat.row(1).isZero(0.0f), "CE Sum ignored 3D position must be zero");

        ai::test::check_finite_diff(
            logits_3d,
            dx_sum,
            [&]() { return ce_sum_smooth.forward(logits_3d, targets_3d); },
            1e-3f,
            2e-4f,
            1e-3f,
            "CrossEntropyLoss Sum 3D (ignore_index + label_smoothing) finite-diff mismatch");

        // 100%-ignored batch with label_smoothing > 0 -> 0.0f and zero grad without NaN.
        const ai::IntTensor all_ignored(ai::TensorShape({3}), std::int32_t{-1});
        AI_CHECK_MSG(ce_smooth.forward(logits, all_ignored) == 0.0f,
                     "CE smoothed 100%-ignored Mean must return 0.0f");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         ce_smooth.backward(), ai::Tensor(ai::TensorShape({3, 4}), 0.0f), 0.0f, 0.0f),
                     "CE smoothed 100%-ignored Mean backward must be all zeros");

        // C = 1 with label_smoothing > 0 -> 0.0f and zero grad.
        const ai::Tensor c1_logits(ai::TensorShape({2, 1}), std::vector<float>{2.0f, -3.0f});
        const ai::IntTensor c1_targets(ai::TensorShape({2}), std::vector<std::int32_t>{0, 0});
        AI_CHECK_MSG(ce_smooth.forward(c1_logits, c1_targets) == 0.0f,
                     "CE smoothed C=1 loss must be 0.0f");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         ce_smooth.backward(), ai::Tensor(ai::TensorShape({2, 1}), 0.0f), 0.0f, 0.0f),
                     "CE smoothed C=1 backward must be 0.0f");
    }

    // 3. Invalid label_smoothing and invalid non-ignored target state preservation.
    {
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        ai::test::expect_throws<std::invalid_argument>(
            []() { ai::CrossEntropyLoss ce(ai::Reduction::Mean, std::nullopt, -0.01f); },
            "negative label_smoothing must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            []() { ai::CrossEntropyLoss ce(ai::Reduction::Mean, std::nullopt, 1.0f); },
            "label_smoothing == 1.0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::CrossEntropyLoss ce(ai::Reduction::Mean, std::nullopt, nan_val); },
            "NaN label_smoothing must throw std::invalid_argument");

        ai::CrossEntropyLoss ce(ai::Reduction::Mean, -100, 0.1f);
        const ai::Tensor valid_logits(
            ai::TensorShape({2, 2}), std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f});
        const ai::IntTensor valid_targets(
            ai::TensorShape({2}), std::vector<std::int32_t>{0, -100});
        const float expected_loss = ce.forward(valid_logits, valid_targets);
        const ai::Tensor expected_grad = ce.backward();

        const ai::IntTensor bad_targets(ai::TensorShape({2}), std::vector<std::int32_t>{-100, 2});
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ce.forward(valid_logits, bad_targets)); },
            "non-ignored out-of-range target must throw std::invalid_argument");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(ce.backward(), expected_grad, 1e-6f, 0.0f),
                     "failed forward() must preserve prior CrossEntropyLoss state");
        static_cast<void>(expected_loss);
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
