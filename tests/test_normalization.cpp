#include "ai/normalization.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::BatchNorm2D>,
              "ai::BatchNorm2D must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::BatchNorm2D>,
              "ai::BatchNorm2D must not be copy-constructible");
static_assert(!std::is_move_constructible_v<ai::BatchNorm2D>,
              "ai::BatchNorm2D must not be move-constructible");

ai::Tensor make_patterned_nchw(const ai::TensorShape& shape, float scale, float offset) {
    ai::Tensor t(shape);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        const int v = static_cast<int>(i % 11) - 5;
        t.data()[i] = offset + scale * static_cast<float>(v);
    }
    return t;
}

void test_init_and_discovery() {
    ai::BatchNorm2D bn(4, 1e-4f, 0.2f);
    AI_CHECK_MSG(bn.num_features() == 4, "num_features mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(bn.eps(), 1e-4f, 0.0f), "eps mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(bn.momentum(), 0.2f, 0.0f), "momentum mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     bn.gamma().data, ai::Tensor(ai::TensorShape({4}), 1.0f), 0.0f, 0.0f),
                 "gamma must initialize to 1");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     bn.beta().data, ai::Tensor(ai::TensorShape({4}), 0.0f), 0.0f, 0.0f),
                 "beta must initialize to 0");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     bn.running_mean(), ai::Tensor(ai::TensorShape({4}), 0.0f), 0.0f, 0.0f),
                 "running_mean must initialize to 0");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     bn.running_var(), ai::Tensor(ai::TensorShape({4}), 1.0f), 0.0f, 0.0f),
                 "running_var must initialize to 1");

    const auto np = bn.named_parameters();
    const auto nb = bn.named_buffers();
    AI_CHECK_MSG(np.size() == 2 && np[0].first == "gamma" && np[1].first == "beta",
                 "named_parameters mismatch");
    AI_CHECK_MSG(nb.size() == 2 && nb[0].first == "running_mean" && nb[1].first == "running_var",
                 "named_buffers mismatch");
    AI_CHECK_MSG(bn.parameters().size() == 2 && bn.buffers().size() == 2,
                 "parameters()/buffers() count mismatch");
}

void test_train_eval_running_stats_and_stability() {
    ai::BatchNorm2D bn(2, 1e-5f, 0.1f);
    // NCHW layout (B=2, C=2, H=1, W=2):
    //   channel 0 -> {10000, 10002, 10004, 10006}
    //   channel 1 -> {-1, 1, 3, 5}
    // Large constant offset on channel 0 tests two-pass double-precision variance stability.
    const ai::Tensor x(ai::TensorShape({2, 2, 1, 2}),
                       {10000.0f, 10002.0f, -1.0f, 1.0f, 10004.0f, 10006.0f, 3.0f, 5.0f});
    const ai::Tensor y = bn.forward(x);

    // Channel 0 values {10000, 10002, 10004, 10006}: mean = 10003, biased var = 5, unbiased var = 20/3.
    const double expected_unbiased_var = 20.0 / 3.0;
    const double expected_rm0 = 0.9 * 0.0 + 0.1 * 10003.0;
    const double expected_rv0 = 0.9 * 1.0 + 0.1 * expected_unbiased_var;
    const double expected_rm1 = 0.9 * 0.0 + 0.1 * 2.0;
    const double expected_rv1 = 0.9 * 1.0 + 0.1 * expected_unbiased_var;

    AI_CHECK_MSG(ai::test::approx_equal(
                     bn.running_mean().data()[0], static_cast<float>(expected_rm0), 1e-3f),
                 "running_mean ch0 mismatch");
    AI_CHECK_MSG(
        ai::test::approx_equal(bn.running_var().data()[0], static_cast<float>(expected_rv0), 1e-4f),
        "running_var ch0 unbiased update mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(
                     bn.running_mean().data()[1], static_cast<float>(expected_rm1), 1e-5f),
                 "running_mean ch1 mismatch");
    AI_CHECK_MSG(
        ai::test::approx_equal(bn.running_var().data()[1], static_cast<float>(expected_rv1), 1e-5f),
        "running_var ch1 unbiased update mismatch");

    // Verify normalized output has zero mean and unit variance per channel (with gamma=1, beta=0).
    for (std::size_t c = 0; c < 2; ++c) {
        double sum = 0.0;
        for (std::size_t b = 0; b < 2; ++b) {
            for (std::size_t w = 0; w < 2; ++w) {
                sum += static_cast<double>(y.at({b, c, 0, w}));
            }
        }
        const double mean = sum / 4.0;
        double var_sum = 0.0;
        for (std::size_t b = 0; b < 2; ++b) {
            for (std::size_t w = 0; w < 2; ++w) {
                const double d = static_cast<double>(y.at({b, c, 0, w})) - mean;
                var_sum += d * d;
            }
        }
        AI_CHECK_MSG(std::abs(mean) < 1e-4, "BatchNorm2D output mean must be 0");
        AI_CHECK_MSG(std::abs(var_sum / 4.0 - 1.0) < 1e-3, "BatchNorm2D output var must be ~1");
    }

    // Eval mode must allow M == 1 and never mutate running stats.
    bn.set_training(false);
    const ai::Tensor rm_before = bn.running_mean().clone();
    const ai::Tensor rv_before = bn.running_var().clone();
    const ai::Tensor x_eval(ai::TensorShape({1, 2, 1, 1}), {500.0f, 3.0f});
    const ai::Tensor y_eval = bn.forward(x_eval);
    AI_CHECK_MSG(y_eval.shape() == ai::TensorShape({1, 2, 1, 1}), "eval M==1 shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.running_mean(), rm_before, 0.0f, 0.0f),
                 "eval must not mutate running_mean");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.running_var(), rv_before, 0.0f, 0.0f),
                 "eval must not mutate running_var");

    // momentum = 0 keeps stats fixed; momentum = 1 replaces stats with latest batch.
    ai::BatchNorm2D bn_m0(1, 1e-5f, 0.0f);
    static_cast<void>(bn_m0.forward(ai::Tensor(ai::TensorShape({2, 1, 1, 1}), {10.0f, 12.0f})));
    AI_CHECK_MSG(ai::test::approx_equal(bn_m0.running_mean().data()[0], 0.0f, 0.0f),
                 "momentum=0 must keep running_mean unchanged");
    AI_CHECK_MSG(ai::test::approx_equal(bn_m0.running_var().data()[0], 1.0f, 0.0f),
                 "momentum=0 must keep running_var unchanged");

    ai::BatchNorm2D bn_m1(1, 1e-5f, 1.0f);
    static_cast<void>(bn_m1.forward(ai::Tensor(ai::TensorShape({2, 1, 1, 1}), {10.0f, 12.0f})));
    AI_CHECK_MSG(ai::test::approx_equal(bn_m1.running_mean().data()[0], 11.0f, 1e-5f),
                 "momentum=1 must set running_mean to batch mean");
    AI_CHECK_MSG(ai::test::approx_equal(bn_m1.running_var().data()[0], 2.0f, 1e-5f),
                 "momentum=1 must set running_var to unbiased batch var");
}

void test_finite_difference_train_and_eval() {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-3f;
    constexpr float kRelTol = 2e-3f;

    // Training mode finite-difference check on X, gamma, beta.
    {
        ai::BatchNorm2D bn(3, 1e-3f, 0.1f);
        auto params = bn.parameters();
        params[0]->data = ai::Tensor(ai::TensorShape({3}), {1.2f, -0.7f, 0.85f});
        params[1]->data = ai::Tensor(ai::TensorShape({3}), {0.3f, -0.4f, 0.15f});

        ai::Tensor x = make_patterned_nchw(ai::TensorShape({2, 3, 2, 3}), 0.25f, 0.1f);
        bn.zero_grad();
        const ai::Tensor y = bn.forward(x);
        const ai::Tensor up = make_patterned_nchw(y.shape(), 0.2f, -0.05f);
        const ai::Tensor dx = bn.backward(up);
        const ai::Tensor dgamma = bn.gamma().grad.clone();
        const ai::Tensor dbeta = bn.beta().grad.clone();

        ai::test::check_finite_diff(
            x,
            dx,
            [&]() { return ai::test::weighted_loss(bn.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "BatchNorm2D train dX finite-diff mismatch");
        ai::test::check_finite_diff(
            params[0]->data,
            dgamma,
            [&]() { return ai::test::weighted_loss(bn.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "BatchNorm2D train dgamma finite-diff mismatch");
        ai::test::check_finite_diff(
            params[1]->data,
            dbeta,
            [&]() { return ai::test::weighted_loss(bn.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "BatchNorm2D train dbeta finite-diff mismatch");
    }

    // Eval mode finite-difference check on X, gamma, beta with non-default running stats.
    {
        ai::BatchNorm2D bn(3, 1e-3f, 0.5f);
        auto params = bn.parameters();
        params[0]->data = ai::Tensor(ai::TensorShape({3}), {1.5f, -0.6f, 0.9f});
        params[1]->data = ai::Tensor(ai::TensorShape({3}), {-0.2f, 0.4f, 0.1f});
        // Populate running_mean / running_var via a training forward pass.
        static_cast<void>(
            bn.forward(make_patterned_nchw(ai::TensorShape({3, 3, 2, 2}), 0.4f, 0.5f)));

        bn.set_training(false);
        const ai::Tensor rm_saved = bn.running_mean().clone();
        const ai::Tensor rv_saved = bn.running_var().clone();

        ai::Tensor x = make_patterned_nchw(ai::TensorShape({2, 3, 2, 2}), 0.25f, -0.2f);
        bn.zero_grad();
        const ai::Tensor y = bn.forward(x);
        const ai::Tensor up = make_patterned_nchw(y.shape(), 0.2f, 0.05f);
        const ai::Tensor dx = bn.backward(up);
        const ai::Tensor dgamma = bn.gamma().grad.clone();
        const ai::Tensor dbeta = bn.beta().grad.clone();

        ai::test::check_finite_diff(
            x,
            dx,
            [&]() { return ai::test::weighted_loss(bn.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "BatchNorm2D eval dX finite-diff mismatch");
        ai::test::check_finite_diff(
            params[0]->data,
            dgamma,
            [&]() { return ai::test::weighted_loss(bn.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "BatchNorm2D eval dgamma finite-diff mismatch");
        ai::test::check_finite_diff(
            params[1]->data,
            dbeta,
            [&]() { return ai::test::weighted_loss(bn.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "BatchNorm2D eval dbeta finite-diff mismatch");

        AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.running_mean(), rm_saved, 0.0f, 0.0f),
                     "eval backward/checks must leave running_mean untouched");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.running_var(), rv_saved, 0.0f, 0.0f),
                     "eval backward/checks must leave running_var untouched");
    }
}

void test_checkpoint_round_trip() {
    ai::test::TempDirGuard tmp("bn");
    const auto ckpt_path = tmp.path() / "bn.aicp";

    ai::BatchNorm2D src(4, 1e-5f, 0.3f);
    src.parameters()[0]->data = ai::Tensor(ai::TensorShape({4}), {1.1f, 0.8f, -0.5f, 2.0f});
    src.parameters()[1]->data = ai::Tensor(ai::TensorShape({4}), {0.2f, -0.1f, 0.4f, -0.3f});
    static_cast<void>(src.forward(make_patterned_nchw(ai::TensorShape({3, 4, 2, 2}), 0.3f, 1.0f)));
    src.set_training(false);

    ai::io::save_checkpoint(ckpt_path, src);

    ai::BatchNorm2D dst(4, 1e-5f, 0.3f);
    ai::io::load_checkpoint(ckpt_path, dst);
    dst.set_training(false);

    AI_CHECK_MSG(ai::test::tensors_approx_equal(dst.gamma().data, src.gamma().data, 0.0f, 0.0f),
                 "checkpoint gamma mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dst.beta().data, src.beta().data, 0.0f, 0.0f),
                 "checkpoint beta mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dst.running_mean(), src.running_mean(), 0.0f, 0.0f),
                 "checkpoint running_mean must persist bitwise");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dst.running_var(), src.running_var(), 0.0f, 0.0f),
                 "checkpoint running_var must persist bitwise");

    const ai::Tensor probe = make_patterned_nchw(ai::TensorShape({2, 4, 3, 3}), 0.2f, -0.5f);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(src.forward(probe), dst.forward(probe), 0.0f, 0.0f),
                 "reloaded BatchNorm2D eval output must match bitwise");
}

void test_no_grad_mode_toggle_and_errors() {
    // Constructor validation.
    ai::test::expect_throws<std::invalid_argument>([]() { ai::BatchNorm2D(0); },
                                                   "num_features == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::BatchNorm2D(4, 0.0f); },
                                                   "eps == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::BatchNorm2D(4, std::numeric_limits<float>::quiet_NaN()); },
        "NaN eps must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::BatchNorm2D(4, 1e-5f, -0.1f); },
                                                   "momentum < 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::BatchNorm2D(4, 1e-5f, 1.1f); },
                                                   "momentum > 1 must throw");

    ai::BatchNorm2D bn(2);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(bn.forward(ai::Tensor(ai::TensorShape({1, 2, 1, 1}), 1.0f))); },
        "B*H*W == 1 in training mode must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(bn.forward(ai::Tensor(ai::TensorShape({2, 3, 2, 2}), 1.0f))); },
        "channel mismatch must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(bn.forward(ai::Tensor(ai::TensorShape({2, 2, 2}), 1.0f))); },
        "rank != 4 must throw");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(bn.backward(ai::Tensor(ai::TensorShape({2, 2, 2, 2}), 1.0f))); },
        "backward before forward must throw");

    // NoGradGuard in training mode still updates running stats, but skips backward cache.
    const ai::Tensor x = make_patterned_nchw(ai::TensorShape({2, 2, 2, 2}), 0.5f, 2.0f);
    {
        ai::NoGradGuard guard;
        static_cast<void>(bn.forward(x));
    }
    AI_CHECK_MSG(bn.running_mean().data()[0] != 0.0f,
                 "NoGradGuard in training mode must still update running_mean");
    ai::test::expect_throws<std::logic_error>([&]() { static_cast<void>(bn.backward(x)); },
                                              "backward after NoGradGuard-only forward must throw");

    // Mode toggle between forward (train) and backward must honor forward-time mode.
    ai::BatchNorm2D toggle_a(2, 1e-3f, 0.1f);
    ai::BatchNorm2D toggle_b(2, 1e-3f, 0.1f);
    const ai::Tensor up = make_patterned_nchw(x.shape(), 0.1f, 0.2f);
    static_cast<void>(toggle_a.forward(x));
    toggle_a.set_training(false);
    const ai::Tensor dx_a = toggle_a.backward(up);
    static_cast<void>(toggle_b.forward(x));
    const ai::Tensor dx_b = toggle_b.backward(up);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_a, dx_b, 0.0f, 0.0f),
                 "backward must honor the mode active during forward()");

    // Corrupted negative running_var in eval mode must throw std::logic_error.
    ai::BatchNorm2D corrupt(2);
    corrupt.buffers()[1]->data()[0] = -1.0f;
    corrupt.set_training(false);
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(corrupt.forward(x)); },
        "negative running_var in eval mode must throw std::logic_error");
}

void test_large_channels_eval_fold_and_nograd_cache_isolation() {
    // Exercise the reusable heap inv_std scratch fallback (C > 64).
    constexpr std::size_t kChannels = 80;
    ai::BatchNorm2D bn(kChannels, 1e-5f, 0.25f);
    for (std::size_t c = 0; c < kChannels; ++c) {
        bn.parameters()[0]->data.data()[c] = 0.5f + 0.02f * static_cast<float>(c);
        bn.parameters()[1]->data.data()[c] = -0.3f + 0.01f * static_cast<float>(c);
    }

    const ai::Tensor x_train =
        make_patterned_nchw(ai::TensorShape({2, kChannels, 2, 3}), 0.4f, 5.0f);
    const ai::Tensor up = make_patterned_nchw(x_train.shape(), 0.1f, -0.05f);
    static_cast<void>(bn.forward(x_train));

    // A NoGradGuard forward with a different shape must not overwrite the live backward cache.
    const ai::Tensor x_other =
        make_patterned_nchw(ai::TensorShape({3, kChannels, 2, 2}), 0.2f, -1.0f);
    {
        ai::NoGradGuard guard;
        static_cast<void>(bn.forward(x_other));
    }
    const ai::Tensor dx = bn.backward(up);
    AI_CHECK_MSG(dx.shape() == x_train.shape(),
                 "NoGradGuard forward must preserve cached shape and state for backward");

    // Verify eval() inference (affine-folded fast path) matches the exact double reference.
    bn.set_training(false);
    const ai::Tensor x_eval =
        make_patterned_nchw(ai::TensorShape({2, kChannels, 3, 2}), 0.3f, 2.0f);
    ai::Tensor y_eval_nograd;
    {
        ai::NoGradGuard guard;
        y_eval_nograd = bn.forward(x_eval);
    }
    const ai::Tensor y_eval_grad = bn.forward(x_eval);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_eval_nograd, y_eval_grad, 1e-6f, 1e-6f),
                 "eval NoGradGuard affine fold must match grad-enabled eval output");

    const std::size_t spatial = 6;
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            const double mean_d = static_cast<double>(bn.running_mean().data()[c]);
            const double var_d = static_cast<double>(bn.running_var().data()[c]);
            const double inv_std_d = 1.0 / std::sqrt(var_d + static_cast<double>(bn.eps()));
            const double gamma_d = static_cast<double>(bn.gamma().data.data()[c]);
            const double beta_d = static_cast<double>(bn.beta().data.data()[c]);
            for (std::size_t i = 0; i < spatial; ++i) {
                const std::size_t idx = (b * kChannels + c) * spatial + i;
                const double expected =
                    ((static_cast<double>(x_eval.data()[idx]) - mean_d) * inv_std_d) * gamma_d +
                    beta_d;
                AI_CHECK_MSG(ai::test::approx_equal(
                                 y_eval_nograd.data()[idx], static_cast<float>(expected), 1e-5f),
                             "eval affine fold value mismatch against reference");
            }
        }
    }
}

void test_accumulation_non_contiguous_and_atomic_failures() {
    // 1. Repeated backward() accumulation without intermediate zero_grad(), then zero_grad().
    {
        ai::BatchNorm2D bn(3, 1e-4f, 0.2f);
        bn.parameters()[0]->data = ai::Tensor(ai::TensorShape({3}), {1.25f, -0.8f, 0.6f});
        bn.parameters()[1]->data = ai::Tensor(ai::TensorShape({3}), {0.1f, -0.35f, 0.25f});
        const ai::Tensor x = make_patterned_nchw(ai::TensorShape({2, 3, 2, 3}), 0.3f, 0.1f);
        const ai::Tensor up = make_patterned_nchw(x.shape(), 0.15f, -0.05f);

        static_cast<void>(bn.forward(x));
        const ai::Tensor dx1 = bn.backward(up);
        const ai::Tensor dg1 = bn.gamma().grad.clone();
        const ai::Tensor db1 = bn.beta().grad.clone();

        const ai::Tensor dx2 = bn.backward(up);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx2, dx1, 0.0f, 0.0f),
                     "repeated BatchNorm2D backward dX must match bitwise");

        ai::Tensor dg_expected = dg1.clone();
        ai::Tensor db_expected = db1.clone();
        for (std::size_t i = 0; i < dg_expected.numel(); ++i) {
            dg_expected.data()[i] *= 2.0f;
            db_expected.data()[i] *= 2.0f;
        }
        AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.gamma().grad, dg_expected, 1e-5f, 1e-5f),
                     "repeated BatchNorm2D backward must accumulate gamma grad");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.beta().grad, db_expected, 1e-5f, 1e-5f),
                     "repeated BatchNorm2D backward must accumulate beta grad");

        bn.zero_grad();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         bn.gamma().grad, ai::Tensor(bn.gamma().shape(), 0.0f), 0.0f, 0.0f),
                     "BatchNorm2D zero_grad must clear gamma grad");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         bn.beta().grad, ai::Tensor(bn.beta().shape(), 0.0f), 0.0f, 0.0f),
                     "BatchNorm2D zero_grad must clear beta grad");
    }

    // 2. Non-contiguous permuted inputs and grad_output in both train and eval modes.
    for (bool training_mode : {true, false}) {
        ai::BatchNorm2D bn_nc(2, 1e-4f, 0.25f);
        ai::BatchNorm2D bn_c(2, 1e-4f, 0.25f);
        const ai::Tensor g_vals(ai::TensorShape({2}), {1.4f, -0.7f});
        const ai::Tensor b_vals(ai::TensorShape({2}), {-0.2f, 0.5f});
        const ai::Tensor rm_vals(ai::TensorShape({2}), {0.3f, -0.4f});
        const ai::Tensor rv_vals(ai::TensorShape({2}), {1.5f, 0.8f});
        bn_nc.parameters()[0]->data = g_vals.clone();
        bn_nc.parameters()[1]->data = b_vals.clone();
        bn_nc.buffers()[0]->copy_from(rm_vals);
        bn_nc.buffers()[1]->copy_from(rv_vals);
        bn_c.parameters()[0]->data = g_vals.clone();
        bn_c.parameters()[1]->data = b_vals.clone();
        bn_c.buffers()[0]->copy_from(rm_vals);
        bn_c.buffers()[1]->copy_from(rv_vals);
        bn_nc.set_training(training_mode);
        bn_c.set_training(training_mode);

        const ai::Tensor x_nc =
            make_patterned_nchw(ai::TensorShape({2, 3, 2, 4}), 0.3f, 0.2f).permute({0, 2, 1, 3});
        const ai::Tensor up_nc =
            make_patterned_nchw(ai::TensorShape({2, 3, 2, 4}), 0.2f, -0.1f).permute({0, 2, 1, 3});
        AI_CHECK_MSG(!x_nc.is_contiguous() && !up_nc.is_contiguous(),
                     "permuted BatchNorm2D tensors must be non-contiguous");

        const ai::Tensor y_nc = bn_nc.forward(x_nc);
        const ai::Tensor dx_nc = bn_nc.backward(up_nc);
        const ai::Tensor y_c = bn_c.forward(x_nc.contiguous());
        const ai::Tensor dx_c = bn_c.backward(up_nc.contiguous());

        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_nc, y_c, 0.0f, 0.0f),
                     "non-contiguous BatchNorm2D forward must match contiguous");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_nc, dx_c, 0.0f, 0.0f),
                     "non-contiguous BatchNorm2D backward dX must match contiguous");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(bn_nc.gamma().grad, bn_c.gamma().grad, 0.0f, 0.0f),
            "non-contiguous BatchNorm2D dgamma must match contiguous");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(bn_nc.beta().grad, bn_c.beta().grad, 0.0f, 0.0f),
            "non-contiguous BatchNorm2D dbeta must match contiguous");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(bn_nc.running_mean(), bn_c.running_mean(), 0.0f, 0.0f),
            "non-contiguous BatchNorm2D running_mean must match contiguous");
        AI_CHECK_MSG(
            ai::test::tensors_approx_equal(bn_nc.running_var(), bn_c.running_var(), 0.0f, 0.0f),
            "non-contiguous BatchNorm2D running_var must match contiguous");
    }

    // 3a. Atomic backward failure on corrupted gamma_/beta_ grad shapes.
    {
        ai::BatchNorm2D bn(3, 1e-4f, 0.1f);
        const ai::Tensor x = make_patterned_nchw(ai::TensorShape({2, 3, 2, 2}), 0.3f, 0.1f);
        const ai::Tensor up = make_patterned_nchw(x.shape(), 0.2f, -0.05f);
        static_cast<void>(bn.forward(x));
        static_cast<void>(bn.backward(up));
        const ai::Tensor saved_dg = bn.gamma().grad.clone();
        const ai::Tensor saved_db = bn.beta().grad.clone();

        bn.parameters()[1]->grad = ai::Tensor(ai::TensorShape({1, 1}), 0.0f);
        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(bn.backward(up)); },
            "corrupted beta_.grad shape must throw std::logic_error");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.gamma().grad, saved_dg, 0.0f, 0.0f),
                     "gamma_.grad must stay intact when beta_.grad invariant fails");

        bn.parameters()[1]->grad = saved_db.clone();
        bn.parameters()[0]->grad = ai::Tensor(ai::TensorShape({1, 1}), 0.0f);
        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(bn.backward(up)); },
            "corrupted gamma_.grad shape must throw std::logic_error");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(bn.beta().grad, saved_db, 0.0f, 0.0f),
                     "beta_.grad must stay intact when gamma_.grad invariant fails");
    }

    // 3b. Atomic checkpoint load failure leaves gamma, beta, running_mean, running_var intact.
    {
        ai::test::TempDirGuard tmp("bn_atomic");
        const auto valid_path = tmp.file("valid.aicp");
        const auto corrupt_path = tmp.file("corrupt.aicp");
        const auto mismatch_path = tmp.file("mismatch.aicp");

        ai::BatchNorm2D src(4, 1e-5f, 0.3f);
        src.parameters()[0]->data = ai::Tensor(ai::TensorShape({4}), {1.1f, 0.8f, -0.5f, 2.0f});
        src.parameters()[1]->data = ai::Tensor(ai::TensorShape({4}), {0.2f, -0.1f, 0.4f, -0.3f});
        static_cast<void>(
            src.forward(make_patterned_nchw(ai::TensorShape({3, 4, 2, 2}), 0.3f, 1.0f)));
        ai::io::save_checkpoint(valid_path, src);

        ai::BatchNorm2D wrong_ch(3, 1e-5f, 0.3f);
        ai::io::save_checkpoint(mismatch_path, wrong_ch);

        // Read valid checkpoint and flip a byte inside the payload to break CRC32/data integrity.
        std::vector<std::uint8_t> bytes;
        {
            std::ifstream in(valid_path, std::ios::binary | std::ios::ate);
            AI_CHECK_MSG(in.is_open(), "failed to open valid BatchNorm2D checkpoint");
            const std::streamsize sz = in.tellg();
            AI_CHECK_MSG(sz > 32, "unexpectedly small BatchNorm2D checkpoint");
            in.seekg(0, std::ios::beg);
            bytes.resize(static_cast<std::size_t>(sz));
            in.read(reinterpret_cast<char*>(bytes.data()), sz);
            AI_CHECK_MSG(in.good(), "failed to read valid BatchNorm2D checkpoint");
        }
        bytes[bytes.size() / 2U] ^= 0x5AU;
        {
            std::ofstream out(corrupt_path, std::ios::binary | std::ios::trunc);
            AI_CHECK_MSG(out.is_open(), "failed to create corrupt BatchNorm2D checkpoint");
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
            AI_CHECK_MSG(out.good(), "failed to write corrupt BatchNorm2D checkpoint");
        }

        ai::BatchNorm2D dst(4, 1e-5f, 0.3f);
        dst.parameters()[0]->data = ai::Tensor(ai::TensorShape({4}), {3.0f, 4.0f, 5.0f, 6.0f});
        dst.parameters()[1]->data = ai::Tensor(ai::TensorShape({4}), {-1.0f, -2.0f, -3.0f, -4.0f});
        dst.buffers()[0]->copy_from(ai::Tensor(ai::TensorShape({4}), {0.5f, 1.5f, 2.5f, 3.5f}));
        dst.buffers()[1]->copy_from(ai::Tensor(ai::TensorShape({4}), {2.0f, 3.0f, 4.0f, 5.0f}));

        const ai::Tensor saved_gamma = dst.gamma().data.clone();
        const ai::Tensor saved_beta = dst.beta().data.clone();
        const ai::Tensor saved_rm = dst.running_mean().clone();
        const ai::Tensor saved_rv = dst.running_var().clone();

        ai::test::expect_throws<std::runtime_error>(
            [&]() { ai::io::load_checkpoint(corrupt_path, dst); },
            "corrupted BatchNorm2D checkpoint must throw std::runtime_error");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dst.gamma().data, saved_gamma, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dst.beta().data, saved_beta, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dst.running_mean(), saved_rm, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dst.running_var(), saved_rv, 0.0f, 0.0f),
                     "corrupt checkpoint failure must leave params and running_* untouched");

        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(mismatch_path, dst); },
            "shape-mismatched BatchNorm2D checkpoint must throw std::invalid_argument");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dst.gamma().data, saved_gamma, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dst.beta().data, saved_beta, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dst.running_mean(), saved_rm, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dst.running_var(), saved_rv, 0.0f, 0.0f),
                     "mismatched checkpoint failure must leave params and running_* untouched");
    }
}

}  // namespace

int main() {
    test_init_and_discovery();
    test_train_eval_running_stats_and_stability();
    test_finite_difference_train_and_eval();
    test_checkpoint_round_trip();
    test_no_grad_mode_toggle_and_errors();
    test_large_channels_eval_fold_and_nograd_cache_isolation();
    test_accumulation_non_contiguous_and_atomic_failures();

    std::cout << "BatchNorm2D tests passed.\n";
    return 0;
}
