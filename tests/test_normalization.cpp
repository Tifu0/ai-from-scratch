#include "ai/normalization.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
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

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() / "ai_from_scratch_bn_test";
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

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
    TempDir tmp;
    const auto ckpt_path = tmp.path / "bn.aicp";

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

}  // namespace

int main() {
    test_init_and_discovery();
    test_train_eval_running_stats_and_stability();
    test_finite_difference_train_and_eval();
    test_checkpoint_round_trip();
    test_no_grad_mode_toggle_and_errors();
    test_large_channels_eval_fold_and_nograd_cache_isolation();

    std::cout << "BatchNorm2D tests passed.\n";
    return 0;
}
