#include "ai/regularization.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/sequential.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::Dropout>,
              "ai::Dropout must inherit from ai::Module");
static_assert(std::is_final_v<ai::Dropout>,
              "ai::Dropout must be final");
static_assert(!std::is_copy_constructible_v<ai::Dropout>,
              "ai::Dropout must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Dropout>,
              "ai::Dropout must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Dropout>,
              "ai::Dropout must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Dropout>,
              "ai::Dropout must not be move-assignable");

ai::Tensor make_tensor_from_matrix(const Eigen::MatrixXf& mat) {
    ai::Tensor t(ai::TensorShape(
        {static_cast<std::size_t>(mat.rows()), static_cast<std::size_t>(mat.cols())}));
    t.as_row_major_matrix(mat.rows(), mat.cols()) = mat;
    return t;
}

void test_module_interface_and_polymorphism() {
    ai::Dropout dropout(0.25f, 42U);
    AI_CHECK_MSG(dropout.is_training(), "Dropout must start in training mode");
    AI_CHECK_MSG(ai::test::approx_equal(dropout.p(), 0.25f, 0.0f, 0.0f), "Dropout::p() mismatch");
    AI_CHECK_MSG(dropout.parameters().empty(), "Dropout::parameters() must be empty");
    dropout.zero_grad();

    std::unique_ptr<ai::Module> poly = std::make_unique<ai::Dropout>(0.5f, 7U);
    AI_CHECK_MSG(poly->is_training(), "Polymorphic Dropout must start in training mode");
    AI_CHECK_MSG(poly->parameters().empty(), "Polymorphic Dropout::parameters() must be empty");
    poly->zero_grad();

    const ai::Tensor x(ai::TensorShape({2, 3}),
                       std::vector<float>{1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f});
    const ai::Tensor dy(ai::TensorShape({2, 3}),
                        std::vector<float>{2.0f, -4.0f, 6.0f, 8.0f, -10.0f, 12.0f});
    poly->set_training(false);
    AI_CHECK_MSG(!poly->is_training(), "set_training(false) must update mode");
    const ai::Tensor y = poly->forward(x);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y, x, 0.0f, 0.0f),
                 "Polymorphic Dropout eval forward must be exact identity");
    const ai::Tensor dx = poly->backward(dy);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx, dy, 0.0f, 0.0f),
                 "Polymorphic Dropout eval backward must be exact identity");
}

void test_constructor_validation() {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();

    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(-0.01f, 1U); },
        "Dropout(p < 0) must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(-1.0f, 1U); },
        "Dropout(p = -1) must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(1.0f, 1U); },
        "Dropout(p == 1.0f) must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(1.5f, 1U); },
        "Dropout(p > 1.0f) must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [nan_val]() { ai::Dropout d(nan_val, 1U); },
        "Dropout(NaN) must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [inf_val]() { ai::Dropout d(inf_val, 1U); },
        "Dropout(+Inf) must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [inf_val]() { ai::Dropout d(-inf_val, 1U); },
        "Dropout(-Inf) must throw std::invalid_argument");

    ai::Dropout zero_p(0.0f, 1U);
    AI_CHECK_MSG(ai::test::approx_equal(zero_p.p(), 0.0f, 0.0f, 0.0f), "Dropout(0.0f) must succeed");

    ai::Dropout near_one(0.999f, 1U);
    AI_CHECK_MSG(ai::test::approx_equal(near_one.p(), 0.999f, 1e-6f, 0.0f),
                 "Dropout(0.999f) must succeed");
}

void test_zero_dropout_identity() {
    ai::Dropout dropout(0.0f, 123U);
    const ai::Tensor x(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            0.5f, -1.5f,  2.25f, -0.75f,
            1.2f,  0.0f, -3.4f,   4.1f,
           -2.1f,  3.3f,  0.8f,  -1.9f});
    const ai::Tensor dy(ai::TensorShape({3, 4}), 2.5f);

    const ai::Tensor y_train = dropout.forward(x);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_train, x, 0.0f, 0.0f),
                 "p == 0.0f training forward must be exact identity");
    const ai::Tensor dx_train = dropout.backward(dy);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_train, dy, 0.0f, 0.0f),
                 "p == 0.0f training backward must be exact identity");

    dropout.set_training(false);
    const ai::Tensor y_eval = dropout.forward(x);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_eval, x, 0.0f, 0.0f),
                 "p == 0.0f eval forward must be exact identity");
    const ai::Tensor dx_eval = dropout.backward(dy);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_eval, dy, 0.0f, 0.0f),
                 "p == 0.0f eval backward must be exact identity");
}

void test_training_mode_determinism_scaling_and_backward() {
    constexpr float kP = 0.25f;
    constexpr float kScale = 1.0f / (1.0f - kP);

    ai::Dropout d1(kP, 999U);
    ai::Dropout d2(kP, 999U);
    ai::Dropout d_other(kP, 1000U);

    Eigen::MatrixXf x_mat(4, 5);
    for (Eigen::Index r = 0; r < x_mat.rows(); ++r) {
        for (Eigen::Index c = 0; c < x_mat.cols(); ++c) {
            x_mat(r, c) = static_cast<float>((r + 1) * 2 + c) * ((r + c) % 2 == 0 ? 1.0f : -1.0f);
        }
    }
    const ai::Tensor x = make_tensor_from_matrix(x_mat);
    const ai::Tensor dy(ai::TensorShape({4, 5}), 1.75f);

    const ai::Tensor y1 = d1.forward(x);
    const ai::Tensor y2 = d2.forward(x);
    const ai::Tensor y_other = d_other.forward(x);

    AI_CHECK_MSG(ai::test::tensors_approx_equal(y1, y2, 0.0f, 0.0f),
                 "Same seed must produce bitwise-identical Dropout forward outputs");
    AI_CHECK_MSG(!ai::test::tensors_approx_equal(y1, y_other, 0.0f, 0.0f),
                 "Distinct seeds should produce distinct Dropout masks");

    const ai::Tensor dx1 = d1.backward(dy);
    const ai::Tensor dx2 = d2.backward(dy);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx1, dx2, 0.0f, 0.0f),
                 "Same seed must produce bitwise-identical Dropout backward gradients");

    // Verify exact inverted dropout scaling (0 or x * scale) and matching backward mask.
    for (std::size_t i = 0; i < x.numel(); ++i) {
        const float out_val = y1.data()[i];
        const float grad_val = dx1.data()[i];
        if (out_val == 0.0f) {
            AI_CHECK_MSG(grad_val == 0.0f, "Dropped element must have zero gradient in backward");
        } else {
            AI_CHECK_MSG(ai::test::approx_equal(out_val, x.data()[i] * kScale, 1e-6f, 1e-6f),
                         "Retained element must equal x / (1 - p)");
            AI_CHECK_MSG(ai::test::approx_equal(grad_val, dy.data()[i] * kScale, 1e-6f, 1e-6f),
                         "Retained element backward must equal dy / (1 - p)");
        }
    }

    // Second forward call also remains deterministic with same seed.
    const ai::Tensor x2(ai::TensorShape({2, 3}), 1.0f);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(d1.forward(x2), d2.forward(x2), 0.0f, 0.0f),
                 "Subsequent Dropout forward calls must stay reproducible for identical seeds");

    // Statistical check across multiple p values: empirical retention rate ~ (1 - p) and mean ~ 1.0.
    for (float stat_p : {0.2f, 0.3f, 0.5f, 0.7f}) {
        ai::Dropout stat_dropout(stat_p, 2024U);
        const ai::Tensor ones(ai::TensorShape({1000, 100}), 1.0f);
        const ai::Tensor stat_out = stat_dropout.forward(ones);
        const float expected_scale = 1.0f / (1.0f - stat_p);

        std::size_t zero_count = 0;
        double sum = 0.0;
        for (std::size_t i = 0; i < stat_out.numel(); ++i) {
            const float val = stat_out.data()[i];
            if (val == 0.0f) {
                ++zero_count;
            } else {
                AI_CHECK_MSG(ai::test::approx_equal(val, expected_scale, 1e-6f, 1e-6f),
                             "Non-zero entry in statistical sample must equal 1 / (1 - p)");
            }
            sum += static_cast<double>(val);
        }

        const double keep_frac =
            1.0 - static_cast<double>(zero_count) / static_cast<double>(stat_out.numel());
        const double mean = sum / static_cast<double>(stat_out.numel());
        AI_CHECK_MSG(std::abs(keep_frac - (1.0 - static_cast<double>(stat_p))) < 0.015,
                     "Empirical retention fraction must be close to 1 - p");
        AI_CHECK_MSG(mean > 0.97 && mean < 1.03,
                     "Inverted dropout output mean must remain unbiased around 1.0");
    }

    // Seed 0 vs seed 1 determinism and divergence check.
    {
        ai::Dropout s0_a(0.5f, 0U);
        ai::Dropout s0_b(0.5f, 0U);
        ai::Dropout s1(0.5f, 1U);
        const ai::Tensor m(ai::TensorShape({8, 8}), 1.0f);
        const ai::Tensor out0_a = s0_a.forward(m);
        const ai::Tensor out0_b = s0_b.forward(m);
        const ai::Tensor out1 = s1.forward(m);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(out0_a, out0_b, 0.0f, 0.0f),
                     "Seed 0 must be deterministic");
        AI_CHECK_MSG(!ai::test::tensors_approx_equal(out0_a, out1, 0.0f, 0.0f),
                     "Seed 0 and Seed 1 must produce distinct masks");
    }

    // Non-contiguous 3D input must match contiguous mask application on flattened buffer.
    {
        ai::Dropout nc_a(0.4f, 55U);
        ai::Dropout nc_b(0.4f, 55U);
        ai::Tensor base(ai::TensorShape({2, 3, 4}));
        for (std::size_t i = 0; i < base.numel(); ++i) {
            base.data()[i] = static_cast<float>(i + 1) * 0.1f;
        }
        const ai::Tensor perm = base.permute({1, 0, 2});
        AI_CHECK_MSG(!perm.is_contiguous(), "Permuted 3D input must be non-contiguous");
        const ai::Tensor y_perm = nc_a.forward(perm);
        const ai::Tensor y_contig = nc_b.forward(perm.contiguous());
        AI_CHECK_MSG(y_perm.shape() == ai::TensorShape({3, 2, 4}),
                     "Non-contiguous 3D Dropout forward shape mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_perm, y_contig, 0.0f, 0.0f),
                     "Non-contiguous Dropout forward must match contiguous forward");
    }
}

void test_mask_buffer_reuse_without_reallocation() {
    ai::Dropout d(0.35f, 12345U);
    const ai::Tensor x(ai::TensorShape({64, 128}), 1.0f);

    static_cast<void>(d.forward(x));
    const float* const initial_ptr = d.cached_mask().data();
    AI_CHECK_MSG(initial_ptr != nullptr, "cached_mask() must be allocated after training forward");

    for (int step = 0; step < 5; ++step) {
        static_cast<void>(d.forward(x));
        AI_CHECK_MSG(d.cached_mask().data() == initial_ptr,
                     "Repeated same-shape Dropout::forward() must reuse cached_mask_ without reallocation");
    }

    // Eval mode toggle and back to training with same shape must still preserve the buffer.
    d.set_training(false);
    static_cast<void>(d.forward(x));
    d.set_training(true);
    static_cast<void>(d.forward(x));
    AI_CHECK_MSG(d.cached_mask().data() == initial_ptr,
                 "Eval/train toggle with same shape must preserve cached_mask_ allocation");
}

void test_eval_mode_identity_and_rng_preservation() {
    ai::Dropout d1(0.5f, 42U);
    ai::Dropout d2(0.5f, 42U);

    const ai::Tensor x(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            1.0f, -2.0f,  3.0f, -4.0f,
            0.5f,  1.5f, -2.5f,  3.5f,
           -1.2f,  2.3f, -3.4f,  4.5f});
    const ai::Tensor dy(ai::TensorShape({3, 4}), -0.75f);

    d1.set_training(false);
    for (int i = 0; i < 5; ++i) {
        const ai::Tensor y_eval = d1.forward(x);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_eval, x, 0.0f, 0.0f),
                     "Eval forward must return exact input");
        const ai::Tensor dx_eval = d1.backward(dy);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_eval, dy, 0.0f, 0.0f),
                     "Eval backward must return exact grad_output");
    }

    // Switching back to training mode must produce the exact same first RNG mask as d2.
    d1.set_training(true);
    const ai::Tensor y1 = d1.forward(x);
    const ai::Tensor y2 = d2.forward(x);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y1, y2, 0.0f, 0.0f),
                 "Eval forward must not advance or alter the RNG sequence");
}

void test_mode_switch_between_forward_and_backward_and_dynamic_shapes() {
    // Case A: forward in training mode, then switch to eval before backward -> must still apply mask.
    {
        ai::Dropout d_switched(0.4f, 314U);
        ai::Dropout d_ref(0.4f, 314U);

        const ai::Tensor x(ai::TensorShape({3, 5}), 2.0f);
        const ai::Tensor dy(ai::TensorShape({3, 5}), 3.0f);

        const ai::Tensor y_switched = d_switched.forward(x);
        const ai::Tensor y_ref = d_ref.forward(x);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_switched, y_ref, 0.0f, 0.0f),
                     "Initial training forward mismatch");

        d_switched.set_training(false);
        const ai::Tensor dx_switched = d_switched.backward(dy);
        const ai::Tensor dx_ref = d_ref.backward(dy);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_switched, dx_ref, 0.0f, 0.0f),
                     "backward() must use mask captured during last forward() even after set_training(false)");
    }

    // Case B: forward in eval mode, then switch to training before backward -> must remain identity.
    {
        ai::Dropout d(0.4f, 314U);
        d.set_training(false);

        const ai::Tensor x(ai::TensorShape({3, 5}), 2.0f);
        const ai::Tensor dy(ai::TensorShape({3, 5}), 3.0f);

        AI_CHECK_MSG(ai::test::tensors_approx_equal(d.forward(x), x, 0.0f, 0.0f),
                     "Eval forward mismatch");
        d.set_training(true);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(d.backward(dy), dy, 0.0f, 0.0f),
                     "backward() must remain identity when last forward() ran in eval mode");
    }

    // Dynamic 2D/3D/4D shapes across consecutive calls.
    {
        ai::Dropout d(0.3f, 888U);
        const std::vector<ai::TensorShape> shapes = {
            ai::TensorShape({2, 3}),
            ai::TensorShape({5, 1}),
            ai::TensorShape({1, 7}),
            ai::TensorShape({2, 3, 4}),
            ai::TensorShape({2, 2, 1, 3}),
            ai::TensorShape({4, 4})};
        for (const auto& shape : shapes) {
            const ai::Tensor x(shape, 1.5f);
            const ai::Tensor dy(shape, -2.0f);

            d.set_training(true);
            const ai::Tensor y_train = d.forward(x);
            AI_CHECK_MSG(y_train.shape() == shape,
                         "Training forward output shape mismatch on dynamic resize");
            const ai::Tensor dx_train = d.backward(dy);
            AI_CHECK_MSG(dx_train.shape() == shape,
                         "Training backward output shape mismatch on dynamic resize");

            d.set_training(false);
            const ai::Tensor y_eval = d.forward(x);
            AI_CHECK_MSG(ai::test::tensors_approx_equal(y_eval, x, 0.0f, 0.0f),
                         "Eval forward failed on dynamic resize");
            const ai::Tensor dx_eval = d.backward(dy);
            AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_eval, dy, 0.0f, 0.0f),
                         "Eval backward failed on dynamic resize");
        }
    }
}

void test_error_handling_and_state_preservation() {
    ai::Dropout fresh(0.5f, 11U);
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(fresh.backward(ai::Tensor(ai::TensorShape({2, 2}), 1.0f))); },
        "backward() before forward() must throw std::logic_error");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(fresh.forward(ai::Tensor{})); },
        "forward() with empty tensor must throw std::invalid_argument");

    // Failed forward before any valid forward must leave backward locked.
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(fresh.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() after failed initial forward() must still throw std::logic_error");

    // Prior valid forward state and RNG stream must survive a subsequent failed forward().
    ai::Dropout d(0.4f, 77U);
    ai::Dropout d_ref(0.4f, 77U);
    const ai::Tensor valid_x(ai::TensorShape({2, 3}), 1.25f);
    const ai::Tensor valid_dy(ai::TensorShape({2, 3}), -0.5f);

    AI_CHECK_MSG(ai::test::tensors_approx_equal(d.forward(valid_x), d_ref.forward(valid_x), 0.0f, 0.0f),
                 "Initial valid forward mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(d.forward(ai::Tensor{})); },
        "Invalid forward() after valid forward() must throw std::invalid_argument");

    // Shape mismatches on backward().
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(d.backward(ai::Tensor{})); },
        "backward() with empty tensor must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(d.backward(ai::Tensor(ai::TensorShape({3, 3}), 1.0f))); },
        "backward() with row mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(d.backward(ai::Tensor(ai::TensorShape({2, 4}), 1.0f))); },
        "backward() with col mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(d.backward(ai::Tensor(ai::TensorShape({1, 2, 3}), 1.0f))); },
        "backward() with rank mismatch must throw std::invalid_argument");

    // Cached mask and RNG stream must remain intact.
    AI_CHECK_MSG(ai::test::tensors_approx_equal(d.backward(valid_dy), d_ref.backward(valid_dy), 0.0f, 0.0f),
                 "Failed forward() must preserve prior cached mask for backward()");
    const ai::Tensor next_x(ai::TensorShape({3, 2}), 0.8f);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(d.forward(next_x), d_ref.forward(next_x), 0.0f, 0.0f),
                 "Failed forward() must preserve RNG stream");
}

void test_finite_differences_standalone_and_sequential() {
    // 1. Standalone Dropout central finite differences (2D and 3D, holding mask fixed via seed).
    for (const auto& shape : {ai::TensorShape({3, 4}), ai::TensorShape({2, 3, 4})}) {
        constexpr float kP = 0.35f;
        constexpr std::uint32_t kSeed = 777U;
        constexpr float kEps = 1e-3f;
        constexpr float kAbsTol = 2e-4f;
        constexpr float kRelTol = 2e-3f;

        ai::Tensor x(shape);
        const std::vector<float> x_vals = {
            0.60f, -0.45f,  0.30f, -0.80f,
           -0.25f,  0.90f, -0.55f,  0.15f,
            0.40f,  0.70f, -0.35f,  0.50f};
        ai::Tensor upstream(shape);
        const std::vector<float> up_vals = {
            0.50f, -0.30f,  0.80f, -0.20f,
           -0.40f,  0.60f, -0.10f,  0.70f,
            0.30f, -0.50f,  0.20f,  0.90f};
        for (std::size_t i = 0; i < x.numel(); ++i) {
            x.data()[i] = x_vals[i % x_vals.size()];
            upstream.data()[i] = up_vals[i % up_vals.size()];
        }

        ai::Dropout d_analytic(kP, kSeed);
        static_cast<void>(d_analytic.forward(x));
        const ai::Tensor analytic_dx = d_analytic.backward(upstream);

        ai::test::check_finite_diff(
            x,
            analytic_dx,
            [&]() {
                ai::Dropout d_fixed(kP, kSeed);
                return ai::test::weighted_loss(d_fixed.forward(x), upstream);
            },
            kEps,
            kAbsTol,
            kRelTol,
            "Standalone Dropout input gradient failed central finite-difference check");
    }

    // 2. Sequential (Linear -> ReLU -> Dropout -> Linear) + CrossEntropyLoss (2D and 3D).
    auto run_seq_check = [](const ai::TensorShape& input_shape,
                            const ai::IntTensor& targets,
                            const char* label) {
        constexpr Eigen::Index kIn = 3;
        constexpr Eigen::Index kHidden = 4;
        constexpr Eigen::Index kOut = 3;
        constexpr float kEps = 1e-3f;
        constexpr float kAbsTol = 5e-4f;
        constexpr float kRelTol = 5e-3f;

        std::vector<ai::Tensor> param_values = {
            ai::Tensor(ai::TensorShape({kHidden, kIn}),
                       std::vector<float>{
                           0.60f, -0.40f,  0.35f,
                          -0.50f,  0.70f,  0.25f,
                           0.30f,  0.55f, -0.65f,
                          -0.45f, -0.35f,  0.80f}),
            ai::Tensor(ai::TensorShape({kHidden}),
                       std::vector<float>{0.40f, -0.35f, 0.30f, -0.25f}),
            ai::Tensor(ai::TensorShape({kOut, kHidden}),
                       std::vector<float>{
                           0.50f, -0.30f, 0.40f,  0.20f,
                          -0.25f,  0.60f, -0.35f, 0.45f,
                           0.35f,  0.25f, 0.55f, -0.50f}),
            ai::Tensor(ai::TensorShape({kOut}),
                       std::vector<float>{-0.20f, 0.15f, 0.35f})};

        auto build_net = [&](const std::vector<ai::Tensor>& pvals,
                             ai::Linear*& fc1_out,
                             ai::Dropout*& drop_out) {
            auto net = std::make_unique<ai::Sequential>();
            fc1_out = &net->add<ai::Linear>(kIn, kHidden, ai::InitStrategy::He, 101U, true);
            net->add<ai::ReLU>();
            constexpr float kDropP = 0.3f;
            constexpr std::uint32_t kDropSeed = 555U;
            drop_out = &net->add<ai::Dropout>(kDropP, kDropSeed);
            net->add<ai::Linear>(kHidden, kOut, ai::InitStrategy::Xavier, 202U, true);

            std::vector<ai::Parameter*> params = net->parameters();
            for (std::size_t idx = 0; idx < params.size(); ++idx) {
                params[idx]->data.copy_from(pvals[idx]);
            }
            return net;
        };

        ai::Tensor x(input_shape);
        const std::vector<float> x_vals = {
            0.65f, -0.40f,  0.30f,
           -0.55f,  0.75f, -0.25f,
            0.45f,  0.35f, -0.60f,
           -0.50f,  0.65f,  0.20f};
        for (std::size_t i = 0; i < x.numel(); ++i) {
            x.data()[i] = x_vals[i % x_vals.size()];
        }

        ai::Linear* fc1 = nullptr;
        ai::Dropout* drop = nullptr;
        auto net = build_net(param_values, fc1, drop);

        // Verify hierarchical set_training() propagation on Sequential.
        AI_CHECK_MSG(drop->is_training(), "Dropout inside Sequential must start in training mode");
        net->set_training(false);
        AI_CHECK_MSG(!drop->is_training(), "Sequential::set_training(false) must propagate to Dropout");
        const ai::Tensor eval_out1 = net->forward(x);
        const ai::Tensor eval_out2 = net->forward(x);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(eval_out1, eval_out2, 0.0f, 0.0f),
                     "Sequential in eval mode must produce deterministic identical outputs");
        net->set_training(true);
        AI_CHECK_MSG(drop->is_training(), "Sequential::set_training(true) must propagate to Dropout");

        // Ensure ReLU pre-activations stay away from 0.
        const ai::Tensor hidden_pre = fc1->forward(x);
        for (std::size_t i = 0; i < hidden_pre.numel(); ++i) {
            AI_CHECK_MSG(std::abs(hidden_pre.data()[i]) > 0.05f,
                         "Test setup requires ReLU pre-activations away from 0");
        }

        // Analytic pass.
        net->zero_grad();
        ai::CrossEntropyLoss ce;
        const ai::Tensor logits = net->forward(x);
        static_cast<void>(ce.forward(logits, targets));
        const ai::Tensor d_logits = ce.backward();
        const ai::Tensor analytic_dx = net->backward(d_logits);

        const std::vector<ai::Parameter*> analytic_params = net->parameters();
        std::vector<ai::Tensor> analytic_param_grads;
        analytic_param_grads.reserve(analytic_params.size());
        for (const ai::Parameter* p : analytic_params) {
            analytic_param_grads.push_back(p->grad.clone());
        }

        auto eval_loss = [&]() -> float {
            ai::Linear* f_eval = nullptr;
            ai::Dropout* d_eval = nullptr;
            auto fresh_net = build_net(param_values, f_eval, d_eval);
            ai::CrossEntropyLoss ce_eval;
            return ce_eval.forward(fresh_net->forward(x), targets);
        };

        ai::test::check_finite_diff(
            x,
            analytic_dx,
            eval_loss,
            kEps,
            kAbsTol,
            kRelTol,
            label);

        for (std::size_t idx = 0; idx < param_values.size(); ++idx) {
            ai::test::check_finite_diff(
                param_values[idx],
                analytic_param_grads[idx],
                eval_loss,
                kEps,
                kAbsTol,
                kRelTol,
                "Sequential with Dropout parameter gradient failed finite-difference check");
        }
    };

    run_seq_check(
        ai::TensorShape({3, 3}),
        ai::IntTensor(ai::TensorShape({3}), std::vector<std::int32_t>{0, 2, 1}),
        "Sequential with Dropout 2D input gradient failed finite-difference check");
    run_seq_check(
        ai::TensorShape({2, 2, 3}),
        ai::IntTensor(ai::TensorShape({2, 2}), std::vector<std::int32_t>{0, 2, 1, 0}),
        "Sequential with Dropout 3D input gradient failed finite-difference check");
}

void test_no_grad_guard_skips_cache_mutation() {
    ai::Dropout fresh(0.5f, 1234U);
    ai::Dropout reference(0.5f, 1234U);
    const ai::Tensor x1(ai::TensorShape({3, 4}), 1.0f);

    ai::Tensor y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = fresh.forward(x1);
    }
    AI_CHECK_MSG(fresh.cached_mask().empty(),
                 "Dropout under NoGradGuard must not allocate or fill cached_mask()");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(fresh.backward(ai::Tensor(ai::TensorShape({3, 4}), 1.0f))); },
        "Dropout::backward() must throw std::logic_error after NoGradGuard-only forward()");

    const ai::Tensor y_ref = reference.forward(x1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_no_grad, y_ref, 0.0f, 0.0f),
                 "Dropout under NoGradGuard in training mode must still apply deterministic mask");

    // Warm cache with x1, then run larger x2 under NoGradGuard in both train and eval mode.
    static_cast<void>(fresh.forward(x1));
    const float* cached_ptr = fresh.cached_mask().data();
    const ai::Tensor saved_mask = fresh.cached_mask().clone();
    const ai::Tensor x2(ai::TensorShape({5, 6}), 2.0f);
    {
        ai::NoGradGuard guard;
        const ai::Tensor y2_train = fresh.forward(x2);
        AI_CHECK_MSG(y2_train.shape() == ai::TensorShape({5, 6}),
                     "Dropout NoGradGuard train shape");
        fresh.set_training(false);
        const ai::Tensor y2_eval = fresh.forward(x2);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y2_eval, x2, 0.0f, 0.0f),
                     "Dropout NoGradGuard eval must be identity");
    }
    AI_CHECK_MSG(fresh.cached_mask().data() == cached_ptr,
                 "Dropout cached_mask() storage must not reallocate under NoGradGuard");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(fresh.cached_mask(), saved_mask, 0.0f, 0.0f),
                 "Dropout cached_mask() values must not mutate under NoGradGuard");
    const ai::Tensor dx1 = fresh.backward(ai::Tensor(ai::TensorShape({3, 4}), 1.0f));
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx1, saved_mask, 0.0f, 0.0f),
                 "Dropout backward() must use pre-NoGradGuard cached mask and mode");
}

}  // namespace

int main() {
    test_module_interface_and_polymorphism();
    test_constructor_validation();
    test_zero_dropout_identity();
    test_training_mode_determinism_scaling_and_backward();
    test_mask_buffer_reuse_without_reallocation();
    test_eval_mode_identity_and_rng_preservation();
    test_mode_switch_between_forward_and_backward_and_dynamic_shapes();
    test_error_handling_and_state_preservation();
    test_finite_differences_standalone_and_sequential();
    test_no_grad_guard_skips_cache_mutation();

    std::cout << "All regularization tests passed!\n";
    return 0;
}
