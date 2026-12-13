#include "ai/regularization.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/sequential.hpp"
#include "test_utils.hpp"

#include <Eigen/Dense>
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

void test_module_interface_and_polymorphism() {
    ai::Dropout dropout(0.25f, 42U);
    AI_CHECK_MSG(dropout.is_training(), "Dropout must start in training mode");
    AI_CHECK_MSG(approx_equal(dropout.p(), 0.25f, 0.0f, 0.0f), "Dropout::p() mismatch");
    AI_CHECK_MSG(dropout.parameters().empty(), "Dropout::parameters() must be empty");
    dropout.zero_grad();

    std::unique_ptr<ai::Module> poly = std::make_unique<ai::Dropout>(0.5f, 7U);
    AI_CHECK_MSG(poly->is_training(), "Polymorphic Dropout must start in training mode");
    AI_CHECK_MSG(poly->parameters().empty(), "Polymorphic Dropout::parameters() must be empty");
    poly->zero_grad();

    Eigen::MatrixXf x(2, 3);
    x << 1.0f, -2.0f, 3.0f,
         4.0f, -5.0f, 6.0f;
    poly->set_training(false);
    AI_CHECK_MSG(!poly->is_training(), "set_training(false) must update mode");
    const Eigen::MatrixXf y = poly->forward(x);
    AI_CHECK_MSG(y == x, "Polymorphic Dropout eval forward must be exact identity");
    const Eigen::MatrixXf dx = poly->backward(x * 2.0f);
    AI_CHECK_MSG(dx == (x * 2.0f), "Polymorphic Dropout eval backward must be exact identity");
}

void test_constructor_validation() {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();

    expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(-0.01f, 1U); },
        "Dropout(p < 0) must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(-1.0f, 1U); },
        "Dropout(p = -1) must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(1.0f, 1U); },
        "Dropout(p == 1.0f) must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        []() { ai::Dropout d(1.5f, 1U); },
        "Dropout(p > 1.0f) must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [nan_val]() { ai::Dropout d(nan_val, 1U); },
        "Dropout(NaN) must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [inf_val]() { ai::Dropout d(inf_val, 1U); },
        "Dropout(+Inf) must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [inf_val]() { ai::Dropout d(-inf_val, 1U); },
        "Dropout(-Inf) must throw std::invalid_argument");

    ai::Dropout zero_p(0.0f, 1U);
    AI_CHECK_MSG(approx_equal(zero_p.p(), 0.0f, 0.0f, 0.0f), "Dropout(0.0f) must succeed");

    ai::Dropout near_one(0.999f, 1U);
    AI_CHECK_MSG(approx_equal(near_one.p(), 0.999f, 1e-6f, 0.0f), "Dropout(0.999f) must succeed");
}

void test_zero_dropout_identity() {
    ai::Dropout dropout(0.0f, 123U);
    Eigen::MatrixXf x(3, 4);
    x <<  0.5f, -1.5f,  2.25f, -0.75f,
          1.2f,  0.0f, -3.4f,   4.1f,
         -2.1f,  3.3f,  0.8f,  -1.9f;
    Eigen::MatrixXf dy = Eigen::MatrixXf::Constant(3, 4, 2.5f);

    const Eigen::MatrixXf y_train = dropout.forward(x);
    AI_CHECK_MSG(y_train == x, "p == 0.0f training forward must be exact identity");
    const Eigen::MatrixXf dx_train = dropout.backward(dy);
    AI_CHECK_MSG(dx_train == dy, "p == 0.0f training backward must be exact identity");

    dropout.set_training(false);
    const Eigen::MatrixXf y_eval = dropout.forward(x);
    AI_CHECK_MSG(y_eval == x, "p == 0.0f eval forward must be exact identity");
    const Eigen::MatrixXf dx_eval = dropout.backward(dy);
    AI_CHECK_MSG(dx_eval == dy, "p == 0.0f eval backward must be exact identity");
}

void test_training_mode_determinism_scaling_and_backward() {
    constexpr float kP = 0.25f;
    constexpr float kScale = 1.0f / (1.0f - kP);

    ai::Dropout d1(kP, 999U);
    ai::Dropout d2(kP, 999U);
    ai::Dropout d_other(kP, 1000U);

    Eigen::MatrixXf x(4, 5);
    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            x(r, c) = static_cast<float>((r + 1) * 2 + c) * ((r + c) % 2 == 0 ? 1.0f : -1.0f);
        }
    }
    Eigen::MatrixXf dy = Eigen::MatrixXf::Ones(4, 5) * 1.75f;

    const Eigen::MatrixXf y1 = d1.forward(x);
    const Eigen::MatrixXf y2 = d2.forward(x);
    const Eigen::MatrixXf y_other = d_other.forward(x);

    AI_CHECK_MSG(y1 == y2, "Same seed must produce bitwise-identical Dropout forward outputs");
    AI_CHECK_MSG(!(y1 == y_other), "Distinct seeds should produce distinct Dropout masks");

    const Eigen::MatrixXf dx1 = d1.backward(dy);
    const Eigen::MatrixXf dx2 = d2.backward(dy);
    AI_CHECK_MSG(dx1 == dx2, "Same seed must produce bitwise-identical Dropout backward gradients");

    // Verify exact inverted dropout scaling (0 or x * scale) and matching backward mask.
    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            const float out_val = y1(r, c);
            const float grad_val = dx1(r, c);
            if (out_val == 0.0f) {
                AI_CHECK_MSG(grad_val == 0.0f, "Dropped element must have zero gradient in backward");
            } else {
                AI_CHECK_MSG(approx_equal(out_val, x(r, c) * kScale, 1e-6f, 1e-6f),
                      "Retained element must equal x / (1 - p)");
                AI_CHECK_MSG(approx_equal(grad_val, dy(r, c) * kScale, 1e-6f, 1e-6f),
                      "Retained element backward must equal dy / (1 - p)");
            }
        }
    }

    // Second forward call also remains deterministic with same seed.
    Eigen::MatrixXf x2 = Eigen::MatrixXf::Ones(2, 3);
    AI_CHECK_MSG(d1.forward(x2) == d2.forward(x2),
          "Subsequent Dropout forward calls must stay reproducible for identical seeds");

    // Statistical check across multiple p values: empirical retention rate ~ (1 - p) and mean ~ 1.0.
    for (float stat_p : {0.2f, 0.3f, 0.5f, 0.7f}) {
        ai::Dropout stat_dropout(stat_p, 2024U);
        const Eigen::MatrixXf ones = Eigen::MatrixXf::Ones(1000, 100);
        const Eigen::MatrixXf stat_out = stat_dropout.forward(ones);
        const float expected_scale = 1.0f / (1.0f - stat_p);

        Eigen::Index zero_count = 0;
        double sum = 0.0;
        for (Eigen::Index i = 0; i < stat_out.size(); ++i) {
            const float val = stat_out.data()[i];
            if (val == 0.0f) {
                ++zero_count;
            } else {
                AI_CHECK_MSG(approx_equal(val, expected_scale, 1e-6f, 1e-6f),
                      "Non-zero entry in statistical sample must equal 1 / (1 - p)");
            }
            sum += static_cast<double>(val);
        }

        const double keep_frac =
            1.0 - static_cast<double>(zero_count) / static_cast<double>(stat_out.size());
        const double mean = sum / static_cast<double>(stat_out.size());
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
        const Eigen::MatrixXf m = Eigen::MatrixXf::Ones(8, 8);
        const Eigen::MatrixXf out0_a = s0_a.forward(m);
        const Eigen::MatrixXf out0_b = s0_b.forward(m);
        const Eigen::MatrixXf out1 = s1.forward(m);
        AI_CHECK_MSG(out0_a == out0_b, "Seed 0 must be deterministic");
        AI_CHECK_MSG(!(out0_a == out1), "Seed 0 and Seed 1 must produce distinct masks");
    }
}

void test_mask_buffer_reuse_without_reallocation() {
    ai::Dropout d(0.35f, 12345U);
    const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(64, 128);

    (void)d.forward(x);
    const float* const initial_ptr = d.cached_mask().data();
    AI_CHECK_MSG(initial_ptr != nullptr, "cached_mask() must be allocated after training forward");

    for (int step = 0; step < 5; ++step) {
        (void)d.forward(x);
        AI_CHECK_MSG(d.cached_mask().data() == initial_ptr,
              "Repeated same-shape Dropout::forward() must reuse cached_mask_ without reallocation");
    }

    // Eval mode toggle and back to training with same shape must still preserve the buffer.
    d.set_training(false);
    (void)d.forward(x);
    d.set_training(true);
    (void)d.forward(x);
    AI_CHECK_MSG(d.cached_mask().data() == initial_ptr,
          "Eval/train toggle with same shape must preserve cached_mask_ allocation");
}

void test_eval_mode_identity_and_rng_preservation() {
    ai::Dropout d1(0.5f, 42U);
    ai::Dropout d2(0.5f, 42U);

    Eigen::MatrixXf x(3, 4);
    x <<  1.0f, -2.0f,  3.0f, -4.0f,
          0.5f,  1.5f, -2.5f,  3.5f,
         -1.2f,  2.3f, -3.4f,  4.5f;
    Eigen::MatrixXf dy = Eigen::MatrixXf::Constant(3, 4, -0.75f);

    d1.set_training(false);
    for (int i = 0; i < 5; ++i) {
        const Eigen::MatrixXf y_eval = d1.forward(x);
        AI_CHECK_MSG(y_eval == x, "Eval forward must return exact input");
        const Eigen::MatrixXf dx_eval = d1.backward(dy);
        AI_CHECK_MSG(dx_eval == dy, "Eval backward must return exact grad_output");
    }

    // Switching back to training mode must produce the exact same first RNG mask as d2.
    d1.set_training(true);
    const Eigen::MatrixXf y1 = d1.forward(x);
    const Eigen::MatrixXf y2 = d2.forward(x);
    AI_CHECK_MSG(y1 == y2, "Eval forward must not advance or alter the RNG sequence");
}

void test_mode_switch_between_forward_and_backward_and_dynamic_shapes() {
    // Case A: forward in training mode, then switch to eval before backward -> must still apply mask.
    {
        ai::Dropout d_switched(0.4f, 314U);
        ai::Dropout d_ref(0.4f, 314U);

        const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(3, 5) * 2.0f;
        const Eigen::MatrixXf dy = Eigen::MatrixXf::Ones(3, 5) * 3.0f;

        const Eigen::MatrixXf y_switched = d_switched.forward(x);
        const Eigen::MatrixXf y_ref = d_ref.forward(x);
        AI_CHECK_MSG(y_switched == y_ref, "Initial training forward mismatch");

        d_switched.set_training(false);
        const Eigen::MatrixXf dx_switched = d_switched.backward(dy);
        const Eigen::MatrixXf dx_ref = d_ref.backward(dy);
        AI_CHECK_MSG(dx_switched == dx_ref,
              "backward() must use mask captured during last forward() even after set_training(false)");
    }

    // Case B: forward in eval mode, then switch to training before backward -> must remain identity.
    {
        ai::Dropout d(0.4f, 314U);
        d.set_training(false);

        const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(3, 5) * 2.0f;
        const Eigen::MatrixXf dy = Eigen::MatrixXf::Ones(3, 5) * 3.0f;

        AI_CHECK_MSG(d.forward(x) == x, "Eval forward mismatch");
        d.set_training(true);
        AI_CHECK_MSG(d.backward(dy) == dy,
              "backward() must remain identity when last forward() ran in eval mode");
    }

    // Dynamic shapes across consecutive calls.
    {
        ai::Dropout d(0.3f, 888U);
        const std::vector<std::pair<Eigen::Index, Eigen::Index>> shapes = {
            {2, 3}, {5, 1}, {1, 7}, {4, 4}
        };
        for (const auto& [rows, cols] : shapes) {
            const Eigen::MatrixXf x = Eigen::MatrixXf::Constant(rows, cols, 1.5f);
            const Eigen::MatrixXf dy = Eigen::MatrixXf::Constant(rows, cols, -2.0f);

            d.set_training(true);
            const Eigen::MatrixXf y_train = d.forward(x);
            AI_CHECK_MSG(y_train.rows() == rows && y_train.cols() == cols,
                  "Training forward output shape mismatch on dynamic resize");
            const Eigen::MatrixXf dx_train = d.backward(dy);
            AI_CHECK_MSG(dx_train.rows() == rows && dx_train.cols() == cols,
                  "Training backward output shape mismatch on dynamic resize");

            d.set_training(false);
            const Eigen::MatrixXf y_eval = d.forward(x);
            AI_CHECK_MSG(y_eval == x, "Eval forward failed on dynamic resize");
            const Eigen::MatrixXf dx_eval = d.backward(dy);
            AI_CHECK_MSG(dx_eval == dy, "Eval backward failed on dynamic resize");
        }
    }
}

void test_error_handling_and_state_preservation() {
    ai::Dropout fresh(0.5f, 11U);
    expect_throws<std::logic_error>(
        [&]() { (void)fresh.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "backward() before forward() must throw std::logic_error");

    expect_throws<std::invalid_argument>(
        [&]() { (void)fresh.forward(Eigen::MatrixXf(0, 3)); },
        "forward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)fresh.forward(Eigen::MatrixXf(2, 0)); },
        "forward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)fresh.forward(Eigen::MatrixXf(0, 0)); },
        "forward() with (0, 0) must throw std::invalid_argument");

    // Failed forward before any valid forward must leave backward locked.
    expect_throws<std::logic_error>(
        [&]() { (void)fresh.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() after failed initial forward() must still throw std::logic_error");

    // Prior valid forward state and RNG stream must survive a subsequent failed forward().
    ai::Dropout d(0.4f, 77U);
    ai::Dropout d_ref(0.4f, 77U);
    const Eigen::MatrixXf valid_x = Eigen::MatrixXf::Constant(2, 3, 1.25f);
    const Eigen::MatrixXf valid_dy = Eigen::MatrixXf::Constant(2, 3, -0.5f);

    AI_CHECK_MSG(d.forward(valid_x) == d_ref.forward(valid_x), "Initial valid forward mismatch");

    expect_throws<std::invalid_argument>(
        [&]() { (void)d.forward(Eigen::MatrixXf(0, 3)); },
        "Invalid forward() after valid forward() must throw std::invalid_argument");

    // Shape mismatches on backward().
    expect_throws<std::invalid_argument>(
        [&]() { (void)d.backward(Eigen::MatrixXf(0, 3)); },
        "backward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)d.backward(Eigen::MatrixXf::Ones(3, 3)); },
        "backward() with row mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)d.backward(Eigen::MatrixXf::Ones(2, 4)); },
        "backward() with col mismatch must throw std::invalid_argument");

    // Cached mask and RNG stream must remain intact.
    AI_CHECK_MSG(d.backward(valid_dy) == d_ref.backward(valid_dy),
          "Failed forward() must preserve prior cached mask for backward()");
    const Eigen::MatrixXf next_x = Eigen::MatrixXf::Constant(3, 2, 0.8f);
    AI_CHECK_MSG(d.forward(next_x) == d_ref.forward(next_x),
          "Failed forward() must preserve RNG stream");
}

void test_finite_differences_standalone_and_sequential() {
    // 1. Standalone Dropout central finite differences (holding Bernoulli mask fixed via seed).
    {
        constexpr float kP = 0.35f;
        constexpr std::uint32_t kSeed = 777U;
        constexpr float kEps = 1e-3f;
        constexpr float kAbsTol = 2e-4f;
        constexpr float kRelTol = 2e-3f;

        Eigen::MatrixXf x(3, 4);
        x <<  0.60f, -0.45f,  0.30f, -0.80f,
             -0.25f,  0.90f, -0.55f,  0.15f,
              0.40f,  0.70f, -0.35f,  0.50f;

        Eigen::MatrixXf upstream(3, 4);
        upstream <<  0.50f, -0.30f,  0.80f, -0.20f,
                    -0.40f,  0.60f, -0.10f,  0.70f,
                     0.30f, -0.50f,  0.20f,  0.90f;

        ai::Dropout d_analytic(kP, kSeed);
        (void)d_analytic.forward(x);
        const Eigen::MatrixXf analytic_dx = d_analytic.backward(upstream);

        for (Eigen::Index r = 0; r < x.rows(); ++r) {
            for (Eigen::Index c = 0; c < x.cols(); ++c) {
                Eigen::MatrixXf x_plus = x;
                Eigen::MatrixXf x_minus = x;
                x_plus(r, c) += kEps;
                x_minus(r, c) -= kEps;

                ai::Dropout d_plus(kP, kSeed);
                ai::Dropout d_minus(kP, kSeed);
                const float l_plus = weighted_loss(d_plus.forward(x_plus), upstream);
                const float l_minus = weighted_loss(d_minus.forward(x_minus), upstream);
                const float num_grad = (l_plus - l_minus) / (2.0f * kEps);

                AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol),
                      "Standalone Dropout input gradient failed central finite-difference check");
            }
        }
    }

    // 2. Sequential (Linear -> ReLU -> Dropout -> Linear) + CrossEntropyLoss.
    {
        constexpr Eigen::Index kBatch = 3;
        constexpr Eigen::Index kIn = 3;
        constexpr Eigen::Index kHidden = 4;
        constexpr Eigen::Index kOut = 3;
        constexpr float kDropP = 0.3f;
        constexpr std::uint32_t kDropSeed = 555U;
        constexpr float kEps = 1e-3f;
        constexpr float kAbsTol = 5e-4f;
        constexpr float kRelTol = 5e-3f;

        auto build_net = [&](ai::Linear*& fc1_out, ai::Dropout*& drop_out) {
            auto net = std::make_unique<ai::Sequential>();
            fc1_out = &net->add<ai::Linear>(kIn, kHidden, ai::InitStrategy::He, 101U, true);
            net->add<ai::ReLU>();
            drop_out = &net->add<ai::Dropout>(kDropP, kDropSeed);
            net->add<ai::Linear>(kHidden, kOut, ai::InitStrategy::Xavier, 202U, true);

            std::vector<ai::Parameter*> params = net->parameters();
            params[0]->data <<  0.60f, -0.40f,  0.35f,
                               -0.50f,  0.70f,  0.25f,
                                0.30f,  0.55f, -0.65f,
                               -0.45f, -0.35f,  0.80f;
            params[1]->data <<  0.40f, -0.35f,  0.30f, -0.25f;
            params[2]->data <<  0.50f, -0.30f,  0.40f,  0.20f,
                               -0.25f,  0.60f, -0.35f,  0.45f,
                                0.35f,  0.25f,  0.55f, -0.50f;
            params[3]->data << -0.20f,  0.15f,  0.35f;
            return net;
        };

        Eigen::MatrixXf x(kBatch, kIn);
        x <<  0.65f, -0.40f,  0.30f,
             -0.55f,  0.75f, -0.25f,
              0.45f,  0.35f, -0.60f;
        Eigen::VectorXi targets(kBatch);
        targets << 0, 2, 1;

        ai::Linear* fc1 = nullptr;
        ai::Dropout* drop = nullptr;
        auto net = build_net(fc1, drop);

        // Verify hierarchical set_training() propagation on Sequential.
        AI_CHECK_MSG(drop->is_training(), "Dropout inside Sequential must start in training mode");
        net->set_training(false);
        AI_CHECK_MSG(!drop->is_training(), "Sequential::set_training(false) must propagate to Dropout");
        const Eigen::MatrixXf eval_out1 = net->forward(x);
        const Eigen::MatrixXf eval_out2 = net->forward(x);
        AI_CHECK_MSG(eval_out1 == eval_out2,
              "Sequential in eval mode must produce deterministic identical outputs");
        net->set_training(true);
        AI_CHECK_MSG(drop->is_training(), "Sequential::set_training(true) must propagate to Dropout");

        // Ensure ReLU pre-activations stay away from 0.
        const Eigen::MatrixXf hidden_pre = fc1->forward(x);
        AI_CHECK_MSG((hidden_pre.array().abs() > 0.05f).all(),
              "Test setup requires ReLU pre-activations away from 0");

        // Analytic pass.
        net->zero_grad();
        ai::CrossEntropyLoss ce;
        const Eigen::MatrixXf logits = net->forward(x);
        (void)ce.forward(logits, targets);
        const Eigen::MatrixXf d_logits = ce.backward();
        const Eigen::MatrixXf analytic_dx = net->backward(d_logits);

        const std::vector<ai::Parameter*> analytic_params = net->parameters();
        std::vector<Eigen::MatrixXf> analytic_param_grads;
        analytic_param_grads.reserve(analytic_params.size());
        for (const ai::Parameter* p : analytic_params) {
            analytic_param_grads.push_back(p->grad);
        }

        // Input gradient finite differences.
        for (Eigen::Index r = 0; r < x.rows(); ++r) {
            for (Eigen::Index c = 0; c < x.cols(); ++c) {
                Eigen::MatrixXf x_plus = x;
                Eigen::MatrixXf x_minus = x;
                x_plus(r, c) += kEps;
                x_minus(r, c) -= kEps;

                ai::Linear* f_p = nullptr;
                ai::Dropout* d_p = nullptr;
                auto net_plus = build_net(f_p, d_p);
                ai::Linear* f_m = nullptr;
                ai::Dropout* d_m = nullptr;
                auto net_minus = build_net(f_m, d_m);

                ai::CrossEntropyLoss ce_plus;
                ai::CrossEntropyLoss ce_minus;
                const float l_plus = ce_plus.forward(net_plus->forward(x_plus), targets);
                const float l_minus = ce_minus.forward(net_minus->forward(x_minus), targets);
                const float num_grad = (l_plus - l_minus) / (2.0f * kEps);

                AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol),
                      "Sequential with Dropout input gradient failed finite-difference check");
            }
        }

        // Parameter gradient finite differences across all 4 parameters.
        for (std::size_t idx = 0; idx < analytic_params.size(); ++idx) {
            const Eigen::MatrixXf& a_grad = analytic_param_grads[idx];
            for (Eigen::Index r = 0; r < a_grad.rows(); ++r) {
                for (Eigen::Index c = 0; c < a_grad.cols(); ++c) {
                    ai::Linear* f_p = nullptr;
                    ai::Dropout* d_p = nullptr;
                    auto net_plus = build_net(f_p, d_p);
                    ai::Linear* f_m = nullptr;
                    ai::Dropout* d_m = nullptr;
                    auto net_minus = build_net(f_m, d_m);

                    net_plus->parameters()[idx]->data(r, c) += kEps;
                    net_minus->parameters()[idx]->data(r, c) -= kEps;

                    ai::CrossEntropyLoss ce_plus;
                    ai::CrossEntropyLoss ce_minus;
                    const float l_plus = ce_plus.forward(net_plus->forward(x), targets);
                    const float l_minus = ce_minus.forward(net_minus->forward(x), targets);
                    const float num_grad = (l_plus - l_minus) / (2.0f * kEps);

                    AI_CHECK_MSG(approx_equal(a_grad(r, c), num_grad, kAbsTol, kRelTol),
                          "Sequential with Dropout parameter gradient failed finite-difference check");
                }
            }
        }
    }
}

void test_no_grad_guard_skips_cache_mutation() {
    ai::Dropout fresh(0.5f, 1234U);
    ai::Dropout reference(0.5f, 1234U);
    Eigen::MatrixXf x1 = Eigen::MatrixXf::Ones(3, 4);

    Eigen::MatrixXf y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = fresh.forward(x1);
    }
    AI_CHECK_MSG(fresh.cached_mask().size() == 0,
          "Dropout under NoGradGuard must not allocate or fill cached_mask()");
    expect_throws<std::logic_error>(
        [&]() { (void)fresh.backward(Eigen::MatrixXf::Ones(3, 4)); },
        "Dropout::backward() must throw std::logic_error after NoGradGuard-only forward()");

    const Eigen::MatrixXf y_ref = reference.forward(x1);
    AI_CHECK_MSG(y_no_grad.isApprox(y_ref, 0.0f),
          "Dropout under NoGradGuard in training mode must still apply deterministic mask");

    // Warm cache with x1, then run larger x2 under NoGradGuard in both train and eval mode.
    (void)fresh.forward(x1);
    const float* cached_ptr = fresh.cached_mask().data();
    const Eigen::MatrixXf saved_mask = fresh.cached_mask();
    const Eigen::MatrixXf x2 = Eigen::MatrixXf::Constant(5, 6, 2.0f);
    {
        ai::NoGradGuard guard;
        const Eigen::MatrixXf y2_train = fresh.forward(x2);
        AI_CHECK_MSG(y2_train.rows() == 5 && y2_train.cols() == 6, "Dropout NoGradGuard train shape");
        fresh.set_training(false);
        const Eigen::MatrixXf y2_eval = fresh.forward(x2);
        AI_CHECK_MSG(y2_eval.isApprox(x2, 0.0f), "Dropout NoGradGuard eval must be identity");
    }
    AI_CHECK_MSG(fresh.cached_mask().data() == cached_ptr,
          "Dropout cached_mask() storage must not reallocate under NoGradGuard");
    AI_CHECK_MSG(fresh.cached_mask().isApprox(saved_mask, 0.0f),
          "Dropout cached_mask() values must not mutate under NoGradGuard");
    const Eigen::MatrixXf dx1 = fresh.backward(Eigen::MatrixXf::Ones(3, 4));
    AI_CHECK_MSG(dx1.isApprox(saved_mask, 0.0f),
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
