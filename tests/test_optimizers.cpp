#include "ai/optimizers.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/sequential.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

static_assert(std::is_abstract_v<ai::Optimizer>,
              "ai::Optimizer must be an abstract base class");
static_assert(std::has_virtual_destructor_v<ai::Optimizer>,
              "ai::Optimizer must have a virtual destructor");
static_assert(!std::is_copy_constructible_v<ai::Optimizer>,
              "ai::Optimizer must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Optimizer>,
              "ai::Optimizer must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Optimizer>,
              "ai::Optimizer must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Optimizer>,
              "ai::Optimizer must not be move-assignable");

template <typename OptT>
constexpr bool check_concrete_optimizer_traits() {
    static_assert(std::is_base_of_v<ai::Optimizer, OptT>,
                  "Optimizer subclass must inherit from ai::Optimizer");
    static_assert(std::is_final_v<OptT>,
                  "Concrete optimizer classes must be marked final");
    static_assert(std::has_virtual_destructor_v<OptT>,
                  "Concrete optimizer must have a virtual destructor");
    static_assert(!std::is_copy_constructible_v<OptT>,
                  "Concrete optimizer must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<OptT>,
                  "Concrete optimizer must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<OptT>,
                  "Concrete optimizer must not be move-constructible");
    static_assert(!std::is_move_assignable_v<OptT>,
                  "Concrete optimizer must not be move-assignable");
    return true;
}

static_assert(check_concrete_optimizer_traits<ai::SGD>());
static_assert(check_concrete_optimizer_traits<ai::Adam>());
static_assert(check_concrete_optimizer_traits<ai::AdamW>());
static_assert(!std::is_convertible_v<std::vector<ai::Parameter*>, ai::Adam>,
              "ai::Adam must not be implicitly convertible from std::vector<Parameter*>");
static_assert(!std::is_convertible_v<std::vector<ai::Parameter*>, ai::AdamW>,
              "ai::AdamW must not be implicitly convertible from std::vector<Parameter*>");

void check_all_finite(const ai::Tensor& t, const char* message) {
    const ai::Tensor tc = t.contiguous();
    for (std::size_t i = 0; i < tc.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(tc.data()[i]), message);
    }
}

struct AdamReferenceState {
    Eigen::VectorXd m;
    Eigen::VectorXd v;
    std::size_t step{0};
};

ai::Tensor reference_adam_step(ai::Tensor& data,
                               const ai::Tensor& grad,
                               AdamReferenceState& state,
                               float lr,
                               float beta1,
                               float beta2,
                               float eps,
                               float weight_decay,
                               bool decoupled) {
    ++state.step;
    const double lr_d = static_cast<double>(lr);
    const double b1_d = static_cast<double>(beta1);
    const double b2_d = static_cast<double>(beta2);
    const double eps_d = static_cast<double>(eps);
    const double wd_d = static_cast<double>(weight_decay);

    const Eigen::Index n = static_cast<Eigen::Index>(data.numel());
    const Eigen::VectorXd data_d =
        Eigen::Map<const Eigen::VectorXf>(data.data(), n).cast<double>();
    Eigen::VectorXd g_d =
        Eigen::Map<const Eigen::VectorXf>(grad.data(), n).cast<double>();
    if (!decoupled && weight_decay > 0.0f) {
        g_d.array() += wd_d * data_d.array();
    }

    state.m.array() = b1_d * state.m.array() + (1.0 - b1_d) * g_d.array();
    state.v.array() = b2_d * state.v.array() + (1.0 - b2_d) * g_d.array().square();

    const double bc1 = 1.0 - std::pow(b1_d, static_cast<double>(state.step));
    const double bc2 = 1.0 - std::pow(b2_d, static_cast<double>(state.step));
    const Eigen::VectorXd m_hat = state.m / bc1;
    const Eigen::VectorXd v_hat = state.v / bc2;

    Eigen::VectorXd updated = data_d;
    if (decoupled && weight_decay > 0.0f) {
        updated.array() *= (1.0 - lr_d * wd_d);
    }
    updated.array() -= lr_d * (m_hat.array() / (v_hat.array().sqrt() + eps_d));
    Eigen::Map<Eigen::VectorXf>(data.data(), n) = updated.cast<float>();
    return data;
}

void test_polymorphic_base_interface() {
    ai::Parameter w(ai::Tensor(ai::TensorShape({2, 2}), 1.0f));
    ai::Parameter b(ai::Tensor(ai::TensorShape({2}), -0.5f));
    w.grad.fill(0.5f);
    b.grad.fill(-1.0f);

    std::vector<std::unique_ptr<ai::Optimizer>> opts;
    opts.push_back(std::make_unique<ai::SGD>(std::vector<ai::Parameter*>{&w, &b}, 0.1f));
    opts.push_back(std::make_unique<ai::Adam>(std::vector<ai::Parameter*>{&w, &b}, 0.05f));
    opts.push_back(std::make_unique<ai::AdamW>(std::vector<ai::Parameter*>{&w, &b}, 0.02f));

    AI_CHECK_MSG(ai::test::approx_equal(opts[0]->lr(), 0.1f, 1e-7f, 0.0f),
                 "polymorphic SGD lr mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(opts[1]->lr(), 0.05f, 1e-7f, 0.0f),
                 "polymorphic Adam lr mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(opts[2]->lr(), 0.02f, 1e-7f, 0.0f),
                 "polymorphic AdamW lr mismatch");

    for (const auto& opt : opts) {
        AI_CHECK_MSG(opt->parameters().size() == 2, "parameters() size mismatch");
        AI_CHECK_MSG(opt->parameters()[0] == &w && opt->parameters()[1] == &b,
                     "parameters() pointer order mismatch");
        opt->step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         w.grad, ai::Tensor(ai::TensorShape({2, 2}), 0.5f), 0.0f, 0.0f),
                     "step() must never mutate w.grad");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         b.grad, ai::Tensor(ai::TensorShape({2}), -1.0f), 0.0f, 0.0f),
                     "step() must never mutate b.grad");
    }

    opts[0]->set_lr(0.25f);
    AI_CHECK_MSG(ai::test::approx_equal(opts[0]->lr(), 0.25f, 1e-7f, 0.0f),
                 "polymorphic set_lr mismatch");
    opts[0]->zero_grad();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     w.grad, ai::Tensor(ai::TensorShape({2, 2}), 0.0f), 0.0f, 0.0f) &&
                     ai::test::tensors_approx_equal(
                         b.grad, ai::Tensor(ai::TensorShape({2}), 0.0f), 0.0f, 0.0f),
                 "polymorphic zero_grad() must reset all registered gradients");
}

void test_sgd_vanilla_exact_steps() {
    ai::Parameter p(ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -2.0f, 0.5f, 4.0f}));
    ai::SGD sgd({&p}, 0.25f);

    AI_CHECK_MSG(ai::test::approx_equal(sgd.lr(), 0.25f, 0.0f, 0.0f), "SGD lr mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(sgd.momentum(), 0.0f, 0.0f, 0.0f),
                 "SGD default momentum mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(sgd.weight_decay(), 0.0f, 0.0f, 0.0f),
                 "SGD default weight_decay mismatch");
    AI_CHECK_MSG(!sgd.nesterov(), "SGD default nesterov mismatch");

    // Step 1
    p.grad = ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{2.0f, -4.0f, 1.0f, 8.0f});
    sgd.step();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     p.data,
                     ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{0.5f, -1.0f, 0.25f, 2.0f}),
                     1e-6f,
                     0.0f),
                 "vanilla SGD step 1 mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     p.grad,
                     ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{2.0f, -4.0f, 1.0f, 8.0f}),
                     0.0f,
                     0.0f),
                 "vanilla SGD step 1 must preserve grad");

    // Step 2
    p.grad = ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{-1.0f, 2.0f, 3.0f, -4.0f});
    sgd.step();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     p.data,
                     ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{0.75f, -1.5f, -0.5f, 3.0f}),
                     1e-6f,
                     0.0f),
                 "vanilla SGD step 2 mismatch");

    // Step 3
    p.grad = ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{0.5f, -0.5f, -2.0f, 1.0f});
    sgd.step();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     p.data,
                     ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{0.625f, -1.375f, 0.0f, 2.75f}),
                     1e-6f,
                     0.0f),
                 "vanilla SGD step 3 mismatch");
}

void test_sgd_momentum_and_nesterov_exact_steps() {
    // Standard momentum (nesterov = false)
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{2.0f, -1.0f}));
        ai::SGD sgd({&p}, 0.5f, 0.5f, 0.0f, false);
        AI_CHECK_MSG(ai::test::approx_equal(sgd.momentum(), 0.5f, 0.0f, 0.0f),
                     "SGD momentum getter mismatch");
        AI_CHECK_MSG(!sgd.nesterov(), "SGD nesterov false getter mismatch");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{4.0f, -2.0f});
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.data, ai::Tensor(ai::TensorShape({1, 2}), 0.0f), 1e-6f, 0.0f),
                     "SGD momentum step 1 mismatch");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{2.0f, 1.0f});
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.data, ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-2.0f, 0.0f}), 1e-6f, 0.0f),
                     "SGD momentum step 2 mismatch");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-1.0f, 3.0f});
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.data, ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-2.5f, -1.5f}), 1e-6f, 0.0f),
                     "SGD momentum step 3 mismatch");
    }

    // Nesterov momentum (nesterov = true)
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{2.0f, -1.0f}));
        ai::SGD sgd({&p}, 0.5f, 0.5f, 0.0f, true);
        AI_CHECK_MSG(sgd.nesterov(), "SGD nesterov true getter mismatch");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{4.0f, -2.0f});
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.data, ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-1.0f, 0.5f}), 1e-6f, 0.0f),
                     "SGD Nesterov step 1 mismatch");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{2.0f, 1.0f});
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.data, ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-3.0f, 0.0f}), 1e-6f, 0.0f),
                     "SGD Nesterov step 2 mismatch");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-1.0f, 3.0f});
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.data, ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-2.75f, -2.25f}), 1e-6f, 0.0f),
                     "SGD Nesterov step 3 mismatch");
    }
}

void test_sgd_weight_decay_exact_steps() {
    // Weight decay without momentum; grad stays untouched across steps.
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1}), 4.0f));
        p.grad.fill(1.0f);
        ai::SGD sgd({&p}, 0.5f, 0.0f, 0.25f, false);
        AI_CHECK_MSG(ai::test::approx_equal(sgd.weight_decay(), 0.25f, 0.0f, 0.0f),
                     "SGD weight_decay getter mismatch");

        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 3.0f, 1e-6f, 0.0f),
                     "SGD weight_decay step 1 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 1.0f, 0.0f, 0.0f),
                     "SGD weight_decay must not modify p.grad");

        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 2.125f, 1e-6f, 0.0f),
                     "SGD weight_decay step 2 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 1.0f, 0.0f, 0.0f),
                     "SGD weight_decay step 2 must not modify p.grad");

        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 1.359375f, 1e-6f, 0.0f),
                     "SGD weight_decay step 3 mismatch");
    }

    // Weight decay + Nesterov momentum
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1, 1}), 4.0f));
        ai::SGD sgd({&p}, 0.5f, 0.5f, 0.25f, true);

        p.grad.fill(1.0f);
        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 2.5f, 1e-6f, 0.0f),
                     "SGD weight_decay + Nesterov step 1 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 1.0f, 0.0f, 0.0f),
                     "SGD weight_decay + Nesterov must leave p.grad untouched");

        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 1.03125f, 1e-6f, 0.0f),
                     "SGD weight_decay + Nesterov step 2 mismatch");

        p.grad.fill(-0.5f);
        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 0.884765625f, 1e-6f, 0.0f),
                     "SGD weight_decay + Nesterov step 3 mismatch");
    }

    // Weight decay + classical momentum against double reference
    {
        const ai::Tensor init(
            ai::TensorShape({2, 2}), std::vector<float>{1.5f, -2.0f, 0.5f, 3.0f});
        ai::Parameter p(init);
        constexpr float kLr = 0.1f;
        constexpr float kMom = 0.8f;
        constexpr float kWd = 0.05f;
        ai::SGD sgd({&p}, kLr, kMom, kWd, false);

        Eigen::VectorXd ref_data =
            Eigen::Map<const Eigen::VectorXf>(init.data(), 4).cast<double>();
        Eigen::VectorXd ref_v = Eigen::VectorXd::Zero(4);

        const std::vector<std::vector<float>> grads = {
            {0.5f, -1.0f, 0.25f, 1.5f},
            {-0.3f, 0.8f, -0.5f, 0.2f},
            {0.1f, -0.2f, 0.9f, -0.6f},
            {0.0f, 0.0f, 0.0f, 0.0f}};

        for (const auto& g_vec : grads) {
            p.grad = ai::Tensor(ai::TensorShape({2, 2}), g_vec);
            sgd.step();

            const Eigen::VectorXd g_d =
                Eigen::Map<const Eigen::VectorXf>(g_vec.data(), 4).cast<double>();
            const Eigen::VectorXd g_eff = g_d + static_cast<double>(kWd) * ref_data;
            ref_v = static_cast<double>(kMom) * ref_v + g_eff;
            ref_data -= static_cast<double>(kLr) * ref_v;

            ai::Tensor ref_t(ai::TensorShape({2, 2}));
            Eigen::Map<Eigen::VectorXf>(ref_t.data(), 4) = ref_data.cast<float>();
            AI_CHECK_MSG(ai::test::tensors_approx_equal(p.data, ref_t, 1e-5f, 1e-5f),
                         "SGD weight_decay + classical momentum must match double reference");
        }
    }
}

void test_adam_exact_steps() {
    // Exact dyadic analytical check without weight decay (t = 1, 2, 3)
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({2}), std::vector<float>{2.0f, -1.0f}));
        ai::Adam adam({&p}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);

        AI_CHECK_MSG(adam.step_count() == 0, "Adam initial step_count must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(adam.beta1(), 0.5f, 0.0f, 0.0f),
                     "Adam beta1 getter mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(adam.beta2(), 0.5f, 0.0f, 0.0f),
                     "Adam beta2 getter mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(adam.eps(), 1.0f, 0.0f, 0.0f),
                     "Adam eps getter mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(adam.weight_decay(), 0.0f, 0.0f, 0.0f),
                     "Adam weight_decay getter mismatch");

        p.grad = ai::Tensor(ai::TensorShape({2}), std::vector<float>{2.0f, -2.0f});
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 1, "Adam step_count must be 1");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 5.0f / 3.0f, 1e-6f, 0.0f),
                     "Adam step 1 col 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[1], -2.0f / 3.0f, 1e-6f, 0.0f),
                     "Adam step 1 col 1 mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.grad, ai::Tensor(ai::TensorShape({2}), std::vector<float>{2.0f, -2.0f}), 0.0f, 0.0f),
                     "Adam must not mutate p.grad");

        adam.step();
        AI_CHECK_MSG(adam.step_count() == 2, "Adam step_count must be 2");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 4.0f / 3.0f, 1e-6f, 0.0f),
                     "Adam step 2 col 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[1], -1.0f / 3.0f, 1e-6f, 0.0f),
                     "Adam step 2 col 1 mismatch");

        p.grad = ai::Tensor(ai::TensorShape({2}), std::vector<float>{-1.0f, 1.0f});
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 3, "Adam step_count must be 3");
        const float m_hat = 0.25f / 0.875f;
        const float v_hat = 2.0f / 0.875f;
        const float delta = 0.5f * (m_hat / (std::sqrt(v_hat) + 1.0f));
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], (4.0f / 3.0f) - delta, 1e-6f, 0.0f),
                     "Adam step 3 col 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[1], (-1.0f / 3.0f) + delta, 1e-6f, 0.0f),
                     "Adam step 3 col 1 mismatch");
    }

    // Standard defaults with coupled L2 weight_decay on 3D parameter
    {
        const ai::Tensor init(
            ai::TensorShape({2, 1, 2}), std::vector<float>{1.25f, -0.75f, 0.50f, 2.00f});
        ai::Parameter p(init);
        ai::Adam adam({&p}, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.1f);

        AdamReferenceState ref{Eigen::VectorXd::Zero(4), Eigen::VectorXd::Zero(4), 0};
        ai::Tensor ref_data = init.clone();

        const std::vector<ai::Tensor> grads = {
            ai::Tensor(ai::TensorShape({2, 1, 2}), std::vector<float>{0.4f, -0.8f, 1.2f, -0.3f}),
            ai::Tensor(ai::TensorShape({2, 1, 2}), std::vector<float>{-0.6f, 0.5f, 0.2f, 0.9f}),
            ai::Tensor(ai::TensorShape({2, 1, 2}), std::vector<float>{0.1f, 0.3f, -0.7f, -0.4f})};

        for (std::size_t t = 0; t < grads.size(); ++t) {
            p.grad.copy_from(grads[t]);
            adam.step();
            reference_adam_step(ref_data, grads[t], ref, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.1f, false);
            AI_CHECK_MSG(adam.step_count() == t + 1, "Adam coupled step_count mismatch");
            AI_CHECK_MSG(ai::test::tensors_approx_equal(p.data, ref_data, 1e-5f, 1e-5f),
                         "Adam coupled L2 step on 3D parameter must match double reference");
        }
    }

    // Edge case: beta1 == 0.0f and beta2 == 0.0f
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{1.0f, -2.0f}));
        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{3.0f, -4.0f});
        ai::Adam adam({&p}, 0.1f, 0.0f, 0.0f, 1.0f, 0.0f);
        adam.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 1.0f - 0.075f, 1e-6f, 0.0f),
                     "Adam beta1=beta2=0 col 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[1], -2.0f + 0.08f, 1e-6f, 0.0f),
                     "Adam beta1=beta2=0 col 1 mismatch");
    }

    // High-beta bias-correction precision check
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1}), 1.0f));
        p.grad.fill(2.0f);
        constexpr float kBeta1 = 0.9999f;
        constexpr float kBeta2 = 0.99999f;
        ai::Adam adam({&p}, 0.1f, kBeta1, kBeta2, 1e-8f, 0.0f);
        AdamReferenceState ref{Eigen::VectorXd::Zero(1), Eigen::VectorXd::Zero(1), 0};
        ai::Tensor ref_data = p.data.clone();

        for (int t = 0; t < 3; ++t) {
            adam.step();
            reference_adam_step(ref_data, p.grad, ref, 0.1f, kBeta1, kBeta2, 1e-8f, 0.0f, false);
            AI_CHECK_MSG(std::isfinite(p.data.data()[0]), "high-beta Adam output must be finite");
            AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], ref_data.data()[0], 1e-5f, 1e-5f),
                         "high-beta Adam must match double reference without cancellation");
        }
    }
}

void test_adamw_exact_steps_and_divergence_from_adam() {
    // 1. With grad == 0 and weight_decay > 0, AdamW decays purely by (1 - lr * wd)
    {
        const ai::Tensor init(ai::TensorShape({1, 2}), std::vector<float>{2.0f, -4.0f});

        ai::Parameter p_adam(init);
        ai::Parameter p_adamw(init);

        constexpr float kLr = 0.1f;
        constexpr float kWd = 0.5f;
        ai::Adam adam({&p_adam}, kLr, 0.9f, 0.999f, 1e-8f, kWd);
        ai::AdamW adamw({&p_adamw}, kLr, 0.9f, 0.999f, 1e-8f, kWd);

        AI_CHECK_MSG(adamw.step_count() == 0, "AdamW initial step_count must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(adamw.beta1(), 0.9f, 0.0f, 0.0f),
                     "AdamW beta1 getter mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(adamw.beta2(), 0.999f, 0.0f, 0.0f),
                     "AdamW beta2 getter mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(adamw.eps(), 1e-8f, 0.0f, 0.0f),
                     "AdamW eps getter mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(adamw.weight_decay(), kWd, 0.0f, 0.0f),
                     "AdamW weight_decay getter mismatch");

        const float factor = 1.0f - kLr * kWd;
        for (std::size_t t = 1; t <= 3; ++t) {
            adam.step();
            adamw.step();
            AI_CHECK_MSG(adamw.step_count() == t, "AdamW step_count mismatch");

            const float pow_f = std::pow(factor, static_cast<float>(t));
            AI_CHECK_MSG(ai::test::approx_equal(p_adamw.data.data()[0], 2.0f * pow_f, 1e-6f, 0.0f),
                         "AdamW zero-grad decay col 0 mismatch");
            AI_CHECK_MSG(ai::test::approx_equal(p_adamw.data.data()[1], -4.0f * pow_f, 1e-6f, 0.0f),
                         "AdamW zero-grad decay col 1 mismatch");
        }

        AI_CHECK_MSG(!ai::test::tensors_approx_equal(p_adam.data, p_adamw.data, 1e-3f, 1e-3f),
                     "Adam and AdamW must diverge with zero gradients and positive weight decay");
    }

    // 2. Non-zero gradients with weight_decay > 0
    {
        const ai::Tensor init(ai::TensorShape({1, 2}), std::vector<float>{2.0f, -3.0f});

        ai::Parameter p_adam(init);
        ai::Parameter p_adamw(init);

        constexpr float kLr = 0.1f;
        constexpr float kBeta1 = 0.5f;
        constexpr float kBeta2 = 0.75f;
        constexpr float kEps = 1e-2f;
        constexpr float kWd = 0.25f;

        ai::Adam adam({&p_adam}, kLr, kBeta1, kBeta2, kEps, kWd);
        ai::AdamW adamw({&p_adamw}, kLr, kBeta1, kBeta2, kEps, kWd);

        AdamReferenceState ref_adam_state{Eigen::VectorXd::Zero(2), Eigen::VectorXd::Zero(2), 0};
        AdamReferenceState ref_adamw_state{Eigen::VectorXd::Zero(2), Eigen::VectorXd::Zero(2), 0};
        ai::Tensor ref_adam_data = init.clone();
        ai::Tensor ref_adamw_data = init.clone();

        const std::vector<ai::Tensor> grads = {
            ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{1.5f, -0.5f}),
            ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-0.75f, 1.25f}),
            ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{0.25f, -1.0f})};

        for (const auto& grad : grads) {
            p_adam.grad.copy_from(grad);
            p_adamw.grad.copy_from(grad);
            adam.step();
            adamw.step();

            reference_adam_step(ref_adam_data, grad, ref_adam_state,
                                kLr, kBeta1, kBeta2, kEps, kWd, false);
            reference_adam_step(ref_adamw_data, grad, ref_adamw_state,
                                kLr, kBeta1, kBeta2, kEps, kWd, true);

            AI_CHECK_MSG(ai::test::tensors_approx_equal(p_adam.data, ref_adam_data, 1e-5f, 1e-5f),
                         "Adam non-zero grad exact step mismatch");
            AI_CHECK_MSG(ai::test::tensors_approx_equal(p_adamw.data, ref_adamw_data, 1e-5f, 1e-5f),
                         "AdamW non-zero grad exact step mismatch");
            AI_CHECK_MSG(!ai::test::tensors_approx_equal(p_adam.data, p_adamw.data, 1e-3f, 1e-3f),
                         "Adam and AdamW must diverge with non-zero gradients and weight decay");
        }
    }

    // 3. Default hyperparameters over 10 steps on 4D parameter
    for (float wd : {0.0f, 0.01f}) {
        const ai::Tensor init(
            ai::TensorShape({1, 2, 1, 2}), std::vector<float>{1.0f, -1.5f, 0.25f, 2.5f});
        ai::Parameter p(init);
        constexpr float kLr = 1e-3f;
        ai::AdamW adamw({&p}, kLr, 0.9f, 0.999f, 1e-8f, wd);

        AdamReferenceState ref_state{Eigen::VectorXd::Zero(4), Eigen::VectorXd::Zero(4), 0};
        ai::Tensor ref_data = init.clone();

        for (int t = 0; t < 10; ++t) {
            ai::Tensor g(ai::TensorShape({1, 2, 1, 2}));
            if (t == 0) {
                g = ai::Tensor(
                    ai::TensorShape({1, 2, 1, 2}), std::vector<float>{0.0f, 1e-9f, -0.5f, 1.25f});
            } else {
                const float s = static_cast<float>(t);
                g = ai::Tensor(
                    ai::TensorShape({1, 2, 1, 2}),
                    std::vector<float>{0.2f * s, -0.15f * s, 0.05f, -0.3f / s});
            }
            p.grad.copy_from(g);
            adamw.step();
            reference_adam_step(ref_data, g, ref_state, kLr, 0.9f, 0.999f, 1e-8f, wd, true);
            AI_CHECK_MSG(ai::test::tensors_approx_equal(p.data, ref_data, 1e-5f, 1e-5f),
                         "AdamW default-hyperparameter multi-step on 4D parameter must match double reference");
        }
    }
}

void test_gradient_accumulation_and_zero_grad_state_preservation() {
    // SGD with momentum
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1}), 5.0f));
        ai::SGD sgd({&p}, 0.5f, 0.5f);

        p.accumulate_grad(ai::Tensor(ai::TensorShape({1}), 1.0f));
        p.accumulate_grad(ai::Tensor(ai::TensorShape({1}), 3.0f));
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 4.0f, 0.0f, 0.0f),
                     "accumulated gradient mismatch before step");

        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 3.0f, 1e-6f, 0.0f),
                     "SGD accumulated step mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 4.0f, 0.0f, 0.0f),
                     "SGD step must not reset p.grad");

        sgd.zero_grad();
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 0.0f, 0.0f, 0.0f),
                     "SGD zero_grad must clear p.grad");

        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], 2.0f, 1e-6f, 0.0f),
                     "SGD zero_grad must preserve velocity state");
    }

    // Adam / AdamW
    {
        ai::Parameter p_adam(ai::Tensor(ai::TensorShape({1, 1}), 5.0f));
        ai::Parameter p_adamw(ai::Tensor(ai::TensorShape({1, 1}), 5.0f));
        ai::Adam adam({&p_adam}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);
        ai::AdamW adamw({&p_adamw}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);

        p_adam.accumulate_grad(ai::Tensor(ai::TensorShape({1, 1}), 1.0f));
        p_adam.accumulate_grad(ai::Tensor(ai::TensorShape({1, 1}), 1.0f));
        p_adamw.accumulate_grad(ai::Tensor(ai::TensorShape({1, 1}), 1.0f));
        p_adamw.accumulate_grad(ai::Tensor(ai::TensorShape({1, 1}), 1.0f));

        adam.step();
        adamw.step();
        AI_CHECK_MSG(ai::test::approx_equal(p_adam.grad.data()[0], 2.0f, 0.0f, 0.0f),
                     "Adam step must not reset grad");
        AI_CHECK_MSG(ai::test::approx_equal(p_adamw.grad.data()[0], 2.0f, 0.0f, 0.0f),
                     "AdamW step must not reset grad");

        const float after_step1 = 5.0f - (1.0f / 3.0f);
        AI_CHECK_MSG(ai::test::approx_equal(p_adam.data.data()[0], after_step1, 1e-6f, 0.0f),
                     "Adam step 1 after accumulation mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p_adamw.data.data()[0], after_step1, 1e-6f, 0.0f),
                     "AdamW step 1 after accumulation mismatch");

        adam.zero_grad();
        adamw.zero_grad();
        AI_CHECK_MSG(p_adam.grad.data()[0] == 0.0f && p_adamw.grad.data()[0] == 0.0f,
                     "zero_grad must clear grad");
        AI_CHECK_MSG(adam.step_count() == 1 && adamw.step_count() == 1,
                     "zero_grad must preserve step_count");

        adam.step();
        adamw.step();
        AI_CHECK_MSG(adam.step_count() == 2 && adamw.step_count() == 2,
                     "step_count must increment from preserved count");
        const float expected_delta = 0.5f * ((2.0f / 3.0f) / (std::sqrt(4.0f / 3.0f) + 1.0f));
        AI_CHECK_MSG(ai::test::approx_equal(p_adam.data.data()[0], after_step1 - expected_delta, 1e-6f, 0.0f),
                     "Adam step 2 after zero_grad must use preserved moments");
        AI_CHECK_MSG(ai::test::approx_equal(p_adamw.data.data()[0], after_step1 - expected_delta, 1e-6f, 0.0f),
                     "AdamW step 2 after zero_grad must use preserved moments");
    }

    // Multiple Sequential::backward() calls before Optimizer::step()
    {
        ai::Sequential net;
        net.add<ai::Linear>(2, 2, ai::InitStrategy::Xavier, 51U, true);
        ai::MSELoss mse(ai::Reduction::Mean);
        ai::Adam adam(net.parameters(), 1e-2f);

        const ai::Tensor x1(ai::TensorShape({1, 2}), std::vector<float>{1.0f, -0.5f});
        const ai::Tensor y1(ai::TensorShape({1, 2}), std::vector<float>{0.5f, 1.0f});

        const ai::Tensor x2(ai::TensorShape({1, 2}), std::vector<float>{-0.5f, 1.5f});
        const ai::Tensor y2(ai::TensorShape({1, 2}), std::vector<float>{-1.0f, 0.0f});

        adam.zero_grad();
        static_cast<void>(mse.forward(net.forward(x1), y1));
        static_cast<void>(net.backward(mse.backward()));
        const ai::Tensor grad_after_first = net.parameters()[0]->grad.clone();

        static_cast<void>(mse.forward(net.forward(x2), y2));
        static_cast<void>(net.backward(mse.backward()));
        const ai::Tensor grad_accumulated = net.parameters()[0]->grad.clone();
        AI_CHECK_MSG(!ai::test::tensors_approx_equal(grad_accumulated, grad_after_first, 1e-6f, 0.0f),
                     "second backward() before step() must accumulate gradients");

        adam.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         net.parameters()[0]->grad, grad_accumulated, 0.0f, 0.0f),
                     "Optimizer::step() on Sequential parameters must not clear gradients");
        AI_CHECK_MSG(adam.step_count() == 1, "Adam step_count must be 1 after accumulated step");

        adam.zero_grad();
        for (const ai::Parameter* param : net.parameters()) {
            AI_CHECK_MSG(ai::test::tensors_approx_equal(
                             param->grad, ai::Tensor(param->shape(), 0.0f), 0.0f, 0.0f),
                         "Optimizer::zero_grad() must clear all Sequential gradients");
        }
        AI_CHECK_MSG(adam.step_count() == 1,
                     "Optimizer::zero_grad() must preserve Sequential optimizer step_count");
    }
}

void test_dynamic_set_lr_and_empty_parameter_list() {
    // Dynamic set_lr including lr == 0.0f
    {
        ai::Parameter p(ai::Tensor(ai::TensorShape({1}), 3.0f));
        p.grad.fill(2.0f);
        ai::Adam adam({&p}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);

        adam.step();
        AI_CHECK_MSG(adam.step_count() == 1, "step_count must be 1 before set_lr");
        const float after_s1 = p.data.data()[0];

        adam.set_lr(0.0f);
        AI_CHECK_MSG(ai::test::approx_equal(adam.lr(), 0.0f, 0.0f, 0.0f), "set_lr(0.0f) mismatch");
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 2, "step_count must advance even with lr == 0");
        AI_CHECK_MSG(ai::test::approx_equal(p.data.data()[0], after_s1, 0.0f, 0.0f),
                     "step() with lr == 0 must not change parameter data");

        adam.set_lr(0.25f);
        AI_CHECK_MSG(ai::test::approx_equal(adam.lr(), 0.25f, 0.0f, 0.0f), "set_lr(0.25f) mismatch");
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 3, "step_count must be 3 after resuming lr");
        AI_CHECK_MSG(p.data.data()[0] < after_s1, "resuming positive lr must update parameter");

        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(-0.01f); },
            "set_lr with negative value must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(nan_f); },
            "set_lr with NaN must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(inf_f); },
            "set_lr with +Inf must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(-inf_f); },
            "set_lr with -Inf must throw std::invalid_argument");
        AI_CHECK_MSG(ai::test::approx_equal(adam.lr(), 0.25f, 0.0f, 0.0f),
                     "failed set_lr must preserve previous learning rate");
    }

    // Empty parameter list ({}) safe no-op across all optimizers
    {
        ai::ReLU parameterless;
        AI_CHECK_MSG(parameterless.parameters().empty(), "ReLU must have empty parameters()");

        ai::SGD sgd_plain(parameterless.parameters(), 0.1f);
        ai::SGD sgd_nesterov({}, 0.1f, 0.9f, 1e-4f, true);
        ai::Adam adam({});
        ai::AdamW adamw({}, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);

        for (ai::Optimizer* opt : std::vector<ai::Optimizer*>{&sgd_plain, &sgd_nesterov, &adam, &adamw}) {
            AI_CHECK_MSG(opt->parameters().empty(), "empty optimizer parameters() must be empty");
            opt->zero_grad();
            opt->step();
            opt->set_lr(0.05f);
            AI_CHECK_MSG(ai::test::approx_equal(opt->lr(), 0.05f, 1e-7f, 0.0f),
                         "set_lr on empty optimizer must still work");
            ai::test::expect_throws<std::invalid_argument>(
                [&]() { opt->set_lr(-1.0f); },
                "invalid set_lr on empty optimizer must throw std::invalid_argument");
        }
        AI_CHECK_MSG(adam.step_count() == 0 && adamw.step_count() == 0,
                     "step() on empty parameter list must be a true no-op preserving step_count == 0");
    }
}

void test_constructor_validation_errors() {
    ai::Parameter valid_p(ai::TensorShape({2, 2}));
    ai::Parameter valid_p2(ai::TensorShape({3}));
    ai::Parameter empty_p;
    ai::Parameter mismatched_p(ai::TensorShape({2, 2}));
    mismatched_p.grad = ai::Tensor(ai::TensorShape({1, 2}), 0.0f);

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    for (float bad_lr : {-0.1f, nan_f, inf_f, -inf_f}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::SGD opt({&valid_p}, bad_lr); },
            "SGD invalid lr must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, bad_lr); },
            "Adam invalid lr must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, bad_lr); },
            "AdamW invalid lr must throw std::invalid_argument");
    }

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&valid_p, nullptr}, 0.1f); },
        "SGD with nullptr parameter must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({nullptr}, 1e-3f); },
        "Adam with nullptr parameter must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&valid_p, nullptr}, 1e-3f); },
        "AdamW with nullptr parameter must throw std::invalid_argument");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&empty_p}, 0.1f); },
        "SGD with empty Parameter must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({&valid_p, &empty_p}, 1e-3f); },
        "Adam with empty Parameter must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&empty_p}, 1e-3f); },
        "AdamW with empty Parameter must throw std::invalid_argument");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&mismatched_p}, 0.1f); },
        "SGD with mismatched Parameter shapes must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({&mismatched_p}, 1e-3f); },
        "Adam with mismatched Parameter shapes must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&mismatched_p}, 1e-3f); },
        "AdamW with mismatched Parameter shapes must throw std::invalid_argument");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&valid_p, &valid_p2, &valid_p}, 0.1f); },
        "SGD with duplicate Parameter* must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({&valid_p, &valid_p}, 1e-3f); },
        "Adam with duplicate Parameter* must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&valid_p, &valid_p2, &valid_p2}, 1e-3f); },
        "AdamW with duplicate Parameter* must throw std::invalid_argument");

    for (float bad_m : {-0.1f, nan_f, inf_f, -inf_f}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::SGD opt({&valid_p}, 0.1f, bad_m); },
            "SGD invalid momentum must throw std::invalid_argument");
    }
    for (float bad_wd : {-1e-4f, nan_f, inf_f, -inf_f}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::SGD opt({&valid_p}, 0.1f, 0.0f, bad_wd); },
            "SGD invalid weight_decay must throw std::invalid_argument");
    }
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&valid_p}, 0.1f, 0.0f, 0.0f, true); },
        "SGD with nesterov=true and momentum=0 must throw std::invalid_argument");

    for (float bad_beta : {-0.01f, 1.0f, 1.5f, nan_f, inf_f, -inf_f}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, bad_beta, 0.999f, 1e-8f, 0.0f); },
            "Adam invalid beta1 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, 0.9f, bad_beta, 1e-8f, 0.0f); },
            "Adam invalid beta2 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, bad_beta, 0.999f, 1e-8f, 0.0f); },
            "AdamW invalid beta1 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, 0.9f, bad_beta, 1e-8f, 0.0f); },
            "AdamW invalid beta2 must throw std::invalid_argument");
    }
    for (float bad_eps : {0.0f, -1e-8f, nan_f, inf_f, -inf_f}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, 0.9f, 0.999f, bad_eps, 0.0f); },
            "Adam invalid eps must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, 0.9f, 0.999f, bad_eps, 0.0f); },
            "AdamW invalid eps must throw std::invalid_argument");
    }
    for (float bad_wd : {-1e-5f, nan_f, inf_f, -inf_f}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, 0.9f, 0.999f, 1e-8f, bad_wd); },
            "Adam invalid weight_decay must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, 0.9f, 0.999f, 1e-8f, bad_wd); },
            "AdamW invalid weight_decay must throw std::invalid_argument");
    }
}

template <typename FactoryFn, typename StepCountFn>
void verify_atomic_step_corruption(FactoryFn&& make_opt,
                                   StepCountFn&& get_step_count,
                                   bool check_buffer_shape_mismatch,
                                   const char* label) {
    ai::Parameter p0(
        ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -2.0f, 0.5f, 3.0f}));
    ai::Parameter p1(ai::Tensor(ai::TensorShape({2}), std::vector<float>{-1.5f, 2.5f}));
    p0.grad = ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{0.4f, -0.8f, 1.2f, -0.4f});
    p1.grad = ai::Tensor(ai::TensorShape({2}), std::vector<float>{-0.5f, 1.5f});

    auto opt = make_opt(std::vector<ai::Parameter*>{&p0, &p1});
    opt->step();

    const ai::Tensor p0_snapshot = p0.data.clone();
    const ai::Tensor p1_snapshot = p1.data.clone();
    const std::size_t step_snapshot = get_step_count(*opt);

    // Case 1: corrupt p1.grad shape while p0 remains valid
    p1.grad = ai::Tensor(ai::TensorShape({2, 2}), 0.0f);
    ai::test::expect_throws<std::logic_error>([&]() { opt->step(); }, label);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p0.data, p0_snapshot, 0.0f, 0.0f),
                 "corrupted p1.grad must not mutate p0.data atomically");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p1.data, p1_snapshot, 0.0f, 0.0f),
                 "corrupted p1.grad must not mutate p1.data atomically");
    AI_CHECK_MSG(get_step_count(*opt) == step_snapshot,
                 "corrupted p1.grad must not advance step_count");

    // Case 2: empty p1 externally
    p1.data = ai::Tensor{};
    p1.grad = ai::Tensor{};
    ai::test::expect_throws<std::logic_error>([&]() { opt->step(); }, label);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(p0.data, p0_snapshot, 0.0f, 0.0f),
                 "emptied p1 must not mutate p0.data atomically");
    AI_CHECK_MSG(get_step_count(*opt) == step_snapshot,
                 "emptied p1 must not advance step_count");

    // Case 3: resize both p1.data and p1.grad externally to mismatch original buffer shape
    if (check_buffer_shape_mismatch) {
        p1.data = ai::Tensor(ai::TensorShape({3, 3}), 1.0f);
        p1.grad = ai::Tensor(ai::TensorShape({3, 3}), 1.0f);
        ai::test::expect_throws<std::logic_error>([&]() { opt->step(); }, label);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(p0.data, p0_snapshot, 0.0f, 0.0f),
                     "resized p1 must not mutate p0.data atomically");
        AI_CHECK_MSG(get_step_count(*opt) == step_snapshot,
                     "resized p1 must not advance step_count");
    }
}

void test_atomic_runtime_corruption_errors() {
    auto no_step = [](const ai::Optimizer&) -> std::size_t { return 0; };

    verify_atomic_step_corruption(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::SGD>(std::move(params), 0.1f);
        },
        no_step,
        false,
        "vanilla SGD must throw std::logic_error on corrupted parameter");

    verify_atomic_step_corruption(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::SGD>(std::move(params), 0.1f, 0.9f, 0.01f, true);
        },
        no_step,
        true,
        "SGD+momentum must throw std::logic_error on corrupted parameter");

    verify_atomic_step_corruption(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::Adam>(std::move(params), 0.05f);
        },
        [](const ai::Optimizer& opt) -> std::size_t {
            return static_cast<const ai::Adam&>(opt).step_count();
        },
        true,
        "Adam must throw std::logic_error on corrupted parameter");

    verify_atomic_step_corruption(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::AdamW>(std::move(params), 0.05f, 0.9f, 0.999f, 1e-8f, 0.01f);
        },
        [](const ai::Optimizer& opt) -> std::size_t {
            return static_cast<const ai::AdamW&>(opt).step_count();
        },
        true,
        "AdamW must throw std::logic_error on corrupted parameter");

    // Verify momentum buffer in SGD is not mutated on failed step().
    {
        ai::Parameter p0(ai::Tensor(ai::TensorShape({1}), 2.0f));
        ai::Parameter p1(ai::Tensor(ai::TensorShape({1}), 1.0f));
        p0.grad.fill(4.0f);
        p1.grad.fill(1.0f);
        ai::SGD sgd({&p0, &p1}, 0.5f, 0.5f);
        sgd.step();

        p1.grad = ai::Tensor(ai::TensorShape({2, 1}), 0.0f);
        ai::test::expect_throws<std::logic_error>(
            [&]() { sgd.step(); },
            "expected std::logic_error on corrupted p1.grad");

        p1.grad = ai::Tensor(ai::TensorShape({1}), 0.0f);
        p0.grad = ai::Tensor(ai::TensorShape({1}), 0.0f);
        sgd.step();
        AI_CHECK_MSG(ai::test::approx_equal(p0.data.data()[0], -1.0f, 1e-6f, 0.0f),
                     "failed step() must not mutate internal velocity buffers");
    }

    // Verify Adam moment buffers and step_count are not mutated on failed step().
    {
        ai::Parameter p0(ai::Tensor(ai::TensorShape({1}), 5.0f));
        ai::Parameter p1(ai::Tensor(ai::TensorShape({1}), 1.0f));
        p0.grad.fill(2.0f);
        p1.grad.fill(1.0f);
        ai::Adam adam({&p0, &p1}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);
        adam.step();

        p1.grad = ai::Tensor(ai::TensorShape({2, 2}), 0.0f);
        ai::test::expect_throws<std::logic_error>(
            [&]() { adam.step(); },
            "expected std::logic_error on corrupted p1.grad in Adam");
        AI_CHECK_MSG(adam.step_count() == 1, "failed Adam step() must preserve step_count");

        p1.grad = ai::Tensor(ai::TensorShape({1}), 0.0f);
        p0.grad = ai::Tensor(ai::TensorShape({1}), 0.0f);
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 2, "recovered Adam step() must advance to step_count 2");
        const float expected_delta = 0.5f * ((2.0f / 3.0f) / (std::sqrt(4.0f / 3.0f) + 1.0f));
        AI_CHECK_MSG(ai::test::approx_equal(
                         p0.data.data()[0], (5.0f - 1.0f / 3.0f) - expected_delta, 1e-6f, 0.0f),
                     "failed Adam step() must not mutate internal moment buffers");
    }
}

template <typename OptimizerFactory>
void verify_quadratic_minimization(OptimizerFactory&& make_opt,
                                   int steps,
                                   float max_final_loss,
                                   const char* label) {
    const ai::Tensor target(
        ai::TensorShape({2, 3}), std::vector<float>{1.5f, -2.0f, 0.5f, -1.0f, 0.75f, 2.5f});
    const ai::Tensor weights(
        ai::TensorShape({2, 3}), std::vector<float>{1.0f, 2.0f, 0.5f, 1.5f, 0.8f, 1.2f});

    ai::Parameter param(
        ai::Tensor(ai::TensorShape({2, 3}), std::vector<float>{-2.5f, 1.5f, -3.0f, 2.0f, -1.5f, -0.5f}));
    auto opt = make_opt(std::vector<ai::Parameter*>{&param});

    auto eval_loss = [&]() -> float {
        const auto d_arr = Eigen::Map<const Eigen::ArrayXf>(param.data.data(), 6);
        const auto t_arr = Eigen::Map<const Eigen::ArrayXf>(target.data(), 6);
        const auto w_arr = Eigen::Map<const Eigen::ArrayXf>(weights.data(), 6);
        return 0.5f * (w_arr * (d_arr - t_arr).square()).sum();
    };

    const float initial_loss = eval_loss();
    for (int i = 0; i < steps; ++i) {
        opt->zero_grad();
        ai::Tensor grad(ai::TensorShape({2, 3}));
        const auto d_arr = Eigen::Map<const Eigen::ArrayXf>(param.data.data(), 6);
        const auto t_arr = Eigen::Map<const Eigen::ArrayXf>(target.data(), 6);
        const auto w_arr = Eigen::Map<const Eigen::ArrayXf>(weights.data(), 6);
        Eigen::Map<Eigen::ArrayXf>(grad.data(), 6) = w_arr * (d_arr - t_arr);
        param.accumulate_grad(grad);
        opt->step();
        check_all_finite(param.data, label);
    }
    const float final_loss = eval_loss();
    AI_CHECK_MSG(std::isfinite(final_loss), label);
    AI_CHECK_MSG(final_loss < initial_loss * 1e-3f && final_loss < max_final_loss, label);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(param.data, target, 5e-2f, 0.0f), label);
}

void test_quadratic_minimization_integration() {
    verify_quadratic_minimization(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::SGD>(std::move(params), 0.15f);
        },
        80, 1e-4f, "vanilla SGD quadratic convergence failed");

    verify_quadratic_minimization(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::SGD>(std::move(params), 0.12f, 0.8f, 0.0f, true);
        },
        60, 1e-4f, "SGD+Nesterov quadratic convergence failed");

    verify_quadratic_minimization(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::Adam>(std::move(params), 0.1f);
        },
        150, 1e-4f, "Adam quadratic convergence failed");

    verify_quadratic_minimization(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::AdamW>(std::move(params), 0.1f, 0.9f, 0.999f, 1e-8f, 0.0f);
        },
        150, 1e-4f, "AdamW quadratic convergence failed");
}

template <typename HiddenActivationT, typename OptimizerFactory, typename... ActArgs>
void verify_sequential_ce_training(OptimizerFactory&& make_opt,
                                   int steps,
                                   const char* label,
                                   ActArgs&&... act_args) {
    ai::Sequential net;
    net.add<ai::Linear>(3, 8, ai::InitStrategy::He, 17U, true);
    net.add<HiddenActivationT>(std::forward<ActArgs>(act_args)...);
    net.add<ai::Linear>(8, 3, ai::InitStrategy::Xavier, 29U, true);

    ai::CrossEntropyLoss ce(ai::Reduction::Mean);
    auto opt = make_opt(net.parameters());

    const ai::Tensor x(
        ai::TensorShape({6, 3}),
        std::vector<float>{
             1.2f, -0.6f, 0.2f,
             0.9f, -0.4f, 0.5f,
            -1.1f,  1.0f, -0.2f,
            -0.8f,  1.3f, 0.1f,
             0.1f, -0.2f, 1.4f,
            -0.3f, -0.5f, 1.1f});
    const ai::IntTensor targets(ai::TensorShape({6}), std::vector<std::int32_t>{0, 0, 1, 1, 2, 2});

    const float initial_loss = ce.forward(net.forward(x), targets);
    AI_CHECK_MSG(std::isfinite(initial_loss), label);

    float last_loss = initial_loss;
    for (int step = 0; step < steps; ++step) {
        opt->zero_grad();
        const float loss = ce.forward(net.forward(x), targets);
        AI_CHECK_MSG(std::isfinite(loss), label);
        static_cast<void>(net.backward(ce.backward()));
        opt->step();
        last_loss = loss;
    }

    const float final_loss = ce.forward(net.forward(x), targets);
    AI_CHECK_MSG(std::isfinite(final_loss), label);
    AI_CHECK_MSG(final_loss < initial_loss * 0.25f && final_loss <= last_loss + 1e-3f, label);
    for (const ai::Parameter* param : net.parameters()) {
        check_all_finite(param->data, label);
        check_all_finite(param->grad, label);
    }
}

void test_sequential_cross_entropy_integration() {
    verify_sequential_ce_training<ai::ReLU>(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::SGD>(std::move(params), 0.15f, 0.8f, 1e-4f, true);
        },
        40, "Sequential(ReLU) + CrossEntropy + SGD Nesterov training failed");

    verify_sequential_ce_training<ai::GELU>(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::Adam>(std::move(params), 0.05f);
        },
        40, "Sequential(GELU) + CrossEntropy + Adam training failed",
        ai::GeluApproximation::Exact);

    verify_sequential_ce_training<ai::ReLU>(
        [](std::vector<ai::Parameter*> params) {
            return std::make_unique<ai::AdamW>(std::move(params), 0.05f, 0.9f, 0.999f, 1e-8f, 1e-3f);
        },
        40, "Sequential(ReLU) + CrossEntropy + AdamW training failed");
}

void test_param_groups_sgd_adam_and_adamw() {
    // AdamW multi-group
    {
        ai::Parameter p_no_decay(ai::Tensor(ai::TensorShape({2, 2}), 10.0f));
        ai::Parameter p_decay(ai::Tensor(ai::TensorShape({2, 2}), 10.0f));
        p_no_decay.zero_grad();
        p_decay.zero_grad();

        ai::ParamGroups groups{
            ai::ParamGroup{{&p_no_decay}, 0.1f, 0.0f},
            ai::ParamGroup{{&p_decay}, 0.2f, 0.1f},
        };
        ai::AdamW opt(std::move(groups), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.5f);
        AI_CHECK_MSG(opt.num_param_groups() == 2, "expected 2 param groups");
        AI_CHECK_MSG(ai::test::approx_equal(opt.lr(), 0.1f, 1e-7f, 1e-6f),
                     "lr() must match group 0");
        AI_CHECK_MSG(opt.param_groups()[1].lr == 0.2f, "group 1 lr mismatch");

        opt.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p_no_decay.data, ai::Tensor(ai::TensorShape({2, 2}), 10.0f), 0.0f, 0.0f),
                     "AdamW group with weight_decay=0 must not decay");
        const float expected_decayed = 10.0f * (1.0f - 0.2f * 0.1f);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p_decay.data, ai::Tensor(ai::TensorShape({2, 2}), expected_decayed), 1e-5f, 1e-5f),
                     "AdamW group with weight_decay>0 must decay with group lr");

        opt.set_group_lr(0, 0.05f);
        AI_CHECK_MSG(opt.param_groups()[0].lr.has_value() && opt.param_groups()[1].lr.has_value(),
                     "group lrs must remain populated after set_group_lr");
        AI_CHECK_MSG(
            ai::test::approx_equal(opt.param_groups()[0].lr.value_or(-1.0f), 0.05f, 1e-7f, 1e-6f),
            "set_group_lr(0) mismatch");
        AI_CHECK_MSG(
            ai::test::approx_equal(opt.param_groups()[1].lr.value_or(-1.0f), 0.2f, 1e-7f, 1e-6f),
            "set_group_lr(0) must not alter group 1");

        opt.set_lr(0.01f);
        AI_CHECK_MSG(opt.param_groups()[0].lr.has_value() && opt.param_groups()[1].lr.has_value(),
                     "group lrs must remain populated after set_lr");
        AI_CHECK_MSG(
            ai::test::approx_equal(opt.param_groups()[0].lr.value_or(-1.0f), 0.01f, 1e-7f, 1e-6f),
            "set_lr must update group 0");
        AI_CHECK_MSG(
            ai::test::approx_equal(opt.param_groups()[1].lr.value_or(-1.0f), 0.01f, 1e-7f, 1e-6f),
            "set_lr must update group 1");
    }

    // SGD multi-group
    {
        ai::Parameter p0(ai::Tensor(ai::TensorShape({1, 2}), 2.0f));
        ai::Parameter p1(ai::Tensor(ai::TensorShape({1, 2}), 2.0f));
        p0.grad.fill(1.0f);
        p1.grad.fill(1.0f);

        ai::SGD sgd(ai::ParamGroups{
                        ai::ParamGroup{{&p0}, std::nullopt, 0.0f},
                        ai::ParamGroup{{&p1}, 0.5f, std::nullopt},
                    },
                    0.1f,
                    0.0f,
                    1.0f,
                    false);
        sgd.step();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p0.data, ai::Tensor(ai::TensorShape({1, 2}), 1.9f), 1e-6f, 0.0f),
                     "SGD group 0 inherited lr / overridden wd mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p1.data, ai::Tensor(ai::TensorShape({1, 2}), 0.5f), 1e-6f, 0.0f),
                     "SGD group 1 overridden lr / inherited wd mismatch");
    }

    // Adam multi-group
    {
        ai::Parameter p0(ai::Tensor(ai::TensorShape({1}), 3.0f));
        ai::Parameter p1(ai::Tensor(ai::TensorShape({1}), 3.0f));
        p0.grad.fill(2.0f);
        p1.grad.fill(2.0f);
        ai::Adam adam(ai::ParamGroups{
                          ai::ParamGroup{{&p0}, 0.1f, 0.0f},
                          ai::ParamGroup{{&p1}, 0.2f, 0.0f},
                      },
                      0.05f);
        adam.step();
        AI_CHECK_MSG(ai::test::approx_equal(p0.data.data()[0], 2.9f, 1e-4f, 1e-4f),
                     "Adam group 0 step mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p1.data.data()[0], 2.8f, 1e-4f, 1e-4f),
                     "Adam group 1 step mismatch");
    }

    // Validation errors for ParamGroups and set_group_lr.
    {
        ai::Parameter p0(ai::TensorShape({1}));
        ai::Parameter p1(ai::TensorShape({1}));
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                ai::AdamW opt(ai::ParamGroups{ai::ParamGroup{{&p0}}, ai::ParamGroup{{&p0}}});
            },
            "duplicate Parameter* across ParamGroups must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                ai::SGD opt(ai::ParamGroups{ai::ParamGroup{{&p0}, -0.1f, 0.0f}}, 0.1f);
            },
            "negative group lr must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                ai::AdamW opt(ai::ParamGroups{ai::ParamGroup{{&p0}, 0.1f, -0.01f}});
            },
            "negative group weight_decay must throw std::invalid_argument");

        ai::SGD opt(ai::ParamGroups{ai::ParamGroup{{&p0}}, ai::ParamGroup{{&p1}}}, 0.1f);
        ai::test::expect_throws<std::out_of_range>(
            [&]() { opt.set_group_lr(2, 0.05f); },
            "out-of-range set_group_lr must throw std::out_of_range");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { opt.set_group_lr(0, std::numeric_limits<float>::quiet_NaN()); },
            "NaN set_group_lr must throw std::invalid_argument");
    }
}

void test_gradient_clipping_norm_and_value() {
    // 1. L2 clip_grad_norm across 1D and 3D parameters
    {
        ai::Parameter p0(ai::TensorShape({2}));
        ai::Parameter p1(ai::TensorShape({1, 1, 1}));
        p0.grad = ai::Tensor(ai::TensorShape({2}), std::vector<float>{3.0f, 0.0f});
        p1.grad.fill(4.0f);
        const double pre_norm = ai::clip_grad_norm({&p0, &p1}, 2.5, 2.0);
        AI_CHECK_MSG(std::abs(pre_norm - 5.0) < 1e-6, "pre-clip L2 norm must be 5.0");
        AI_CHECK_MSG(ai::test::approx_equal(p0.grad.data()[0], 1.5f, 1e-6f, 1e-6f),
                     "clipped grad p0[0]");
        AI_CHECK_MSG(ai::test::approx_equal(p0.grad.data()[1], 0.0f, 1e-6f, 1e-6f),
                     "clipped grad p0[1]");
        AI_CHECK_MSG(ai::test::approx_equal(p1.grad.data()[0], 2.0f, 1e-6f, 1e-6f),
                     "clipped grad p1[0]");
    }

    // 2. Norm < max_norm leaves gradients completely intact.
    {
        ai::Parameter p(ai::TensorShape({1, 2}));
        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{1.0f, -2.0f});
        const ai::Tensor saved = p.grad.clone();
        const double pre_norm = ai::clip_grad_norm({&p}, 10.0, 2.0);
        AI_CHECK_MSG(std::abs(pre_norm - std::sqrt(5.0)) < 1e-6, "pre-clip norm mismatch");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(p.grad, saved, 0.0f, 0.0f),
                     "grad < max_norm must remain untouched");
    }

    // 3. L1 and L_inf norms + zero norm + double precision overflow guard.
    {
        ai::Parameter p(ai::TensorShape({1, 2}));
        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-3.0f, 5.0f});
        const double l1 = ai::clip_grad_norm({&p}, 4.0, 1.0);
        AI_CHECK_MSG(std::abs(l1 - 8.0) < 1e-6, "L1 norm mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], -1.5f, 1e-6f, 1e-6f), "L1 clipped p[0]");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[1], 2.5f, 1e-6f, 1e-6f), "L1 clipped p[1]");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{-4.0f, 1.0f});
        const double linf =
            ai::clip_grad_norm({&p}, 2.0, std::numeric_limits<double>::infinity());
        AI_CHECK_MSG(std::abs(linf - 4.0) < 1e-6, "L_inf norm mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], -2.0f, 1e-6f, 1e-6f),
                     "L_inf clipped p[0]");

        p.grad.fill(0.0f);
        const double zero_norm = ai::clip_grad_norm({&p}, 1.0, 2.0);
        AI_CHECK_MSG(zero_norm == 0.0, "zero grad norm must return 0.0");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         p.grad, ai::Tensor(ai::TensorShape({1, 2}), 0.0f), 0.0f, 0.0f),
                     "zero grad must remain zero");

        p.grad = ai::Tensor(ai::TensorShape({1, 2}), std::vector<float>{3.0e20f, 4.0e20f});
        const double huge_norm = ai::clip_grad_norm({&p}, 5.0e19, 2.0);
        AI_CHECK_MSG(std::isfinite(huge_norm) && std::abs(huge_norm - 5.0e20) < 1.0e15,
                     "double accumulation must prevent float32 squared overflow");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], 3.0e19f, 1e14f, 1e-5f),
                     "clipped huge grad mismatch");
    }

    // 4. Non-finite gradients (+Inf / NaN)
    {
        ai::Parameter p(ai::TensorShape({1, 2}));
        p.grad = ai::Tensor(
            ai::TensorShape({1, 2}),
            std::vector<float>{std::numeric_limits<float>::infinity(), 1.0f});
        const double inf_norm = ai::clip_grad_norm({&p}, 1.0, 2.0);
        AI_CHECK_MSG(std::isinf(inf_norm), "Inf grad must yield Inf norm");
        AI_CHECK_MSG(std::isinf(p.grad.data()[0]), "Inf grad must not be corrupted into NaN");
        AI_CHECK_MSG(p.grad.data()[1] == 1.0f,
                     "finite entry must remain untouched on non-finite norm");

        p.grad = ai::Tensor(
            ai::TensorShape({1, 2}),
            std::vector<float>{std::numeric_limits<float>::quiet_NaN(), 2.0f});
        const double nan_norm = ai::clip_grad_norm({&p}, 1.0, 2.0);
        AI_CHECK_MSG(std::isnan(nan_norm), "NaN grad must yield NaN norm");
        AI_CHECK_MSG(p.grad.data()[1] == 2.0f, "finite entry must remain untouched on NaN norm");
    }

    // 5. clip_grad_norm error handling + empty params.
    {
        AI_CHECK_MSG(ai::clip_grad_norm({}, 1.0, 2.0) == 0.0,
                     "empty params clip_grad_norm must return 0.0");
        ai::Parameter p(ai::TensorShape({1}));
        p.grad.fill(1.0f);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::clip_grad_norm({&p}, 0.0, 2.0)); },
            "max_norm == 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::clip_grad_norm({&p}, -1.0, 2.0)); },
            "max_norm < 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(
                    ai::clip_grad_norm({&p}, std::numeric_limits<double>::infinity(), 2.0));
            },
            "Inf max_norm must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::clip_grad_norm({&p}, 1.0, 0.0)); },
            "norm_type == 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::clip_grad_norm({&p}, 1.0, -2.0)); },
            "norm_type < 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::clip_grad_norm({nullptr}, 1.0, 2.0)); },
            "nullptr in clip_grad_norm must throw std::invalid_argument");
    }

    // 6. clip_grad_value symmetric clamping, NaN preservation, and validation on 3D parameter.
    {
        ai::Parameter p(ai::TensorShape({1, 2, 2}));
        p.grad = ai::Tensor(
            ai::TensorShape({1, 2, 2}), std::vector<float>{-5.0f, -0.5f, 0.5f, 3.0f});
        ai::clip_grad_value({&p}, 1.25f);
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[0], -1.25f, 1e-6f, 1e-6f),
                     "clip_grad_value lower bound");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[1], -0.5f, 1e-6f, 1e-6f),
                     "clip_grad_value interior neg");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[2], 0.5f, 1e-6f, 1e-6f),
                     "clip_grad_value interior pos");
        AI_CHECK_MSG(ai::test::approx_equal(p.grad.data()[3], 1.25f, 1e-6f, 1e-6f),
                     "clip_grad_value upper bound");

        p.grad = ai::Tensor(
            ai::TensorShape({1, 2, 2}),
            std::vector<float>{std::numeric_limits<float>::quiet_NaN(), 2.0f, -2.0f, 0.0f});
        ai::clip_grad_value({&p}, 1.0f);
        AI_CHECK_MSG(std::isnan(p.grad.data()[0]), "clip_grad_value must preserve NaN");
        AI_CHECK_MSG(p.grad.data()[1] == 1.0f && p.grad.data()[2] == -1.0f,
                     "clip_grad_value must clamp finite entries alongside NaN");

        ai::clip_grad_value({}, 1.0f);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::clip_grad_value({&p}, -0.1f); },
            "negative clip_value must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::clip_grad_value({&p}, std::numeric_limits<float>::quiet_NaN()); },
            "NaN clip_value must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::clip_grad_value({nullptr}, 1.0f); },
            "nullptr in clip_grad_value must throw std::invalid_argument");
    }
}

}  // namespace

int main() {
    test_polymorphic_base_interface();
    test_sgd_vanilla_exact_steps();
    test_sgd_momentum_and_nesterov_exact_steps();
    test_sgd_weight_decay_exact_steps();
    test_adam_exact_steps();
    test_adamw_exact_steps_and_divergence_from_adam();
    test_gradient_accumulation_and_zero_grad_state_preservation();
    test_dynamic_set_lr_and_empty_parameter_list();
    test_constructor_validation_errors();
    test_atomic_runtime_corruption_errors();
    test_quadratic_minimization_integration();
    test_sequential_cross_entropy_integration();
    test_param_groups_sgd_adam_and_adamw();
    test_gradient_clipping_norm_and_value();

    std::cout << "Optimizer tests passed.\n";
    return 0;
}
