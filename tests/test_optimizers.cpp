#include "ai/optimizers.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/sequential.hpp"
#include "test_utils.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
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

struct AdamReferenceState {
    Eigen::MatrixXd m;
    Eigen::MatrixXd v;
    std::size_t step{0};
};

Eigen::MatrixXf reference_adam_step(Eigen::MatrixXf& data,
                                    const Eigen::MatrixXf& grad,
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

    const Eigen::MatrixXd data_d = data.cast<double>();
    Eigen::MatrixXd g_d = grad.cast<double>();
    if (!decoupled && weight_decay > 0.0f) {
        g_d.array() += wd_d * data_d.array();
    }

    state.m.array() = b1_d * state.m.array() + (1.0 - b1_d) * g_d.array();
    state.v.array() = b2_d * state.v.array() + (1.0 - b2_d) * g_d.array().square();

    const double bc1 = 1.0 - std::pow(b1_d, static_cast<double>(state.step));
    const double bc2 = 1.0 - std::pow(b2_d, static_cast<double>(state.step));
    const Eigen::MatrixXd m_hat = state.m / bc1;
    const Eigen::MatrixXd v_hat = state.v / bc2;

    Eigen::MatrixXd updated = data_d;
    if (decoupled && weight_decay > 0.0f) {
        updated.array() *= (1.0 - lr_d * wd_d);
    }
    updated.array() -= lr_d * (m_hat.array() / (v_hat.array().sqrt() + eps_d));
    data = updated.cast<float>();
    return data;
}

void test_polymorphic_base_interface() {
    ai::Parameter w(Eigen::MatrixXf::Constant(2, 2, 1.0f));
    ai::Parameter b(Eigen::MatrixXf::Constant(1, 2, -0.5f));
    w.grad = Eigen::MatrixXf::Constant(2, 2, 0.5f);
    b.grad = Eigen::MatrixXf::Constant(1, 2, -1.0f);

    std::vector<std::unique_ptr<ai::Optimizer>> opts;
    opts.push_back(std::make_unique<ai::SGD>(std::vector<ai::Parameter*>{&w, &b}, 0.1f));
    opts.push_back(std::make_unique<ai::Adam>(std::vector<ai::Parameter*>{&w, &b}, 0.05f));
    opts.push_back(std::make_unique<ai::AdamW>(std::vector<ai::Parameter*>{&w, &b}, 0.02f));

    AI_CHECK_MSG(approx_equal(opts[0]->lr(), 0.1f, 1e-7f, 0.0f), "polymorphic SGD lr mismatch");
    AI_CHECK_MSG(approx_equal(opts[1]->lr(), 0.05f, 1e-7f, 0.0f), "polymorphic Adam lr mismatch");
    AI_CHECK_MSG(approx_equal(opts[2]->lr(), 0.02f, 1e-7f, 0.0f), "polymorphic AdamW lr mismatch");

    for (const auto& opt : opts) {
        AI_CHECK_MSG(opt->parameters().size() == 2, "parameters() size mismatch");
        AI_CHECK_MSG(opt->parameters()[0] == &w && opt->parameters()[1] == &b,
              "parameters() pointer order mismatch");
        opt->step();
        AI_CHECK_MSG(w.grad.isApprox(Eigen::MatrixXf::Constant(2, 2, 0.5f), 0.0f),
              "step() must never mutate w.grad");
        AI_CHECK_MSG(b.grad.isApprox(Eigen::MatrixXf::Constant(1, 2, -1.0f), 0.0f),
              "step() must never mutate b.grad");
    }

    opts[0]->set_lr(0.25f);
    AI_CHECK_MSG(approx_equal(opts[0]->lr(), 0.25f, 1e-7f, 0.0f),
          "polymorphic set_lr mismatch");
    opts[0]->zero_grad();
    AI_CHECK_MSG(w.grad.isZero(0.0f) && b.grad.isZero(0.0f),
          "polymorphic zero_grad() must reset all registered gradients");
}

void test_sgd_vanilla_exact_steps() {
    ai::Parameter p((Eigen::MatrixXf(2, 2) << 1.0f, -2.0f, 0.5f, 4.0f).finished());
    ai::SGD sgd({&p}, 0.25f);

    AI_CHECK_MSG(approx_equal(sgd.lr(), 0.25f, 0.0f, 0.0f), "SGD lr mismatch");
    AI_CHECK_MSG(approx_equal(sgd.momentum(), 0.0f, 0.0f, 0.0f), "SGD default momentum mismatch");
    AI_CHECK_MSG(approx_equal(sgd.weight_decay(), 0.0f, 0.0f, 0.0f), "SGD default weight_decay mismatch");
    AI_CHECK_MSG(!sgd.nesterov(), "SGD default nesterov mismatch");

    // Step 1
    p.grad << 2.0f, -4.0f, 1.0f, 8.0f;
    sgd.step();
    AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(2, 2) << 0.5f, -1.0f, 0.25f, 2.0f).finished(), 1e-6f),
          "vanilla SGD step 1 mismatch");
    AI_CHECK_MSG(p.grad.isApprox((Eigen::MatrixXf(2, 2) << 2.0f, -4.0f, 1.0f, 8.0f).finished(), 0.0f),
          "vanilla SGD step 1 must preserve grad");

    // Step 2
    p.grad << -1.0f, 2.0f, 3.0f, -4.0f;
    sgd.step();
    AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(2, 2) << 0.75f, -1.5f, -0.5f, 3.0f).finished(), 1e-6f),
          "vanilla SGD step 2 mismatch");

    // Step 3
    p.grad << 0.5f, -0.5f, -2.0f, 1.0f;
    sgd.step();
    AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(2, 2) << 0.625f, -1.375f, 0.0f, 2.75f).finished(), 1e-6f),
          "vanilla SGD step 3 mismatch");
}

void test_sgd_momentum_and_nesterov_exact_steps() {
    // Standard momentum (nesterov = false)
    {
        ai::Parameter p((Eigen::MatrixXf(1, 2) << 2.0f, -1.0f).finished());
        ai::SGD sgd({&p}, 0.5f, 0.5f, 0.0f, false);
        AI_CHECK_MSG(approx_equal(sgd.momentum(), 0.5f, 0.0f, 0.0f), "SGD momentum getter mismatch");
        AI_CHECK_MSG(!sgd.nesterov(), "SGD nesterov false getter mismatch");

        p.grad << 4.0f, -2.0f;
        sgd.step();
        AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(1, 2) << 0.0f, 0.0f).finished(), 1e-6f),
              "SGD momentum step 1 mismatch");

        p.grad << 2.0f, 1.0f;
        sgd.step();
        AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(1, 2) << -2.0f, 0.0f).finished(), 1e-6f),
              "SGD momentum step 2 mismatch");

        p.grad << -1.0f, 3.0f;
        sgd.step();
        AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(1, 2) << -2.5f, -1.5f).finished(), 1e-6f),
              "SGD momentum step 3 mismatch");
    }

    // Nesterov momentum (nesterov = true)
    {
        ai::Parameter p((Eigen::MatrixXf(1, 2) << 2.0f, -1.0f).finished());
        ai::SGD sgd({&p}, 0.5f, 0.5f, 0.0f, true);
        AI_CHECK_MSG(sgd.nesterov(), "SGD nesterov true getter mismatch");

        p.grad << 4.0f, -2.0f;
        sgd.step();
        AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(1, 2) << -1.0f, 0.5f).finished(), 1e-6f),
              "SGD Nesterov step 1 mismatch");

        p.grad << 2.0f, 1.0f;
        sgd.step();
        AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(1, 2) << -3.0f, 0.0f).finished(), 1e-6f),
              "SGD Nesterov step 2 mismatch");

        p.grad << -1.0f, 3.0f;
        sgd.step();
        AI_CHECK_MSG(p.data.isApprox((Eigen::MatrixXf(1, 2) << -2.75f, -2.25f).finished(), 1e-6f),
              "SGD Nesterov step 3 mismatch");
    }
}

void test_sgd_weight_decay_exact_steps() {
    // Weight decay without momentum; grad stays untouched across steps.
    {
        ai::Parameter p((Eigen::MatrixXf(1, 1) << 4.0f).finished());
        p.grad << 1.0f;
        ai::SGD sgd({&p}, 0.5f, 0.0f, 0.25f, false);
        AI_CHECK_MSG(approx_equal(sgd.weight_decay(), 0.25f, 0.0f, 0.0f),
              "SGD weight_decay getter mismatch");

        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 3.0f, 1e-6f, 0.0f),
              "SGD weight_decay step 1 mismatch");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 1.0f, 0.0f, 0.0f),
              "SGD weight_decay must not modify p.grad");

        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 2.125f, 1e-6f, 0.0f),
              "SGD weight_decay step 2 mismatch");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 1.0f, 0.0f, 0.0f),
              "SGD weight_decay step 2 must not modify p.grad");

        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 1.359375f, 1e-6f, 0.0f),
              "SGD weight_decay step 3 mismatch");
    }

    // Weight decay + Nesterov momentum
    {
        ai::Parameter p((Eigen::MatrixXf(1, 1) << 4.0f).finished());
        ai::SGD sgd({&p}, 0.5f, 0.5f, 0.25f, true);

        p.grad << 1.0f;
        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 2.5f, 1e-6f, 0.0f),
              "SGD weight_decay + Nesterov step 1 mismatch");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 1.0f, 0.0f, 0.0f),
              "SGD weight_decay + Nesterov must leave p.grad untouched");

        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 1.03125f, 1e-6f, 0.0f),
              "SGD weight_decay + Nesterov step 2 mismatch");

        p.grad << -0.5f;
        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 0.884765625f, 1e-6f, 0.0f),
              "SGD weight_decay + Nesterov step 3 mismatch");
    }

    // Weight decay + classical momentum (nesterov = false) against double reference
    {
        Eigen::MatrixXf init(2, 2);
        init <<  1.5f, -2.0f,
                 0.5f,  3.0f;
        ai::Parameter p(init);
        constexpr float kLr = 0.1f;
        constexpr float kMom = 0.8f;
        constexpr float kWd = 0.05f;
        ai::SGD sgd({&p}, kLr, kMom, kWd, false);

        Eigen::MatrixXd ref_data = init.cast<double>();
        Eigen::MatrixXd ref_v = Eigen::MatrixXd::Zero(2, 2);

        std::vector<Eigen::MatrixXf> grads(4, Eigen::MatrixXf(2, 2));
        grads[0] <<  0.5f, -1.0f,  0.25f, 1.5f;
        grads[1] << -0.3f,  0.8f, -0.5f,  0.2f;
        grads[2] <<  0.1f, -0.2f,  0.9f, -0.6f;
        grads[3] <<  0.0f,  0.0f,  0.0f,  0.0f;

        for (std::size_t t = 0; t < grads.size(); ++t) {
            p.grad = grads[t];
            sgd.step();

            const Eigen::MatrixXd g_eff =
                grads[t].cast<double>().array() + static_cast<double>(kWd) * ref_data.array();
            ref_v.array() = static_cast<double>(kMom) * ref_v.array() + g_eff.array();
            ref_data.array() -= static_cast<double>(kLr) * ref_v.array();

            AI_CHECK_MSG(p.data.isApprox(ref_data.cast<float>(), 1e-5f),
                  "SGD weight_decay + classical momentum must match double reference");
        }
    }
}

void test_adam_exact_steps() {
    // Exact dyadic analytical check without weight decay (t = 1, 2, 3)
    {
        ai::Parameter p((Eigen::MatrixXf(1, 2) << 2.0f, -1.0f).finished());
        ai::Adam adam({&p}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);

        AI_CHECK_MSG(adam.step_count() == 0, "Adam initial step_count must be 0");
        AI_CHECK_MSG(approx_equal(adam.beta1(), 0.5f, 0.0f, 0.0f), "Adam beta1 getter mismatch");
        AI_CHECK_MSG(approx_equal(adam.beta2(), 0.5f, 0.0f, 0.0f), "Adam beta2 getter mismatch");
        AI_CHECK_MSG(approx_equal(adam.eps(), 1.0f, 0.0f, 0.0f), "Adam eps getter mismatch");
        AI_CHECK_MSG(approx_equal(adam.weight_decay(), 0.0f, 0.0f, 0.0f), "Adam weight_decay getter mismatch");

        // t = 1: m_hat = [2, -2], v_hat = [4, 4], step = 0.5 * [2/3, -2/3]
        p.grad << 2.0f, -2.0f;
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 1, "Adam step_count must be 1");
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 5.0f / 3.0f, 1e-6f, 0.0f), "Adam step 1 col 0 mismatch");
        AI_CHECK_MSG(approx_equal(p.data(0, 1), -2.0f / 3.0f, 1e-6f, 0.0f), "Adam step 1 col 1 mismatch");
        AI_CHECK_MSG(p.grad.isApprox((Eigen::MatrixXf(1, 2) << 2.0f, -2.0f).finished(), 0.0f),
              "Adam must not mutate p.grad");

        // t = 2: m = [1.5, -1.5], v = [3, 3], bc = 0.75 -> m_hat = [2, -2], v_hat = [4, 4]
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 2, "Adam step_count must be 2");
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 4.0f / 3.0f, 1e-6f, 0.0f), "Adam step 2 col 0 mismatch");
        AI_CHECK_MSG(approx_equal(p.data(0, 1), -1.0f / 3.0f, 1e-6f, 0.0f), "Adam step 2 col 1 mismatch");

        // t = 3: grad = [-1, 1], m = [0.25, -0.25], v = [2, 2], bc = 0.875
        p.grad << -1.0f, 1.0f;
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 3, "Adam step_count must be 3");
        const float m_hat = 0.25f / 0.875f;
        const float v_hat = 2.0f / 0.875f;
        const float delta = 0.5f * (m_hat / (std::sqrt(v_hat) + 1.0f));
        AI_CHECK_MSG(approx_equal(p.data(0, 0), (4.0f / 3.0f) - delta, 1e-6f, 0.0f),
              "Adam step 3 col 0 mismatch");
        AI_CHECK_MSG(approx_equal(p.data(0, 1), (-1.0f / 3.0f) + delta, 1e-6f, 0.0f),
              "Adam step 3 col 1 mismatch");
    }

    // Standard defaults (beta1 = 0.9, beta2 = 0.999, eps = 1e-8) with coupled L2 weight_decay
    {
        Eigen::MatrixXf init(2, 2);
        init <<  1.25f, -0.75f,
                 0.50f,  2.00f;
        ai::Parameter p(init);
        ai::Adam adam({&p}, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.1f);

        AdamReferenceState ref{
            Eigen::MatrixXd::Zero(2, 2),
            Eigen::MatrixXd::Zero(2, 2),
            0,
        };
        Eigen::MatrixXf ref_data = init;

        std::vector<Eigen::MatrixXf> grads(3, Eigen::MatrixXf(2, 2));
        grads[0] <<  0.4f, -0.8f,  1.2f, -0.3f;
        grads[1] << -0.6f,  0.5f,  0.2f,  0.9f;
        grads[2] <<  0.1f,  0.3f, -0.7f, -0.4f;

        for (std::size_t t = 0; t < grads.size(); ++t) {
            p.grad = grads[t];
            adam.step();
            reference_adam_step(ref_data, grads[t], ref, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.1f, false);
            AI_CHECK_MSG(adam.step_count() == t + 1, "Adam coupled step_count mismatch");
            AI_CHECK_MSG(p.data.isApprox(ref_data, 1e-5f),
                  "Adam coupled L2 step must match double reference");
        }
    }

    // Edge case: beta1 == 0.0f and beta2 == 0.0f (valid boundary in [0, 1))
    {
        ai::Parameter p((Eigen::MatrixXf(1, 2) << 1.0f, -2.0f).finished());
        p.grad << 3.0f, -4.0f;
        ai::Adam adam({&p}, 0.1f, 0.0f, 0.0f, 1.0f, 0.0f);
        adam.step();
        // m_hat = g, v_hat = g^2 -> delta = 0.1 * g / (|g| + 1) = [0.1 * 3/4, -0.1 * 4/5]
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 1.0f - 0.075f, 1e-6f, 0.0f),
              "Adam beta1=beta2=0 col 0 mismatch");
        AI_CHECK_MSG(approx_equal(p.data(0, 1), -2.0f + 0.08f, 1e-6f, 0.0f),
              "Adam beta1=beta2=0 col 1 mismatch");
    }

    // High-beta bias-correction precision check (beta near 1 without cancellation)
    {
        ai::Parameter p((Eigen::MatrixXf(1, 1) << 1.0f).finished());
        p.grad << 2.0f;
        constexpr float kBeta1 = 0.9999f;
        constexpr float kBeta2 = 0.99999f;
        ai::Adam adam({&p}, 0.1f, kBeta1, kBeta2, 1e-8f, 0.0f);
        AdamReferenceState ref{Eigen::MatrixXd::Zero(1, 1), Eigen::MatrixXd::Zero(1, 1), 0};
        Eigen::MatrixXf ref_data = p.data;

        for (int t = 0; t < 3; ++t) {
            adam.step();
            reference_adam_step(ref_data, p.grad, ref, 0.1f, kBeta1, kBeta2, 1e-8f, 0.0f, false);
            AI_CHECK_MSG(std::isfinite(p.data(0, 0)), "high-beta Adam output must be finite");
            AI_CHECK_MSG(approx_equal(p.data(0, 0), ref_data(0, 0), 1e-5f, 1e-5f),
                  "high-beta Adam must match double reference without cancellation");
        }
    }
}

void test_adamw_exact_steps_and_divergence_from_adam() {
    // 1. With grad == 0 and weight_decay > 0, AdamW decays purely by (1 - lr * wd)
    //    whereas coupled Adam injects wd * data into m_t and v_t.
    {
        Eigen::MatrixXf init(1, 2);
        init << 2.0f, -4.0f;

        ai::Parameter p_adam(init);
        ai::Parameter p_adamw(init);
        p_adam.grad.setZero();
        p_adamw.grad.setZero();

        constexpr float kLr = 0.1f;
        constexpr float kWd = 0.5f;
        ai::Adam adam({&p_adam}, kLr, 0.9f, 0.999f, 1e-8f, kWd);
        ai::AdamW adamw({&p_adamw}, kLr, 0.9f, 0.999f, 1e-8f, kWd);

        AI_CHECK_MSG(adamw.step_count() == 0, "AdamW initial step_count must be 0");
        AI_CHECK_MSG(approx_equal(adamw.beta1(), 0.9f, 0.0f, 0.0f), "AdamW beta1 getter mismatch");
        AI_CHECK_MSG(approx_equal(adamw.beta2(), 0.999f, 0.0f, 0.0f), "AdamW beta2 getter mismatch");
        AI_CHECK_MSG(approx_equal(adamw.eps(), 1e-8f, 0.0f, 0.0f), "AdamW eps getter mismatch");
        AI_CHECK_MSG(approx_equal(adamw.weight_decay(), kWd, 0.0f, 0.0f), "AdamW weight_decay getter mismatch");

        const float factor = 1.0f - kLr * kWd;  // 0.95f
        for (std::size_t t = 1; t <= 3; ++t) {
            adam.step();
            adamw.step();
            AI_CHECK_MSG(adamw.step_count() == t, "AdamW step_count mismatch");

            const float pow_f = std::pow(factor, static_cast<float>(t));
            AI_CHECK_MSG(approx_equal(p_adamw.data(0, 0), 2.0f * pow_f, 1e-6f, 0.0f),
                  "AdamW zero-grad decay col 0 mismatch");
            AI_CHECK_MSG(approx_equal(p_adamw.data(0, 1), -4.0f * pow_f, 1e-6f, 0.0f),
                  "AdamW zero-grad decay col 1 mismatch");
        }

        // After 1st step on [2, -4]: AdamW gives [1.9, -3.8], while Adam takes ~0.1 adaptive step.
        // After 3 steps they must remain distinctly different.
        AI_CHECK_MSG(!p_adam.data.isApprox(p_adamw.data, 1e-3f),
              "Adam and AdamW must diverge with zero gradients and positive weight decay");
    }

    // 2. With non-zero gradients and weight_decay > 0 over t = 1, 2, 3:
    //    both match their exact formulas and differ from each other.
    {
        Eigen::MatrixXf init(1, 2);
        init << 2.0f, -3.0f;

        ai::Parameter p_adam(init);
        ai::Parameter p_adamw(init);

        constexpr float kLr = 0.1f;
        constexpr float kBeta1 = 0.5f;
        constexpr float kBeta2 = 0.75f;
        constexpr float kEps = 1e-2f;
        constexpr float kWd = 0.25f;

        ai::Adam adam({&p_adam}, kLr, kBeta1, kBeta2, kEps, kWd);
        ai::AdamW adamw({&p_adamw}, kLr, kBeta1, kBeta2, kEps, kWd);

        AdamReferenceState ref_adam_state{Eigen::MatrixXd::Zero(1, 2), Eigen::MatrixXd::Zero(1, 2), 0};
        AdamReferenceState ref_adamw_state{Eigen::MatrixXd::Zero(1, 2), Eigen::MatrixXd::Zero(1, 2), 0};
        Eigen::MatrixXf ref_adam_data = init;
        Eigen::MatrixXf ref_adamw_data = init;

        std::vector<Eigen::MatrixXf> grads(3, Eigen::MatrixXf(1, 2));
        grads[0] <<  1.5f, -0.5f;
        grads[1] << -0.75f, 1.25f;
        grads[2] <<  0.25f, -1.0f;

        for (std::size_t t = 0; t < grads.size(); ++t) {
            p_adam.grad = grads[t];
            p_adamw.grad = grads[t];
            adam.step();
            adamw.step();

            reference_adam_step(ref_adam_data, grads[t], ref_adam_state,
                                kLr, kBeta1, kBeta2, kEps, kWd, false);
            reference_adam_step(ref_adamw_data, grads[t], ref_adamw_state,
                                kLr, kBeta1, kBeta2, kEps, kWd, true);

            AI_CHECK_MSG(p_adam.data.isApprox(ref_adam_data, 1e-5f),
                  "Adam non-zero grad exact step mismatch");
            AI_CHECK_MSG(p_adamw.data.isApprox(ref_adamw_data, 1e-5f),
                  "AdamW non-zero grad exact step mismatch");
            AI_CHECK_MSG(!p_adam.data.isApprox(p_adamw.data, 1e-3f),
                  "Adam and AdamW must diverge with non-zero gradients and weight decay");
        }
    }

    // 3. Default hyperparameters (beta1=0.9, beta2=0.999, eps=1e-8) over 10 steps
    //    for both AdamW(wd=0) and AdamW(wd=0.01) including zero and tiny gradients.
    for (float wd : {0.0f, 0.01f}) {
        Eigen::MatrixXf init(2, 2);
        init <<  1.0f, -1.5f,
                 0.25f, 2.5f;
        ai::Parameter p(init);
        constexpr float kLr = 1e-3f;
        ai::AdamW adamw({&p}, kLr, 0.9f, 0.999f, 1e-8f, wd);

        AdamReferenceState ref_state{Eigen::MatrixXd::Zero(2, 2), Eigen::MatrixXd::Zero(2, 2), 0};
        Eigen::MatrixXf ref_data = init;

        for (int t = 0; t < 10; ++t) {
            Eigen::MatrixXf g(2, 2);
            if (t == 0) {
                g << 0.0f, 1e-9f, -0.5f, 1.25f;
            } else {
                const float s = static_cast<float>(t);
                g << 0.2f * s, -0.15f * s, 0.05f, -0.3f / s;
            }
            p.grad = g;
            adamw.step();
            reference_adam_step(ref_data, g, ref_state, kLr, 0.9f, 0.999f, 1e-8f, wd, true);
            AI_CHECK_MSG(p.data.isApprox(ref_data, 1e-5f),
                  "AdamW default-hyperparameter multi-step must match double reference");
        }
    }
}

void test_gradient_accumulation_and_zero_grad_state_preservation() {
    // SGD with momentum: accumulate gradients across 2 backward passes before step,
    // verify step leaves grad intact, and zero_grad preserves velocity buffer.
    {
        ai::Parameter p((Eigen::MatrixXf(1, 1) << 5.0f).finished());
        ai::SGD sgd({&p}, 0.5f, 0.5f);

        p.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, 1.0f));
        p.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, 3.0f));
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 4.0f, 0.0f, 0.0f),
              "accumulated gradient mismatch before step");

        // Step 1 uses accumulated grad = 4.0: v_1 = 4.0, data = 5.0 - 0.5 * 4.0 = 3.0
        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 3.0f, 1e-6f, 0.0f),
              "SGD accumulated step mismatch");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 4.0f, 0.0f, 0.0f),
              "SGD step must not reset p.grad");

        // zero_grad resets p.grad to 0, preserving v_1 = 4.0.
        sgd.zero_grad();
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 0.0f, 0.0f, 0.0f),
              "SGD zero_grad must clear p.grad");

        // Step 2 with grad == 0 still moves via preserved velocity:
        // v_2 = 0.5 * 4.0 + 0 = 2.0, data = 3.0 - 0.5 * 2.0 = 2.0
        sgd.step();
        AI_CHECK_MSG(approx_equal(p.data(0, 0), 2.0f, 1e-6f, 0.0f),
              "SGD zero_grad must preserve velocity state");
    }

    // Adam / AdamW: accumulate grads, step leaves grad intact, zero_grad preserves m, v, step_count
    {
        ai::Parameter p_adam((Eigen::MatrixXf(1, 1) << 5.0f).finished());
        ai::Parameter p_adamw((Eigen::MatrixXf(1, 1) << 5.0f).finished());
        ai::Adam adam({&p_adam}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);
        ai::AdamW adamw({&p_adamw}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);

        p_adam.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, 1.0f));
        p_adam.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, 1.0f));
        p_adamw.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, 1.0f));
        p_adamw.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, 1.0f));

        adam.step();
        adamw.step();
        AI_CHECK_MSG(approx_equal(p_adam.grad(0, 0), 2.0f, 0.0f, 0.0f),
              "Adam step must not reset grad");
        AI_CHECK_MSG(approx_equal(p_adamw.grad(0, 0), 2.0f, 0.0f, 0.0f),
              "AdamW step must not reset grad");

        const float after_step1 = 5.0f - (1.0f / 3.0f);
        AI_CHECK_MSG(approx_equal(p_adam.data(0, 0), after_step1, 1e-6f, 0.0f),
              "Adam step 1 after accumulation mismatch");
        AI_CHECK_MSG(approx_equal(p_adamw.data(0, 0), after_step1, 1e-6f, 0.0f),
              "AdamW step 1 after accumulation mismatch");

        adam.zero_grad();
        adamw.zero_grad();
        AI_CHECK_MSG(p_adam.grad.isZero(0.0f) && p_adamw.grad.isZero(0.0f),
              "zero_grad must clear grad");
        AI_CHECK_MSG(adam.step_count() == 1 && adamw.step_count() == 1,
              "zero_grad must preserve step_count");

        // Step 2 with grad == 0 uses preserved m_1 = 1.0, v_1 = 2.0, step_count = 2:
        // m_2 = 0.5, v_2 = 1.0, bc = 0.75 -> m_hat = 2/3, v_hat = 4/3
        adam.step();
        adamw.step();
        AI_CHECK_MSG(adam.step_count() == 2 && adamw.step_count() == 2,
              "step_count must increment from preserved count");
        const float expected_delta = 0.5f * ((2.0f / 3.0f) / (std::sqrt(4.0f / 3.0f) + 1.0f));
        AI_CHECK_MSG(approx_equal(p_adam.data(0, 0), after_step1 - expected_delta, 1e-6f, 0.0f),
              "Adam step 2 after zero_grad must use preserved moments");
        AI_CHECK_MSG(approx_equal(p_adamw.data(0, 0), after_step1 - expected_delta, 1e-6f, 0.0f),
              "AdamW step 2 after zero_grad must use preserved moments");
    }

    // Multiple Sequential::backward() calls before Optimizer::step()
    {
        ai::Sequential net;
        net.add<ai::Linear>(2, 2, ai::InitStrategy::Xavier, 51U, true);
        ai::MSELoss mse(ai::Reduction::Mean);
        ai::Adam adam(net.parameters(), 1e-2f);

        Eigen::MatrixXf x1(1, 2);
        x1 << 1.0f, -0.5f;
        Eigen::MatrixXf y1(1, 2);
        y1 << 0.5f, 1.0f;

        Eigen::MatrixXf x2(1, 2);
        x2 << -0.5f, 1.5f;
        Eigen::MatrixXf y2(1, 2);
        y2 << -1.0f, 0.0f;

        adam.zero_grad();
        (void)mse.forward(net.forward(x1), y1);
        (void)net.backward(mse.backward());
        const Eigen::MatrixXf grad_after_first = net.parameters()[0]->grad;

        (void)mse.forward(net.forward(x2), y2);
        (void)net.backward(mse.backward());
        const Eigen::MatrixXf grad_accumulated = net.parameters()[0]->grad;
        AI_CHECK_MSG(!grad_accumulated.isApprox(grad_after_first, 1e-6f),
              "second backward() before step() must accumulate gradients");

        adam.step();
        AI_CHECK_MSG(net.parameters()[0]->grad.isApprox(grad_accumulated, 0.0f),
              "Optimizer::step() on Sequential parameters must not clear gradients");
        AI_CHECK_MSG(adam.step_count() == 1, "Adam step_count must be 1 after accumulated step");

        adam.zero_grad();
        for (const ai::Parameter* param : net.parameters()) {
            AI_CHECK_MSG(param->grad.isZero(0.0f),
                  "Optimizer::zero_grad() must clear all Sequential gradients");
        }
        AI_CHECK_MSG(adam.step_count() == 1,
              "Optimizer::zero_grad() must preserve Sequential optimizer step_count");
    }
}

void test_dynamic_set_lr_and_empty_parameter_list() {
    // Dynamic set_lr including lr == 0.0f while preserving moments and step_count
    {
        ai::Parameter p((Eigen::MatrixXf(1, 1) << 3.0f).finished());
        p.grad << 2.0f;
        ai::Adam adam({&p}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);

        adam.step();
        AI_CHECK_MSG(adam.step_count() == 1, "step_count must be 1 before set_lr");
        const float after_s1 = p.data(0, 0);

        adam.set_lr(0.0f);
        AI_CHECK_MSG(approx_equal(adam.lr(), 0.0f, 0.0f, 0.0f), "set_lr(0.0f) mismatch");
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 2, "step_count must advance even with lr == 0");
        AI_CHECK_MSG(approx_equal(p.data(0, 0), after_s1, 0.0f, 0.0f),
              "step() with lr == 0 must not change parameter data");

        adam.set_lr(0.25f);
        AI_CHECK_MSG(approx_equal(adam.lr(), 0.25f, 0.0f, 0.0f), "set_lr(0.25f) mismatch");
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 3, "step_count must be 3 after resuming lr");
        AI_CHECK_MSG(p.data(0, 0) < after_s1, "resuming positive lr must update parameter");

        // Invalid set_lr must throw and preserve previous lr
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(-0.01f); },
            "set_lr with negative value must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(nan_f); },
            "set_lr with NaN must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(inf_f); },
            "set_lr with +Inf must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { adam.set_lr(-inf_f); },
            "set_lr with -Inf must throw std::invalid_argument");
        AI_CHECK_MSG(approx_equal(adam.lr(), 0.25f, 0.0f, 0.0f),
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
            AI_CHECK_MSG(approx_equal(opt->lr(), 0.05f, 1e-7f, 0.0f),
                  "set_lr on empty optimizer must still work");
            expect_throws<std::invalid_argument>(
                [&]() { opt->set_lr(-1.0f); },
                "invalid set_lr on empty optimizer must throw std::invalid_argument");
        }
        AI_CHECK_MSG(adam.step_count() == 0 && adamw.step_count() == 0,
              "step() on empty parameter list must be a true no-op preserving step_count == 0");
    }
}

void test_constructor_validation_errors() {
    ai::Parameter valid_p(2, 2);
    ai::Parameter valid_p2(1, 3);
    ai::Parameter empty_p;
    ai::Parameter mismatched_p(2, 2);
    mismatched_p.grad = Eigen::MatrixXf::Zero(1, 2);

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // Base Optimizer validations (shared across SGD, Adam, AdamW)
    for (float bad_lr : {-0.1f, nan_f, inf_f, -inf_f}) {
        expect_throws<std::invalid_argument>(
            [&]() { ai::SGD opt({&valid_p}, bad_lr); },
            "SGD invalid lr must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, bad_lr); },
            "Adam invalid lr must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, bad_lr); },
            "AdamW invalid lr must throw std::invalid_argument");
    }

    expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&valid_p, nullptr}, 0.1f); },
        "SGD with nullptr parameter must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({nullptr}, 1e-3f); },
        "Adam with nullptr parameter must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&valid_p, nullptr}, 1e-3f); },
        "AdamW with nullptr parameter must throw std::invalid_argument");

    expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&empty_p}, 0.1f); },
        "SGD with empty Parameter must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({&valid_p, &empty_p}, 1e-3f); },
        "Adam with empty Parameter must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&empty_p}, 1e-3f); },
        "AdamW with empty Parameter must throw std::invalid_argument");

    expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&mismatched_p}, 0.1f); },
        "SGD with mismatched Parameter shapes must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({&mismatched_p}, 1e-3f); },
        "Adam with mismatched Parameter shapes must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&mismatched_p}, 1e-3f); },
        "AdamW with mismatched Parameter shapes must throw std::invalid_argument");

    expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&valid_p, &valid_p2, &valid_p}, 0.1f); },
        "SGD with duplicate Parameter* must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::Adam opt({&valid_p, &valid_p}, 1e-3f); },
        "Adam with duplicate Parameter* must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { ai::AdamW opt({&valid_p, &valid_p2, &valid_p2}, 1e-3f); },
        "AdamW with duplicate Parameter* must throw std::invalid_argument");

    // SGD-specific hyperparameter validations
    for (float bad_m : {-0.1f, nan_f, inf_f, -inf_f}) {
        expect_throws<std::invalid_argument>(
            [&]() { ai::SGD opt({&valid_p}, 0.1f, bad_m); },
            "SGD invalid momentum must throw std::invalid_argument");
    }
    for (float bad_wd : {-1e-4f, nan_f, inf_f, -inf_f}) {
        expect_throws<std::invalid_argument>(
            [&]() { ai::SGD opt({&valid_p}, 0.1f, 0.0f, bad_wd); },
            "SGD invalid weight_decay must throw std::invalid_argument");
    }
    expect_throws<std::invalid_argument>(
        [&]() { ai::SGD opt({&valid_p}, 0.1f, 0.0f, 0.0f, true); },
        "SGD with nesterov=true and momentum=0 must throw std::invalid_argument");

    // Adam and AdamW hyperparameter validations
    for (float bad_beta : {-0.01f, 1.0f, 1.5f, nan_f, inf_f, -inf_f}) {
        expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, bad_beta, 0.999f, 1e-8f, 0.0f); },
            "Adam invalid beta1 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, 0.9f, bad_beta, 1e-8f, 0.0f); },
            "Adam invalid beta2 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, bad_beta, 0.999f, 1e-8f, 0.0f); },
            "AdamW invalid beta1 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, 0.9f, bad_beta, 1e-8f, 0.0f); },
            "AdamW invalid beta2 must throw std::invalid_argument");
    }
    for (float bad_eps : {0.0f, -1e-8f, nan_f, inf_f, -inf_f}) {
        expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, 0.9f, 0.999f, bad_eps, 0.0f); },
            "Adam invalid eps must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, 0.9f, 0.999f, bad_eps, 0.0f); },
            "AdamW invalid eps must throw std::invalid_argument");
    }
    for (float bad_wd : {-1e-5f, nan_f, inf_f, -inf_f}) {
        expect_throws<std::invalid_argument>(
            [&]() { ai::Adam opt({&valid_p}, 1e-3f, 0.9f, 0.999f, 1e-8f, bad_wd); },
            "Adam invalid weight_decay must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::AdamW opt({&valid_p}, 1e-3f, 0.9f, 0.999f, 1e-8f, bad_wd); },
            "AdamW invalid weight_decay must throw std::invalid_argument");
    }
}

template <typename FactoryFn, typename StepCountFn>
void verify_atomic_step_corruption(FactoryFn&& make_opt,
                                   StepCountFn&& get_step_count,
                                   bool check_buffer_shape_mismatch,
                                   const char* label) {
    ai::Parameter p0((Eigen::MatrixXf(2, 2) << 1.0f, -2.0f, 0.5f, 3.0f).finished());
    ai::Parameter p1((Eigen::MatrixXf(1, 2) << -1.5f, 2.5f).finished());
    p0.grad << 0.4f, -0.8f, 1.2f, -0.4f;
    p1.grad << -0.5f, 1.5f;

    auto opt = make_opt(std::vector<ai::Parameter*>{&p0, &p1});
    // Advance once to populate internal velocity / moment / step_count state
    opt->step();

    const Eigen::MatrixXf p0_snapshot = p0.data;
    const Eigen::MatrixXf p1_snapshot = p1.data;
    const std::size_t step_snapshot = get_step_count(*opt);

    // Case 1: corrupt p1.grad shape while p0 remains valid
    p1.grad = Eigen::MatrixXf::Zero(2, 2);
    expect_throws<std::logic_error>(
        [&]() { opt->step(); },
        label);
    AI_CHECK_MSG(p0.data.isApprox(p0_snapshot, 0.0f),
          "corrupted p1.grad must not mutate p0.data atomically");
    AI_CHECK_MSG(p1.data.isApprox(p1_snapshot, 0.0f),
          "corrupted p1.grad must not mutate p1.data atomically");
    AI_CHECK_MSG(get_step_count(*opt) == step_snapshot,
          "corrupted p1.grad must not advance step_count");

    // Case 2: empty p1 externally
    p1.data.resize(0, 0);
    p1.grad.resize(0, 0);
    expect_throws<std::logic_error>(
        [&]() { opt->step(); },
        label);
    AI_CHECK_MSG(p0.data.isApprox(p0_snapshot, 0.0f),
          "emptied p1 must not mutate p0.data atomically");
    AI_CHECK_MSG(get_step_count(*opt) == step_snapshot,
          "emptied p1 must not advance step_count");

    // Case 3: resize both p1.data and p1.grad externally to mismatch original buffer shape
    if (check_buffer_shape_mismatch) {
        p1.data = Eigen::MatrixXf::Ones(3, 3);
        p1.grad = Eigen::MatrixXf::Ones(3, 3);
        expect_throws<std::logic_error>(
            [&]() { opt->step(); },
            label);
        AI_CHECK_MSG(p0.data.isApprox(p0_snapshot, 0.0f),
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

    // Extra check: verify momentum buffer in SGD was not mutated on failed step().
    {
        ai::Parameter p0((Eigen::MatrixXf(1, 1) << 2.0f).finished());
        ai::Parameter p1((Eigen::MatrixXf(1, 1) << 1.0f).finished());
        p0.grad << 4.0f;
        p1.grad << 1.0f;
        ai::SGD sgd({&p0, &p1}, 0.5f, 0.5f);
        sgd.step();  // v0 = 4, p0 = 0

        // Corrupt p1.grad and fail step()
        p1.grad = Eigen::MatrixXf::Zero(2, 1);
        expect_throws<std::logic_error>(
            [&]() { sgd.step(); },
            "expected std::logic_error on corrupted p1.grad");

        // Restore p1 and clear gradients; next step must use v0 = 4 -> v0 = 2, p0 = 0 - 0.5*2 = -1
        p1.grad = Eigen::MatrixXf::Zero(1, 1);
        p0.grad = Eigen::MatrixXf::Zero(1, 1);
        sgd.step();
        AI_CHECK_MSG(approx_equal(p0.data(0, 0), -1.0f, 1e-6f, 0.0f),
              "failed step() must not mutate internal velocity buffers");
    }

    // Extra check: verify Adam/AdamW moment buffers and step_count are not mutated on failed step().
    {
        ai::Parameter p0((Eigen::MatrixXf(1, 1) << 5.0f).finished());
        ai::Parameter p1((Eigen::MatrixXf(1, 1) << 1.0f).finished());
        p0.grad << 2.0f;
        p1.grad << 1.0f;
        ai::Adam adam({&p0, &p1}, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f);
        adam.step();  // step_count = 1, m0 = 1, v0 = 2, p0 = 5 - 1/3

        p1.grad = Eigen::MatrixXf::Zero(2, 2);
        expect_throws<std::logic_error>(
            [&]() { adam.step(); },
            "expected std::logic_error on corrupted p1.grad in Adam");
        AI_CHECK_MSG(adam.step_count() == 1, "failed Adam step() must preserve step_count");

        p1.grad = Eigen::MatrixXf::Zero(1, 1);
        p0.grad = Eigen::MatrixXf::Zero(1, 1);
        adam.step();
        AI_CHECK_MSG(adam.step_count() == 2, "recovered Adam step() must advance to step_count 2");
        const float expected_delta = 0.5f * ((2.0f / 3.0f) / (std::sqrt(4.0f / 3.0f) + 1.0f));
        AI_CHECK_MSG(approx_equal(p0.data(0, 0), (5.0f - 1.0f / 3.0f) - expected_delta, 1e-6f, 0.0f),
              "failed Adam step() must not mutate internal moment buffers");
    }
}

template <typename OptimizerFactory>
void verify_quadratic_minimization(OptimizerFactory&& make_opt,
                                   int steps,
                                   float max_final_loss,
                                   const char* label) {
    Eigen::MatrixXf target(2, 3);
    target <<  1.5f, -2.0f,  0.5f,
              -1.0f,  0.75f, 2.5f;
    Eigen::MatrixXf weights(2, 3);
    weights << 1.0f, 2.0f, 0.5f,
               1.5f, 0.8f, 1.2f;

    ai::Parameter param((Eigen::MatrixXf(2, 3) << -2.5f,  1.5f, -3.0f,
                                                   2.0f, -1.5f, -0.5f).finished());
    auto opt = make_opt(std::vector<ai::Parameter*>{&param});

    auto eval_loss = [&]() -> float {
        const Eigen::MatrixXf diff = param.data - target;
        return 0.5f * (weights.array() * diff.array().square()).sum();
    };

    const float initial_loss = eval_loss();
    for (int i = 0; i < steps; ++i) {
        opt->zero_grad();
        const Eigen::MatrixXf grad = (weights.array() * (param.data - target).array()).matrix();
        param.accumulate_grad(grad);
        opt->step();
        check_all_finite(param.data, label);
    }
    const float final_loss = eval_loss();
    AI_CHECK_MSG(std::isfinite(final_loss), label);
    AI_CHECK_MSG(final_loss < initial_loss * 1e-3f && final_loss < max_final_loss, label);
    AI_CHECK_MSG(param.data.isApprox(target, 5e-2f), label);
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

    Eigen::MatrixXf x(6, 3);
    x <<  1.2f, -0.6f,  0.2f,
          0.9f, -0.4f,  0.5f,
         -1.1f,  1.0f, -0.2f,
         -0.8f,  1.3f,  0.1f,
          0.1f, -0.2f,  1.4f,
         -0.3f, -0.5f,  1.1f;
    Eigen::VectorXi targets(6);
    targets << 0, 0, 1, 1, 2, 2;

    const float initial_loss = ce.forward(net.forward(x), targets);
    AI_CHECK_MSG(std::isfinite(initial_loss), label);

    float last_loss = initial_loss;
    for (int step = 0; step < steps; ++step) {
        opt->zero_grad();
        const float loss = ce.forward(net.forward(x), targets);
        AI_CHECK_MSG(std::isfinite(loss), label);
        (void)net.backward(ce.backward());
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
    // AdamW: Group 0 has weight_decay = 0.0f (no decay even with zero grad),
    // Group 1 has weight_decay = 0.1f (decays with zero grad), and different LRs.
    {
        ai::Parameter p_no_decay(Eigen::MatrixXf::Constant(2, 2, 10.0f));
        ai::Parameter p_decay(Eigen::MatrixXf::Constant(2, 2, 10.0f));
        p_no_decay.grad.setZero();
        p_decay.grad.setZero();

        ai::ParamGroups groups{
            ai::ParamGroup{{&p_no_decay}, 0.1f, 0.0f},
            ai::ParamGroup{{&p_decay}, 0.2f, 0.1f},
        };
        ai::AdamW opt(std::move(groups), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.5f);
        AI_CHECK_MSG(opt.num_param_groups() == 2, "expected 2 param groups");
        AI_CHECK_MSG(approx_equal(opt.lr(), 0.1f, 1e-7f, 1e-6f), "lr() must match group 0");
        AI_CHECK_MSG(approx_equal(opt.param_groups()[1].lr.value(), 0.2f, 1e-7f, 1e-6f),
              "group 1 lr mismatch");

        opt.step();
        AI_CHECK_MSG(p_no_decay.data.isApprox(Eigen::MatrixXf::Constant(2, 2, 10.0f), 0.0f),
              "AdamW group with weight_decay=0 must not decay");
        const float expected_decayed = 10.0f * (1.0f - 0.2f * 0.1f);
        AI_CHECK_MSG(p_decay.data.isApprox(Eigen::MatrixXf::Constant(2, 2, expected_decayed), 1e-5f),
              "AdamW group with weight_decay>0 must decay with group lr");

        opt.set_group_lr(0, 0.05f);
        AI_CHECK_MSG(approx_equal(opt.param_groups()[0].lr.value(), 0.05f, 1e-7f, 1e-6f),
              "set_group_lr(0) mismatch");
        AI_CHECK_MSG(approx_equal(opt.param_groups()[1].lr.value(), 0.2f, 1e-7f, 1e-6f),
              "set_group_lr(0) must not alter group 1");

        opt.set_lr(0.01f);
        AI_CHECK_MSG(approx_equal(opt.param_groups()[0].lr.value(), 0.01f, 1e-7f, 1e-6f),
              "set_lr must update group 0");
        AI_CHECK_MSG(approx_equal(opt.param_groups()[1].lr.value(), 0.01f, 1e-7f, 1e-6f),
              "set_lr must update group 1");
    }

    // SGD and Adam multi-group distinct lr and inherited defaults.
    {
        ai::Parameter p0(Eigen::MatrixXf::Constant(1, 2, 2.0f));
        ai::Parameter p1(Eigen::MatrixXf::Constant(1, 2, 2.0f));
        p0.grad.setConstant(1.0f);
        p1.grad.setConstant(1.0f);

        ai::SGD sgd(ai::ParamGroups{
                        ai::ParamGroup{{&p0}, std::nullopt, 0.0f},
                        ai::ParamGroup{{&p1}, 0.5f, std::nullopt},
                    },
                    0.1f,
                    0.0f,
                    1.0f,
                    false);
        sgd.step();
        // Group 0: lr=0.1, wd=0.0 => 2.0 - 0.1 * 1.0 = 1.9
        // Group 1: lr=0.5, wd=1.0 => 2.0 - 0.5 * (1.0 + 1.0 * 2.0) = 0.5
        AI_CHECK_MSG(p0.data.isApprox(Eigen::MatrixXf::Constant(1, 2, 1.9f), 1e-6f),
              "SGD group 0 inherited lr / overridden wd mismatch");
        AI_CHECK_MSG(p1.data.isApprox(Eigen::MatrixXf::Constant(1, 2, 0.5f), 1e-6f),
              "SGD group 1 overridden lr / inherited wd mismatch");
    }

    {
        ai::Parameter p0(Eigen::MatrixXf::Constant(1, 1, 3.0f));
        ai::Parameter p1(Eigen::MatrixXf::Constant(1, 1, 3.0f));
        p0.grad.setConstant(2.0f);
        p1.grad.setConstant(2.0f);
        ai::Adam adam(ai::ParamGroups{
                          ai::ParamGroup{{&p0}, 0.1f, 0.0f},
                          ai::ParamGroup{{&p1}, 0.2f, 0.0f},
                      },
                      0.05f);
        adam.step();
        // Step 1 with bias correction: Adam takes -lr * sign(g) (roughly -lr).
        AI_CHECK_MSG(approx_equal(p0.data(0, 0), 2.9f, 1e-4f, 1e-4f),
              "Adam group 0 step mismatch");
        AI_CHECK_MSG(approx_equal(p1.data(0, 0), 2.8f, 1e-4f, 1e-4f),
              "Adam group 1 step mismatch");
    }

    // Validation errors for ParamGroups and set_group_lr.
    {
        ai::Parameter p0(1, 1);
        ai::Parameter p1(1, 1);
        expect_throws<std::invalid_argument>(
            [&]() {
                ai::AdamW opt(ai::ParamGroups{ai::ParamGroup{{&p0}}, ai::ParamGroup{{&p0}}});
            },
            "duplicate Parameter* across ParamGroups must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() {
                ai::SGD opt(ai::ParamGroups{ai::ParamGroup{{&p0}, -0.1f, 0.0f}}, 0.1f);
            },
            "negative group lr must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() {
                ai::AdamW opt(ai::ParamGroups{ai::ParamGroup{{&p0}, 0.1f, -0.01f}});
            },
            "negative group weight_decay must throw std::invalid_argument");

        ai::SGD opt(ai::ParamGroups{ai::ParamGroup{{&p0}}, ai::ParamGroup{{&p1}}}, 0.1f);
        expect_throws<std::out_of_range>(
            [&]() { opt.set_group_lr(2, 0.05f); },
            "out-of-range set_group_lr must throw std::out_of_range");
        expect_throws<std::invalid_argument>(
            [&]() { opt.set_group_lr(0, std::numeric_limits<float>::quiet_NaN()); },
            "NaN set_group_lr must throw std::invalid_argument");
    }
}

void test_gradient_clipping_norm_and_value() {
    // 1. L2 clip_grad_norm: norm > max_norm scales down exactly to max_norm.
    {
        ai::Parameter p0(1, 2);
        ai::Parameter p1(1, 1);
        p0.grad << 3.0f, 0.0f;
        p1.grad << 4.0f;
        // Total L2 norm = sqrt(9 + 16) = 5.0
        const double pre_norm = ai::clip_grad_norm({&p0, &p1}, 2.5, 2.0);
        AI_CHECK_MSG(std::abs(pre_norm - 5.0) < 1e-6, "pre-clip L2 norm must be 5.0");
        AI_CHECK_MSG(approx_equal(p0.grad(0, 0), 1.5f, 1e-6f, 1e-6f), "clipped grad p0(0,0)");
        AI_CHECK_MSG(approx_equal(p0.grad(0, 1), 0.0f, 1e-6f, 1e-6f), "clipped grad p0(0,1)");
        AI_CHECK_MSG(approx_equal(p1.grad(0, 0), 2.0f, 1e-6f, 1e-6f), "clipped grad p1(0,0)");
    }

    // 2. Norm < max_norm leaves gradients completely intact.
    {
        ai::Parameter p(1, 2);
        p.grad << 1.0f, -2.0f;
        const Eigen::MatrixXf saved = p.grad;
        const double pre_norm = ai::clip_grad_norm({&p}, 10.0, 2.0);
        AI_CHECK_MSG(std::abs(pre_norm - std::sqrt(5.0)) < 1e-6, "pre-clip norm mismatch");
        AI_CHECK_MSG(p.grad.isApprox(saved, 0.0f), "grad < max_norm must remain untouched");
    }

    // 3. L1 and L_inf norms + zero norm + double precision overflow guard.
    {
        ai::Parameter p(1, 2);
        p.grad << -3.0f, 5.0f;
        const double l1 = ai::clip_grad_norm({&p}, 4.0, 1.0);
        AI_CHECK_MSG(std::abs(l1 - 8.0) < 1e-6, "L1 norm mismatch");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), -1.5f, 1e-6f, 1e-6f), "L1 clipped p(0,0)");
        AI_CHECK_MSG(approx_equal(p.grad(0, 1), 2.5f, 1e-6f, 1e-6f), "L1 clipped p(0,1)");

        p.grad << -4.0f, 1.0f;
        const double linf =
            ai::clip_grad_norm({&p}, 2.0, std::numeric_limits<double>::infinity());
        AI_CHECK_MSG(std::abs(linf - 4.0) < 1e-6, "L_inf norm mismatch");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), -2.0f, 1e-6f, 1e-6f), "L_inf clipped p(0,0)");

        p.grad.setZero();
        const double zero_norm = ai::clip_grad_norm({&p}, 1.0, 2.0);
        AI_CHECK_MSG(zero_norm == 0.0, "zero grad norm must return 0.0");
        AI_CHECK_MSG(p.grad.isZero(0.0f), "zero grad must remain zero");

        // Large float32 values whose squares overflow float32 (1e20^2 = 1e40 > FLT_MAX),
        // but stay exact in double.
        p.grad << 3.0e20f, 4.0e20f;
        const double huge_norm = ai::clip_grad_norm({&p}, 5.0e19, 2.0);
        AI_CHECK_MSG(std::isfinite(huge_norm) && std::abs(huge_norm - 5.0e20) < 1.0e15,
              "double accumulation must prevent float32 squared overflow");
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), 3.0e19f, 1e14f, 1e-5f),
              "clipped huge grad mismatch");
    }

    // 4. Non-finite gradients (+Inf / NaN) must not turn Inf into NaN via Inf * 0.
    {
        ai::Parameter p(1, 2);
        p.grad << std::numeric_limits<float>::infinity(), 1.0f;
        const double inf_norm = ai::clip_grad_norm({&p}, 1.0, 2.0);
        AI_CHECK_MSG(std::isinf(inf_norm), "Inf grad must yield Inf norm");
        AI_CHECK_MSG(std::isinf(p.grad(0, 0)), "Inf grad must not be corrupted into NaN");
        AI_CHECK_MSG(p.grad(0, 1) == 1.0f, "finite entry must remain untouched on non-finite norm");

        p.grad << std::numeric_limits<float>::quiet_NaN(), 2.0f;
        const double nan_norm = ai::clip_grad_norm({&p}, 1.0, 2.0);
        AI_CHECK_MSG(std::isnan(nan_norm), "NaN grad must yield NaN norm");
        AI_CHECK_MSG(p.grad(0, 1) == 2.0f, "finite entry must remain untouched on NaN norm");
    }

    // 5. clip_grad_norm error handling + empty params.
    {
        AI_CHECK_MSG(ai::clip_grad_norm({}, 1.0, 2.0) == 0.0,
              "empty params clip_grad_norm must return 0.0");
        ai::Parameter p(1, 1);
        p.grad.setConstant(1.0f);
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::clip_grad_norm({&p}, 0.0, 2.0); },
            "max_norm == 0 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::clip_grad_norm({&p}, -1.0, 2.0); },
            "max_norm < 0 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::clip_grad_norm({&p}, std::numeric_limits<double>::infinity(), 2.0); },
            "Inf max_norm must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::clip_grad_norm({&p}, 1.0, 0.0); },
            "norm_type == 0 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::clip_grad_norm({&p}, 1.0, -2.0); },
            "norm_type < 0 must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::clip_grad_norm({nullptr}, 1.0, 2.0); },
            "nullptr in clip_grad_norm must throw std::invalid_argument");
    }

    // 6. clip_grad_value symmetric clamping, NaN preservation, and validation.
    {
        ai::Parameter p(1, 4);
        p.grad << -5.0f, -0.5f, 0.5f, 3.0f;
        ai::clip_grad_value({&p}, 1.25f);
        AI_CHECK_MSG(approx_equal(p.grad(0, 0), -1.25f, 1e-6f, 1e-6f), "clip_grad_value lower bound");
        AI_CHECK_MSG(approx_equal(p.grad(0, 1), -0.5f, 1e-6f, 1e-6f), "clip_grad_value interior neg");
        AI_CHECK_MSG(approx_equal(p.grad(0, 2), 0.5f, 1e-6f, 1e-6f), "clip_grad_value interior pos");
        AI_CHECK_MSG(approx_equal(p.grad(0, 3), 1.25f, 1e-6f, 1e-6f), "clip_grad_value upper bound");

        p.grad << std::numeric_limits<float>::quiet_NaN(), 2.0f, -2.0f, 0.0f;
        ai::clip_grad_value({&p}, 1.0f);
        AI_CHECK_MSG(std::isnan(p.grad(0, 0)), "clip_grad_value must preserve NaN");
        AI_CHECK_MSG(p.grad(0, 1) == 1.0f && p.grad(0, 2) == -1.0f,
              "clip_grad_value must clamp finite entries alongside NaN");

        ai::clip_grad_value({}, 1.0f);
        expect_throws<std::invalid_argument>(
            [&]() { ai::clip_grad_value({&p}, -0.1f); },
            "negative clip_value must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
            [&]() { ai::clip_grad_value({&p}, std::numeric_limits<float>::quiet_NaN()); },
            "NaN clip_value must throw std::invalid_argument");
        expect_throws<std::invalid_argument>(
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
