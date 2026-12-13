#include "ai/factories.hpp"
#include "ai/trainer.hpp"

#include "ai/activations.hpp"
#include "ai/data.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/regularization.hpp"
#include "ai/schedulers.hpp"
#include "ai/sequential.hpp"
#include "ai/softmax.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

bool approx_equal(float a, float b, float abs_tol = 1e-6f) {
    return std::abs(a - b) <= abs_tol;
}

template <typename T>
const T& require_value(const std::optional<T>& opt, const char* msg) {
    if (!opt.has_value()) {
        ::ai::test::fail(__FILE__, __LINE__, "opt.has_value()", msg);
    }
    return *opt;
}

// Custom non-Sequential ai::Module verifying that ai::fit has no dependency on Sequential.
class CustomTwoLayerNet final : public ai::Module {
public:
    CustomTwoLayerNet(Eigen::Index in_dim,
                      Eigen::Index hidden_dim,
                      Eigen::Index num_classes,
                      float dropout_p,
                      std::uint32_t seed)
        : fc1_(in_dim, hidden_dim, ai::InitStrategy::He, seed, true),
          act_(),
          drop_(dropout_p, seed + 1U),
          fc2_(hidden_dim, num_classes, ai::InitStrategy::Xavier, seed + 2U, true) {}

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        Eigen::MatrixXf h = fc1_.forward(input);
        h = act_.forward(h);
        h = drop_.forward(h);
        return fc2_.forward(h);
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        Eigen::MatrixXf g = fc2_.backward(grad_output);
        g = drop_.backward(g);
        g = act_.backward(g);
        return fc1_.backward(g);
    }

    std::vector<ai::Parameter*> parameters() override {
        std::vector<ai::Parameter*> params = fc1_.parameters();
        std::vector<ai::Parameter*> fc2_params = fc2_.parameters();
        params.insert(params.end(), fc2_params.begin(), fc2_params.end());
        return params;
    }

    void set_training(bool training) override {
        ai::Module::set_training(training);
        fc1_.set_training(training);
        act_.set_training(training);
        drop_.set_training(training);
        fc2_.set_training(training);
    }

    bool dropout_is_training() const noexcept { return drop_.is_training(); }

private:
    ai::Linear fc1_;
    ai::ReLU act_;
    ai::Dropout drop_;
    ai::Linear fc2_;
};

class EmptyShapeDataset final : public ai::Dataset {
public:
    EmptyShapeDataset(Eigen::Index size, Eigen::Index feature_dim)
        : size_(size),
          feature_dim_(feature_dim) {}

    Eigen::Index size() const noexcept override { return size_; }
    Eigen::Index feature_dim() const noexcept override { return feature_dim_; }

    ai::Batch get_batch(std::span<const Eigen::Index>) const override {
        throw std::logic_error("EmptyShapeDataset::get_batch must never be called");
    }

private:
    Eigen::Index size_;
    Eigen::Index feature_dim_;
};

ai::TensorDataset make_linear_separable_dataset(Eigen::Index samples_per_class,
                                                float offset = 0.0f) {
    const Eigen::Index total = samples_per_class * 2;
    ai::RowMajorMatrixXf inputs(total, 2);
    Eigen::VectorXi targets(total);
    for (Eigen::Index i = 0; i < samples_per_class; ++i) {
        const float jitter = 0.05f * static_cast<float>((i % 5) - 2);
        inputs(i, 0) = -1.5f + offset + jitter;
        inputs(i, 1) = -1.2f + jitter;
        targets(i) = 0;

        const Eigen::Index pos_idx = samples_per_class + i;
        inputs(pos_idx, 0) = 1.5f + offset + jitter;
        inputs(pos_idx, 1) = 1.2f + jitter;
        targets(pos_idx) = 1;
    }
    return ai::TensorDataset(std::move(inputs), std::move(targets));
}

ai::TensorDataset make_rings_dataset(Eigen::Index samples_per_class, float phase_offset) {
    constexpr float kTwoPi = 6.28318530718f;
    const Eigen::Index total = samples_per_class * 3;
    ai::RowMajorMatrixXf inputs(total, 2);
    Eigen::VectorXi targets(total);

    const float radii[3] = {0.45f, 1.35f, 2.25f};
    Eigen::Index row = 0;
    for (int cls = 0; cls < 3; ++cls) {
        for (Eigen::Index i = 0; i < samples_per_class; ++i) {
            const float angle =
                phase_offset +
                kTwoPi * static_cast<float>(i) / static_cast<float>(samples_per_class);
            const float r = radii[cls] + 0.06f * std::sin(3.0f * angle + static_cast<float>(cls));
            inputs(row, 0) = r * std::cos(angle);
            inputs(row, 1) = r * std::sin(angle);
            targets(row) = cls;
            ++row;
        }
    }
    return ai::TensorDataset(std::move(inputs), std::move(targets));
}

void test_factories() {
    // 1. recommended_init mapping.
    AI_CHECK(ai::recommended_init(ai::ActivationType::ReLU) == ai::InitStrategy::He);
    AI_CHECK(ai::recommended_init(ai::ActivationType::LeakyReLU) == ai::InitStrategy::He);
    AI_CHECK(ai::recommended_init(ai::ActivationType::ELU) == ai::InitStrategy::He);
    AI_CHECK(ai::recommended_init(ai::ActivationType::SiLU) == ai::InitStrategy::He);
    AI_CHECK(ai::recommended_init(ai::ActivationType::GELU) == ai::InitStrategy::He);
    AI_CHECK(ai::recommended_init(ai::ActivationType::Sigmoid) == ai::InitStrategy::Xavier);
    AI_CHECK(ai::recommended_init(ai::ActivationType::Tanh) == ai::InitStrategy::Xavier);
    AI_CHECK(ai::recommended_init(static_cast<ai::ActivationType>(99)) == ai::InitStrategy::Xavier);

    // 2. to_string formatting including invalid enum fallbacks.
    AI_CHECK(ai::to_string(ai::ActivationType::ReLU) == "relu");
    AI_CHECK(ai::to_string(ai::ActivationType::LeakyReLU) == "leaky_relu");
    AI_CHECK(ai::to_string(ai::ActivationType::ELU) == "elu");
    AI_CHECK(ai::to_string(ai::ActivationType::Sigmoid) == "sigmoid");
    AI_CHECK(ai::to_string(ai::ActivationType::Tanh) == "tanh");
    AI_CHECK(ai::to_string(ai::ActivationType::SiLU) == "silu");
    AI_CHECK(ai::to_string(ai::ActivationType::GELU) == "gelu");
    AI_CHECK(ai::to_string(static_cast<ai::ActivationType>(99)) == "unknown");

    AI_CHECK(ai::to_string(ai::OptimizerType::SGD) == "sgd");
    AI_CHECK(ai::to_string(ai::OptimizerType::Adam) == "adam");
    AI_CHECK(ai::to_string(ai::OptimizerType::AdamW) == "adamw");
    AI_CHECK(ai::to_string(static_cast<ai::OptimizerType>(99)) == "unknown");

    // 3. make_activation across all supported types plus invalid enumerator.
    const Eigen::MatrixXf probe = Eigen::MatrixXf::Constant(2, 3, -0.5f);
    {
        const auto relu = ai::make_activation(ai::ActivationType::ReLU);
        AI_CHECK(dynamic_cast<const ai::ReLU*>(relu.get()) != nullptr);
        AI_CHECK(approx_equal(relu->forward(probe)(0, 0), 0.0f));

        const auto lrelu = ai::make_activation(ai::ActivationType::LeakyReLU);
        const auto* lrelu_ptr = dynamic_cast<const ai::LeakyReLU*>(lrelu.get());
        AI_CHECK(lrelu_ptr != nullptr && approx_equal(lrelu_ptr->negative_slope(), 0.01f));
        AI_CHECK(approx_equal(lrelu->forward(probe)(0, 0), -0.005f));

        const auto elu = ai::make_activation(ai::ActivationType::ELU);
        const auto* elu_ptr = dynamic_cast<const ai::ELU*>(elu.get());
        AI_CHECK(elu_ptr != nullptr && approx_equal(elu_ptr->alpha(), 1.0f));
        AI_CHECK(elu->forward(probe)(0, 0) < 0.0f);

        const auto sig = ai::make_activation(ai::ActivationType::Sigmoid);
        AI_CHECK(dynamic_cast<const ai::Sigmoid*>(sig.get()) != nullptr);

        const auto th = ai::make_activation(ai::ActivationType::Tanh);
        AI_CHECK(dynamic_cast<const ai::Tanh*>(th.get()) != nullptr);

        const auto silu = ai::make_activation(ai::ActivationType::SiLU);
        AI_CHECK(dynamic_cast<const ai::SiLU*>(silu.get()) != nullptr);

        const auto gelu = ai::make_activation(ai::ActivationType::GELU);
        const auto* gelu_ptr = dynamic_cast<const ai::GELU*>(gelu.get());
        AI_CHECK(gelu_ptr != nullptr && gelu_ptr->approximation() == ai::GeluApproximation::Exact);
        AI_CHECK(gelu->forward(probe).rows() == 2);
        AI_CHECK(gelu->backward(Eigen::MatrixXf::Ones(2, 3)).rows() == 2);

        expect_throws<std::invalid_argument>(
            []() { static_cast<void>(ai::make_activation(static_cast<ai::ActivationType>(99))); },
            "Invalid ActivationType in make_activation must throw std::invalid_argument");
    }

    // 4. build_optimizer across all types and invalid configurations.
    {
        ai::Linear lin(4, 2, ai::InitStrategy::Xavier, 7U, true);

        ai::OptimizerConfig sgd_cfg;
        sgd_cfg.type = ai::OptimizerType::SGD;
        sgd_cfg.lr = 0.1f;
        sgd_cfg.momentum = 0.9f;
        sgd_cfg.weight_decay = 1e-4f;
        sgd_cfg.nesterov = true;
        const auto sgd_opt = ai::build_optimizer(sgd_cfg, lin.parameters());
        const auto* sgd = dynamic_cast<const ai::SGD*>(sgd_opt.get());
        AI_CHECK(sgd != nullptr && approx_equal(sgd->lr(), 0.1f) &&
                 approx_equal(sgd->momentum(), 0.9f) &&
                 approx_equal(sgd->weight_decay(), 1e-4f) && sgd->nesterov());

        ai::OptimizerConfig adam_cfg;
        adam_cfg.type = ai::OptimizerType::Adam;
        adam_cfg.lr = 2e-3f;
        adam_cfg.beta1 = 0.85f;
        adam_cfg.beta2 = 0.98f;
        adam_cfg.eps = 1e-6f;
        adam_cfg.weight_decay = 5e-4f;
        const auto adam_opt = ai::build_optimizer(adam_cfg, lin.parameters());
        const auto* adam = dynamic_cast<const ai::Adam*>(adam_opt.get());
        AI_CHECK(adam != nullptr && approx_equal(adam->lr(), 2e-3f) &&
                 approx_equal(adam->beta1(), 0.85f) &&
                 approx_equal(adam->beta2(), 0.98f) &&
                 approx_equal(adam->eps(), 1e-6f, 1e-10f) &&
                 approx_equal(adam->weight_decay(), 5e-4f));

        ai::OptimizerConfig adamw_cfg;
        const auto adamw_opt = ai::build_optimizer(adamw_cfg, lin.parameters());
        const auto* adamw = dynamic_cast<const ai::AdamW*>(adamw_opt.get());
        AI_CHECK(adamw != nullptr && approx_equal(adamw->lr(), 1e-3f));

        ai::OptimizerConfig bad_type;
        bad_type.type = static_cast<ai::OptimizerType>(99);
        expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::build_optimizer(bad_type, lin.parameters())); },
            "Invalid OptimizerType must throw std::invalid_argument");

        ai::OptimizerConfig bad_lr;
        bad_lr.lr = -0.01f;
        expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::build_optimizer(bad_lr, lin.parameters())); },
            "Negative lr in build_optimizer must throw std::invalid_argument");

        ai::OptimizerConfig bad_nesterov;
        bad_nesterov.type = ai::OptimizerType::SGD;
        bad_nesterov.momentum = 0.0f;
        bad_nesterov.nesterov = true;
        expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::build_optimizer(bad_nesterov, lin.parameters())); },
            "Nesterov with momentum=0 must throw std::invalid_argument");

        expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::build_optimizer(adamw_cfg, {nullptr})); },
            "Null Parameter* in build_optimizer must throw std::invalid_argument");
    }
}

void test_fit_decoupled_from_sequential() {
    const ai::TensorDataset train_ds = make_linear_separable_dataset(30, 0.0f);
    const ai::TensorDataset val_ds = make_linear_separable_dataset(10, 0.05f);
    const ai::TensorDataset test_ds = make_linear_separable_dataset(10, -0.05f);

    // 1. Standalone ai::Linear (not wrapped in Sequential).
    {
        ai::Linear linear_model(2, 2, ai::InitStrategy::Xavier, 17U, true);
        ai::OptimizerConfig opt_cfg;
        opt_cfg.type = ai::OptimizerType::AdamW;
        opt_cfg.lr = 0.05f;
        auto optimizer = ai::build_optimizer(opt_cfg, linear_model.parameters());

        ai::TrainConfig train_cfg;
        train_cfg.batch_size = 16;
        train_cfg.epochs = 20;
        train_cfg.seed = 17U;

        const ai::TrainSummary summary =
            ai::fit(linear_model, *optimizer, train_ds, train_cfg, &val_ds, &test_ds);
        AI_CHECK(summary.history.size() == 20);
        AI_CHECK(summary.history.back().train_loss < summary.history.front().train_loss * 0.25f);
        AI_CHECK(require_value(summary.history.back().val_metrics, "Expected val_metrics").accuracy >
                 0.95f);
        AI_CHECK(require_value(summary.test_metrics, "Expected test_metrics").accuracy > 0.95f);
    }

    // 2. Custom non-Sequential Module with Dropout verifying mode toggling & convergence.
    {
        const ai::TensorDataset rings_train = make_rings_dataset(40, 0.0f);
        const ai::TensorDataset rings_val = make_rings_dataset(15, 0.1f);
        const ai::TensorDataset rings_test = make_rings_dataset(15, 0.2f);

        CustomTwoLayerNet custom_model(2, 32, 3, 0.1f, 31U);
        ai::OptimizerConfig opt_cfg;
        opt_cfg.type = ai::OptimizerType::AdamW;
        opt_cfg.lr = 0.02f;
        auto optimizer = ai::build_optimizer(opt_cfg, custom_model.parameters());

        ai::TrainConfig train_cfg;
        train_cfg.batch_size = 24;
        train_cfg.epochs = 35;
        train_cfg.seed = 31U;

        custom_model.set_training(false);
        const ai::TrainSummary summary = ai::fit(
            custom_model,
            *optimizer,
            rings_train,
            train_cfg,
            &rings_val,
            &rings_test,
            [&](const ai::EpochMetrics& m) {
                AI_CHECK_MSG(custom_model.is_training() && custom_model.dropout_is_training(),
                             "fit must keep training mode enabled after per-epoch val evaluation");
                AI_CHECK(m.val_metrics.has_value());
                AI_CHECK(m.elapsed_seconds >= 0.0);
            });

        AI_CHECK(custom_model.is_training() && custom_model.dropout_is_training());
        AI_CHECK(summary.history.size() == 35);
        AI_CHECK(summary.history.back().train_loss < summary.history.front().train_loss * 0.4f);
        AI_CHECK(require_value(summary.test_metrics, "Expected test_metrics").accuracy > 0.90f);
    }
}

void test_fit_weighted_loss_and_nll_overload() {
    // N = 10, batch_size = 4 -> partial trailing batch of size 2.
    Eigen::MatrixXf inputs(10, 3);
    Eigen::VectorXi targets(10);
    for (Eigen::Index i = 0; i < 10; ++i) {
        inputs(i, 0) = static_cast<float>(i) * 0.2f - 0.8f;
        inputs(i, 1) = (i % 2 == 0) ? 1.1f : -0.9f;
        inputs(i, 2) = static_cast<float>((i * 3) % 4) * 0.4f;
        targets(i) = static_cast<int>(i % 3);
    }
    const ai::TensorDataset ds(inputs, targets);

    // 1. With lr = 0.0f and no dropout, epoch train_loss must match exact full-epoch evaluate()
    //    for both Reduction::Mean and Reduction::Sum on CrossEntropyLoss.
    {
        ai::Sequential model;
        model.add<ai::Linear>(3, 5, ai::InitStrategy::He, 12U, true);
        model.add<ai::Tanh>();
        model.add<ai::Linear>(5, 3, ai::InitStrategy::Xavier, 34U, true);

        ai::SGD zero_lr_opt(model.parameters(), 0.0f);
        ai::TrainConfig cfg;
        cfg.batch_size = 4;
        cfg.epochs = 1;
        cfg.shuffle = false;
        cfg.drop_last = false;
        cfg.seed = 9U;

        ai::CrossEntropyLoss ce_mean(ai::Reduction::Mean);
        const ai::TrainSummary s_mean = ai::fit(model, zero_lr_opt, ce_mean, ds, cfg, &ds, nullptr);
        AI_CHECK(s_mean.history.size() == 1);
        const ai::EvaluationResult& mean_val =
            require_value(s_mean.history[0].val_metrics, "Expected mean val_metrics");
        AI_CHECK(approx_equal(s_mean.history[0].train_loss, mean_val.loss, 1e-5f) &&
                 approx_equal(s_mean.history[0].train_accuracy, mean_val.accuracy, 1e-6f));

        ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);
        const ai::TrainSummary s_sum = ai::fit(model, zero_lr_opt, ce_sum, ds, cfg, &ds, nullptr);
        const ai::EvaluationResult& sum_val =
            require_value(s_sum.history[0].val_metrics, "Expected sum val_metrics");
        AI_CHECK(approx_equal(s_sum.history[0].train_loss, sum_val.loss, 1e-5f) &&
                 approx_equal(s_sum.history[0].train_loss, s_mean.history[0].train_loss, 1e-5f) &&
                 approx_equal(s_sum.history[0].train_accuracy, sum_val.accuracy, 1e-6f));
    }

    // 2. NLLLoss overload: exact weighted mean at lr=0 and convergence with lr > 0.
    {
        ai::Sequential nll_model;
        nll_model.add<ai::Linear>(2, 16, ai::InitStrategy::He, 21U, true);
        nll_model.add<ai::ReLU>();
        nll_model.add<ai::Linear>(16, 2, ai::InitStrategy::Xavier, 22U, true);
        nll_model.add<ai::LogSoftmax>();

        const ai::TensorDataset lin_train = make_linear_separable_dataset(20);
        const ai::TensorDataset lin_test = make_linear_separable_dataset(10, 0.05f);

        ai::SGD zero_opt(nll_model.parameters(), 0.0f);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);
        ai::TrainConfig check_cfg;
        check_cfg.batch_size = 12;  // 40 -> 12, 12, 12, 4
        check_cfg.epochs = 1;
        check_cfg.shuffle = false;
        const ai::TrainSummary s_check =
            ai::fit(nll_model, zero_opt, nll_sum, lin_train, check_cfg, &lin_train, nullptr);
        AI_CHECK(approx_equal(
            s_check.history[0].train_loss,
            require_value(s_check.history[0].val_metrics, "Expected val_metrics").loss,
            1e-5f));

        ai::AdamW opt(nll_model.parameters(), 0.03f);
        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::TrainConfig train_cfg;
        train_cfg.batch_size = 12;
        train_cfg.epochs = 20;
        train_cfg.seed = 42U;
        const ai::TrainSummary s_train =
            ai::fit(nll_model, opt, nll_mean, lin_train, train_cfg, nullptr, &lin_test);
        AI_CHECK(s_train.history.back().train_loss < s_train.history.front().train_loss * 0.25f);
        AI_CHECK(require_value(s_train.test_metrics, "Expected test_metrics").accuracy > 0.95f);
    }
}

void test_fit_callbacks_seed_reproducibility_and_drop_last() {
    const ai::TensorDataset train_ds = make_rings_dataset(25, 0.0f);
    const ai::TensorDataset val_ds = make_rings_dataset(10, 0.1f);
    const ai::TensorDataset test_ds = make_rings_dataset(10, 0.2f);

    // 1. Callback invocation order, optional outputs, and seed determinism / divergence.
    auto make_model = [](std::uint32_t seed) {
        auto m = std::make_unique<ai::Sequential>();
        m->add<ai::Linear>(2, 24, ai::InitStrategy::He, seed, true);
        m->add(ai::make_activation(ai::ActivationType::SiLU));
        m->add<ai::Linear>(24, 3, ai::InitStrategy::Xavier, seed + 1U, true);
        return m;
    };

    ai::TrainConfig cfg;
    cfg.batch_size = 16;
    cfg.epochs = 12;
    cfg.shuffle = true;
    cfg.drop_last = false;
    cfg.seed = 1234U;

    ai::OptimizerConfig opt_cfg;
    opt_cfg.type = ai::OptimizerType::AdamW;
    opt_cfg.lr = 0.02f;

    std::vector<int> callback_epochs;
    auto m1 = make_model(77U);
    auto o1 = ai::build_optimizer(opt_cfg, m1->parameters());
    const ai::TrainSummary s1 = ai::fit(
        *m1,
        *o1,
        train_ds,
        cfg,
        &val_ds,
        &test_ds,
        [&](const ai::EpochMetrics& em) { callback_epochs.push_back(em.epoch); });

    AI_CHECK(callback_epochs.size() == 12);
    for (std::size_t i = 0; i < callback_epochs.size(); ++i) {
        AI_CHECK(callback_epochs[i] == static_cast<int>(i + 1));
    }
    AI_CHECK(s1.history.size() == 12);
    AI_CHECK(s1.test_metrics.has_value());

    // Identical seed -> bitwise identical trajectory and test metrics.
    auto m2 = make_model(77U);
    auto o2 = ai::build_optimizer(opt_cfg, m2->parameters());
    const ai::TrainSummary s2 = ai::fit(*m2, *o2, train_ds, cfg, &val_ds, &test_ds);
    AI_CHECK(s1.history.back().train_loss == s2.history.back().train_loss);
    AI_CHECK(require_value(s1.history.back().val_metrics, "Expected s1 val").loss ==
             require_value(s2.history.back().val_metrics, "Expected s2 val").loss);
    const ai::EvaluationResult& s1_test = require_value(s1.test_metrics, "Expected s1 test");
    const ai::EvaluationResult& s2_test = require_value(s2.test_metrics, "Expected s2 test");
    AI_CHECK(s1_test.loss == s2_test.loss &&
             s1_test.correct_samples == s2_test.correct_samples);

    // Different seed with shuffle=true -> different batch order & weights trajectory.
    cfg.seed = 5678U;
    auto m3 = make_model(77U);
    auto o3 = ai::build_optimizer(opt_cfg, m3->parameters());
    const ai::TrainSummary s3 = ai::fit(*m3, *o3, train_ds, cfg, &val_ds, &test_ds);
    AI_CHECK(!approx_equal(s1.history.back().train_loss, s3.history.back().train_loss, 1e-7f));

    // shuffle=false ignores TrainConfig::seed when model has no stochastic layers.
    cfg.shuffle = false;
    cfg.seed = 111U;
    auto m4 = make_model(77U);
    auto o4 = ai::build_optimizer(opt_cfg, m4->parameters());
    const ai::TrainSummary s4 = ai::fit(*m4, *o4, train_ds, cfg);

    cfg.seed = 999U;
    auto m5 = make_model(77U);
    auto o5 = ai::build_optimizer(opt_cfg, m5->parameters());
    const ai::TrainSummary s5 = ai::fit(*m5, *o5, train_ds, cfg);
    AI_CHECK(!s4.history[0].val_metrics.has_value());
    AI_CHECK(!s4.test_metrics.has_value());
    AI_CHECK(s4.history.back().train_loss == s5.history.back().train_loss);

    // 2. drop_last=true genuinely excludes trailing partial samples from the epoch.
    {
        // 10 samples: first 8 match class 0 with strong positive margin, last 2 are mislabeled class 1.
        Eigen::MatrixXf drop_inputs(10, 2);
        Eigen::VectorXi drop_targets(10);
        for (Eigen::Index i = 0; i < 8; ++i) {
            drop_inputs(i, 0) = 2.0f;
            drop_inputs(i, 1) = 0.0f;
            drop_targets(i) = 0;
        }
        for (Eigen::Index i = 8; i < 10; ++i) {
            drop_inputs(i, 0) = 20.0f;
            drop_inputs(i, 1) = 0.0f;
            drop_targets(i) = 1;
        }
        const ai::TensorDataset drop_ds(drop_inputs, drop_targets);
        const ai::TensorDataset first_eight(drop_inputs.topRows(8), drop_targets.head(8));

        ai::Linear lin(2, 2, ai::InitStrategy::Xavier, 5U, true);
        ai::SGD zero_opt(lin.parameters(), 0.0f);
        ai::TrainConfig drop_cfg;
        drop_cfg.batch_size = 4;
        drop_cfg.epochs = 1;
        drop_cfg.shuffle = false;
        drop_cfg.drop_last = true;

        const ai::TrainSummary drop_summary =
            ai::fit(lin, zero_opt, drop_ds, drop_cfg, &first_eight, nullptr);
        const ai::EvaluationResult& drop_val =
            require_value(drop_summary.history[0].val_metrics, "Expected drop_last val_metrics");
        AI_CHECK(approx_equal(drop_summary.history[0].train_loss, drop_val.loss, 1e-6f) &&
                 approx_equal(drop_summary.history[0].train_accuracy, drop_val.accuracy, 1e-6f));
    }
}

void test_fit_validation_errors() {
    const ai::TensorDataset valid_ds = make_linear_separable_dataset(6);
    const ai::TensorDataset wrong_dim_ds(Eigen::MatrixXf::Ones(4, 5), Eigen::VectorXi::Zero(4));
    const EmptyShapeDataset zero_rows_ds(0, 2);
    const EmptyShapeDataset zero_cols_ds(4, 0);

    ai::Linear model(2, 2, ai::InitStrategy::Xavier, 3U, true);
    ai::SGD opt(model.parameters(), 0.01f);
    ai::TrainConfig cfg;
    cfg.batch_size = 4;
    cfg.epochs = 2;

    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, zero_rows_ds, cfg)); },
        "train_dataset with size() == 0 must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, zero_cols_ds, cfg)); },
        "train_dataset with feature_dim() == 0 must throw std::invalid_argument");

    ai::TrainConfig bad_bs = cfg;
    bad_bs.batch_size = 0;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_bs)); },
        "batch_size == 0 must throw std::invalid_argument");
    bad_bs.batch_size = -3;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_bs)); },
        "negative batch_size must throw std::invalid_argument");

    ai::TrainConfig bad_epochs = cfg;
    bad_epochs.epochs = 0;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_epochs)); },
        "epochs == 0 must throw std::invalid_argument");
    bad_epochs.epochs = -1;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_epochs)); },
        "negative epochs must throw std::invalid_argument");

    ai::TrainConfig zero_batches = cfg;
    zero_batches.batch_size = valid_ds.size() + 1;
    zero_batches.drop_last = true;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, zero_batches)); },
        "drop_last with batch_size > train_dataset.size() must throw std::invalid_argument");

    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, cfg, &zero_rows_ds)); },
        "Empty val_dataset must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, cfg, &wrong_dim_ds)); },
        "val_dataset feature_dim mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, cfg, nullptr, &zero_rows_ds)); },
        "Empty test_dataset must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, cfg, nullptr, &wrong_dim_ds)); },
        "test_dataset feature_dim mismatch must throw std::invalid_argument");

    ai::Sequential empty_seq;
    ai::SGD empty_opt({}, 0.01f);
    expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::fit(empty_seq, empty_opt, valid_ds, cfg)); },
        "Empty Sequential passed to ai::fit must propagate std::logic_error");

    ai::TrainConfig bad_accum = cfg;
    bad_accum.grad_accum_steps = 0;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_accum)); },
        "grad_accum_steps == 0 must throw std::invalid_argument");

    ai::TrainConfig bad_clip = cfg;
    bad_clip.max_grad_norm = 0.0;
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_clip)); },
        "max_grad_norm <= 0 must throw std::invalid_argument");

    ai::TrainConfig nan_clip = cfg;
    nan_clip.max_grad_norm = std::numeric_limits<double>::quiet_NaN();
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, nan_clip)); },
        "NaN max_grad_norm must throw std::invalid_argument");

    ai::TrainConfig bad_sched_mode = cfg;
    bad_sched_mode.scheduler_step_mode = static_cast<ai::SchedulerStepMode>(99);
    expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::fit(model, opt, valid_ds, bad_sched_mode)); },
        "Invalid SchedulerStepMode must throw std::invalid_argument");
}

void test_grad_accum_exact_equivalence_including_partial_remainder() {
    auto build_two_layer = []() {
        auto net = std::make_unique<ai::Sequential>();
        net->add<ai::Linear>(4, 5, ai::InitStrategy::He, 101U, true);
        net->add<ai::Tanh>();
        net->add<ai::Linear>(5, 3, ai::InitStrategy::Xavier, 202U, true);
        return net;
    };

    // Case 1: Exact full accumulation (N = 12, B = 3, K = 4 => 1 batch of size 12 vs 4 micro-batches of 3).
    {
        ai::RowMajorMatrixXf x(12, 4);
        Eigen::VectorXi y(12);
        for (Eigen::Index i = 0; i < 12; ++i) {
            for (Eigen::Index j = 0; j < 4; ++j) {
                x(i, j) = 0.1f * static_cast<float>((i * 5 + j) % 11 - 5);
            }
            y(i) = static_cast<int>(i % 3);
        }
        ai::TensorDataset ds(x, y);

        auto m_big = build_two_layer();
        auto m_accum = build_two_layer();
        ai::AdamW opt_big(m_big->parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::AdamW opt_accum(m_accum->parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.01f);

        ai::TrainConfig cfg_big;
        cfg_big.batch_size = 12;
        cfg_big.epochs = 2;
        cfg_big.shuffle = false;
        cfg_big.grad_accum_steps = 1;

        ai::TrainConfig cfg_accum = cfg_big;
        cfg_accum.batch_size = 3;
        cfg_accum.grad_accum_steps = 4;

        std::size_t accum_step_calls = 0;
        const ai::TrainSummary s_big = ai::fit(*m_big, opt_big, ds, cfg_big);
        const ai::TrainSummary s_accum = ai::fit(
            *m_accum,
            opt_accum,
            ds,
            cfg_accum,
            nullptr,
            nullptr,
            {},
            nullptr,
            [&](const ai::StepMetrics& sm) {
                ++accum_step_calls;
                AI_CHECK(sm.step == accum_step_calls);
                AI_CHECK(sm.epoch_step == 1);
            });

        AI_CHECK_MSG(accum_step_calls == 2, "expected 1 optimizer step per epoch");
        AI_CHECK_MSG(opt_big.step_count() == 2 && opt_accum.step_count() == 2,
              "step_count mismatch between big batch and grad_accum_steps");
        AI_CHECK_MSG(approx_equal(s_big.history.back().train_loss, s_accum.history.back().train_loss, 1e-5f),
              "train_loss mismatch between 1x(B*K) and KxB");

        const auto p_big = m_big->parameters();
        const auto p_accum = m_accum->parameters();
        for (std::size_t i = 0; i < p_big.size(); ++i) {
            AI_CHECK_MSG(p_big[i]->data.isApprox(p_accum[i]->data, 1e-5f),
                  "updated parameters must match between 1 batch (B*K) and K micro-batches of B");
        }
    }

    // Case 2: Trailing partial accumulation window AND trailing partial micro-batch:
    // N = 11, B = 3, K = 2 => micro-batches [3, 3, 3, 2] -> windows [6, 5].
    // Compare directly against manual single-step updates on batch [0..6) and batch [6..11).
    {
        ai::RowMajorMatrixXf x(11, 4);
        Eigen::VectorXi y(11);
        for (Eigen::Index i = 0; i < 11; ++i) {
            for (Eigen::Index j = 0; j < 4; ++j) {
                x(i, j) = 0.15f * static_cast<float>((i * 3 + j) % 7 - 3);
            }
            y(i) = static_cast<int>(i % 3);
        }
        ai::TensorDataset ds(x, y);

        auto m_ref = build_two_layer();
        auto m_accum = build_two_layer();
        ai::SGD opt_ref(m_ref->parameters(), 0.1f, 0.9f, 1e-3f, false);
        ai::SGD opt_accum(m_accum->parameters(), 0.1f, 0.9f, 1e-3f, false);

        ai::CrossEntropyLoss ce_ref(ai::Reduction::Mean);
        for (const auto& [start, count] : std::vector<std::pair<Eigen::Index, Eigen::Index>>{{0, 6}, {6, 5}}) {
            opt_ref.zero_grad();
            const Eigen::MatrixXf logits = m_ref->forward(x.middleRows(start, count));
            (void)ce_ref.forward(logits, y.segment(start, count));
            (void)m_ref->backward(ce_ref.backward());
            opt_ref.step();
        }

        ai::TrainConfig cfg_accum;
        cfg_accum.batch_size = 3;
        cfg_accum.epochs = 1;
        cfg_accum.shuffle = false;
        cfg_accum.drop_last = false;
        cfg_accum.grad_accum_steps = 2;
        (void)ai::fit(*m_accum, opt_accum, ds, cfg_accum);

        const auto p_ref = m_ref->parameters();
        const auto p_accum = m_accum->parameters();
        for (std::size_t i = 0; i < p_ref.size(); ++i) {
            AI_CHECK_MSG(p_ref[i]->data.isApprox(p_accum[i]->data, 1e-5f),
                  "trailing partial window + partial micro-batch parameters must match exact effective batches");
        }
    }
}

void test_trainer_clipping_schedulers_and_step_callbacks() {
    ai::RowMajorMatrixXf x(8, 3);
    Eigen::VectorXi y(8);
    for (Eigen::Index i = 0; i < 8; ++i) {
        x(i, 0) = (i % 2 == 0) ? 2.0f : -2.0f;
        x(i, 1) = 0.5f * static_cast<float>(i);
        x(i, 2) = -0.25f * static_cast<float>(i);
        y(i) = static_cast<int>(i % 2);
    }
    ai::TensorDataset ds(x, y);

    // PerStep scheduler + max_grad_norm + StepCallback
    {
        ai::Linear model(3, 2, ai::InitStrategy::Xavier, 77U, true);
        ai::SGD opt(model.parameters(), 0.2f);
        ai::StepLR sched(opt, 2, 0.5f);  // step 0,1 -> 0.2; step 2,3 -> 0.1

        ai::TrainConfig cfg;
        cfg.batch_size = 4;  // 2 steps per epoch
        cfg.epochs = 2;      // 4 total steps
        cfg.shuffle = false;
        cfg.max_grad_norm = 0.25;
        cfg.scheduler_step_mode = ai::SchedulerStepMode::PerStep;

        std::vector<ai::StepMetrics> steps;
        (void)ai::fit(
            model,
            opt,
            ds,
            cfg,
            nullptr,
            nullptr,
            {},
            &sched,
            [&](const ai::StepMetrics& sm) { steps.push_back(sm); });

        AI_CHECK_MSG(steps.size() == 4, "expected 4 StepMetrics entries");
        AI_CHECK_MSG(sched.step_count() == 4, "PerStep scheduler must advance 4 times");
        AI_CHECK_MSG(approx_equal(steps[0].lr, 0.2f), "step 1 lr must be 0.2");
        AI_CHECK_MSG(approx_equal(steps[1].lr, 0.2f), "step 2 lr must be 0.2");
        AI_CHECK_MSG(approx_equal(steps[2].lr, 0.1f), "step 3 lr must be 0.1");
        AI_CHECK_MSG(approx_equal(steps[3].lr, 0.1f), "step 4 lr must be 0.1");
        for (const auto& sm : steps) {
            AI_CHECK_MSG(sm.grad_norm.has_value() && std::isfinite(*sm.grad_norm),
                  "grad_norm must be recorded when max_grad_norm is set");
        }
    }

    // PerEpoch scheduler
    {
        ai::Linear model(3, 2, ai::InitStrategy::Xavier, 88U, true);
        ai::SGD opt(model.parameters(), 0.4f);
        ai::StepLR sched(opt, 1, 0.5f);

        ai::TrainConfig cfg;
        cfg.batch_size = 4;
        cfg.epochs = 2;
        cfg.shuffle = false;
        cfg.scheduler_step_mode = ai::SchedulerStepMode::PerEpoch;

        std::vector<ai::StepMetrics> steps;
        (void)ai::fit(
            model,
            opt,
            ds,
            cfg,
            nullptr,
            nullptr,
            {},
            &sched,
            [&](const ai::StepMetrics& sm) { steps.push_back(sm); });

        AI_CHECK_MSG(steps.size() == 4, "expected 4 StepMetrics entries");
        AI_CHECK_MSG(sched.step_count() == 2, "PerEpoch scheduler must advance once per epoch");
        AI_CHECK_MSG(approx_equal(steps[0].lr, 0.4f) && approx_equal(steps[1].lr, 0.4f),
              "epoch 1 steps must use lr=0.4");
        AI_CHECK_MSG(approx_equal(steps[2].lr, 0.2f) && approx_equal(steps[3].lr, 0.2f),
              "epoch 2 steps must use lr=0.2");
        AI_CHECK_MSG(!steps[0].grad_norm.has_value(),
              "grad_norm must be nullopt when max_grad_norm is not set");
    }
}

}  // namespace

int main() {
    test_factories();
    test_fit_decoupled_from_sequential();
    test_fit_weighted_loss_and_nll_overload();
    test_fit_callbacks_seed_reproducibility_and_drop_last();
    test_fit_validation_errors();
    test_grad_accum_exact_equivalence_including_partial_remainder();
    test_trainer_clipping_schedulers_and_step_callbacks();

    std::cout << "All trainer and factory tests passed!\n";
    return 0;
}
