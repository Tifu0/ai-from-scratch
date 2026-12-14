#include "ai/metrics.hpp"

#include "ai/activations.hpp"
#include "ai/data.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/regularization.hpp"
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
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_same_v<decltype(ai::EvaluationResult::loss), float>,
              "EvaluationResult::loss must be float");
static_assert(std::is_same_v<decltype(ai::EvaluationResult::accuracy), float>,
              "EvaluationResult::accuracy must be float");
static_assert(std::is_same_v<decltype(ai::EvaluationResult::total_samples), Eigen::Index>,
              "EvaluationResult::total_samples must be Eigen::Index");
static_assert(std::is_same_v<decltype(ai::EvaluationResult::correct_samples), Eigen::Index>,
              "EvaluationResult::correct_samples must be Eigen::Index");

class ThrowOnSecondBatchModule final : public ai::Module {
public:
    ai::Tensor forward(const ai::Tensor& input) override {
        ++calls_;
        if (calls_ >= 2) {
            throw std::runtime_error("Simulated failure during evaluation forward");
        }
        return ai::Tensor(ai::TensorShape({input.dim(0), 3}), 1.0f);
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output.clone();
    }

private:
    int calls_{0};
};

void test_count_correct_and_accuracy_basic() {
    // Partial accuracy (3 / 5 = 0.6f) and equivalence across raw logits, Softmax, LogSoftmax.
    {
        const ai::Tensor logits(
            ai::TensorShape({5, 3}),
            std::vector<float>{
                 3.0f,  1.0f, -1.0f,  // pred 0
                -2.0f,  4.0f,  0.5f,  // pred 1
                 0.1f,  0.2f,  2.5f,  // pred 2
                 1.5f,  2.0f,  0.0f,  // pred 1
                 5.0f, -1.0f,  2.0f   // pred 0
            });
        const ai::IntTensor targets(ai::TensorShape({5}), std::vector<std::int32_t>{0, 1, 0, 1, 2});

        AI_CHECK_MSG(ai::count_correct(logits, targets) == 3,
                     "count_correct partial match count mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(logits, targets), 0.6f, 1e-6f, 0.0f),
                     "accuracy partial match mismatch");

        ai::Softmax softmax;
        ai::LogSoftmax log_softmax;
        const ai::Tensor probs = softmax.forward(logits);
        const ai::Tensor log_probs = log_softmax.forward(logits);

        AI_CHECK_MSG(ai::count_correct(probs, targets) == 3,
                     "count_correct on Softmax probabilities must match raw logits");
        AI_CHECK_MSG(ai::count_correct(log_probs, targets) == 3,
                     "count_correct on LogSoftmax log-probabilities must match raw logits");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(probs, targets), 0.6f, 1e-6f, 0.0f),
                     "accuracy on Softmax probabilities mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(log_probs, targets), 0.6f, 1e-6f, 0.0f),
                     "accuracy on LogSoftmax log-probabilities mismatch");
    }

    // 3D (B, T, C) and non-contiguous permuted logits/targets
    {
        const ai::Tensor logits_3d(
            ai::TensorShape({2, 2, 3}),
            std::vector<float>{
                3.0f, 1.0f, 0.0f,  // pred 0
                0.0f, 4.0f, 1.0f,  // pred 1
                0.0f, 0.0f, 2.0f,  // pred 2
                1.0f, 5.0f, 2.0f   // pred 1
            });
        const ai::IntTensor targets_2d(
            ai::TensorShape({2, 2}), std::vector<std::int32_t>{0, 1, 0, 1});
        AI_CHECK_MSG(ai::count_correct(logits_3d, targets_2d) == 3,
                     "3D count_correct mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(logits_3d, targets_2d), 0.75f, 1e-6f, 0.0f),
                     "3D accuracy mismatch");

        const ai::Tensor perm_logits = logits_3d.permute({1, 0, 2});
        const ai::IntTensor perm_targets = targets_2d.permute({1, 0});
        AI_CHECK_MSG(!perm_logits.is_contiguous() && !perm_targets.is_contiguous(),
                     "Permuted tensors must be non-contiguous");
        AI_CHECK_MSG(ai::count_correct(perm_logits, perm_targets) == 3,
                     "Non-contiguous 3D count_correct mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(perm_logits, perm_targets), 0.75f, 1e-6f, 0.0f),
                     "Non-contiguous 3D accuracy mismatch");
    }

    // 0% and 100% accuracy.
    {
        const ai::Tensor logits(
            ai::TensorShape({3, 3}),
            std::vector<float>{2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 2.0f});
        const ai::IntTensor all_right(ai::TensorShape({3}), std::vector<std::int32_t>{0, 1, 2});
        const ai::IntTensor all_wrong(ai::TensorShape({3}), std::vector<std::int32_t>{1, 2, 0});

        AI_CHECK_MSG(ai::count_correct(logits, all_right) == 3, "100% count_correct mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(logits, all_right), 1.0f, 0.0f, 0.0f),
                     "100% accuracy must be 1.0f");
        AI_CHECK_MSG(ai::count_correct(logits, all_wrong) == 0, "0% count_correct mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(logits, all_wrong), 0.0f, 0.0f, 0.0f),
                     "0% accuracy must be 0.0f");
    }

    // Deterministic tie-breaking toward lowest column index.
    {
        const ai::Tensor tie_logits(
            ai::TensorShape({4, 3}),
            std::vector<float>{
                 1.0f,  1.0f,  0.5f,
                -2.0f, -1.0f, -1.0f,
                 0.0f,  0.0f,  0.0f,
                 0.5f,  2.0f,  2.0f});

        const ai::IntTensor expected_preds(
            ai::TensorShape({4}), std::vector<std::int32_t>{0, 1, 0, 1});
        AI_CHECK_MSG(ai::count_correct(tie_logits, expected_preds) == 4,
                     "argmax tie-breaking must deterministically pick lowest column index");

        const ai::IntTensor higher_indices(
            ai::TensorShape({4}), std::vector<std::int32_t>{1, 2, 2, 2});
        AI_CHECK_MSG(ai::count_correct(tie_logits, higher_indices) == 0,
                     "argmax tie-breaking must not pick higher tied column index");
    }

    // Edge case: B = 1, C = 1.
    {
        const ai::Tensor single(ai::TensorShape({1, 1}), -3.5f);
        const ai::IntTensor target(ai::TensorShape({1}), std::int32_t{0});
        AI_CHECK_MSG(ai::count_correct(single, target) == 1, "B=1, C=1 count_correct mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(single, target), 1.0f, 0.0f, 0.0f),
                     "B=1, C=1 accuracy mismatch");
    }
}

void test_count_correct_and_accuracy_validation() {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();

    const ai::IntTensor targets3(ai::TensorShape({3}), std::vector<std::int32_t>{0, 1, 2});

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::count_correct(ai::Tensor{}, ai::IntTensor{})); },
        "count_correct with empty tensors must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(ai::count_correct(ai::Tensor(ai::TensorShape({3}), 1.0f), targets3));
        },
        "count_correct with rank < 2 logits must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(ai::count_correct(
                ai::Tensor(ai::TensorShape({3, 3}), 1.0f),
                ai::IntTensor(ai::TensorShape({3, 1}), std::int32_t{0})));
        },
        "count_correct with targets rank != logits.rank() - 1 must throw std::invalid_argument");

    const ai::Tensor valid_logits(ai::TensorShape({3, 3}), 1.0f);
    ai::Tensor nan_logits = valid_logits.clone();
    nan_logits.data()[1 * 3 + 2] = nan_val;
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::count_correct(nan_logits, targets3)); },
        "count_correct with NaN logits must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::accuracy(nan_logits, targets3)); },
        "accuracy with NaN logits must throw std::invalid_argument");

    const ai::IntTensor wrong_len(ai::TensorShape({2}), std::vector<std::int32_t>{0, 1});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::count_correct(valid_logits, wrong_len)); },
        "count_correct with targets leading shape != logits leading shape must throw std::invalid_argument");

    const ai::IntTensor neg_target(ai::TensorShape({3}), std::vector<std::int32_t>{0, -1, 2});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::count_correct(valid_logits, neg_target)); },
        "count_correct with negative target must throw std::invalid_argument");

    const ai::IntTensor oob_target(ai::TensorShape({3}), std::vector<std::int32_t>{0, 3, 1});
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::count_correct(valid_logits, oob_target)); },
        "count_correct with target >= C must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::accuracy(valid_logits, oob_target)); },
        "accuracy with target >= C must throw std::invalid_argument");
}

void test_evaluate_exact_sample_weighted_loss_and_accuracy() {
    constexpr std::size_t kSamples = 10;
    constexpr std::size_t kFeatures = 4;
    constexpr std::size_t kClasses = 3;
    constexpr Eigen::Index kBatchSize = 4;

    ai::Tensor inputs(ai::TensorShape({kSamples, kFeatures}));
    ai::IntTensor targets(ai::TensorShape({kSamples}));
    for (std::size_t i = 0; i < kSamples; ++i) {
        inputs.data()[i * kFeatures + 0] = static_cast<float>(i) * 0.25f - 1.0f;
        inputs.data()[i * kFeatures + 1] = static_cast<float>(i % 3) - 1.0f;
        inputs.data()[i * kFeatures + 2] = static_cast<float>((i * 7) % 5) * 0.3f;
        inputs.data()[i * kFeatures + 3] = (i % 2 == 0) ? 0.8f : -0.6f;
        targets.data()[i] = static_cast<std::int32_t>(i % kClasses);
    }

    ai::TensorDataset dataset(inputs, targets);

    // 1. CrossEntropyLoss with Reduction::Mean and Reduction::Sum.
    {
        ai::Sequential model;
        model.add<ai::Linear>(static_cast<Eigen::Index>(kFeatures), 6, ai::InitStrategy::He, 12U, true);
        model.add<ai::ReLU>();
        model.add<ai::Linear>(6, static_cast<Eigen::Index>(kClasses), ai::InitStrategy::Xavier, 34U, true);

        model.set_training(false);
        const ai::Tensor full_logits = model.forward(inputs);
        ai::CrossEntropyLoss full_ce(ai::Reduction::Mean);
        const float expected_loss = full_ce.forward(full_logits, targets);
        const Eigen::Index expected_correct = ai::count_correct(full_logits, targets);
        const float expected_acc = ai::accuracy(full_logits, targets);

        ai::DataLoader loader_seq(dataset, kBatchSize, false, 1U, false);
        ai::DataLoader loader_shuf(dataset, kBatchSize, true, 99U, false);

        ai::CrossEntropyLoss ce_mean(ai::Reduction::Mean);
        ai::CrossEntropyLoss ce_sum(ai::Reduction::Sum);

        const ai::EvaluationResult res_mean = ai::evaluate(model, loader_seq, ce_mean);
        const ai::EvaluationResult res_sum = ai::evaluate(model, loader_shuf, ce_sum);

        AI_CHECK_MSG(res_mean.total_samples == static_cast<Eigen::Index>(kSamples),
                     "CrossEntropy Mean total_samples mismatch");
        AI_CHECK_MSG(res_mean.correct_samples == expected_correct,
                     "CrossEntropy Mean correct_samples mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_mean.accuracy, expected_acc, 1e-6f, 0.0f),
                     "CrossEntropy Mean accuracy mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_mean.loss, expected_loss, 1e-5f, 1e-5f),
                     "CrossEntropy Mean loss must match exact full-dataset sample-weighted mean");

        AI_CHECK_MSG(res_sum.total_samples == static_cast<Eigen::Index>(kSamples),
                     "CrossEntropy Sum total_samples mismatch");
        AI_CHECK_MSG(res_sum.correct_samples == expected_correct,
                     "CrossEntropy Sum correct_samples mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_sum.accuracy, expected_acc, 1e-6f, 0.0f),
                     "CrossEntropy Sum accuracy mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_sum.loss, expected_loss, 1e-5f, 1e-5f),
                     "CrossEntropy Sum loss must match exact full-dataset sample-weighted mean");
    }

    // 2. NLLLoss with Reduction::Mean and Reduction::Sum (model ending in LogSoftmax).
    {
        ai::Sequential model;
        model.add<ai::Linear>(static_cast<Eigen::Index>(kFeatures), 5, ai::InitStrategy::He, 56U, true);
        model.add<ai::Tanh>();
        model.add<ai::Linear>(5, static_cast<Eigen::Index>(kClasses), ai::InitStrategy::Xavier, 78U, true);
        model.add<ai::LogSoftmax>();

        model.set_training(false);
        const ai::Tensor full_log_probs = model.forward(inputs);
        ai::NLLLoss full_nll(ai::Reduction::Mean);
        const float expected_loss = full_nll.forward(full_log_probs, targets);
        const Eigen::Index expected_correct = ai::count_correct(full_log_probs, targets);
        const float expected_acc = ai::accuracy(full_log_probs, targets);

        ai::DataLoader loader_seq(dataset, kBatchSize, false, 1U, false);
        ai::DataLoader loader_shuf(dataset, kBatchSize, true, 42U, false);

        ai::NLLLoss nll_mean(ai::Reduction::Mean);
        ai::NLLLoss nll_sum(ai::Reduction::Sum);

        const ai::EvaluationResult res_mean = ai::evaluate(model, loader_seq, nll_mean);
        const ai::EvaluationResult res_sum = ai::evaluate(model, loader_shuf, nll_sum);

        AI_CHECK_MSG(res_mean.total_samples == static_cast<Eigen::Index>(kSamples),
                     "NLL Mean total_samples mismatch");
        AI_CHECK_MSG(res_mean.correct_samples == expected_correct,
                     "NLL Mean correct_samples mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_mean.accuracy, expected_acc, 1e-6f, 0.0f),
                     "NLL Mean accuracy mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_mean.loss, expected_loss, 1e-5f, 1e-5f),
                     "NLL Mean loss must match exact full-dataset sample-weighted mean");

        AI_CHECK_MSG(res_sum.total_samples == static_cast<Eigen::Index>(kSamples),
                     "NLL Sum total_samples mismatch");
        AI_CHECK_MSG(res_sum.correct_samples == expected_correct,
                     "NLL Sum correct_samples mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_sum.accuracy, expected_acc, 1e-6f, 0.0f),
                     "NLL Sum accuracy mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(res_sum.loss, expected_loss, 1e-5f, 1e-5f),
                     "NLL Sum loss must match exact full-dataset sample-weighted mean");
    }
}

void test_evaluate_validation_and_training_mode_raii() {
    const ai::Tensor inputs(ai::TensorShape({6, 4}), 1.0f);
    const ai::IntTensor targets(
        ai::TensorShape({6}), std::vector<std::int32_t>{0, 1, 2, 0, 1, 2});
    ai::TensorDataset dataset(inputs, targets);

    // 1. Empty DataLoader
    {
        ai::DataLoader empty_loader(dataset, 8, false, 1U, true);
        AI_CHECK_MSG(empty_loader.num_batches() == 0, "Expected num_batches() == 0");

        ai::Sequential model;
        model.add<ai::Linear>(4, 3, ai::InitStrategy::Xavier, 10U, true);
        ai::CrossEntropyLoss ce;
        ai::NLLLoss nll;

        model.set_training(true);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::evaluate(model, empty_loader, ce)); },
            "evaluate with CrossEntropyLoss and 0 batches must throw std::invalid_argument");
        AI_CHECK_MSG(model.is_training(),
                     "Training mode must remain preserved when evaluate throws on 0 batches");

        model.set_training(false);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::evaluate(model, empty_loader, nll)); },
            "evaluate with NLLLoss and 0 batches must throw std::invalid_argument");
        AI_CHECK_MSG(!model.is_training(),
                     "Eval mode must remain preserved when evaluate throws on 0 batches");
    }

    // 2. Dropout inside Sequential
    {
        ai::Sequential model;
        model.add<ai::Linear>(4, 8, ai::InitStrategy::He, 11U, true);
        model.add<ai::ReLU>();
        auto& dropout = model.add<ai::Dropout>(0.5f, 123U);
        model.add<ai::Linear>(8, 3, ai::InitStrategy::Xavier, 22U, true);

        ai::DataLoader loader(dataset, 2, false, 1U, false);
        ai::CrossEntropyLoss ce;

        model.set_training(true);
        const ai::EvaluationResult r1 = ai::evaluate(model, loader, ce);
        AI_CHECK_MSG(model.is_training(), "evaluate must restore model.is_training() == true");
        AI_CHECK_MSG(dropout.is_training(),
                     "evaluate must restore child Dropout.is_training() == true");

        const ai::EvaluationResult r2 = ai::evaluate(model, loader, ce);
        AI_CHECK_MSG(r1.loss == r2.loss && r1.accuracy == r2.accuracy &&
                         r1.correct_samples == r2.correct_samples,
                     "Repeated evaluate() calls with Dropout must be bitwise deterministic");
        AI_CHECK_MSG(model.is_training() && dropout.is_training(),
                     "evaluate must keep training mode true after second call");

        const ai::Tensor train_logits = model.forward(inputs);
        const float train_loss = ce.forward(train_logits, targets);
        AI_CHECK_MSG(!ai::test::approx_equal(train_loss, r1.loss, 1e-6f, 0.0f),
                     "evaluate() must disable Dropout while training-mode forward keeps Dropout active");

        model.set_training(false);
        const ai::EvaluationResult r3 = ai::evaluate(model, loader, ce);
        AI_CHECK_MSG(!model.is_training() && !dropout.is_training(),
                     "evaluate must preserve model.is_training() == false");
        AI_CHECK_MSG(r3.loss == r1.loss,
                     "Eval result must match when starting from training == false");
    }

    // 3. RAII restoration on exception
    {
        ThrowOnSecondBatchModule throwing_model;
        ai::DataLoader loader(dataset, 2, false, 1U, false);
        ai::CrossEntropyLoss ce;

        throwing_model.set_training(true);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::evaluate(throwing_model, loader, ce)); },
            "evaluate must propagate exception thrown by model.forward()");
        AI_CHECK_MSG(throwing_model.is_training(),
                     "RAII guard must restore training mode == true after model.forward() throws");

        ai::Sequential small_out_model;
        small_out_model.add<ai::Linear>(4, 2, ai::InitStrategy::Xavier, 33U, true);
        small_out_model.set_training(true);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::evaluate(small_out_model, loader, ce)); },
            "evaluate must propagate exception thrown by loss_fn.forward()");
        AI_CHECK_MSG(small_out_model.is_training(),
                     "RAII guard must restore training mode == true after loss_fn.forward() throws");
    }
}

void test_end_to_end_training_and_evaluation() {
    constexpr std::size_t kTrainN = 48;
    constexpr std::size_t kValN = 18;
    constexpr std::size_t kFeatures = 6;
    constexpr std::size_t kClasses = 3;

    auto make_dataset = [&](std::size_t n, std::size_t offset) {
        ai::Tensor x(ai::TensorShape({n, kFeatures}));
        ai::IntTensor y(ai::TensorShape({n}));
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t cls = (i + offset) % kClasses;
            y.data()[i] = static_cast<std::int32_t>(cls);
            for (std::size_t j = 0; j < kFeatures; ++j) {
                const float signal = (j / 2 == cls) ? 2.0f : -0.75f;
                const float jitter = 0.05f * static_cast<float>(static_cast<int>((i * 3 + j) % 5) - 2);
                x.data()[i * kFeatures + j] = signal + jitter;
            }
        }
        return ai::TensorDataset(std::move(x), std::move(y));
    };

    ai::TensorDataset train_ds = make_dataset(kTrainN, 0);
    ai::TensorDataset val_ds = make_dataset(kValN, 1);

    ai::DataLoader train_loader(train_ds, 12, true, 101U, false);
    ai::DataLoader val_loader(val_ds, 7, false, 202U, false);

    ai::Sequential model;
    model.add<ai::Linear>(static_cast<Eigen::Index>(kFeatures), 16, ai::InitStrategy::He, 11U, true);
    model.add<ai::ReLU>();
    auto& dropout = model.add<ai::Dropout>(0.2f, 22U);
    model.add<ai::Linear>(16, static_cast<Eigen::Index>(kClasses), ai::InitStrategy::Xavier, 33U, true);

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
    ai::AdamW optimizer(model.parameters(), 0.05f);

    model.set_training(true);
    const ai::EvaluationResult init_train = ai::evaluate(model, train_loader, loss_fn);
    const ai::EvaluationResult init_val = ai::evaluate(model, val_loader, loss_fn);
    AI_CHECK_MSG(model.is_training() && dropout.is_training(),
                 "Model must remain in training mode after initial evaluations");

    ai::Batch batch;
    for (int epoch = 0; epoch < 25; ++epoch) {
        model.set_training(true);
        train_loader.reset();
        while (train_loader.has_next()) {
            train_loader.next(batch);
            optimizer.zero_grad();
            const ai::Tensor logits = model.forward(batch.inputs);
            static_cast<void>(loss_fn.forward(logits, batch.targets));
            static_cast<void>(model.backward(loss_fn.backward()));
            optimizer.step();
        }
    }

    const ai::EvaluationResult final_train = ai::evaluate(model, train_loader, loss_fn);
    const ai::EvaluationResult final_val = ai::evaluate(model, val_loader, loss_fn);

    AI_CHECK_MSG(std::isfinite(final_train.loss) && std::isfinite(final_val.loss),
                 "Evaluated train/val losses must be finite");
    AI_CHECK_MSG(final_train.loss < init_train.loss,
                 "Training loss evaluated via evaluate() must decrease");
    AI_CHECK_MSG(final_val.loss < init_val.loss,
                 "Validation loss evaluated via evaluate() must decrease");
    AI_CHECK_MSG(final_val.accuracy > 0.9f,
                 "Validation accuracy must reach > 0.9 on separable synthetic data");
    AI_CHECK_MSG(final_val.total_samples == static_cast<Eigen::Index>(kValN),
                 "Validation total_samples mismatch");
}

void test_metrics_ignore_index_and_evaluate_no_grad_guard() {
    // 1. count_correct & accuracy with ignore_index (partial and 100% ignored).
    {
        const ai::Tensor logits(
            ai::TensorShape({4, 3}),
            std::vector<float>{
                5.0f, 1.0f, 0.0f,
                0.0f, 5.0f, 1.0f,
                1.0f, 0.0f, 5.0f,
                5.0f, 0.0f, 0.0f});
        const ai::IntTensor targets(
            ai::TensorShape({4}), std::vector<std::int32_t>{0, -100, 0, -100});

        AI_CHECK_MSG(ai::count_correct(logits, targets, -100) == 1,
                     "count_correct with ignore_index must count only active matches");
        AI_CHECK_MSG(ai::test::approx_equal(ai::accuracy(logits, targets, -100), 0.5f, 1e-6f, 1e-6f),
                     "accuracy with ignore_index must divide by active sample count");

        const ai::IntTensor all_ignored(ai::TensorShape({4}), std::int32_t{-100});
        AI_CHECK_MSG(ai::count_correct(logits, all_ignored, -100) == 0,
                     "all-ignored count_correct must be 0");
        AI_CHECK_MSG(ai::accuracy(logits, all_ignored, -100) == 0.0f,
                     "all-ignored accuracy must be 0.0f without NaN");
    }

    // 2. evaluate() runs under NoGradGuard and handles ignore_index.
    {
        ai::Sequential model;
        auto& lin = model.add<ai::Linear>(2, 3, ai::InitStrategy::Xavier, 91U, true);
        model.add<ai::ReLU>();
        model.add<ai::Linear>(3, 3, ai::InitStrategy::Xavier, 92U, true);

        const ai::Tensor inputs(
            ai::TensorShape({4, 2}),
            std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, -1.0f});
        const ai::IntTensor targets(
            ai::TensorShape({4}), std::vector<std::int32_t>{0, -100, 2, -100});
        ai::TensorDataset ds(inputs, targets);
        ai::DataLoader loader(ds, 2, false, 0U, false);
        ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean, -100);

        AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be enabled before evaluate()");
        const ai::EvaluationResult res = ai::evaluate(model, loader, loss_fn);
        AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be restored after evaluate()");
        AI_CHECK_MSG(res.total_samples == 2,
                     "evaluate() total_samples must exclude ignored targets");

        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(lin.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
            "evaluate() must execute under NoGradGuard so fresh layers do not populate caches");
    }
}

}  // namespace

int main() {
    test_count_correct_and_accuracy_basic();
    test_count_correct_and_accuracy_validation();
    test_evaluate_exact_sample_weighted_loss_and_accuracy();
    test_evaluate_validation_and_training_mode_raii();
    test_end_to_end_training_and_evaluation();
    test_metrics_ignore_index_and_evaluate_no_grad_guard();

    std::cout << "All metrics tests passed!\n";
    return 0;
}
