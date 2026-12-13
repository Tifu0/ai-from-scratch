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
#include "test_utils.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {

static_assert(std::is_same_v<decltype(ai::EvaluationResult::loss), float>,
              "EvaluationResult::loss must be float");
static_assert(std::is_same_v<decltype(ai::EvaluationResult::accuracy), float>,
              "EvaluationResult::accuracy must be float");
static_assert(std::is_same_v<decltype(ai::EvaluationResult::total_samples), Eigen::Index>,
              "EvaluationResult::total_samples must be Eigen::Index");
static_assert(std::is_same_v<decltype(ai::EvaluationResult::correct_samples), Eigen::Index>,
              "EvaluationResult::correct_samples must be Eigen::Index");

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

class ThrowOnSecondBatchModule final : public ai::Module {
public:
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        ++calls_;
        if (calls_ >= 2) {
            throw std::runtime_error("Simulated failure during evaluation forward");
        }
        return Eigen::MatrixXf::Ones(input.rows(), 3);
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return grad_output;
    }

private:
    int calls_{0};
};

void test_count_correct_and_accuracy_basic() {
    // Partial accuracy (3 / 5 = 0.6f) and equivalence across raw logits, Softmax, LogSoftmax.
    {
        Eigen::MatrixXf logits(5, 3);
        logits <<  3.0f,  1.0f, -1.0f,  // pred 0
                  -2.0f,  4.0f,  0.5f,  // pred 1
                   0.1f,  0.2f,  2.5f,  // pred 2
                   1.5f,  2.0f,  0.0f,  // pred 1
                   5.0f, -1.0f,  2.0f;  // pred 0
        Eigen::VectorXi targets(5);
        targets << 0, 1, 0, 1, 2;  // 3 matches: indices 0, 1, 3

        AI_CHECK_MSG(ai::count_correct(logits, targets) == 3,
              "count_correct partial match count mismatch");
        AI_CHECK_MSG(approx_equal(ai::accuracy(logits, targets), 0.6f, 1e-6f, 0.0f),
              "accuracy partial match mismatch");

        ai::Softmax softmax;
        ai::LogSoftmax log_softmax;
        const Eigen::MatrixXf probs = softmax.forward(logits);
        const Eigen::MatrixXf log_probs = log_softmax.forward(logits);

        AI_CHECK_MSG(ai::count_correct(probs, targets) == 3,
              "count_correct on Softmax probabilities must match raw logits");
        AI_CHECK_MSG(ai::count_correct(log_probs, targets) == 3,
              "count_correct on LogSoftmax log-probabilities must match raw logits");
        AI_CHECK_MSG(approx_equal(ai::accuracy(probs, targets), 0.6f, 1e-6f, 0.0f),
              "accuracy on Softmax probabilities mismatch");
        AI_CHECK_MSG(approx_equal(ai::accuracy(log_probs, targets), 0.6f, 1e-6f, 0.0f),
              "accuracy on LogSoftmax log-probabilities mismatch");
    }

    // 0% and 100% accuracy.
    {
        Eigen::MatrixXf logits(3, 3);
        logits << 2.0f, 0.0f, 0.0f,
                  0.0f, 2.0f, 0.0f,
                  0.0f, 0.0f, 2.0f;
        Eigen::VectorXi all_right(3);
        all_right << 0, 1, 2;
        Eigen::VectorXi all_wrong(3);
        all_wrong << 1, 2, 0;

        AI_CHECK_MSG(ai::count_correct(logits, all_right) == 3, "100% count_correct mismatch");
        AI_CHECK_MSG(approx_equal(ai::accuracy(logits, all_right), 1.0f, 0.0f, 0.0f),
              "100% accuracy must be 1.0f");
        AI_CHECK_MSG(ai::count_correct(logits, all_wrong) == 0, "0% count_correct mismatch");
        AI_CHECK_MSG(approx_equal(ai::accuracy(logits, all_wrong), 0.0f, 0.0f, 0.0f),
              "0% accuracy must be 0.0f");
    }

    // Deterministic tie-breaking toward lowest column index.
    {
        Eigen::MatrixXf tie_logits(4, 3);
        tie_logits <<  1.0f,  1.0f,  0.5f,  // tie (0, 1) -> 0
                      -2.0f, -1.0f, -1.0f,  // tie (1, 2) -> 1
                       0.0f,  0.0f,  0.0f,  // tie (0, 1, 2) -> 0
                       0.5f,  2.0f,  2.0f;  // tie (1, 2) -> 1

        Eigen::VectorXi expected_preds(4);
        expected_preds << 0, 1, 0, 1;
        AI_CHECK_MSG(ai::count_correct(tie_logits, expected_preds) == 4,
              "argmax tie-breaking must deterministically pick lowest column index");

        Eigen::VectorXi higher_indices(4);
        higher_indices << 1, 2, 2, 2;
        AI_CHECK_MSG(ai::count_correct(tie_logits, higher_indices) == 0,
              "argmax tie-breaking must not pick higher tied column index");
    }

    // Edge case: B = 1, C = 1.
    {
        Eigen::MatrixXf single(1, 1);
        single << -3.5f;
        Eigen::VectorXi target(1);
        target << 0;
        AI_CHECK_MSG(ai::count_correct(single, target) == 1, "B=1, C=1 count_correct mismatch");
        AI_CHECK_MSG(approx_equal(ai::accuracy(single, target), 1.0f, 0.0f, 0.0f),
              "B=1, C=1 accuracy mismatch");
    }
}

void test_count_correct_and_accuracy_validation() {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();

    Eigen::VectorXi targets3(3);
    targets3 << 0, 1, 2;
    Eigen::VectorXi targets0(0);

    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(Eigen::MatrixXf(0, 3), targets0); },
        "count_correct with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(Eigen::MatrixXf(3, 0), targets3); },
        "count_correct with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(Eigen::MatrixXf(0, 0), targets0); },
        "count_correct with (0, 0) must throw std::invalid_argument");

    Eigen::MatrixXf valid_logits = Eigen::MatrixXf::Ones(3, 3);
    Eigen::MatrixXf nan_logits = valid_logits;
    nan_logits(1, 2) = nan_val;
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(nan_logits, targets3); },
        "count_correct with NaN logits must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::accuracy(nan_logits, targets3); },
        "accuracy with NaN logits must throw std::invalid_argument");

    Eigen::VectorXi wrong_len(2);
    wrong_len << 0, 1;
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(valid_logits, wrong_len); },
        "count_correct with targets.size() != B must throw std::invalid_argument");

    Eigen::VectorXi neg_target(3);
    neg_target << 0, -1, 2;
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(valid_logits, neg_target); },
        "count_correct with negative target must throw std::invalid_argument");

    Eigen::VectorXi oob_target(3);
    oob_target << 0, 3, 1;
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::count_correct(valid_logits, oob_target); },
        "count_correct with target >= C must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)ai::accuracy(valid_logits, oob_target); },
        "accuracy with target >= C must throw std::invalid_argument");
}

void test_evaluate_exact_sample_weighted_loss_and_accuracy() {
    // N = 10, B = 4 -> batches of sizes 4, 4, 2 (trailing partial batch!).
    constexpr Eigen::Index kSamples = 10;
    constexpr Eigen::Index kFeatures = 4;
    constexpr Eigen::Index kClasses = 3;
    constexpr Eigen::Index kBatchSize = 4;

    Eigen::MatrixXf inputs(kSamples, kFeatures);
    Eigen::VectorXi targets(kSamples);
    for (Eigen::Index i = 0; i < kSamples; ++i) {
        inputs(i, 0) = static_cast<float>(i) * 0.25f - 1.0f;
        inputs(i, 1) = static_cast<float>(i % 3) - 1.0f;
        inputs(i, 2) = static_cast<float>((i * 7) % 5) * 0.3f;
        inputs(i, 3) = (i % 2 == 0) ? 0.8f : -0.6f;
        targets(i) = static_cast<int>(i % kClasses);
    }

    ai::TensorDataset dataset(inputs, targets);

    // 1. CrossEntropyLoss with Reduction::Mean and Reduction::Sum.
    {
        ai::Sequential model;
        model.add<ai::Linear>(kFeatures, 6, ai::InitStrategy::He, 12U, true);
        model.add<ai::ReLU>();
        model.add<ai::Linear>(6, kClasses, ai::InitStrategy::Xavier, 34U, true);

        model.set_training(false);
        const Eigen::MatrixXf full_logits = model.forward(inputs);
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

        AI_CHECK_MSG(res_mean.total_samples == kSamples, "CrossEntropy Mean total_samples mismatch");
        AI_CHECK_MSG(res_mean.correct_samples == expected_correct, "CrossEntropy Mean correct_samples mismatch");
        AI_CHECK_MSG(approx_equal(res_mean.accuracy, expected_acc, 1e-6f, 0.0f),
              "CrossEntropy Mean accuracy mismatch");
        AI_CHECK_MSG(approx_equal(res_mean.loss, expected_loss, 1e-5f, 1e-5f),
              "CrossEntropy Mean loss must match exact full-dataset sample-weighted mean");

        AI_CHECK_MSG(res_sum.total_samples == kSamples, "CrossEntropy Sum total_samples mismatch");
        AI_CHECK_MSG(res_sum.correct_samples == expected_correct, "CrossEntropy Sum correct_samples mismatch");
        AI_CHECK_MSG(approx_equal(res_sum.accuracy, expected_acc, 1e-6f, 0.0f),
              "CrossEntropy Sum accuracy mismatch");
        AI_CHECK_MSG(approx_equal(res_sum.loss, expected_loss, 1e-5f, 1e-5f),
              "CrossEntropy Sum loss must match exact full-dataset sample-weighted mean");
    }

    // 2. NLLLoss with Reduction::Mean and Reduction::Sum (model ending in LogSoftmax).
    {
        ai::Sequential model;
        model.add<ai::Linear>(kFeatures, 5, ai::InitStrategy::He, 56U, true);
        model.add<ai::Tanh>();
        model.add<ai::Linear>(5, kClasses, ai::InitStrategy::Xavier, 78U, true);
        model.add<ai::LogSoftmax>();

        model.set_training(false);
        const Eigen::MatrixXf full_log_probs = model.forward(inputs);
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

        AI_CHECK_MSG(res_mean.total_samples == kSamples, "NLL Mean total_samples mismatch");
        AI_CHECK_MSG(res_mean.correct_samples == expected_correct, "NLL Mean correct_samples mismatch");
        AI_CHECK_MSG(approx_equal(res_mean.accuracy, expected_acc, 1e-6f, 0.0f),
              "NLL Mean accuracy mismatch");
        AI_CHECK_MSG(approx_equal(res_mean.loss, expected_loss, 1e-5f, 1e-5f),
              "NLL Mean loss must match exact full-dataset sample-weighted mean");

        AI_CHECK_MSG(res_sum.total_samples == kSamples, "NLL Sum total_samples mismatch");
        AI_CHECK_MSG(res_sum.correct_samples == expected_correct, "NLL Sum correct_samples mismatch");
        AI_CHECK_MSG(approx_equal(res_sum.accuracy, expected_acc, 1e-6f, 0.0f),
              "NLL Sum accuracy mismatch");
        AI_CHECK_MSG(approx_equal(res_sum.loss, expected_loss, 1e-5f, 1e-5f),
              "NLL Sum loss must match exact full-dataset sample-weighted mean");
    }
}

void test_evaluate_validation_and_training_mode_raii() {
    Eigen::MatrixXf inputs = Eigen::MatrixXf::Ones(6, 4);
    Eigen::VectorXi targets(6);
    targets << 0, 1, 2, 0, 1, 2;
    ai::TensorDataset dataset(inputs, targets);

    // 1. Empty DataLoader (num_batches() == 0 due to drop_last = true and batch_size > N).
    {
        ai::DataLoader empty_loader(dataset, 8, false, 1U, true);
        AI_CHECK_MSG(empty_loader.num_batches() == 0, "Expected num_batches() == 0");

        ai::Sequential model;
        model.add<ai::Linear>(4, 3, ai::InitStrategy::Xavier, 10U, true);
        ai::CrossEntropyLoss ce;
        ai::NLLLoss nll;

        model.set_training(true);
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::evaluate(model, empty_loader, ce); },
            "evaluate with CrossEntropyLoss and 0 batches must throw std::invalid_argument");
        AI_CHECK_MSG(model.is_training(), "Training mode must remain preserved when evaluate throws on 0 batches");

        model.set_training(false);
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::evaluate(model, empty_loader, nll); },
            "evaluate with NLLLoss and 0 batches must throw std::invalid_argument");
        AI_CHECK_MSG(!model.is_training(), "Eval mode must remain preserved when evaluate throws on 0 batches");
    }

    // 2. Dropout inside Sequential: evaluate enforces eval mode (deterministic) & restores mode.
    {
        ai::Sequential model;
        model.add<ai::Linear>(4, 8, ai::InitStrategy::He, 11U, true);
        model.add<ai::ReLU>();
        auto& dropout = model.add<ai::Dropout>(0.5f, 123U);
        model.add<ai::Linear>(8, 3, ai::InitStrategy::Xavier, 22U, true);

        ai::DataLoader loader(dataset, 2, false, 1U, false);
        ai::CrossEntropyLoss ce;

        // Starting from training == true:
        model.set_training(true);
        const ai::EvaluationResult r1 = ai::evaluate(model, loader, ce);
        AI_CHECK_MSG(model.is_training(), "evaluate must restore model.is_training() == true");
        AI_CHECK_MSG(dropout.is_training(), "evaluate must restore child Dropout.is_training() == true");

        const ai::EvaluationResult r2 = ai::evaluate(model, loader, ce);
        AI_CHECK_MSG(r1.loss == r2.loss && r1.accuracy == r2.accuracy &&
                  r1.correct_samples == r2.correct_samples,
              "Repeated evaluate() calls with Dropout must be bitwise deterministic");
        AI_CHECK_MSG(model.is_training() && dropout.is_training(),
              "evaluate must keep training mode true after second call");

        // Verify training-mode forward differs from eval-mode loss (dropout active vs inactive).
        const Eigen::MatrixXf train_logits = model.forward(inputs);
        const float train_loss = ce.forward(train_logits, targets);
        AI_CHECK_MSG(!approx_equal(train_loss, r1.loss, 1e-6f, 0.0f),
              "evaluate() must disable Dropout while training-mode forward keeps Dropout active");

        // Starting from training == false:
        model.set_training(false);
        const ai::EvaluationResult r3 = ai::evaluate(model, loader, ce);
        AI_CHECK_MSG(!model.is_training() && !dropout.is_training(),
              "evaluate must preserve model.is_training() == false");
        AI_CHECK_MSG(r3.loss == r1.loss, "Eval result must match when starting from training == false");
    }

    // 3. RAII restoration when an exception is thrown mid-evaluation (by model or by loss_fn).
    {
        ThrowOnSecondBatchModule throwing_model;
        ai::DataLoader loader(dataset, 2, false, 1U, false);
        ai::CrossEntropyLoss ce;

        throwing_model.set_training(true);
        expect_throws<std::runtime_error>(
            [&]() { (void)ai::evaluate(throwing_model, loader, ce); },
            "evaluate must propagate exception thrown by model.forward()");
        AI_CHECK_MSG(throwing_model.is_training(),
              "RAII guard must restore training mode == true after model.forward() throws");

        // Exception thrown by loss_fn (target index 2 out of bounds for 2-column output).
        ai::Sequential small_out_model;
        small_out_model.add<ai::Linear>(4, 2, ai::InitStrategy::Xavier, 33U, true);
        small_out_model.set_training(true);
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::evaluate(small_out_model, loader, ce); },
            "evaluate must propagate exception thrown by loss_fn.forward()");
        AI_CHECK_MSG(small_out_model.is_training(),
              "RAII guard must restore training mode == true after loss_fn.forward() throws");
    }
}

void test_end_to_end_training_and_evaluation() {
    constexpr Eigen::Index kTrainN = 48;
    constexpr Eigen::Index kValN = 18;
    constexpr Eigen::Index kFeatures = 6;
    constexpr Eigen::Index kClasses = 3;

    auto make_dataset = [&](Eigen::Index n, Eigen::Index offset) {
        Eigen::MatrixXf x(n, kFeatures);
        Eigen::VectorXi y(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            const int cls = static_cast<int>((i + offset) % kClasses);
            y(i) = cls;
            for (Eigen::Index j = 0; j < kFeatures; ++j) {
                const float signal = (j / 2 == cls) ? 2.0f : -0.75f;
                const float jitter = 0.05f * static_cast<float>(((i * 3 + j) % 5) - 2);
                x(i, j) = signal + jitter;
            }
        }
        return ai::TensorDataset(std::move(x), std::move(y));
    };

    ai::TensorDataset train_ds = make_dataset(kTrainN, 0);
    ai::TensorDataset val_ds = make_dataset(kValN, 1);

    ai::DataLoader train_loader(train_ds, 12, true, 101U, false);
    ai::DataLoader val_loader(val_ds, 7, false, 202U, false);  // 7 -> batches of 7, 7, 4

    ai::Sequential model;
    model.add<ai::Linear>(kFeatures, 16, ai::InitStrategy::He, 11U, true);
    model.add<ai::ReLU>();
    auto& dropout = model.add<ai::Dropout>(0.2f, 22U);
    model.add<ai::Linear>(16, kClasses, ai::InitStrategy::Xavier, 33U, true);

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
    ai::AdamW optimizer(model.parameters(), 0.05f);

    model.set_training(true);
    const ai::EvaluationResult init_train = ai::evaluate(model, train_loader, loss_fn);
    const ai::EvaluationResult init_val = ai::evaluate(model, val_loader, loss_fn);
    AI_CHECK_MSG(model.is_training() && dropout.is_training(),
          "Model must remain in training mode after initial evaluations");

    for (int epoch = 0; epoch < 25; ++epoch) {
        model.set_training(true);
        train_loader.reset();
        while (train_loader.has_next()) {
            const ai::Batch batch = train_loader.next();
            optimizer.zero_grad();
            const Eigen::MatrixXf logits = model.forward(batch.inputs);
            (void)loss_fn.forward(logits, batch.targets);
            (void)model.backward(loss_fn.backward());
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
    AI_CHECK_MSG(final_val.total_samples == kValN, "Validation total_samples mismatch");
}

void test_metrics_ignore_index_and_evaluate_no_grad_guard() {
    // 1. count_correct & accuracy with ignore_index (partial and 100% ignored).
    {
        Eigen::MatrixXf logits(4, 3);
        logits << 5.0f, 1.0f, 0.0f,  // pred 0
                  0.0f, 5.0f, 1.0f,  // pred 1
                  1.0f, 0.0f, 5.0f,  // pred 2
                  5.0f, 0.0f, 0.0f;  // pred 0
        Eigen::VectorXi targets(4);
        targets << 0, -100, 0, -100;  // 0 matches, 2 mismatches, 1&3 ignored

        AI_CHECK_MSG(ai::count_correct(logits, targets, -100) == 1,
              "count_correct with ignore_index must count only active matches");
        AI_CHECK_MSG(approx_equal(ai::accuracy(logits, targets, -100), 0.5f, 1e-6f, 1e-6f),
              "accuracy with ignore_index must divide by active sample count");

        Eigen::VectorXi all_ignored = Eigen::VectorXi::Constant(4, -100);
        AI_CHECK_MSG(ai::count_correct(logits, all_ignored, -100) == 0,
              "all-ignored count_correct must be 0");
        AI_CHECK_MSG(ai::accuracy(logits, all_ignored, -100) == 0.0f,
              "all-ignored accuracy must be 0.0f without NaN");
    }

    // 2. evaluate() runs under NoGradGuard (fresh Linear backward() throws std::logic_error)
    //    and handles CrossEntropyLoss with ignore_index.
    {
        ai::Sequential model;
        auto& lin = model.add<ai::Linear>(2, 3, ai::InitStrategy::Xavier, 91U, true);
        model.add<ai::ReLU>();
        model.add<ai::Linear>(3, 3, ai::InitStrategy::Xavier, 92U, true);

        ai::RowMajorMatrixXf inputs(4, 2);
        inputs << 1.0f, 0.0f,
                  0.0f, 1.0f,
                 -1.0f, 0.0f,
                  0.0f, -1.0f;
        Eigen::VectorXi targets(4);
        targets << 0, -100, 2, -100;
        ai::TensorDataset ds(inputs, targets);
        ai::DataLoader loader(ds, 2, false, 0U, false);
        ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean, -100);

        AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be enabled before evaluate()");
        const ai::EvaluationResult res = ai::evaluate(model, loader, loss_fn);
        AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be restored after evaluate()");
        AI_CHECK_MSG(res.total_samples == 2,
              "evaluate() total_samples must exclude ignored targets");

        expect_throws<std::logic_error>(
            [&]() { (void)lin.backward(Eigen::MatrixXf::Ones(2, 3)); },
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
