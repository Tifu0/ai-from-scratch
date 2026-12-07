#include "ai/metrics.hpp"

#include <stdexcept>

namespace ai {

namespace {

class TrainingModeGuard {
public:
    explicit TrainingModeGuard(Module& model)
        : model_(model),
          prev_training_(model.is_training()) {
        model_.set_training(false);
    }

    ~TrainingModeGuard() noexcept {
        try {
            model_.set_training(prev_training_);
        } catch (...) {
            // Destructor is noexcept: swallow any exception from set_training() during
            // stack unwinding so std::terminate is never invoked.
            return;
        }
    }

    TrainingModeGuard(const TrainingModeGuard&) = delete;
    TrainingModeGuard& operator=(const TrainingModeGuard&) = delete;
    TrainingModeGuard(TrainingModeGuard&&) = delete;
    TrainingModeGuard& operator=(TrainingModeGuard&&) = delete;

private:
    Module& model_;
    bool prev_training_;
};

template <typename LossFn>
EvaluationResult evaluate_impl(Module& model, DataLoader& loader, LossFn& loss_fn) {
    if (loader.num_batches() <= 0) {
        throw std::invalid_argument("evaluate requires loader.num_batches() > 0");
    }

    TrainingModeGuard mode_guard(model);
    loader.reset();

    double total_loss = 0.0;
    Eigen::Index total_samples = 0;
    Eigen::Index correct_samples = 0;
    const Reduction reduction = loss_fn.reduction();

    while (loader.has_next()) {
        const Batch batch = loader.next();
        const Eigen::MatrixXf logits = model.forward(batch.inputs);
        const float batch_loss = loss_fn.forward(logits, batch.targets);
        const Eigen::Index batch_samples = batch.inputs.rows();

        if (reduction == Reduction::Mean) {
            total_loss += static_cast<double>(batch_loss) * static_cast<double>(batch_samples);
        } else {
            total_loss += static_cast<double>(batch_loss);
        }

        correct_samples += count_correct(logits, batch.targets);
        total_samples += batch_samples;
    }

    if (total_samples <= 0) {
        throw std::logic_error("evaluate processed zero samples from loader");
    }

    const float mean_loss = static_cast<float>(total_loss / static_cast<double>(total_samples));
    const float global_accuracy =
        static_cast<float>(correct_samples) / static_cast<float>(total_samples);

    return EvaluationResult{
        mean_loss,
        global_accuracy,
        total_samples,
        correct_samples,
    };
}

}  // namespace

Eigen::Index count_correct(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets) {
    if (logits.rows() == 0 || logits.cols() == 0) {
        throw std::invalid_argument("count_correct logits must have non-zero rows and columns");
    }
    if (logits.array().isNaN().any()) {
        throw std::invalid_argument("count_correct logits must not contain NaN values");
    }
    if (targets.size() != logits.rows()) {
        throw std::invalid_argument("count_correct targets size must match logits row count");
    }

    const auto target_indices = targets.array().cast<Eigen::Index>();
    if ((target_indices < 0).any() || (target_indices >= logits.cols()).any()) {
        throw std::invalid_argument(
            "count_correct target class index out of range [0, C - 1]");
    }

    Eigen::Index correct = 0;
    const Eigen::Index batch_size = logits.rows();
    for (Eigen::Index i = 0; i < batch_size; ++i) {
        Eigen::Index pred_col = 0;
        (void)logits.row(i).maxCoeff(&pred_col);
        if (pred_col == static_cast<Eigen::Index>(targets(i))) {
            ++correct;
        }
    }
    return correct;
}

float accuracy(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets) {
    const Eigen::Index correct = count_correct(logits, targets);
    return static_cast<float>(correct) / static_cast<float>(targets.size());
}

EvaluationResult evaluate(Module& model, DataLoader& loader, CrossEntropyLoss& loss_fn) {
    return evaluate_impl(model, loader, loss_fn);
}

EvaluationResult evaluate(Module& model, DataLoader& loader, NLLLoss& loss_fn) {
    return evaluate_impl(model, loader, loss_fn);
}

}  // namespace ai
