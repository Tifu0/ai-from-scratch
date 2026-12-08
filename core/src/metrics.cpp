#include "ai/metrics.hpp"
#include "classification_epoch.hpp"
#include "validation.hpp"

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
    return detail::run_classification_epoch(
        model, loader, loss_fn, /*reset_loader=*/true, "evaluate", nullptr);
}

}  // namespace

Eigen::Index count_correct(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets) {
    detail::validate_classification_inputs(logits, targets, "count_correct");
    if (logits.array().isNaN().any()) {
        throw std::invalid_argument("count_correct logits must not contain NaN values");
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
