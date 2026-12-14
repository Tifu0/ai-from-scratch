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
    NoGradGuard no_grad_guard;
    return detail::run_classification_epoch(
        model, loader, loss_fn, /*reset_loader=*/true, "evaluate", nullptr);
}

}  // namespace

Eigen::Index count_correct(const Tensor& logits,
                           const IntTensor& targets,
                           std::optional<std::int32_t> ignore_index) {
    detail::validate_classification_inputs(logits, targets, "count_correct", ignore_index);

    const Tensor logits_src = logits.contiguous();
    const IntTensor targets_src = targets.contiguous();

    const auto logits_mat = logits_src.flatten_last_dim();
    if (logits_mat.array().isNaN().any()) {
        throw std::invalid_argument("count_correct logits must not contain NaN values");
    }

    Eigen::Index correct = 0;
    const Eigen::Index total_positions = logits_mat.rows();
    const std::int32_t* target_ptr = targets_src.data();
    if (ignore_index.has_value()) {
        const std::int32_t ignored = *ignore_index;
        for (Eigen::Index i = 0; i < total_positions; ++i) {
            const std::int32_t target = target_ptr[i];
            if (target == ignored) {
                continue;
            }
            Eigen::Index pred_col = 0;
            (void)logits_mat.row(i).maxCoeff(&pred_col);
            if (pred_col == static_cast<Eigen::Index>(target)) {
                ++correct;
            }
        }
    } else {
        for (Eigen::Index i = 0; i < total_positions; ++i) {
            Eigen::Index pred_col = 0;
            (void)logits_mat.row(i).maxCoeff(&pred_col);
            if (pred_col == static_cast<Eigen::Index>(target_ptr[i])) {
                ++correct;
            }
        }
    }
    return correct;
}

float accuracy(const Tensor& logits,
               const IntTensor& targets,
               std::optional<std::int32_t> ignore_index) {
    const Eigen::Index correct = count_correct(logits, targets, ignore_index);
    const IntTensor targets_src = targets.contiguous();

    const Eigen::Index total_positions = static_cast<Eigen::Index>(targets_src.numel());
    Eigen::Index valid_count = total_positions;
    if (ignore_index.has_value()) {
        const Eigen::Map<const Eigen::Array<std::int32_t, Eigen::Dynamic, 1>> target_vec(
            targets_src.data(), total_positions);
        valid_count = (target_vec != *ignore_index).count();
    }
    if (valid_count == 0) {
        return 0.0f;
    }
    return static_cast<float>(static_cast<double>(correct) / static_cast<double>(valid_count));
}

EvaluationResult evaluate(Module& model, DataLoader& loader, CrossEntropyLoss& loss_fn) {
    return evaluate_impl(model, loader, loss_fn);
}

EvaluationResult evaluate(Module& model, DataLoader& loader, NLLLoss& loss_fn) {
    return evaluate_impl(model, loader, loss_fn);
}

}  // namespace ai
