#include "ai/trainer.hpp"

#include "classification_epoch.hpp"

#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace ai {

namespace {

void validate_eval_dataset(const Dataset* dataset,
                           const TensorShape& expected_sample_shape,
                           const char* name) {
    if (dataset == nullptr) {
        return;
    }
    if (dataset->size() <= 0 || dataset->sample_shape().rank() == 0 ||
        dataset->sample_shape().numel() == 0) {
        throw std::invalid_argument(std::string(name) + " must be non-empty");
    }
    if (dataset->sample_shape() != expected_sample_shape) {
        throw std::invalid_argument(
            std::string(name) + " sample_shape() must match train_dataset.sample_shape()");
    }
}

template <typename LossFn>
TrainSummary fit_impl(Module& model,
                      Optimizer& optimizer,
                      LossFn& loss_fn,
                      const Dataset& train_dataset,
                      const TrainConfig& config,
                      const Dataset* val_dataset,
                      const Dataset* test_dataset,
                      const EpochCallback& on_epoch,
                      LRScheduler* scheduler,
                      const StepCallback& on_step) {
    if (train_dataset.size() <= 0 || train_dataset.sample_shape().rank() == 0 ||
        train_dataset.sample_shape().numel() == 0) {
        throw std::invalid_argument("fit requires a non-empty train_dataset");
    }
    if (config.batch_size <= 0) {
        throw std::invalid_argument("TrainConfig::batch_size must be > 0");
    }
    if (config.epochs <= 0) {
        throw std::invalid_argument("TrainConfig::epochs must be > 0");
    }
    if (config.grad_accum_steps == 0) {
        throw std::invalid_argument("TrainConfig::grad_accum_steps must be >= 1");
    }
    if (config.max_grad_norm.has_value() &&
        (!std::isfinite(*config.max_grad_norm) || *config.max_grad_norm <= 0.0)) {
        throw std::invalid_argument("TrainConfig::max_grad_norm must be finite and > 0.0");
    }
    if (config.scheduler_step_mode != SchedulerStepMode::PerStep &&
        config.scheduler_step_mode != SchedulerStepMode::PerEpoch) {
        throw std::invalid_argument("TrainConfig::scheduler_step_mode is invalid");
    }

    const TensorShape sample_shape = train_dataset.sample_shape();
    validate_eval_dataset(val_dataset, sample_shape, "val_dataset");
    validate_eval_dataset(test_dataset, sample_shape, "test_dataset");

    DataLoader train_loader(
        train_dataset, config.batch_size, config.shuffle, config.seed, config.drop_last);
    if (train_loader.num_batches() <= 0) {
        throw std::invalid_argument(
            "fit training DataLoader has zero batches (batch_size > dataset size with drop_last)");
    }

    std::unique_ptr<DataLoader> val_loader;
    if (val_dataset != nullptr) {
        val_loader = std::make_unique<DataLoader>(
            *val_dataset, config.batch_size, false, config.seed, false);
    }

    std::unique_ptr<DataLoader> test_loader;
    if (test_dataset != nullptr) {
        test_loader = std::make_unique<DataLoader>(
            *test_dataset, config.batch_size, false, config.seed, false);
    }

    TrainSummary summary;
    summary.history.reserve(static_cast<std::size_t>(config.epochs));
    std::size_t global_step = 0;

    for (int epoch = 1; epoch <= config.epochs; ++epoch) {
        const auto epoch_start = std::chrono::steady_clock::now();
        model.set_training(true);

        const EvaluationResult train_res = detail::run_classification_epoch(
            model,
            train_loader,
            loss_fn,
            /*reset_loader=*/epoch > 1,
            "fit",
            &optimizer,
            epoch,
            &global_step,
            config.grad_accum_steps,
            config.max_grad_norm,
            scheduler,
            config.scheduler_step_mode,
            on_step);

        EpochMetrics metrics;
        metrics.epoch = epoch;
        metrics.train_loss = train_res.loss;
        metrics.train_accuracy = train_res.accuracy;

        if (val_loader) {
            metrics.val_metrics = evaluate(model, *val_loader, loss_fn);
        }

        if (scheduler != nullptr && config.scheduler_step_mode == SchedulerStepMode::PerEpoch) {
            scheduler->step();
        }

        const auto epoch_end = std::chrono::steady_clock::now();
        metrics.elapsed_seconds =
            std::chrono::duration<double>(epoch_end - epoch_start).count();

        summary.history.push_back(metrics);
        if (on_epoch) {
            on_epoch(summary.history.back());
        }
    }

    if (test_loader) {
        summary.test_metrics = evaluate(model, *test_loader, loss_fn);
    }

    return summary;
}

}  // namespace

TrainSummary fit(Module& model,
                 Optimizer& optimizer,
                 const Dataset& train_dataset,
                 const TrainConfig& config,
                 const Dataset* val_dataset,
                 const Dataset* test_dataset,
                 const EpochCallback& on_epoch,
                 LRScheduler* scheduler,
                 const StepCallback& on_step) {
    CrossEntropyLoss default_loss(Reduction::Mean);
    return fit_impl(model,
                    optimizer,
                    default_loss,
                    train_dataset,
                    config,
                    val_dataset,
                    test_dataset,
                    on_epoch,
                    scheduler,
                    on_step);
}

TrainSummary fit(Module& model,
                 Optimizer& optimizer,
                 CrossEntropyLoss& loss_fn,
                 const Dataset& train_dataset,
                 const TrainConfig& config,
                 const Dataset* val_dataset,
                 const Dataset* test_dataset,
                 const EpochCallback& on_epoch,
                 LRScheduler* scheduler,
                 const StepCallback& on_step) {
    return fit_impl(model,
                    optimizer,
                    loss_fn,
                    train_dataset,
                    config,
                    val_dataset,
                    test_dataset,
                    on_epoch,
                    scheduler,
                    on_step);
}

TrainSummary fit(Module& model,
                 Optimizer& optimizer,
                 NLLLoss& loss_fn,
                 const Dataset& train_dataset,
                 const TrainConfig& config,
                 const Dataset* val_dataset,
                 const Dataset* test_dataset,
                 const EpochCallback& on_epoch,
                 LRScheduler* scheduler,
                 const StepCallback& on_step) {
    return fit_impl(model,
                    optimizer,
                    loss_fn,
                    train_dataset,
                    config,
                    val_dataset,
                    test_dataset,
                    on_epoch,
                    scheduler,
                    on_step);
}

}  // namespace ai
