#include "cnn_trainer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ai::cnn {

namespace {

std::string format_float_roundtrip(float value) {
    std::array<char, 64> buf{};
    const auto [ptr, ec] =
        std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::general);
    if (ec != std::errc{}) {
        throw std::runtime_error("Failed to format best_loss metadata value");
    }
    return std::string(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
}

}  // namespace

std::string_view to_string(SchedulerType scheduler) noexcept {
    switch (scheduler) {
        case SchedulerType::None:
            return "none";
        case SchedulerType::Cosine:
            return "cosine";
        case SchedulerType::Step:
            return "step";
    }
    return "unknown";
}

std::unique_ptr<ai::LRScheduler> build_scheduler(SchedulerType type,
                                                 ai::Optimizer& optimizer,
                                                 int total_epochs) {
    if (total_epochs <= 0) {
        throw std::invalid_argument("build_scheduler total_epochs must be > 0");
    }
    const std::size_t steps = static_cast<std::size_t>(total_epochs);
    switch (type) {
        case SchedulerType::None:
            return nullptr;
        case SchedulerType::Cosine:
            return std::make_unique<ai::CosineAnnealingLR>(optimizer, steps, 0.0f);
        case SchedulerType::Step:
            return std::make_unique<ai::StepLR>(
                optimizer, std::max<std::size_t>(1U, steps / 3U), 0.1f);
    }
    throw std::invalid_argument("build_scheduler received an invalid SchedulerType");
}

CNNTrainResult train_cnn(ai::Sequential& model,
                         ai::Optimizer& optimizer,
                         const ai::Dataset& train_dataset,
                         const CNNTrainOptions& options,
                         ai::LRScheduler* scheduler,
                         const ai::Dataset* val_dataset,
                         const ai::Dataset* test_dataset,
                         const EpochCallback& on_epoch) {
    if (model.empty()) {
        throw std::invalid_argument("train_cnn requires a non-empty Sequential model");
    }
    if (options.start_epoch < 0) {
        throw std::invalid_argument("CNNTrainOptions::start_epoch must be >= 0");
    }
    if (options.train.epochs > 0 &&
        options.start_epoch > std::numeric_limits<int>::max() - options.train.epochs) {
        throw std::invalid_argument("CNNTrainOptions::start_epoch + epochs overflows int");
    }
    if (std::isnan(options.initial_best_loss) ||
        options.initial_best_loss == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument(
            "CNNTrainOptions::initial_best_loss must be finite or +infinity");
    }
    if (options.save_checkpoint_path.has_value() && options.save_checkpoint_path->empty()) {
        throw std::invalid_argument(
            "CNNTrainOptions::save_checkpoint_path must not be empty when set");
    }

    TrainConfig fit_config = options.train;
    fit_config.scheduler_step_mode = ai::SchedulerStepMode::PerEpoch;

    const char* best_metric_name = (val_dataset != nullptr) ? "val_loss" : "train_loss";
    CNNTrainResult result;
    result.best_loss = options.initial_best_loss;

    const EpochCallback wrapped_callback = [&](const EpochMetrics& metrics) {
        const float monitored_loss =
            metrics.val_metrics.has_value() ? metrics.val_metrics->loss : metrics.train_loss;
        const int cumulative_epoch = options.start_epoch + metrics.epoch;

        if (std::isfinite(monitored_loss) && monitored_loss < result.best_loss) {
            result.best_loss = monitored_loss;
            result.best_epoch = cumulative_epoch;

            if (options.save_checkpoint_path.has_value()) {
                ai::io::Metadata meta = options.checkpoint_metadata;
                meta["epoch"] = std::to_string(cumulative_epoch);
                meta["best_loss"] = format_float_roundtrip(result.best_loss);
                meta["best_metric"] = best_metric_name;
                ai::io::save_checkpoint(
                    *options.save_checkpoint_path, model, &optimizer, scheduler, meta);
                result.saved_checkpoint = true;
            }
        }

        if (on_epoch) {
            on_epoch(metrics);
        }
    };

    result.summary = ai::fit(model,
                             optimizer,
                             train_dataset,
                             fit_config,
                             val_dataset,
                             test_dataset,
                             wrapped_callback,
                             scheduler);
    return result;
}

}  // namespace ai::cnn
