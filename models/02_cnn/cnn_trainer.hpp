/**
 * @file cnn_trainer.hpp
 * @brief Stage 2 CNN training wrapper with optional LR scheduling and best-model AICP checkpointing.
 */

#pragma once

#include "ai/data.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/sequential.hpp"
#include "ai/serialization.hpp"
#include "ai/trainer.hpp"

#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>

namespace ai::cnn {

/**
 * @brief Training loop configuration parameters (re-exported from ai_core).
 */
using TrainConfig = ai::TrainConfig;

/**
 * @brief Recorded metrics for a completed epoch (re-exported from ai_core).
 */
using EpochMetrics = ai::EpochMetrics;

/**
 * @brief Aggregated training history and optional test metrics (re-exported from ai_core).
 */
using TrainSummary = ai::TrainSummary;

/**
 * @brief Per-epoch observer callback type (re-exported from ai_core).
 */
using EpochCallback = ai::EpochCallback;

/**
 * @brief Supported per-epoch learning-rate scheduler policies for Stage 2 CNN training.
 */
enum class SchedulerType {
    None,    ///< Constant learning rate (no scheduler attached).
    Cosine,  ///< Half-cosine decay via ai::CosineAnnealingLR down to 0.0f over total epochs.
    Step  ///< Multiplicative step decay via ai::StepLR (gamma = 0.1f, step_size = max(1, epochs / 3)).
};

/**
 * @brief Returns a canonical lowercase name for a SchedulerType enumerator.
 * @param scheduler Scheduler enumerator to format.
 * @return String view naming the scheduler, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(SchedulerType scheduler) noexcept;

/**
 * @brief Options governing Stage 2 CNN training, scheduling, and best-model checkpointing.
 */
struct CNNTrainOptions {
    TrainConfig train;                             ///< Core ai::fit training hyperparameters.
    SchedulerType scheduler{SchedulerType::None};  ///< Scheduler policy metadata label.
    std::optional<std::filesystem::path>
        save_checkpoint_path;              ///< Optional atomic AICP v1 output path.
    int start_epoch{0};                    ///< Completed epochs prior to this run (>= 0).
    ai::io::Metadata checkpoint_metadata;  ///< Base metadata saved into checkpoints.
    float initial_best_loss{
        std::numeric_limits<float>::infinity()};  ///< Best loss baseline (+inf or finite).
};

/**
 * @brief Summary returned by train_cnn() including best-checkpoint tracking metadata.
 */
struct CNNTrainResult {
    TrainSummary summary;  ///< Full epoch history and optional final test evaluation.
    int best_epoch{0};     ///< Cumulative best epoch index (0 if no epoch beat initial_best_loss).
    float best_loss{
        std::numeric_limits<float>::infinity()};  ///< Lowest monitored finite loss observed.
    bool saved_checkpoint{
        false};  ///< True if at least one checkpoint file was written during this run.
};

/**
 * @brief Constructs a per-epoch LRScheduler bound to optimizer according to type.
 * @param type Scheduler policy selector.
 * @param optimizer Target optimizer that must outlive the returned scheduler.
 * @param total_epochs Total number of training epochs used to derive schedule length (must be > 0).
 * @return Owning unique_ptr to CosineAnnealingLR or StepLR, or nullptr for SchedulerType::None.
 * @throws std::invalid_argument If total_epochs <= 0 or type is unrecognized.
 */
[[nodiscard]] std::unique_ptr<ai::LRScheduler> build_scheduler(SchedulerType type,
                                                               ai::Optimizer& optimizer,
                                                               int total_epochs);

/**
 * @brief Executes mini-batch supervised CNN training via ai::fit() with best-model checkpointing.
 *
 * Monitors val_metrics->loss when val_dataset != nullptr, or train_loss otherwise. Whenever a
 * finite monitored loss strictly improves below the running best (initialized from
 * options.initial_best_loss), writes an atomic AICP v1 checkpoint capturing model, optimizer,
 * optional scheduler, and checkpoint metadata augmented with "epoch", "best_loss", and
 * "best_metric". Non-finite monitored losses never overwrite an existing best checkpoint.
 *
 * @param model Non-empty Sequential CNN outputting raw logits of shape (B, C).
 * @param optimizer Decoupled Optimizer bound to model.parameters().
 * @param train_dataset Non-empty 4D-batched training Dataset (3D per-sample shape).
 * @param options Training, scheduling, resume baseline, and checkpoint options.
 * @param scheduler Optional LRScheduler bound to optimizer, stepped once per epoch.
 * @param val_dataset Optional non-empty validation Dataset matching train_dataset.sample_shape().
 * @param test_dataset Optional non-empty test Dataset matching train_dataset.sample_shape().
 * @param on_epoch Optional observer callback invoked once per epoch after checkpoint tracking.
 * @return CNNTrainResult containing TrainSummary and best-checkpoint tracking fields.
 * @throws std::invalid_argument If model is empty, start_epoch < 0, initial_best_loss is NaN or
 *         -inf, save_checkpoint_path is empty when engaged, or ai::fit validation fails.
 */
[[nodiscard]] CNNTrainResult train_cnn(ai::Sequential& model,
                                       ai::Optimizer& optimizer,
                                       const ai::Dataset& train_dataset,
                                       const CNNTrainOptions& options,
                                       ai::LRScheduler* scheduler = nullptr,
                                       const ai::Dataset* val_dataset = nullptr,
                                       const ai::Dataset* test_dataset = nullptr,
                                       const EpochCallback& on_epoch = {});

}  // namespace ai::cnn
