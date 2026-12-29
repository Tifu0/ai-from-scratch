/**
 * @file trainer.hpp
 * @brief Generic dataset-agnostic supervised training engine for ai::Module models.
 */

#pragma once

#include "ai/data.hpp"
#include "ai/losses.hpp"
#include "ai/metrics.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace ai {

/**
 * @brief Scheduling cadence controlling when an attached LRScheduler::step() is invoked in fit().
 */
enum class SchedulerStepMode : std::uint8_t {
    PerStep,  ///< Advance scheduler after every completed optimizer step (including partial trailing windows).
    PerEpoch  ///< Advance scheduler once at the end of each completed epoch.
};

/**
 * @brief Training loop configuration parameters for fit().
 */
struct TrainConfig {
    Eigen::Index batch_size{64};                              ///< Mini-batch size (must be > 0).
    int epochs{10};                                           ///< Number of full training epochs to run (must be > 0).
    std::uint32_t seed{42U};                                  ///< Explicit RNG seed controlling DataLoader shuffling.
    bool shuffle{true};                                       ///< Whether to shuffle training samples at each epoch.
    bool drop_last{false};                                    ///< Whether to drop trailing partial batches during training.
    std::size_t grad_accum_steps{1};                          ///< Micro-batches accumulated per optimizer step (must be >= 1).
    std::optional<double> max_grad_norm{std::nullopt};        ///< Optional L2 gradient norm clipping threshold (> 0.0 when set).
    SchedulerStepMode scheduler_step_mode{SchedulerStepMode::PerEpoch};  ///< Cadence for optional LRScheduler::step().
};

/**
 * @brief Recorded metrics for a single completed optimizer step inside fit().
 */
struct StepMetrics {
    int epoch{0};                      ///< 1-based epoch index.
    std::size_t step{0};               ///< 1-based global optimizer step counter across fit().
    std::size_t epoch_step{0};         ///< 1-based optimizer step counter within the current epoch.
    float loss{0.0f};                  ///< Exact sample-weighted mean loss over the accumulation window.
    float lr{0.0f};                    ///< Active optimizer learning rate applied for this step.
    std::optional<double> grad_norm;   ///< Pre-clip total L2 gradient norm when max_grad_norm is engaged.
};

/**
 * @brief Recorded metrics for a single completed training epoch.
 */
struct EpochMetrics {
    int epoch{0};                                 ///< 1-based epoch index.
    float train_loss{0.0f};                       ///< Exact sample-weighted mean loss over epoch.
    float train_accuracy{0.0f};                   ///< Fraction of correctly classified training samples.
    std::optional<EvaluationResult> val_metrics;  ///< Validation metrics when val_dataset != nullptr.
    double elapsed_seconds{0.0};                  ///< Wall-clock duration of the epoch in seconds.
};

/**
 * @brief Aggregated training history and optional final test evaluation results.
 */
struct TrainSummary {
    std::vector<EpochMetrics> history;                 ///< Per-epoch metrics ordered from epoch 1 to epochs.
    std::optional<EvaluationResult> test_metrics;  ///< Final test metrics when test_dataset != nullptr.
};

/**
 * @brief Observer callback invoked after each completed epoch with its EpochMetrics.
 */
using EpochCallback = std::function<void(const EpochMetrics&)>;

/**
 * @brief Observer callback invoked after each completed optimizer step with its StepMetrics.
 */
using StepCallback = std::function<void(const StepMetrics&)>;

/**
 * @brief Executes mini-batch supervised classification training using CrossEntropyLoss(Mean).
 *
 * Operates over any Module implementation without coupling to Sequential. Training mode is
 * enabled on every epoch, while validation and test evaluations delegate to evaluate() to
 * disable stochastic regularization and run under NoGradGuard via RAII.
 *
 * @param model Module under training accepting DataLoader batch inputs and outputting (B, C) logits.
 * @param optimizer Decoupled Optimizer bound to trainable model parameters.
 * @param train_dataset Non-empty training dataset with positive sample count and feature_dim().
 * @param config Validated training hyperparameters (batch_size > 0, epochs > 0, grad_accum_steps >= 1).
 * @param val_dataset Optional non-empty validation dataset matching train_dataset.feature_dim().
 * @param test_dataset Optional non-empty test dataset matching train_dataset.feature_dim().
 * @param on_epoch Optional callback invoked once at the end of every epoch.
 * @param scheduler Optional decoupled LRScheduler stepped according to config.scheduler_step_mode.
 * @param on_step Optional callback invoked once after each completed optimizer step.
 * @return TrainSummary containing full epoch history and optional test_metrics.
 * @throws std::invalid_argument If any dataset is empty or has mismatched feature_dim(),
 *         config parameters are invalid, or the training DataLoader yields zero batches.
 */
[[nodiscard]] TrainSummary fit(Module& model,
                               Optimizer& optimizer,
                               const Dataset& train_dataset,
                               const TrainConfig& config,
                               const Dataset* val_dataset = nullptr,
                               const Dataset* test_dataset = nullptr,
                               const EpochCallback& on_epoch = {},
                               LRScheduler* scheduler = nullptr,
                               const StepCallback& on_step = {});

/**
 * @brief Executes mini-batch supervised classification training with an explicit CrossEntropyLoss.
 *
 * Shares the sample-weighted classification epoch accumulation loop with evaluate(), ensuring
 * exact sample-weighted per-sample mean loss under both Reduction::Mean and Reduction::Sum.
 *
 * @param model Module under training accepting DataLoader batch inputs and outputting (B, C) logits.
 * @param optimizer Decoupled Optimizer bound to trainable model parameters.
 * @param loss_fn CrossEntropyLoss instance (supports Reduction::Mean, Reduction::Sum, ignore_index,
 *        and label_smoothing).
 * @param train_dataset Non-empty training dataset with positive sample count and feature_dim().
 * @param config Validated training hyperparameters (batch_size > 0, epochs > 0, grad_accum_steps >= 1).
 * @param val_dataset Optional non-empty validation dataset matching train_dataset.feature_dim().
 * @param test_dataset Optional non-empty test dataset matching train_dataset.feature_dim().
 * @param on_epoch Optional callback invoked once at the end of every epoch.
 * @param scheduler Optional decoupled LRScheduler stepped according to config.scheduler_step_mode.
 * @param on_step Optional callback invoked once after each completed optimizer step.
 * @return TrainSummary containing full epoch history and optional test_metrics.
 * @throws std::invalid_argument If any dataset is empty or has mismatched feature_dim(),
 *         config parameters are invalid, or the training DataLoader yields zero batches.
 */
[[nodiscard]] TrainSummary fit(Module& model,
                               Optimizer& optimizer,
                               CrossEntropyLoss& loss_fn,
                               const Dataset& train_dataset,
                               const TrainConfig& config,
                               const Dataset* val_dataset = nullptr,
                               const Dataset* test_dataset = nullptr,
                               const EpochCallback& on_epoch = {},
                               LRScheduler* scheduler = nullptr,
                               const StepCallback& on_step = {});

/**
 * @brief Executes mini-batch supervised classification training with an explicit NLLLoss.
 *
 * Intended for models outputting log-probabilities of shape (B, C) (e.g., ending in LogSoftmax).
 * Shares the sample-weighted classification epoch accumulation loop with evaluate().
 *
 * @param model Module under training accepting DataLoader batch inputs and outputting (B, C) log-probs.
 * @param optimizer Decoupled Optimizer bound to trainable model parameters.
 * @param loss_fn NLLLoss instance (supports Reduction::Mean, Reduction::Sum, and ignore_index).
 * @param train_dataset Non-empty training dataset with positive sample count and feature_dim().
 * @param config Validated training hyperparameters (batch_size > 0, epochs > 0, grad_accum_steps >= 1).
 * @param val_dataset Optional non-empty validation dataset matching train_dataset.feature_dim().
 * @param test_dataset Optional non-empty test dataset matching train_dataset.feature_dim().
 * @param on_epoch Optional callback invoked once at the end of every epoch.
 * @param scheduler Optional decoupled LRScheduler stepped according to config.scheduler_step_mode.
 * @param on_step Optional callback invoked once after each completed optimizer step.
 * @return TrainSummary containing full epoch history and optional test_metrics.
 * @throws std::invalid_argument If any dataset is empty or has mismatched feature_dim(),
 *         config parameters are invalid, or the training DataLoader yields zero batches.
 */
[[nodiscard]] TrainSummary fit(Module& model,
                               Optimizer& optimizer,
                               NLLLoss& loss_fn,
                               const Dataset& train_dataset,
                               const TrainConfig& config,
                               const Dataset* val_dataset = nullptr,
                               const Dataset* test_dataset = nullptr,
                               const EpochCallback& on_epoch = {},
                               LRScheduler* scheduler = nullptr,
                               const StepCallback& on_step = {});

}  // namespace ai
