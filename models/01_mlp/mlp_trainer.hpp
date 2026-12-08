/**
 * @file mlp_trainer.hpp
 * @brief Stage 1 MLP training wrapper delegating generic supervised training to ai::fit().
 */

#pragma once

#include "ai/data.hpp"
#include "ai/optimizers.hpp"
#include "ai/sequential.hpp"
#include "ai/trainer.hpp"

namespace ai::mlp {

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
 * @brief Executes mini-batch supervised training for a non-empty Sequential MLP via ai::fit().
 *
 * Validates that model is non-empty (throwing std::invalid_argument if empty) and delegates
 * dataset validation, batching, optimization, and evaluation to ai::fit().
 *
 * @param model Non-empty Sequential model outputting raw logits of shape (B, C).
 * @param optimizer Decoupled Optimizer bound to model.parameters().
 * @param train_dataset Non-empty training dataset with positive sample count and feature_dim().
 * @param config Validated training hyperparameters (batch_size > 0, epochs > 0).
 * @param val_dataset Optional non-empty validation dataset matching train_dataset.feature_dim().
 * @param test_dataset Optional non-empty test dataset matching train_dataset.feature_dim().
 * @param on_epoch Optional callback invoked once at the end of every epoch.
 * @return TrainSummary containing full epoch history and optional test_metrics.
 * @throws std::invalid_argument If model is empty, any dataset is empty or has mismatched
 *         feature_dim(), config parameters are non-positive, or the training loader yields 0 batches.
 */
[[nodiscard]] TrainSummary train_mlp(ai::Sequential& model,
                                     ai::Optimizer& optimizer,
                                     const ai::Dataset& train_dataset,
                                     const TrainConfig& config,
                                     const ai::Dataset* val_dataset = nullptr,
                                     const ai::Dataset* test_dataset = nullptr,
                                     const EpochCallback& on_epoch = {});

}  // namespace ai::mlp
