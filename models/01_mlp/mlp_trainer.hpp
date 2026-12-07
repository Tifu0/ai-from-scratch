/**
 * @file mlp_trainer.hpp
 * @brief Dataset-agnostic epoch training and evaluation engine for Stage 1 MLP models.
 */

#pragma once

#include "ai/data.hpp"
#include "ai/metrics.hpp"
#include "ai/optimizers.hpp"
#include "ai/sequential.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace ai::mlp {

/**
 * @brief Training loop configuration parameters for train_mlp().
 */
struct TrainConfig {
    Eigen::Index batch_size{64};  ///< Mini-batch size (must be > 0).
    int epochs{10};               ///< Number of full training epochs to run (must be > 0).
    std::uint32_t seed{42U};      ///< Explicit RNG seed controlling DataLoader shuffling.
    bool shuffle{true};           ///< Whether to shuffle training samples at each epoch.
    bool drop_last{false};        ///< Whether to drop trailing partial batches during training.
};

/**
 * @brief Recorded metrics for a single completed training epoch.
 */
struct EpochMetrics {
    int epoch{0};                                 ///< 1-based epoch index.
    float train_loss{0.0f};                       ///< Exact sample-weighted mean CrossEntropyLoss over epoch.
    float train_accuracy{0.0f};                   ///< Fraction of correctly classified training samples.
    std::optional<ai::EvaluationResult> val_metrics;  ///< Validation metrics when val_dataset != nullptr.
    double elapsed_seconds{0.0};                  ///< Wall-clock duration of the epoch in seconds.
};

/**
 * @brief Aggregated training history and optional final test evaluation results.
 */
struct TrainSummary {
    std::vector<EpochMetrics> history;                 ///< Per-epoch metrics ordered from epoch 1 to epochs.
    std::optional<ai::EvaluationResult> test_metrics;  ///< Final test metrics when test_dataset != nullptr.
};

/**
 * @brief Observer callback invoked after each completed epoch with its EpochMetrics.
 */
using EpochCallback = std::function<void(const EpochMetrics&)>;

/**
 * @brief Executes mini-batch supervised training and optional validation/test evaluation.
 *
 * Uses ai::CrossEntropyLoss(ai::Reduction::Mean), ai::DataLoader, ai::count_correct, and
 * ai::evaluate without duplicating batching or evaluation logic. Training mode is enabled for
 * each training epoch, while ai::evaluate forces evaluation mode on validation/test passes and
 * restores training mode via RAII.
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
 *         feature_dim(), config parameters are non-positive, or train_loader yields 0 batches.
 */
[[nodiscard]] TrainSummary train_mlp(ai::Sequential& model,
                       ai::Optimizer& optimizer,
                       const ai::Dataset& train_dataset,
                       const TrainConfig& config,
                       const ai::Dataset* val_dataset = nullptr,
                       const ai::Dataset* test_dataset = nullptr,
                       const EpochCallback& on_epoch = {});

}  // namespace ai::mlp
