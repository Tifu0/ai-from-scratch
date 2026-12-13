/**
 * @file metrics.hpp
 * @brief Classification accuracy metrics and dataset-wide model evaluation helpers.
 */

#pragma once

#include "ai/data.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"

#include <Eigen/Core>
#include <optional>

namespace ai {

/**
 * @brief Aggregated evaluation metrics computed across a full DataLoader epoch.
 */
struct EvaluationResult {
    float loss;                    ///< Exact sample-weighted mean loss over all evaluated samples.
    float accuracy;                ///< Global classification accuracy (correct_samples / total_samples).
    Eigen::Index total_samples;    ///< Total number of samples evaluated across all batches.
    Eigen::Index correct_samples;  ///< Total number of correctly predicted samples.
};

/**
 * @brief Counts exact top-1 argmax matches between batched predictions and integer targets.
 *
 * Works identically with raw logits, Softmax probabilities, or LogSoftmax log-probabilities.
 * Ties in argmax break deterministically toward the lowest column index. Rows whose target
 * equals ignore_index (when engaged) are excluded from the count.
 *
 * @param logits Prediction matrix of shape (B, C) with B >= 1, C >= 1, and no NaN entries.
 * @param targets Integer class index vector of length B with entries in [0, C - 1] or
 *        equal to ignore_index when engaged.
 * @param ignore_index Optional target class index to exclude from counting.
 * @return Number of active rows i where argmax_c logits(i, c) == targets(i).
 * @throws std::invalid_argument If logits is empty, contains NaN, targets.size() != B,
 *         or any non-ignored target index lies outside [0, C - 1].
 */
[[nodiscard]] Eigen::Index count_correct(const Eigen::MatrixXf& logits,
                                         const Eigen::VectorXi& targets,
                                         std::optional<int> ignore_index = std::nullopt);

/**
 * @brief Computes batched top-1 classification accuracy in [0.0f, 1.0f].
 *
 * Delegates validation and argmax counting to count_correct(). Rows whose target equals
 * ignore_index (when engaged) are excluded from both numerator and denominator; returns
 * 0.0f without dividing by zero if all samples are ignored.
 *
 * @param logits Prediction matrix of shape (B, C) with B >= 1, C >= 1, and no NaN entries.
 * @param targets Integer class index vector of length B with entries in [0, C - 1] or
 *        equal to ignore_index when engaged.
 * @param ignore_index Optional target class index to exclude from accuracy computation.
 * @return Fraction of active samples predicted correctly in [0.0f, 1.0f], or 0.0f if all
 *         samples are ignored.
 * @throws std::invalid_argument If logits is empty, contains NaN, targets.size() != B,
 *         or any non-ignored target index lies outside [0, C - 1].
 */
[[nodiscard]] float accuracy(const Eigen::MatrixXf& logits,
                             const Eigen::VectorXi& targets,
                             std::optional<int> ignore_index = std::nullopt);

/**
 * @brief Evaluates a Module over a DataLoader epoch using CrossEntropyLoss.
 *
 * Forces evaluation mode (`set_training(false)`) during the loop and always restores the
 * module's previous training mode via RAII upon normal return or exception. Accumulates
 * sample-weighted mean loss in double precision across variable-size batches.
 *
 * @param model Model under evaluation (must accept DataLoader batch inputs and output (B, C)).
 * @param loader DataLoader with num_batches() > 0 (reset() is called at evaluation start).
 * @param loss_fn CrossEntropyLoss instance (supports both Reduction::Mean and Reduction::Sum).
 * @return Aggregated EvaluationResult over all samples yielded by loader.
 * @throws std::invalid_argument If loader.num_batches() <= 0 or batch predictions/targets are invalid.
 */
[[nodiscard]] EvaluationResult evaluate(Module& model, DataLoader& loader, CrossEntropyLoss& loss_fn);

/**
 * @brief Evaluates a Module over a DataLoader epoch using NLLLoss.
 *
 * Forces evaluation mode (`set_training(false)`) during the loop and always restores the
 * module's previous training mode via RAII upon normal return or exception. Accumulates
 * sample-weighted mean loss in double precision across variable-size batches.
 *
 * @param model Model under evaluation (typically ending in LogSoftmax, outputting (B, C)).
 * @param loader DataLoader with num_batches() > 0 (reset() is called at evaluation start).
 * @param loss_fn NLLLoss instance (supports both Reduction::Mean and Reduction::Sum).
 * @return Aggregated EvaluationResult over all samples yielded by loader.
 * @throws std::invalid_argument If loader.num_batches() <= 0 or batch predictions/targets are invalid.
 */
[[nodiscard]] EvaluationResult evaluate(Module& model, DataLoader& loader, NLLLoss& loss_fn);

}  // namespace ai
