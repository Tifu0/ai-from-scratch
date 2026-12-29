/**
 * @file metrics.hpp
 * @brief Classification accuracy metrics and dataset-wide model evaluation helpers.
 */

#pragma once

#include "ai/data.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstdint>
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
 * Accepts N-D prediction tensors with rank >= 2, projecting leading dimensions via
 * flatten_last_dim(). Non-contiguous inputs are materialized automatically before projection.
 * Ties in argmax break deterministically toward the lowest column index. Positions whose target
 * equals ignore_index (when engaged) are excluded from the count.
 *
 * @param logits Prediction Tensor of shape (d_0, ..., d_{k-2}, C) with rank >= 2, C >= 1,
 *        and no NaN entries.
 * @param targets Integer target IntTensor of shape (d_0, ..., d_{k-2}) with entries in
 *        [0, C - 1] or equal to ignore_index when engaged.
 * @param ignore_index Optional target class index to exclude from counting.
 * @return Number of active positions where argmax_c logits[..., c] == targets[...].
 * @throws std::invalid_argument If logits has rank < 2, is empty, contains NaN, targets shape
 *         does not match leading dimensions of logits, or any non-ignored target index lies
 *         outside [0, C - 1].
 */
[[nodiscard]] Eigen::Index count_correct(const Tensor& logits,
                                         const IntTensor& targets,
                                         std::optional<std::int32_t> ignore_index = std::nullopt);

/**
 * @brief Computes batched top-1 classification accuracy in [0.0f, 1.0f].
 *
 * Delegates validation and argmax counting to count_correct(). Positions whose target equals
 * ignore_index (when engaged) are excluded from both numerator and denominator; returns
 * 0.0f without dividing by zero if all positions are ignored.
 *
 * @param logits Prediction Tensor of shape (d_0, ..., d_{k-2}, C) with rank >= 2, C >= 1,
 *        and no NaN entries.
 * @param targets Integer target IntTensor of shape (d_0, ..., d_{k-2}) with entries in
 *        [0, C - 1] or equal to ignore_index when engaged.
 * @param ignore_index Optional target class index to exclude from accuracy computation.
 * @return Fraction of active positions predicted correctly in [0.0f, 1.0f], or 0.0f if all
 *         positions are ignored.
 * @throws std::invalid_argument If logits has rank < 2, is empty, contains NaN, targets shape
 *         does not match leading dimensions of logits, or any non-ignored target index lies
 *         outside [0, C - 1].
 */
[[nodiscard]] float accuracy(const Tensor& logits,
                             const IntTensor& targets,
                             std::optional<std::int32_t> ignore_index = std::nullopt);

/**
 * @brief Evaluates a Module over a DataLoader epoch using CrossEntropyLoss.
 *
 * Forces evaluation mode (`set_training(false)`) during the loop and always restores the
 * module's previous training mode via RAII upon normal return or exception. Accumulates
 * sample-weighted mean loss in double precision across variable-size batches.
 *
 * @param model Model under evaluation (must accept DataLoader batch inputs and output N-D logits).
 * @param loader DataLoader with num_batches() > 0 (reset() is called at evaluation start).
 * @param loss_fn CrossEntropyLoss instance (supports both Reduction::Mean and Reduction::Sum).
 * @return Aggregated EvaluationResult over all active targets yielded by loader.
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
 * @param model Model under evaluation (typically ending in LogSoftmax).
 * @param loader DataLoader with num_batches() > 0 (reset() is called at evaluation start).
 * @param loss_fn NLLLoss instance (supports both Reduction::Mean and Reduction::Sum).
 * @return Aggregated EvaluationResult over all active targets yielded by loader.
 * @throws std::invalid_argument If loader.num_batches() <= 0 or batch predictions/targets are invalid.
 */
[[nodiscard]] EvaluationResult evaluate(Module& model, DataLoader& loader, NLLLoss& loss_fn);

/**
 * @brief Computes overflow-safe perplexity exp(mean_nll) in IEEE-754 double precision.
 *
 * Accepts -0.0 and returns 1.0. Inputs equal to +infinity or greater than or equal to
 * std::log(std::numeric_limits<double>::max()) return +infinity directly without overflow
 * or floating-point range errors.
 *
 * @param mean_nll Mean negative log-likelihood in [0.0, +infinity].
 * @return Perplexity value exp(mean_nll) in [1.0, +infinity].
 * @throws std::invalid_argument If mean_nll is NaN or strictly negative (< 0.0).
 */
[[nodiscard]] double perplexity(double mean_nll);

}  // namespace ai
