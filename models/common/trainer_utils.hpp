/**
 * @file trainer_utils.hpp
 * @brief Shared training loop, token-counting, and parameter-counting helpers for model targets.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ai::models {

/**
 * @brief Extracts target content token IDs excluding `<bos>`, `<pad>`, and `<eos>` onward.
 * @param raw_target Tokenized target sequence potentially containing special markers.
 * @return Vector of content token IDs before the first `<eos>` token.
 */
[[nodiscard]] std::vector<std::int32_t> extract_target_content(
    const std::vector<std::int32_t>& raw_target);

/**
 * @brief Counts label elements that are not equal to @p ignore_index.
 * @param labels Integer tensor containing token or class labels.
 * @param ignore_index Label value to exclude from the count.
 * @return Number of active (non-ignored) elements in @p labels.
 */
[[nodiscard]] std::size_t count_non_ignored_tokens(const ai::IntTensor& labels,
                                                   std::int32_t ignore_index);

/**
 * @brief Builds the identity index permutation `[0, 1, ..., n - 1]`.
 * @param n Number of elements.
 * @return Vector of length @p n filled with consecutive zero-based indices.
 */
[[nodiscard]] std::vector<std::size_t> make_indices(std::size_t n);

/**
 * @brief Extracts a contiguous mini-batch slice of indices clamped to `all.size()`.
 * @param all Source index vector.
 * @param offset Starting index into @p all.
 * @param batch_size Maximum number of indices to copy.
 * @return Vector containing up to @p batch_size elements from `all[offset...]`, or empty if
 *         `offset >= all.size()` or `batch_size == 0`.
 */
[[nodiscard]] std::vector<std::size_t> slice_batch_indices(const std::vector<std::size_t>& all,
                                                           std::size_t offset,
                                                           std::size_t batch_size);

/**
 * @brief Computes training throughput in active tokens per second.
 * @param active_tokens Number of active non-pad tokens processed during training.
 * @param train_seconds Elapsed training-only wall-clock time in seconds.
 * @return `active_tokens / train_seconds`, or `0.0` if `train_seconds <= 0.0`.
 */
[[nodiscard]] double compute_tok_per_sec(std::size_t active_tokens, double train_seconds) noexcept;

/**
 * @brief Counts the total scalar parameter elements exposed by a module.
 * @param model Target Module to inspect.
 * @return Sum of `param->data.numel()` across all non-null unique parameters.
 */
[[nodiscard]] std::size_t count_parameters(ai::Module& model);

/**
 * @brief Splits module parameters into `decay` (2D+) and `no_decay` (1D/bias) AdamW groups.
 *
 * Places every parameter whose name equals `"bias"` or ends with `".bias"`, or whose
 * `data.rank() == 1` (such as LayerNorm `gamma`/`beta` and RMSNorm `gamma`), into `no_decay`
 * with `weight_decay = 0.0f`. All remaining 2D+ weight matrices (including deduplicated
 * weight-tied parameters) go into `decay` with `weight_decay = @p weight_decay`. Preserves
 * first-appearance order and omits empty groups.
 *
 * @param model Target Module whose unique named parameters are partitioned.
 * @param weight_decay Finite non-negative weight decay applied only to the `decay` group.
 * @return Ordered vector of non-empty `ai::ParamGroup` definitions (`decay` then `no_decay`).
 * @throws std::invalid_argument If @p weight_decay is non-finite or negative.
 * @throws std::logic_error If `model.named_parameters()` reports null pointers or empty/colliding
 *         names.
 */
[[nodiscard]] std::vector<ai::ParamGroup> build_param_groups(ai::Module& model, float weight_decay);

}  // namespace ai::models
