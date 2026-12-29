/**
 * @file checkpoint_utils.hpp
 * @brief Shared AICP checkpoint metadata validation and float formatting helpers for models.
 */

#pragma once

#include "ai/serialization.hpp"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace ai::models {

/**
 * @brief Verifies that a metadata key exists in @p loaded and matches @p expected verbatim.
 * @param loaded Metadata dictionary loaded from a checkpoint file.
 * @param expected Expected metadata dictionary derived from the current CLI configuration.
 * @param key Metadata key to compare (must exist in @p expected).
 * @throws std::invalid_argument If @p key is missing from @p loaded or its value differs.
 * @throws std::out_of_range If @p key is absent from @p expected.
 */
void require_metadata_match(const ai::io::Metadata& loaded,
                            const ai::io::Metadata& expected,
                            const std::string& key);

/**
 * @brief Verifies that every key in @p expected exists in @p loaded with an identical value.
 * @param loaded Metadata dictionary loaded from a checkpoint file.
 * @param expected Expected metadata dictionary derived from the current CLI configuration.
 * @throws std::invalid_argument If any expected key is missing from @p loaded or differs.
 */
void require_all_metadata_match(const ai::io::Metadata& loaded, const ai::io::Metadata& expected);

/**
 * @brief Builds epoch-based checkpoint metadata from a base dictionary and tracked metrics.
 *
 * Copies @p base_metadata and sets `"epoch"`, `"best_loss"` (round-trip float32), and
 * `"best_metric"` (when @p best_metric is engaged).
 *
 * @param base_metadata Base key-sorted checkpoint metadata dictionary.
 * @param epoch Cumulative 1-based epoch index.
 * @param best_loss Best monitored finite loss value.
 * @param best_metric Optional validation metric value recorded under `"best_metric"`.
 * @return Augmented metadata dictionary ready for ai::io::save_checkpoint().
 * @throws std::runtime_error If round-trip float formatting fails.
 */
[[nodiscard]] ai::io::Metadata build_epoch_checkpoint_metadata(
    const ai::io::Metadata& base_metadata,
    int epoch,
    float best_loss,
    std::optional<float> best_metric = std::nullopt);

/**
 * @brief Updates best-loss tracking and optionally saves an atomic AICP v1 checkpoint.
 *
 * Does nothing and returns `false` when @p monitored_loss is non-finite or not strictly less than
 * @p best_loss. Otherwise, when @p save_path is engaged, invokes @p build_metadata with
 * @p monitored_loss, writes the checkpoint via ai::io::save_checkpoint(), and sets
 * @p saved_checkpoint to `true`. Updates @p best_loss to @p monitored_loss only after any
 * requested write succeeds (strong exception safety) and returns `true`.
 *
 * @param model Target Module to serialize when @p save_path is engaged.
 * @param optimizer Decoupled Optimizer state to serialize when @p save_path is engaged.
 * @param scheduler Optional LRScheduler state to serialize (may be nullptr).
 * @param save_path Optional destination checkpoint path (when empty nullopt, only tracks best).
 * @param monitored_loss Current epoch/step loss monitored for strict finite improvement.
 * @param best_loss In/out lowest finite monitored loss observed so far.
 * @param saved_checkpoint In/out flag set to `true` when a checkpoint file is written.
 * @param build_metadata Callback returning checkpoint metadata for the new best loss (required
 *        when @p save_path is engaged).
 * @return `true` if @p monitored_loss was finite and strictly less than prior @p best_loss.
 * @throws std::invalid_argument If @p save_path is engaged and @p build_metadata is empty, or if
 *         checkpoint validation fails.
 * @throws std::runtime_error If saving the checkpoint fails.
 */
[[nodiscard]] bool maybe_save_best(ai::Module& model,
                                   const ai::Optimizer& optimizer,
                                   const ai::LRScheduler* scheduler,
                                   const std::optional<std::filesystem::path>& save_path,
                                   float monitored_loss,
                                   float& best_loss,
                                   bool& saved_checkpoint,
                                   const std::function<ai::io::Metadata(float)>& build_metadata);

/**
 * @brief Parses the required non-negative integer `"epoch"` field from checkpoint metadata.
 * @param loaded Metadata dictionary loaded from a checkpoint file.
 * @return Non-negative completed epoch count stored in `"epoch"`.
 * @throws std::invalid_argument If `"epoch"` is missing, malformed, out of range, or negative.
 */
[[nodiscard]] int parse_metadata_epoch(const ai::io::Metadata& loaded);

/**
 * @brief Parses the optional `"best_loss"` float32 field from checkpoint metadata.
 *
 * Returns `+infinity` when `"best_loss"` is absent. Accepts valid non-zero float32 subnormals
 * and `+infinity`, while rejecting empty strings, trailing characters, overflow, full underflow
 * to zero, `NaN`, and `-infinity`.
 *
 * @param loaded Metadata dictionary loaded from a checkpoint file.
 * @return Parsed float32 best loss value, or `+infinity` if `"best_loss"` is omitted.
 * @throws std::invalid_argument If `"best_loss"` is present but malformed or out of domain.
 */
[[nodiscard]] float parse_metadata_best_loss(const ai::io::Metadata& loaded);

/**
 * @brief Formats a float32 value using locale-independent shortest round-trip representation.
 *
 * Uses `std::to_chars(..., std::chars_format::general)` so the emitted string round-trips back to
 * the exact IEEE 754 float32 bit pattern via `std::from_chars`.
 *
 * @param value Float32 value to format.
 * @return Locale-independent formatted string.
 * @throws std::runtime_error If `std::to_chars` fails to format @p value into the scratch buffer.
 */
[[nodiscard]] std::string format_float_roundtrip(float value);

}  // namespace ai::models
