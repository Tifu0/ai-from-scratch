/**
 * @file checkpoint_utils.hpp
 * @brief Shared AICP checkpoint metadata validation and float formatting helpers for models.
 */

#pragma once

#include "ai/serialization.hpp"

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
