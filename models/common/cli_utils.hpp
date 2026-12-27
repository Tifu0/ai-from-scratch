/**
 * @file cli_utils.hpp
 * @brief Shared strict CLI argument parsing helpers for model executables.
 */

#pragma once

#include "ai/factories.hpp"

#include <Eigen/Core>
#include <charconv>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ai::models {

/**
 * @brief Consumes and returns the mandatory argument value following a CLI flag.
 * @param index Current index in argv; incremented to point at the consumed value.
 * @param argc Total argument count from main().
 * @param argv Argument vector from main().
 * @param flag Flag name used in error diagnostics.
 * @return Non-owning view over the consumed argument value.
 * @throws std::invalid_argument If no argument follows index or the next argv entry is null.
 */
[[nodiscard]] std::string_view require_value(int& index,
                                             int argc,
                                             char* argv[],
                                             std::string_view flag);

/**
 * @brief Strictly parses a finite decimal or scientific float32 value using std::from_chars.
 *
 * Rejects empty strings, leading whitespace, hex float literals, trailing characters, NaN/Inf,
 * overflow, and complete underflow to zero, while accepting valid non-zero float32 subnormals.
 *
 * @param text Raw string token to parse.
 * @param flag Flag name used in error diagnostics.
 * @return Parsed finite float32 value.
 * @throws std::invalid_argument If text is not a valid representable finite float32 literal.
 */
[[nodiscard]] float parse_float(std::string_view text, std::string_view flag);

/**
 * @brief Strictly parses a finite float32 value constrained to >= 0.0f.
 * @param text Raw string token to parse.
 * @param flag Flag name used in error diagnostics.
 * @return Parsed non-negative finite float32 value.
 * @throws std::invalid_argument If parsing fails or the parsed value is negative.
 */
[[nodiscard]] float parse_non_negative_float(std::string_view text, std::string_view flag);

/**
 * @brief Strictly parses a base-10 integer of type IntT using std::from_chars.
 * @tparam IntT Target integral type supported by std::from_chars.
 * @param text Raw string token to parse.
 * @param flag Flag name used in error diagnostics.
 * @return Parsed integer value.
 * @throws std::invalid_argument If text is empty, malformed, out of range, or has trailing chars.
 */
template <typename IntT>
[[nodiscard]] IntT parse_integer(std::string_view text, std::string_view flag) {
    if (text.empty()) {
        throw std::invalid_argument(std::string("Empty integer value for ") + std::string(flag));
    }
    IntT value{};
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        throw std::invalid_argument(std::string("Invalid integer value '") + std::string(text) +
                                    "' for " + std::string(flag));
    }
    return value;
}

/**
 * @brief Strictly parses a strictly positive Eigen::Index value (> 0).
 * @param text Raw string token to parse.
 * @param flag Flag name used in error diagnostics.
 * @return Parsed positive Eigen::Index value.
 * @throws std::invalid_argument If parsing fails or the parsed value is <= 0.
 */
[[nodiscard]] Eigen::Index parse_positive_index(std::string_view text, std::string_view flag);

/**
 * @brief Parses a canonical lowercase activation name into ai::ActivationType.
 * @param text Activation name (relu|leaky_relu|elu|sigmoid|tanh|silu|gelu).
 * @return Matching ai::ActivationType enumerator.
 * @throws std::invalid_argument If text does not match a supported activation name.
 */
[[nodiscard]] ai::ActivationType parse_activation(std::string_view text);

/**
 * @brief Parses a canonical lowercase optimizer name into ai::OptimizerType.
 * @param text Optimizer name (sgd|adam|adamw).
 * @return Matching ai::OptimizerType enumerator.
 * @throws std::invalid_argument If text does not match a supported optimizer name.
 */
[[nodiscard]] ai::OptimizerType parse_optimizer(std::string_view text);

/**
 * @brief Validates that a CLI path argument is non-empty and wraps it as std::filesystem::path.
 * @param text Raw string token representing a filesystem path.
 * @param flag Flag name used in error diagnostics.
 * @return Constructed std::filesystem::path matching @p text.
 * @throws std::invalid_argument If @p text is empty.
 */
[[nodiscard]] std::filesystem::path parse_non_empty_path(std::string_view text,
                                                         std::string_view flag);

}  // namespace ai::models
