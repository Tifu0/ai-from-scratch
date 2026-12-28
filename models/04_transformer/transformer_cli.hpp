/**
 * @file transformer_cli.hpp
 * @brief Command-line configuration and strict argument parsing for Stage 4 (`ai_transformer`).
 */

#pragma once

#include "sequence_task_data.hpp"
#include "transformer_model.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace ai::transformer {

/**
 * @brief Complete validated configuration parsed from Stage 4 `ai_transformer` CLI arguments.
 */
struct CLIConfig {
    ai::models::TaskType task{ai::models::TaskType::Reverse};  ///< Task generator or file source.
    std::optional<std::filesystem::path> data_file;            ///< Input `.tsv`/`.txt` path.
    TransformerArch arch{TransformerArch::EncoderDecoder};     ///< Macro-architecture selector.
    ai::NormType norm{ai::NormType::LayerNorm};                ///< Pre-Norm layer type.
    PositionalType pos{PositionalType::Sinusoidal};            ///< Positional encoding type.
    ai::FFNType ffn{ai::FFNType::GELU};                        ///< Feed-forward sublayer type.
    std::size_t n_layers{2};                                   ///< Layer count (> 0).
    Eigen::Index n_heads{4};                                   ///< Query attention heads (> 0).
    Eigen::Index n_kv_heads{0};                                ///< KV heads (0 = n_heads).
    Eigen::Index d_model{64};                                  ///< Model width (> 0).
    Eigen::Index d_ff{128};                                    ///< FFN hidden width (> 0).
    float dropout{0.0f};                                       ///< Dropout in [0, 1).
    int epochs{25};                                            ///< Training epochs (> 0).
    Eigen::Index batch_size{32};                               ///< Mini-batch size (> 0).
    float lr{3e-3f};                                           ///< Peak AdamW learning rate (>= 0).
    bool lr_explicit{false};                                   ///< True when --lr was passed.
    float weight_decay{0.01f};                                 ///< Decay-group weight decay (>= 0).
    bool weight_decay_explicit{false};        ///< True when --weight-decay was passed.
    std::optional<std::size_t> warmup_steps;  ///< Optional warmup override.
    float clip_norm{1.0f};                    ///< Global L2 clip norm (> 0).
    std::optional<std::filesystem::path> save_checkpoint_path;  ///< Optional checkpoint save path.
    std::optional<std::filesystem::path> resume_path;  ///< Optional checkpoint resume path.
    std::uint32_t seed{42U};                           ///< Explicit RNG seed.
    bool show_help{false};                             ///< True when -h/--help passed.
};

/**
 * @brief Parses and strictly validates Stage 4 `ai_transformer` CLI arguments.
 *
 * Enforces conflict checks (`--task file` requires `--data-file` and vice versa), head
 * divisibility (`d_model % heads == 0`, `heads % kv_heads == 0`), even `head_dim` when
 * `--pos rope`, numeric bounds, non-empty paths, and unknown/positional argument rejection.
 *
 * @param argc Argument count from main().
 * @param argv Argument vector from main().
 * @return Populated and validated CLIConfig.
 * @throws std::invalid_argument On unknown flags, positional args, missing values, empty paths,
 *         invalid enums, malformed numbers, out-of-range bounds, conflicts, divisibility errors,
 *         or null argv.
 */
[[nodiscard]] CLIConfig parse_args(int argc, char* argv[]);

/**
 * @brief Formats concise Stage 4 CLI help text listing all flags and defaults.
 * @param program_name Executable invocation name shown in the usage line.
 * @return Multi-line help string suitable for standard output.
 */
[[nodiscard]] std::string usage_text(std::string_view program_name);

}  // namespace ai::transformer
