/**
 * @file rnn_cli.hpp
 * @brief Command-line configuration and strict argument parsing for Stage 3 (`ai_rnn`).
 */

#pragma once

#include "rnn_data.hpp"
#include "rnn_model.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace ai::rnn {

/**
 * @brief Complete validated configuration parsed from Stage 3 `ai_rnn` CLI arguments.
 */
struct CLIConfig {
    TaskType task{TaskType::Reverse};                  ///< Task generator or file source selector.
    ModelMode mode{ModelMode::Seq2Seq};                ///< Execution mode (seq2seq or classify).
    CellType cell{CellType::GRU};                      ///< Recurrent unit family (rnn, gru, lstm).
    AttentionType attention{AttentionType::Bahdanau};  ///< Attention mode (defaults by mode).
    bool bidirectional{false};                         ///< Enables bidirectional encoder.
    std::optional<std::filesystem::path> data_file;  ///< Input `.tsv`/`.txt` path (TaskType::File).
    Eigen::Index hidden_size{64};                    ///< Per-direction hidden dimension (> 0).
    Eigen::Index embed_dim{32};                      ///< Token embedding dimension (> 0).
    float teacher_forcing{0.5f};                     ///< Teacher forcing probability in [0, 1].
    float clip_norm{5.0f};                           ///< Global L2 gradient clipping norm (> 0).
    int epochs{20};                                  ///< Number of training epochs (> 0).
    Eigen::Index batch_size{32};                     ///< Mini-batch size (> 0).
    float lr{5e-3f};                                 ///< AdamW learning rate (>= 0).
    bool lr_explicit{false};                         ///< True when --lr was explicitly passed.
    std::optional<std::filesystem::path> save_checkpoint_path;  ///< Optional checkpoint save path.
    std::optional<std::filesystem::path> resume_path;  ///< Optional checkpoint resume path.
    std::uint32_t seed{42U};                           ///< Explicit RNG seed.
    bool show_help{false};                             ///< True when -h or --help was passed.
};

/**
 * @brief Parses and strictly validates Stage 3 `ai_rnn` CLI arguments and flag conflicts.
 *
 * Applies a mode-aware default for `--attention` (`bahdanau` for `seq2seq`, `none` for
 * `classify`) independent of flag order when `--attention` is omitted. Rejects `--task file`
 * without `--data-file`, `--data-file` with non-file tasks, and explicit `--attention
 * bahdanau|luong` or `--teacher-forcing` under `--mode classify`.
 *
 * @param argc Argument count passed from main().
 * @param argv Argument vector passed from main().
 * @return Populated and validated CLIConfig.
 * @throws std::invalid_argument On unknown flags, positional args, missing values, empty paths,
 *         invalid enums, malformed numbers, out-of-range bounds, flag conflicts, or null argv.
 */
[[nodiscard]] CLIConfig parse_args(int argc, char* argv[]);

/**
 * @brief Formats concise Stage 3 CLI help and option defaults.
 * @param program_name Executable invocation name shown in the usage line.
 * @return Multi-line help string suitable for standard output.
 */
[[nodiscard]] std::string usage_text(std::string_view program_name);

}  // namespace ai::rnn
