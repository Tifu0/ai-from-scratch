/**
 * @file llm_cli.hpp
 * @brief Strict CLI configuration, argument parsing, and tokenizer fingerprinting for `ai_llm`.
 */

#pragma once

#include "ai/bpe.hpp"
#include "ai/sampling.hpp"
#include "ai/token_dataset.hpp"
#include "llm_model.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ai::llm {

/**
 * @brief Supported top-level subcommands of `ai_llm`.
 */
enum class Subcommand : std::uint8_t {
    Help,      ///< Print CLI usage text and exit 0.
    Tokenize,  ///< Train byte-level BPE tokenizer and emit `AITD` v1 binary tokens.
    Train,     ///< Train or resume a weight-tied `MiniLLM` checkpoint.
    Generate   ///< Stream autoregressive tokens from a saved checkpoint via `KVCache`.
};

/**
 * @brief Parsed arguments for `ai_llm tokenize`.
 */
struct TokenizeConfig {
    std::filesystem::path input_path;              ///< Source raw corpus text file.
    std::size_t vocab_size{512U};                  ///< Target BPE vocabulary size.
    std::size_t min_freq{2U};                      ///< Minimum merge pair frequency (`>= 1`).
    ai::TokenDType dtype{ai::TokenDType::UInt32};  ///< On-disk `AITD` v1 element width.
    std::filesystem::path out_tokenizer_path;      ///< Destination `AIBP` v1 tokenizer path.
    std::filesystem::path out_tokens_path;         ///< Destination `AITD` v1 token binary path.
};

/**
 * @brief Parsed arguments for `ai_llm train`.
 */
struct TrainConfig {
    std::filesystem::path tokens_path;     ///< Pre-tokenized `AITD` v1 training file.
    std::filesystem::path tokenizer_path;  ///< `AIBP` v1 tokenizer file.
    std::optional<std::filesystem::path> val_tokens_path;  ///< Optional separate validation file.
    float val_split{0.1f};           ///< Contiguous suffix split in `[0, 1)` (`0` off).
    bool val_split_explicit{false};  ///< True when `--val-split` was passed.
    std::size_t n_layers{4U};        ///< Decoder block count (`> 0`).
    Eigen::Index n_heads{4};         ///< Query attention heads (`> 0`).
    Eigen::Index n_kv_heads{0};      ///< KV heads (`0` defaults to `n_heads`).
    Eigen::Index d_model{128};       ///< Model width (`> 0`).
    Eigen::Index d_ff{0};            ///< FFN width (`0` uses `default_d_ff()`).
    Eigen::Index seq_len{128};       ///< Context length `T` (`> 0`).
    ai::NormType norm_type{ai::NormType::RMSNorm};  ///< Pre-Norm layer selector.
    ai::FFNType ffn_type{ai::FFNType::SwiGLU};      ///< FFN sublayer selector.
    float dropout{0.0f};                            ///< Dropout probability in `[0, 1)`.
    std::size_t batch_size{16U};                    ///< Micro-batch size `B` (`> 0`).
    std::size_t grad_accum_steps{1U};               ///< Micro-batches per optimizer step (`> 0`).
    std::size_t steps{500U};                        ///< Total target optimizer steps (`> 0`).
    std::optional<std::size_t> stop_at_step;        ///< Optional early-stop step in `[1, steps]`.
    float lr{3e-4f};                                ///< Peak `AdamW` learning rate (`>= 0`).
    bool lr_explicit{false};                        ///< True when `--lr` was passed.
    std::optional<float> min_lr;                    ///< Floor LR (defaults to `0.1f * lr`).
    bool min_lr_explicit{false};                    ///< True when `--min-lr` was passed.
    float weight_decay{0.01f};                      ///< 2D+ group weight decay (`>= 0`).
    bool weight_decay_explicit{false};              ///< True when `--weight-decay` was passed.
    std::optional<std::size_t> warmup_steps;        ///< Linear warmup steps override.
    float clip_norm{1.0f};                          ///< Global L2 clip norm (`> 0`).
    std::size_t log_every{10U};                     ///< Structured logging step interval (`> 0`).
    std::size_t eval_every{50U};                    ///< Validation step interval (`> 0`).
    std::size_t eval_batches{8U};                   ///< Validation batches per eval (`> 0`).
    std::size_t save_every{50U};                    ///< `latest.ckpt` save interval (`> 0`).
    std::filesystem::path save_dir{"ckpts"};        ///< Output checkpoint directory.
    std::optional<std::filesystem::path> resume_path;  ///< Optional checkpoint path to resume.
    std::uint32_t seed{42U};                           ///< Explicit base RNG seed.
};

/**
 * @brief Parsed arguments for `ai_llm generate`.
 */
struct GenerateConfig {
    std::filesystem::path checkpoint_path;  ///< Source `AICP` v1 checkpoint file.
    std::filesystem::path tokenizer_path;   ///< Matching `AIBP` v1 tokenizer file.
    std::string prompt;               ///< Prompt text (may be empty if tokenizer has `<bos>`).
    std::size_t max_new_tokens{64U};  ///< Maximum tokens to generate.
    /// Default sampling configuration.
    ai::SamplingConfig sampling{
        .temperature = 0.8f,
        .top_k = 40U,
        .top_p = 0.9f,
        .repetition_penalty = 1.1f,
    };
    std::uint32_t seed{42U};  ///< Explicit sampling PRNG seed.
};

/**
 * @brief Top-level parsed CLI configuration for `ai_llm`.
 */
struct CLIConfig {
    Subcommand subcommand{Subcommand::Help};  ///< Selected subcommand.
    TokenizeConfig tokenize;                  ///< Valid when `subcommand == Tokenize`.
    TrainConfig train;                        ///< Valid when `subcommand == Train`.
    GenerateConfig generate;                  ///< Valid when `subcommand == Generate`.
};

/**
 * @brief Parses and strictly validates Stage 5 `ai_llm` subcommand CLI arguments.
 *
 * @param argc Argument count from `main()`.
 * @param argv Argument vector from `main()`.
 * @return Populated and validated `CLIConfig`.
 * @throws std::invalid_argument On null `argv`, missing/unknown subcommands, missing required
 *         flags, unknown/positional arguments, empty paths, invalid enums, malformed numbers,
 *         conflicts (e.g., explicit `--val-split` with `--val-tokens`), or invalid model/sampling
 *         hyperparameters.
 */
[[nodiscard]] CLIConfig parse_args(int argc, char* argv[]);

/**
 * @brief Formats concise multi-subcommand help text for `ai_llm`.
 * @param program_name Executable invocation name shown in usage lines.
 * @return Formatted multi-line help text suitable for standard output.
 */
[[nodiscard]] std::string usage_text(std::string_view program_name);

/**
 * @brief Computes a deterministic 64-bit FNV-1a hex fingerprint of a `BPETokenizer` vocabulary.
 *
 * Hashes special token entries and every length-prefixed token byte string in `[0, vocab_size())`
 * so checkpoint metadata detects tokenizer mismatches without embedding large vocabulary tables.
 *
 * @param tokenizer Target `BPETokenizer` to fingerprint.
 * @return 16-character lowercase hexadecimal fingerprint string.
 */
[[nodiscard]] std::string compute_tokenizer_fingerprint(const ai::BPETokenizer& tokenizer);

/**
 * @brief Computes a deterministic IEEE 802.3 CRC32 hex fingerprint over a token ID sequence.
 *
 * Encodes each token ID as little-endian `uint32_t` bytes so the fingerprint is portable across
 * host endianness and independent of on-disk `uint16`/`uint32` `AITD` packing.
 *
 * @param tokens Flat token ID sequence to fingerprint.
 * @return 8-character lowercase hexadecimal CRC32 string.
 */
[[nodiscard]] std::string compute_dataset_crc32(std::span<const std::int32_t> tokens);

}  // namespace ai::llm
