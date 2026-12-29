/**
 * @file sequence_task_data.hpp
 * @brief Shared reproducible algorithmic sequence generators, TSV loader, and batch utilities.
 */

#pragma once

#include "ai/sequence_data.hpp"
#include "ai/tensor.hpp"
#include "ai/tokenizer.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace ai::models {

/**
 * @brief Supported sequence dataset task families shared across Stage 3 and Stage 4.
 */
enum class TaskType : std::uint8_t {
    Reverse,  ///< String reversal (seq2seq) or palindrome detection (classify).
    Sort,     ///< Ascending digit sorting (seq2seq) or non-decreasing check (classify).
    Add,      ///< Integer addition "a+b" -> "c" (seq2seq) or sum parity (classify).
    File      ///< External tab-separated `.tsv` / `.txt` dataset loaded from disk.
};

/**
 * @brief Supported dataset label formatting modes.
 */
enum class ModelMode : std::uint8_t {
    Seq2Seq,  ///< Encoder-decoder or causal sequence-to-sequence generation.
    Classify  ///< Sequence classification predicting discrete class logits.
};

/**
 * @brief Returns a canonical lowercase name for a TaskType enumerator.
 * @param task Task enumerator to format.
 * @return String view naming the task, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(TaskType task) noexcept;

/**
 * @brief Returns a canonical lowercase name for a ModelMode enumerator.
 * @param mode Mode enumerator to format.
 * @return String view naming the mode, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(ModelMode mode) noexcept;

/**
 * @brief Train, validation, and test sequence splits sharing a training-fitted tokenizer.
 */
struct TaskSplits {
    ai::SequenceDataset train;      ///< Training split used to fit tokenizer and optimize weights.
    ai::SequenceDataset val;        ///< Disjoint validation split for model selection.
    ai::SequenceDataset test;       ///< Disjoint test split for final reporting.
    ai::CharTokenizer tokenizer;    ///< Byte-level tokenizer fitted strictly on training data.
    Eigen::Index num_classes{0};    ///< Class count in Classify mode (>= 1); 0 in Seq2Seq mode.
    std::size_t max_target_len{0};  ///< Max unpadded target content length across splits (Seq2Seq).
};

/**
 * @brief Shifted teacher-forcing decoder inputs, labels, and target padding mask.
 */
struct DecoderBatchTensors {
    ai::IntTensor dec_inputs;           ///< Shifted input IDs of shape (B, T_tgt - 1).
    ai::IntTensor dec_labels;           ///< Shifted label IDs of shape (B, T_tgt - 1).
    ai::IntTensor target_padding_mask;  ///< Label mask (B, T_tgt - 1): 1 for `<pad>`, 0 for valid.
};

/**
 * @brief Generates disjoint reproducible algorithmic train/val/test splits.
 *
 * Deduplicates strictly on the raw input string across all splits to prevent data leakage
 * between train, validation, and test sets. For Classify mode, produces balanced 50/50 binary
 * labels (palindrome for Reverse, non-decreasing for Sort, sum parity for Add).
 *
 * @param task Algorithmic task selector (must not be TaskType::File).
 * @param mode Execution mode (Seq2Seq or Classify).
 * @param num_train Number of training samples (must be > 0).
 * @param num_val Number of validation samples (must be > 0).
 * @param num_test Number of test samples (must be > 0).
 * @param seed Explicit RNG seed passed to std::mt19937.
 * @param min_len Minimum generated sequence length (must be >= 1 and <= max_len).
 * @param max_len Maximum generated sequence length (must be >= min_len).
 * @return TaskSplits owning disjoint splits and a tokenizer fitted strictly on training samples.
 * @throws std::invalid_argument If task is File or invalid, mode is invalid, split sizes are 0,
 *         length bounds are invalid, or unique samples cannot be drawn within the budget.
 */
[[nodiscard]] TaskSplits generate_task_data(TaskType task,
                                            ModelMode mode,
                                            std::size_t num_train,
                                            std::size_t num_val,
                                            std::size_t num_test,
                                            std::uint32_t seed,
                                            std::size_t min_len = 2,
                                            std::size_t max_len = 6);

/**
 * @brief Loads tab-separated sequence pairs from a `.tsv` / `.txt` file into 80/10/10 splits.
 *
 * Expects each non-empty line to contain `<source>\t<target>` (in Seq2Seq mode) or
 * `<text>\t<non_negative_integer_label>` (in Classify mode). Shuffles deterministically via
 * Fisher-Yates using @p seed and fits the tokenizer strictly on training data.
 *
 * @param path Path to the input tab-separated dataset file.
 * @param mode Execution mode (Seq2Seq or Classify).
 * @param seed Explicit RNG seed controlling the deterministic split shuffle.
 * @return TaskSplits owning non-empty train, val, and test splits and training tokenizer.
 * @throws std::runtime_error If @p path cannot be opened or read.
 * @throws std::invalid_argument If @p path is empty, fewer than 3 valid lines exist, any line
 *         lacks a tab separator or has empty fields, or Classify labels are malformed/out of range.
 */
[[nodiscard]] TaskSplits load_tsv_task_data(const std::filesystem::path& path,
                                            ModelMode mode,
                                            std::uint32_t seed);

/**
 * @brief Encodes non-reserved CharTokenizer byte entries into deterministic lowercase hex.
 * @param tokenizer Source CharTokenizer whose IDs 4..vocab_size()-1 are serialized.
 * @return Lowercase hexadecimal string of length `2 * (tokenizer.vocab_size() - 4)`.
 * @throws std::invalid_argument If any non-reserved vocabulary entry is not a single byte or
 *         exceeds int32_t indexing bounds.
 */
[[nodiscard]] std::string encode_vocab_bytes_hex(const ai::CharTokenizer& tokenizer);

/**
 * @brief Splits a collated target batch into teacher-forcing inputs and shifted labels.
 * @param batch Collated PaddedBatch whose targets have shape (B, T_tgt) with T_tgt >= 2.
 * @return DecoderBatchTensors holding dec_inputs [0, T_tgt-1), dec_labels [1, T_tgt), and mask.
 * @throws std::invalid_argument If targets or target_padding_mask shapes are invalid or T_tgt < 2.
 */
[[nodiscard]] DecoderBatchTensors split_decoder_targets(const ai::PaddedBatch& batch);

}  // namespace ai::models
