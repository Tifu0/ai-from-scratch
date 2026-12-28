/**
 * @file transformer_trainer.hpp
 * @brief Stage 4 training, evaluation, causal sequence packing, and AICP v1 checkpointing.
 */

#pragma once

#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/sequence_data.hpp"
#include "ai/serialization.hpp"
#include "transformer_model.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace ai::transformer {

/**
 * @brief Packed causal sequence sample derived from a tokenized Seq2Seq pair.
 */
struct CausalDatasetPair {
    std::vector<std::int32_t> full_sequence;  ///< Packed `src + <eos> + <bos> + tgt + <eos>`.
    std::vector<std::int32_t> prompt;         ///< Prompt prefix `src + <eos> + <bos>`.
    std::vector<std::int32_t>
        expected_completion;  ///< Target content excluding `<bos>` and `<eos>`.
};

/**
 * @brief Converts Seq2Seq tokenized samples into causal LM sequences and prompt/target pairs.
 * @param dataset Source SequenceDataset produced by ai::models task generators or TSV loader.
 * @return Vector of CausalDatasetPair aligned 1-to-1 with @p dataset.
 * @throws std::invalid_argument If @p dataset is empty, any sample has fewer than 2 tokens in
 *         combined `input + target`, or the derived prompt prefix is empty.
 */
[[nodiscard]] std::vector<CausalDatasetPair> build_causal_samples(
    const ai::SequenceDataset& dataset);

/**
 * @brief Configuration options for Stage 4 Transformer training loops.
 */
struct TransformerTrainOptions {
    int epochs{25};                        ///< Number of epochs to run in this invocation (> 0).
    Eigen::Index batch_size{32};           ///< Mini-batch size (> 0).
    std::uint32_t seed{42U};               ///< Explicit RNG seed for per-epoch shuffling.
    std::optional<double> clip_norm{1.0};  ///< Optional global L2 gradient clip norm (> 0.0).
    std::size_t max_decode_len{16};        ///< Maximum greedy decode length during evaluation.
    std::optional<std::filesystem::path>
        save_checkpoint_path;              ///< Optional atomic AICP v1 destination path.
    int start_epoch{0};                    ///< Cumulative completed epochs before this run (>= 0).
    ai::io::Metadata checkpoint_metadata;  ///< Base metadata merged into saved checkpoints.
    float initial_best_loss{std::numeric_limits<
        float>::infinity()};  ///< Baseline best monitored loss (+inf or finite).
};

/**
 * @brief Metrics recorded at the end of a completed Stage 4 training epoch.
 */
struct TransformerEpochMetrics {
    int epoch{0};                   ///< Cumulative 1-based epoch number.
    float train_loss{0.0f};         ///< Token-weighted mean training cross-entropy loss.
    std::optional<float> val_loss;  ///< Token-weighted validation loss when val set provided.
    std::optional<float> val_exact_match;  ///< Autoregressive greedy exact-match accuracy.
    double grad_norm{0.0};  ///< Mean pre-clip L2 norm over finite batches (0.0 if none).
    float lr{0.0f};  ///< Effective LR used on the last applied step (or current LR if skipped).
    double tokens_per_sec{
        0.0};  ///< Train-only non-pad tokens/s: target tokens in encoder_decoder, and all non-pad
               ///< shifted labels of `src + <eos> + <bos> + tgt + <eos>` (excluding index 0) in
               ///< decoder_only.
    double elapsed_seconds{0.0};   ///< Wall-clock epoch duration including validation (s).
    std::size_t skipped_steps{0};  ///< Batches skipped due to non-finite gradient norm.
};

/**
 * @brief Paired loss and exact-match evaluation result.
 */
struct TransformerEvalResult {
    float loss{0.0f};         ///< Token-weighted mean cross-entropy loss (double accumulation).
    float exact_match{0.0f};  ///< Autoregressive greedy exact-match accuracy.
};

/**
 * @brief Aggregated summary returned by train_encoder_decoder() and train_decoder_only().
 */
struct TransformerTrainResult {
    std::vector<TransformerEpochMetrics> history;  ///< Per-epoch metrics for this run.
    std::optional<float> final_test_loss;          ///< Final test loss when test set provided.
    std::optional<float> final_test_exact_match;   ///< Final test exact-match when provided.
    int best_epoch{0};                             ///< Cumulative epoch index of best checkpoint.
    float best_loss{
        std::numeric_limits<float>::infinity()};  ///< Lowest finite monitored loss observed.
    bool saved_checkpoint{false};                 ///< True if at least one checkpoint was written.
};

/**
 * @brief Optional per-epoch observer callback invoked after checkpoint tracking.
 */
using TransformerEpochCallback = std::function<void(const TransformerEpochMetrics&)>;

/**
 * @brief Evaluates an EncoderDecoderTransformer under eval mode and NoGradGuard.
 * @param model Model under evaluation.
 * @param dataset Non-empty Seq2Seq evaluation dataset.
 * @param batch_size Positive evaluation mini-batch size.
 * @param max_decode_len Maximum greedy decode steps per batch.
 * @return TransformerEvalResult containing token-weighted loss and greedy exact-match accuracy.
 * @throws std::invalid_argument If dataset is empty, batch_size <= 0, or samples are invalid.
 */
[[nodiscard]] TransformerEvalResult evaluate_encoder_decoder(EncoderDecoderTransformer& model,
                                                             const ai::SequenceDataset& dataset,
                                                             Eigen::Index batch_size,
                                                             std::size_t max_decode_len);

/**
 * @brief Evaluates a DecoderOnlyTransformer under eval mode and NoGradGuard.
 * @param model Model under evaluation.
 * @param dataset Non-empty Seq2Seq dataset converted via build_causal_samples().
 * @param batch_size Positive evaluation mini-batch size.
 * @param max_decode_len Maximum greedy new tokens generated past each prompt.
 * @return TransformerEvalResult containing causal token-weighted loss and greedy exact-match.
 * @throws std::invalid_argument If dataset is empty, batch_size <= 0, or samples are invalid.
 */
[[nodiscard]] TransformerEvalResult evaluate_decoder_only(DecoderOnlyTransformer& model,
                                                          const ai::SequenceDataset& dataset,
                                                          Eigen::Index batch_size,
                                                          std::size_t max_decode_len);

/**
 * @brief Trains an EncoderDecoderTransformer with per-step LR scheduling and clipping.
 * @param model Model whose parameters are registered in @p optimizer.
 * @param optimizer Decoupled Optimizer (typically AdamW with decay/no_decay ParamGroups).
 * @param train_dataset Non-empty Seq2Seq training dataset.
 * @param options Training hyperparameters, clipping, resume baseline, and checkpoint path.
 * @param scheduler Optional LRScheduler stepped once immediately after every optimizer.step().
 * @param val_dataset Optional non-empty validation dataset.
 * @param test_dataset Optional non-empty test dataset evaluated after training completes.
 * @param on_epoch Optional observer callback invoked after checkpoint tracking.
 * @return TransformerTrainResult with epoch history, optional test metrics, and checkpoint state.
 * @throws std::invalid_argument If options or datasets fail validation.
 */
[[nodiscard]] TransformerTrainResult train_encoder_decoder(
    EncoderDecoderTransformer& model,
    ai::Optimizer& optimizer,
    const ai::SequenceDataset& train_dataset,
    const TransformerTrainOptions& options,
    ai::LRScheduler* scheduler = nullptr,
    const ai::SequenceDataset* val_dataset = nullptr,
    const ai::SequenceDataset* test_dataset = nullptr,
    const TransformerEpochCallback& on_epoch = {});

/**
 * @brief Trains a DecoderOnlyTransformer with pure causal next-token loss and per-step scheduling.
 * @param model Model whose parameters are registered in @p optimizer.
 * @param optimizer Decoupled Optimizer (typically AdamW with decay/no_decay ParamGroups).
 * @param train_dataset Non-empty Seq2Seq dataset packed into causal sequences.
 * @param options Training hyperparameters, clipping, resume baseline, and checkpoint path.
 * @param scheduler Optional LRScheduler stepped once immediately after every optimizer.step().
 * @param val_dataset Optional non-empty validation dataset.
 * @param test_dataset Optional non-empty test dataset evaluated after training completes.
 * @param on_epoch Optional observer callback invoked after checkpoint tracking.
 * @return TransformerTrainResult with epoch history, optional test metrics, and checkpoint state.
 * @throws std::invalid_argument If options or datasets fail validation.
 */
[[nodiscard]] TransformerTrainResult train_decoder_only(
    DecoderOnlyTransformer& model,
    ai::Optimizer& optimizer,
    const ai::SequenceDataset& train_dataset,
    const TransformerTrainOptions& options,
    ai::LRScheduler* scheduler = nullptr,
    const ai::SequenceDataset* val_dataset = nullptr,
    const ai::SequenceDataset* test_dataset = nullptr,
    const TransformerEpochCallback& on_epoch = {});

}  // namespace ai::transformer
