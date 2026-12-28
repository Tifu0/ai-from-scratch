/**
 * @file rnn_trainer.hpp
 * @brief Stage 3 training, evaluation, gradient clipping, and AICP v1 checkpointing routines.
 */

#pragma once

#include "ai/optimizers.hpp"
#include "ai/sequence_data.hpp"
#include "ai/serialization.hpp"
#include "rnn_model.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace ai::rnn {

/**
 * @brief Configuration options for Stage 3 classifier and Seq2Seq training loops.
 */
struct RNNTrainOptions {
    int epochs{20};                        ///< Number of epochs to run in this invocation (> 0).
    Eigen::Index batch_size{32};           ///< Mini-batch size (> 0).
    std::uint32_t seed{42U};               ///< Base seed for shuffling and teacher forcing RNG.
    float teacher_forcing{0.5f};           ///< Teacher forcing ratio in [0.0f, 1.0f] (Seq2Seq).
    std::optional<double> clip_norm{5.0};  ///< Optional global L2 clip bound (> 0.0).
    std::size_t max_decode_len{16};        ///< Max autoregressive decode length for eval.
    std::optional<std::filesystem::path>
        save_checkpoint_path;              ///< Optional destination atomic AICP v1 path.
    int start_epoch{0};                    ///< Cumulative epochs completed prior to run (>= 0).
    ai::io::Metadata checkpoint_metadata;  ///< Base metadata merged into saved checkpoints.
    float initial_best_loss{
        std::numeric_limits<float>::infinity()};  ///< Baseline best loss (+inf or finite).
};

/**
 * @brief Metrics captured at the end of a completed Stage 3 training epoch.
 */
struct RNNEpochMetrics {
    int epoch{0};                     ///< Cumulative 1-based epoch number.
    float train_loss{0.0f};           ///< Token- or sample-weighted mean training loss.
    std::optional<float> val_loss;    ///< Validation loss when a validation split is provided.
    std::optional<float> val_metric;  ///< Accuracy (classify) or exact-match (seq2seq).
    double grad_norm{0.0};            ///< Mean pre-clip L2 norm over finite batches (0.0 if none).
    float lr{0.0f};  ///< Effective LR used on the last applied step (or current LR if skipped).
    double tokens_per_sec{
        0.0};  ///< Train-only non-pad tokens/s (target tokens for seq2seq, input for classify).
    double elapsed_seconds{0.0};   ///< Wall-clock duration of this epoch in seconds.
    std::size_t skipped_steps{0};  ///< Batches skipped due to non-finite gradient norm.
};

/**
 * @brief Aggregated summary returned by train_classifier() and train_seq2seq().
 */
struct RNNTrainResult {
    std::vector<RNNEpochMetrics> history;    ///< Per-epoch metrics recorded during this run.
    std::optional<float> final_test_loss;    ///< Final test loss when test split is provided.
    std::optional<float> final_test_metric;  ///< Final test accuracy or exact-match score.
    int best_epoch{0};                       ///< Cumulative epoch index of best checkpoint.
    float best_loss{
        std::numeric_limits<float>::infinity()};  ///< Lowest finite monitored loss seen.
    bool saved_checkpoint{false};                 ///< True if at least one checkpoint was written.
};

/**
 * @brief Paired loss and metric result returned by evaluation helpers.
 */
struct RNNEvalResult {
    float loss{0.0f};    ///< Mean loss accumulated in double precision.
    float metric{0.0f};  ///< Top-1 accuracy (classify) or exact-match accuracy (seq2seq).
};

/**
 * @brief Optional per-epoch observer callback invoked after checkpoint tracking.
 */
using RNNEpochCallback = std::function<void(const RNNEpochMetrics&)>;

/**
 * @brief Evaluates a SequenceClassifier under NoGradGuard restoring training mode via RAII.
 * @param model Classifier module under evaluation.
 * @param dataset Non-empty sequence classification dataset.
 * @param batch_size Positive evaluation batch size.
 * @return RNNEvalResult holding sample-weighted mean cross-entropy loss and accuracy.
 * @throws std::invalid_argument If dataset is empty, batch_size <= 0, or samples are invalid.
 */
[[nodiscard]] RNNEvalResult evaluate_classifier(SequenceClassifier& model,
                                                const ai::SequenceDataset& dataset,
                                                Eigen::Index batch_size);

/**
 * @brief Evaluates a Seq2Seq model under NoGradGuard restoring training mode via RAII.
 *
 * Computes loss with teacher forcing (`1.0f`, ignoring `<pad>` tokens), and computes exact-match
 * sequence accuracy strictly via autoregressive decode_greedy() (excluding both `<bos>` and
 * `<eos>` from both prediction and ground-truth comparisons).
 *
 * @param model Seq2Seq module under evaluation.
 * @param dataset Non-empty Seq2Seq evaluation dataset.
 * @param batch_size Positive evaluation batch size.
 * @param max_decode_len Maximum greedy decode steps executed per batch.
 * @return RNNEvalResult holding token-weighted mean cross-entropy loss and exact-match accuracy.
 * @throws std::invalid_argument If dataset is empty, batch_size <= 0, or samples are invalid.
 */
[[nodiscard]] RNNEvalResult evaluate_seq2seq(Seq2Seq& model,
                                             const ai::SequenceDataset& dataset,
                                             Eigen::Index batch_size,
                                             std::size_t max_decode_len);

/**
 * @brief Trains a SequenceClassifier with optional gradient clipping and best-loss checkpointing.
 * @param model Classifier module whose parameters are bound to @p optimizer.
 * @param optimizer Decoupled Optimizer instance.
 * @param train_dataset Non-empty training dataset.
 * @param options Training hyperparameters, clipping, resume baseline, and checkpoint path.
 * @param val_dataset Optional non-empty validation dataset.
 * @param test_dataset Optional non-empty test dataset evaluated after training.
 * @param on_epoch Optional per-epoch callback invoked after checkpoint tracking.
 * @return RNNTrainResult with epoch history, optional test metrics, and checkpoint state.
 * @throws std::invalid_argument If options or datasets fail validation.
 */
[[nodiscard]] RNNTrainResult train_classifier(SequenceClassifier& model,
                                              ai::Optimizer& optimizer,
                                              const ai::SequenceDataset& train_dataset,
                                              const RNNTrainOptions& options,
                                              const ai::SequenceDataset* val_dataset = nullptr,
                                              const ai::SequenceDataset* test_dataset = nullptr,
                                              const RNNEpochCallback& on_epoch = {});

/**
 * @brief Trains a Seq2Seq model with teacher forcing, gradient clipping, and checkpointing.
 * @param model Seq2Seq module whose parameters are bound to @p optimizer.
 * @param optimizer Decoupled Optimizer instance.
 * @param train_dataset Non-empty training dataset.
 * @param options Training hyperparameters, teacher forcing, clipping, and checkpoint path.
 * @param val_dataset Optional non-empty validation dataset.
 * @param test_dataset Optional non-empty test dataset evaluated after training.
 * @param on_epoch Optional per-epoch callback invoked after checkpoint tracking.
 * @return RNNTrainResult with epoch history, optional test metrics, and checkpoint state.
 * @throws std::invalid_argument If options or datasets fail validation.
 */
[[nodiscard]] RNNTrainResult train_seq2seq(Seq2Seq& model,
                                           ai::Optimizer& optimizer,
                                           const ai::SequenceDataset& train_dataset,
                                           const RNNTrainOptions& options,
                                           const ai::SequenceDataset* val_dataset = nullptr,
                                           const ai::SequenceDataset* test_dataset = nullptr,
                                           const RNNEpochCallback& on_epoch = {});

}  // namespace ai::rnn
