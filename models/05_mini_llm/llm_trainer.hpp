/**
 * @file llm_trainer.hpp
 * @brief Stage 5 Mini-LLM training loop, contiguous splitting, evaluation, and checkpointing.
 */

#pragma once

#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/serialization.hpp"
#include "ai/token_dataset.hpp"
#include "llm_model.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace ai::llm {

/**
 * @brief Contiguous non-overlapping train/validation token ID split.
 */
struct TokenSplit {
    std::vector<std::int32_t> train;  ///< Contiguous prefix assigned to training.
    std::vector<std::int32_t> val;    ///< Contiguous suffix assigned to validation (may be empty).
};

/**
 * @brief Splits a flat token stream contiguously into non-overlapping train and validation spans.
 *
 * When @p val_split is `0.0f`, splitting is disabled and all tokens go to `train`. Otherwise
 * `val_len = floor(tokens.size() * val_split)` is carved strictly from the suffix of @p tokens
 * when both `val_len > seq_len` and `tokens.size() - val_len > seq_len`; if the corpus is too
 * short for two valid `TokenDataset` instances, all tokens stay in `train` and `val` is empty.
 *
 * @param tokens Flat token ID sequence.
 * @param seq_len Context window length `T` (must be > 0).
 * @param val_split Fraction of trailing tokens reserved for validation in `[0.0f, 1.0f)`.
 * @return Contiguous `TokenSplit` containing `train` and optional `val` vectors.
 * @throws std::invalid_argument If @p seq_len == 0 or @p val_split is non-finite or outside
 *         `[0.0f, 1.0f)`.
 */
[[nodiscard]] TokenSplit split_tokens_contiguous(std::span<const std::int32_t> tokens,
                                                 std::size_t seq_len,
                                                 float val_split);

/**
 * @brief Configuration options controlling `train_llm()`.
 */
struct LLMTrainOptions {
    std::size_t total_steps{500U};            ///< Total target optimizer steps.
    std::size_t start_step{0U};               ///< Completed step count loaded on resume.
    std::optional<std::size_t> stop_at_step;  ///< Optional early-stop step in `[1, total]`.
    std::size_t batch_size{16U};              ///< Micro-batch size `B` (must be > 0).
    std::size_t grad_accum_steps{1U};         ///< Micro-batches per optimizer step (`>= 1`).
    std::optional<double> clip_norm{1.0};     ///< Optional global L2 grad clip threshold.
    std::size_t log_every{10U};               ///< Step interval for `on_log` callbacks.
    std::size_t eval_every{50U};              ///< Step interval for validation evaluation.
    std::size_t eval_batches{8U};             ///< Fixed validation batches per evaluation.
    std::size_t save_every{50U};              ///< Step interval for saving `latest.ckpt`.
    std::uint32_t seed{42U};                  ///< Base RNG seed for step-seeded sampling.
    std::optional<std::filesystem::path>
        save_dir;                          ///< Directory for `best.ckpt` and `latest.ckpt`.
    ai::io::Metadata checkpoint_metadata;  ///< Static architecture/tokenizer metadata.
    float initial_best_loss{
        std::numeric_limits<float>::infinity()};  ///< Running best loss (`+inf` on fresh runs).
};

/**
 * @brief Structured metrics recorded for a single optimizer step.
 */
struct LLMStepMetrics {
    std::size_t step{0U};            ///< 1-based cumulative optimizer step.
    std::size_t total_steps{0U};     ///< Total target optimizer steps.
    double loss{0.0};                ///< Mean cross-entropy loss across micro-batches.
    std::optional<double> val_loss;  ///< Validation loss when evaluated on this step.
    double perplexity{1.0};          ///< Overflow-safe `exp(val_loss.value_or(loss))`.
    float lr{0.0f};                  ///< Effective learning rate used for this step.
    double grad_norm{0.0};           ///< Pre-clip total L2 norm (`0.0` when unclipped).
    double tokens_per_sec{0.0};      ///< Training throughput since the previous log point.
    bool skipped{false};             ///< True if non-finite grad norm skipped the step.
};

/**
 * @brief Aggregated validation loss and perplexity returned by `evaluate_llm()`.
 */
struct LLMEvalResult {
    double loss{0.0};        ///< Double-precision mean cross-entropy over evaluated target tokens.
    double perplexity{1.0};  ///< Overflow-safe `ai::perplexity(loss)`.
};

/**
 * @brief Summary returned after `train_llm()` finishes its step range.
 */
struct LLMTrainResult {
    std::size_t final_step{0U};           ///< Final completed optimizer step.
    double last_loss{0.0};                ///< Last step training loss (`0.0` if zero steps ran).
    std::optional<double> last_val_loss;  ///< Most recently evaluated validation loss.
    float best_loss{std::numeric_limits<float>::infinity()};  ///< Best monitored loss observed.
    std::size_t best_step{0U};      ///< Step at which `best_loss` was achieved.
    std::size_t skipped_steps{0U};  ///< Count of steps skipped due to non-finite grad norm.
    bool saved_best{false};         ///< True if `best.ckpt` was written during this call.
    bool saved_latest{false};       ///< True if `latest.ckpt` was written during this call.
};

/// Callback invoked with structured metrics on log or evaluation steps.
using StepCallback = std::function<void(const LLMStepMetrics&)>;

/**
 * @brief Evaluates a `MiniLLM` deterministically over sampled validation token windows.
 *
 * Unconditionally forces evaluation mode via `ai::TrainingModeGuard(model, false)` and disables
 * gradient caching via `ai::NoGradGuard`, guaranteeing dropout is inactive even when the model
 * uses `dropout > 0.0f` and restoring the caller's training mode on return or exception.
 *
 * @param model Target `MiniLLM` model to evaluate.
 * @param val_dataset Validation `TokenDataset` with `seq_len() <= model.config().max_seq_len`.
 * @param batch_size Batch size `B` (must be > 0).
 * @param num_batches Number of sampled validation batches (must be > 0).
 * @param seed Explicit PRNG seed for deterministic window sampling.
 * @return Aggregated `LLMEvalResult` holding mean loss and overflow-safe perplexity.
 * @throws std::invalid_argument If `batch_size == 0`, `num_batches == 0`, `val_dataset` is
 *         empty, or `val_dataset.seq_len() > model.config().max_seq_len`.
 */
[[nodiscard]] LLMEvalResult evaluate_llm(MiniLLM& model,
                                         const ai::TokenDataset& val_dataset,
                                         std::size_t batch_size,
                                         std::size_t num_batches,
                                         std::uint32_t seed);

/**
 * @brief Runs step-based causal LM training with gradient accumulation and atomic checkpointing.
 *
 * Samples deterministic step-seeded mini-batches via `derive_seed(options.seed, step)` so
 * resuming from any saved `latest.ckpt` replays the exact same future batches. Writes
 * `best.ckpt` whenever finite monitored loss (`val_loss` on eval steps, else step `loss`)
 * strictly improves over `initial_best_loss`, and writes `latest.ckpt` every `save_every` steps
 * and on the final executed step.
 *
 * @param model Target weight-tied `MiniLLM`.
 * @param optimizer Decoupled optimizer owning parameter groups referencing @p model.
 * @param train_dataset Pre-tokenized training dataset with `seq_len() <= max_seq_len`.
 * @param options Step budget, accumulation, clipping, intervals, seed, and checkpoint options.
 * @param scheduler Optional per-step learning-rate scheduler advanced after applied steps.
 * @param val_dataset Optional validation `TokenDataset` evaluated every `eval_every` steps.
 * @param on_log Optional callback invoked on step `start_step + 1`, multiples of `log_every`, and
 *        the final step of the run.
 * @param on_eval Optional callback invoked whenever validation evaluation runs.
 * @return `LLMTrainResult` summarizing the completed run.
 * @throws std::invalid_argument On invalid options, mismatched dataset sequence lengths, or invalid
 *         `save_dir`.
 * @throws std::runtime_error If `save_dir` cannot be created or checkpoint writing fails.
 */
LLMTrainResult train_llm(MiniLLM& model,
                         ai::Optimizer& optimizer,
                         const ai::TokenDataset& train_dataset,
                         const LLMTrainOptions& options,
                         ai::LRScheduler* scheduler = nullptr,
                         const ai::TokenDataset* val_dataset = nullptr,
                         const StepCallback& on_log = {},
                         const StepCallback& on_eval = {});

}  // namespace ai::llm
