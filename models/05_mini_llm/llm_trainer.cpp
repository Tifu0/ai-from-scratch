/**
 * @file llm_trainer.cpp
 * @brief Implementation of Stage 5 Mini-LLM splitting, evaluation, and training engine.
 */

#include "llm_trainer.hpp"

#include "ai/losses.hpp"
#include "ai/metrics.hpp"
#include "ai/module.hpp"
#include "checkpoint_utils.hpp"
#include "seed_utils.hpp"
#include "trainer_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ai::llm {
namespace {

void validate_dataset_for_model(const ai::TokenDataset& dataset,
                                const MiniLLM& model,
                                const char* label) {
    if (dataset.num_windows() == 0U) {
        throw std::invalid_argument(std::string(label) + " must contain at least one window");
    }
    if (dataset.seq_len() > static_cast<std::size_t>(model.config().max_seq_len)) {
        throw std::invalid_argument(std::string(label) +
                                    " seq_len exceeds model config().max_seq_len");
    }
}

void validate_train_options(const LLMTrainOptions& options) {
    if (options.total_steps < options.start_step) {
        throw std::invalid_argument("LLMTrainOptions::total_steps must be >= start_step");
    }
    if (options.stop_at_step.has_value() &&
        (*options.stop_at_step == 0U || *options.stop_at_step > options.total_steps)) {
        throw std::invalid_argument("LLMTrainOptions::stop_at_step must be in [1, total_steps]");
    }
    if (options.batch_size == 0U) {
        throw std::invalid_argument("LLMTrainOptions::batch_size must be > 0");
    }
    if (options.grad_accum_steps == 0U) {
        throw std::invalid_argument("LLMTrainOptions::grad_accum_steps must be > 0");
    }
    if (options.clip_norm.has_value() &&
        (!std::isfinite(*options.clip_norm) || *options.clip_norm <= 0.0)) {
        throw std::invalid_argument("LLMTrainOptions::clip_norm must be finite and > 0.0");
    }
    if (options.log_every == 0U || options.eval_every == 0U || options.eval_batches == 0U ||
        options.save_every == 0U) {
        throw std::invalid_argument(
            "LLMTrainOptions intervals (log_every, eval_every, eval_batches, save_every) must be "
            "> 0");
    }
    if (std::isnan(options.initial_best_loss) ||
        options.initial_best_loss == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument(
            "LLMTrainOptions::initial_best_loss must be +infinity or finite");
    }
    if (options.save_dir.has_value()) {
        if (options.save_dir->empty()) {
            throw std::invalid_argument(
                "LLMTrainOptions::save_dir must not be empty when specified");
        }
        std::error_code ec;
        if (std::filesystem::exists(*options.save_dir, ec) &&
            !std::filesystem::is_directory(*options.save_dir, ec)) {
            throw std::invalid_argument(
                "LLMTrainOptions::save_dir refers to an existing non-directory path");
        }
        if (!std::filesystem::exists(*options.save_dir, ec)) {
            std::filesystem::create_directories(*options.save_dir, ec);
            if (ec) {
                throw std::runtime_error("Failed to create save_dir '" +
                                         options.save_dir->string() + "': " + ec.message());
            }
        }
    }
}

void scale_tensor_inplace(ai::Tensor& tensor, float scale) noexcept {
    if (scale == 1.0f || tensor.empty()) {
        return;
    }
    Eigen::Map<Eigen::ArrayXf> map(tensor.data(), static_cast<Eigen::Index>(tensor.numel()));
    map *= scale;
}

[[nodiscard]] std::string format_double_roundtrip(double value) {
    std::array<char, 64> buf{};
    const auto [ptr, ec] =
        std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::general);
    if (ec != std::errc{}) {
        throw std::runtime_error("Failed to format double metadata value");
    }
    return std::string(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
}

[[nodiscard]] ai::io::Metadata build_step_metadata(const ai::io::Metadata& base_meta,
                                                   const LLMTrainOptions& options,
                                                   std::size_t step,
                                                   float best_loss,
                                                   const LLMStepMetrics& metrics) {
    ai::io::Metadata meta = base_meta;
    meta["seed"] = std::to_string(options.seed);
    meta["batch_size"] = std::to_string(options.batch_size);
    meta["grad_accum_steps"] = std::to_string(options.grad_accum_steps);
    meta["step"] = std::to_string(step);
    meta["best_loss"] = ai::models::format_float_roundtrip(best_loss);
    meta["loss"] = format_double_roundtrip(metrics.loss);
    if (metrics.val_loss.has_value()) {
        meta["val_loss"] = format_double_roundtrip(*metrics.val_loss);
    }
    meta["perplexity"] = format_double_roundtrip(metrics.perplexity);
    return meta;
}

}  // namespace

TokenSplit split_tokens_contiguous(std::span<const std::int32_t> tokens,
                                   std::size_t seq_len,
                                   float val_split) {
    if (seq_len == 0U) {
        throw std::invalid_argument("split_tokens_contiguous seq_len must be > 0");
    }
    if (!std::isfinite(val_split) || val_split < 0.0f || val_split >= 1.0f) {
        throw std::invalid_argument(
            "split_tokens_contiguous val_split must be finite and in [0.0, 1.0)");
    }

    TokenSplit split;
    if (val_split == 0.0f) {
        split.train.assign(tokens.begin(), tokens.end());
        return split;
    }

    const std::size_t val_len = static_cast<std::size_t>(
        std::floor(static_cast<double>(tokens.size()) * static_cast<double>(val_split)));
    if (val_len > seq_len && tokens.size() > val_len && (tokens.size() - val_len) > seq_len) {
        const std::size_t split_idx = tokens.size() - val_len;
        const auto offset = static_cast<std::ptrdiff_t>(split_idx);
        split.train.assign(tokens.begin(), tokens.begin() + offset);
        split.val.assign(tokens.begin() + offset, tokens.end());
        return split;
    }

    split.train.assign(tokens.begin(), tokens.end());
    return split;
}

LLMEvalResult evaluate_llm(MiniLLM& model,
                           const ai::TokenDataset& val_dataset,
                           std::size_t batch_size,
                           std::size_t num_batches,
                           std::uint32_t seed) {
    validate_dataset_for_model(val_dataset, model, "val_dataset");
    if (batch_size == 0U) {
        throw std::invalid_argument("evaluate_llm batch_size must be > 0");
    }
    if (num_batches == 0U) {
        throw std::invalid_argument("evaluate_llm num_batches must be > 0");
    }

    ai::TrainingModeGuard mode_guard(model, false);
    ai::NoGradGuard no_grad;
    ai::CrossEntropyLoss loss_fn(ai::Reduction::Sum);

    std::mt19937 rng(seed);
    ai::TokenBatch batch;
    double loss_sum = 0.0;
    std::size_t total_tokens = 0U;
    const std::size_t tokens_per_batch = batch_size * val_dataset.seq_len();

    for (std::size_t i = 0U; i < num_batches; ++i) {
        val_dataset.sample_batch_into(batch_size, rng, batch);
        const ai::Tensor logits = model.forward_tokens(batch.input_ids);
        loss_sum += static_cast<double>(loss_fn.forward(logits, batch.target_ids));
        total_tokens += tokens_per_batch;
    }

    const double mean_loss =
        (total_tokens > 0U) ? std::max(0.0, loss_sum / static_cast<double>(total_tokens)) : 0.0;
    return LLMEvalResult{mean_loss, ai::perplexity(mean_loss)};
}

LLMTrainResult train_llm(MiniLLM& model,
                         ai::Optimizer& optimizer,
                         const ai::TokenDataset& train_dataset,
                         const LLMTrainOptions& options,
                         ai::LRScheduler* scheduler,
                         const ai::TokenDataset* val_dataset,
                         const StepCallback& on_log,
                         const StepCallback& on_eval) {
    validate_dataset_for_model(train_dataset, model, "train_dataset");
    if (val_dataset != nullptr) {
        validate_dataset_for_model(*val_dataset, model, "val_dataset");
    }
    validate_train_options(options);

    const std::size_t end_step = options.stop_at_step.value_or(options.total_steps);
    LLMTrainResult result;
    result.final_step = options.start_step;
    result.best_loss = options.initial_best_loss;
    if (options.start_step >= end_step) {
        return result;
    }

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
    ai::TokenBatch batch;
    const auto& params = optimizer.parameters();
    const float accum_scale = 1.0f / static_cast<float>(options.grad_accum_steps);
    const std::size_t tokens_per_step =
        options.batch_size * train_dataset.seq_len() * options.grad_accum_steps;

    std::size_t interval_tokens = 0U;
    double interval_train_seconds = 0.0;

    for (std::size_t step = options.start_step + 1U; step <= end_step; ++step) {
        const auto step_t0 = std::chrono::steady_clock::now();
        model.set_training(true);

        // Step-seeded RNG guarantees resuming at any step replays the exact same future batches.
        std::mt19937 step_rng(
            ai::models::derive_seed(options.seed, static_cast<std::uint32_t>(step)));

        optimizer.zero_grad();
        double step_loss_sum = 0.0;
        for (std::size_t micro = 0U; micro < options.grad_accum_steps; ++micro) {
            train_dataset.sample_batch_into(options.batch_size, step_rng, batch);
            const ai::Tensor logits = model.forward_tokens(batch.input_ids);
            const float micro_loss = loss_fn.forward(logits, batch.target_ids);
            ai::Tensor grad_logits = loss_fn.backward();
            scale_tensor_inplace(grad_logits, accum_scale);
            model.backward_tokens(grad_logits);
            step_loss_sum += static_cast<double>(micro_loss);
        }

        const double step_loss =
            std::max(0.0, step_loss_sum / static_cast<double>(options.grad_accum_steps));
        double grad_norm = 0.0;
        bool apply_step = true;
        if (options.clip_norm.has_value()) {
            grad_norm = ai::clip_grad_norm(params, *options.clip_norm);
            if (!std::isfinite(grad_norm)) {
                apply_step = false;
                ++result.skipped_steps;
            }
        }

        float applied_lr = optimizer.lr();
        if (apply_step) {
            optimizer.step();
            if (scheduler != nullptr) {
                scheduler->step();
            }
        }

        const auto step_t1 = std::chrono::steady_clock::now();
        interval_train_seconds += std::chrono::duration<double>(step_t1 - step_t0).count();
        interval_tokens += tokens_per_step;

        LLMStepMetrics metrics;
        metrics.step = step;
        metrics.total_steps = options.total_steps;
        metrics.loss = step_loss;
        metrics.lr = applied_lr;
        metrics.grad_norm = std::isfinite(grad_norm) ? grad_norm : 0.0;
        metrics.skipped = !apply_step;

        const bool should_eval =
            (val_dataset != nullptr) && ((step % options.eval_every == 0U) || (step == end_step));
        if (should_eval) {
            const LLMEvalResult eval_res =
                evaluate_llm(model,
                             *val_dataset,
                             options.batch_size,
                             options.eval_batches,
                             ai::models::derive_seed(options.seed, 0xE7A10000U));
            metrics.val_loss = eval_res.loss;
            metrics.perplexity = eval_res.perplexity;
            result.last_val_loss = eval_res.loss;
        } else {
            metrics.perplexity = ai::perplexity(step_loss);
        }

        const bool should_log = (step == options.start_step + 1U) ||
                                (step % options.log_every == 0U) || (step == end_step);
        metrics.tokens_per_sec =
            ai::models::compute_tok_per_sec(interval_tokens, interval_train_seconds);

        const bool should_check_best = (val_dataset != nullptr) ? should_eval : true;
        if (should_check_best) {
            const float monitored = static_cast<float>(metrics.val_loss.value_or(metrics.loss));
            const std::optional<std::filesystem::path> best_path =
                options.save_dir.has_value()
                    ? std::optional<std::filesystem::path>(*options.save_dir / "best.ckpt")
                    : std::nullopt;
            if (ai::models::maybe_save_best(
                    model,
                    optimizer,
                    scheduler,
                    best_path,
                    monitored,
                    result.best_loss,
                    result.saved_best,
                    [&](float best_loss) {
                        return build_step_metadata(
                            options.checkpoint_metadata, options, step, best_loss, metrics);
                    })) {
                result.best_step = step;
            }
        }

        const bool should_save_latest = options.save_dir.has_value() &&
                                        ((step % options.save_every == 0U) || (step == end_step));
        if (should_save_latest) {
            const ai::io::Metadata meta = build_step_metadata(
                options.checkpoint_metadata, options, step, result.best_loss, metrics);
            ai::io::save_checkpoint(
                *options.save_dir / "latest.ckpt", model, &optimizer, scheduler, meta);
            result.saved_latest = true;
        }

        result.final_step = step;
        result.last_loss = step_loss;

        if (should_eval && on_eval) {
            on_eval(metrics);
        }
        if (should_log) {
            if (on_log) {
                on_log(metrics);
            }
            interval_tokens = 0U;
            interval_train_seconds = 0.0;
        }
    }

    return result;
}

}  // namespace ai::llm
