/**
 * @file transformer_trainer.cpp
 * @brief Implementation of Stage 4 Transformer training, evaluation, and causal packing helpers.
 */

#include "transformer_trainer.hpp"

#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/sequence_data.hpp"
#include "ai/serialization.hpp"
#include "ai/tokenizer.hpp"
#include "checkpoint_utils.hpp"
#include "seed_utils.hpp"
#include "sequence_task_data.hpp"
#include "trainer_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai::transformer {
namespace {

void validate_common_options(const ai::SequenceDataset& train_dataset,
                             const TransformerTrainOptions& options,
                             const ai::SequenceDataset* val_dataset,
                             const ai::SequenceDataset* test_dataset) {
    if (train_dataset.empty()) {
        throw std::invalid_argument("train_dataset must not be empty");
    }
    if (val_dataset != nullptr && val_dataset->empty()) {
        throw std::invalid_argument("val_dataset must not be empty when provided");
    }
    if (test_dataset != nullptr && test_dataset->empty()) {
        throw std::invalid_argument("test_dataset must not be empty when provided");
    }
    if (options.epochs <= 0) {
        throw std::invalid_argument("TransformerTrainOptions::epochs must be positive");
    }
    if (options.batch_size <= 0) {
        throw std::invalid_argument("TransformerTrainOptions::batch_size must be positive");
    }
    if (options.start_epoch < 0) {
        throw std::invalid_argument("TransformerTrainOptions::start_epoch must be non-negative");
    }
    if (std::isnan(options.initial_best_loss) ||
        options.initial_best_loss == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument(
            "TransformerTrainOptions::initial_best_loss must be +infinity or finite");
    }
    if (options.clip_norm.has_value() &&
        (!std::isfinite(*options.clip_norm) || *options.clip_norm <= 0.0)) {
        throw std::invalid_argument("TransformerTrainOptions::clip_norm must be finite and > 0");
    }
    if (options.save_checkpoint_path.has_value() && options.save_checkpoint_path->empty()) {
        throw std::invalid_argument(
            "TransformerTrainOptions::save_checkpoint_path must not be empty when specified");
    }
}

struct CausalBatchTensors {
    ai::IntTensor inputs;
    ai::IntTensor input_mask;
    ai::IntTensor labels;
};

CausalBatchTensors collate_causal_batch(const std::vector<CausalDatasetPair>& pairs,
                                        const std::vector<std::size_t>& batch_idx) {
    std::vector<ai::SequenceSample> raw;
    raw.reserve(batch_idx.size());
    for (const std::size_t idx : batch_idx) {
        raw.push_back(ai::SequenceSample{pairs[idx].full_sequence, {}});
    }
    const ai::PaddedBatch padded = ai::pad_collate(raw, ai::kPadTokenId, ai::kPadTokenId);
    const std::size_t seq_len = padded.inputs.dim(1);
    if (seq_len < 2U) {
        throw std::invalid_argument("Causal batch sequence length must be >= 2");
    }
    return CausalBatchTensors{
        padded.inputs.slice(1, 0, seq_len - 1U).contiguous(),
        padded.padding_mask.slice(1, 0, seq_len - 1U).contiguous(),
        padded.inputs.slice(1, 1, seq_len).contiguous(),
    };
}

}  // namespace

std::vector<CausalDatasetPair> build_causal_samples(const ai::SequenceDataset& dataset) {
    if (dataset.empty()) {
        throw std::invalid_argument("build_causal_samples dataset must not be empty");
    }
    std::vector<CausalDatasetPair> pairs;
    pairs.reserve(dataset.size());
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        const auto& sample = dataset.at(i);
        CausalDatasetPair pair;
        pair.full_sequence.reserve(sample.input.size() + sample.target.size());
        pair.full_sequence.insert(
            pair.full_sequence.end(), sample.input.begin(), sample.input.end());
        pair.full_sequence.insert(
            pair.full_sequence.end(), sample.target.begin(), sample.target.end());
        if (pair.full_sequence.size() < 2U) {
            throw std::invalid_argument(
                "build_causal_samples requires combined sequence length >= 2");
        }
        pair.prompt = sample.input;
        if (!sample.target.empty() && sample.target.front() == ai::kBosTokenId) {
            pair.prompt.push_back(ai::kBosTokenId);
        }
        if (pair.prompt.empty()) {
            throw std::invalid_argument("build_causal_samples requires non-empty prompt prefix");
        }
        pair.expected_completion = ai::models::extract_target_content(sample.target);
        pairs.push_back(std::move(pair));
    }
    return pairs;
}

TransformerEvalResult evaluate_encoder_decoder(EncoderDecoderTransformer& model,
                                               const ai::SequenceDataset& dataset,
                                               Eigen::Index batch_size,
                                               std::size_t max_decode_len) {
    if (dataset.empty()) {
        throw std::invalid_argument("evaluate_encoder_decoder dataset must not be empty");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("evaluate_encoder_decoder batch_size must be positive");
    }

    ai::TrainingModeGuard mode_guard(model, false);
    ai::NoGradGuard no_grad;
    ai::CrossEntropyLoss loss_fn(ai::Reduction::Sum, ai::kPadTokenId);

    const std::vector<std::size_t> indices = ai::models::make_indices(dataset.size());
    const auto bs = static_cast<std::size_t>(batch_size);
    double total_loss = 0.0;
    std::size_t total_tokens = 0;
    std::size_t exact_matches = 0;
    std::size_t total_samples = 0;

    for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
        const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
        const ai::PaddedBatch batch =
            dataset.get_batch(batch_idx, ai::kPadTokenId, ai::kPadTokenId);
        const ai::models::DecoderBatchTensors dec = ai::models::split_decoder_targets(batch);
        const std::size_t t_tgt = batch.target_padding_mask.dim(1);
        const ai::IntTensor dec_input_mask =
            batch.target_padding_mask.slice(1, 0, t_tgt - 1U).contiguous();

        const ai::Tensor logits =
            model.forward_seq2seq(batch.inputs, batch.padding_mask, dec.dec_inputs, dec_input_mask);
        total_loss += static_cast<double>(loss_fn.forward(logits, dec.dec_labels));
        total_tokens += ai::models::count_non_ignored_tokens(dec.dec_labels, ai::kPadTokenId);

        const auto preds = model.decode_greedy(
            batch.inputs, batch.padding_mask, max_decode_len, ai::kBosTokenId, ai::kEosTokenId);
        for (std::size_t b = 0; b < batch_idx.size(); ++b) {
            if (preds[b] == ai::models::extract_target_content(dataset.at(batch_idx[b]).target)) {
                ++exact_matches;
            }
        }
        total_samples += batch_idx.size();
    }

    const float mean_loss = (total_tokens > 0U)
                                ? static_cast<float>(total_loss / static_cast<double>(total_tokens))
                                : 0.0f;
    const float exact_match =
        static_cast<float>(static_cast<double>(exact_matches) / static_cast<double>(total_samples));
    return TransformerEvalResult{mean_loss, exact_match};
}

TransformerEvalResult evaluate_decoder_only(DecoderOnlyTransformer& model,
                                            const ai::SequenceDataset& dataset,
                                            Eigen::Index batch_size,
                                            std::size_t max_decode_len) {
    if (dataset.empty()) {
        throw std::invalid_argument("evaluate_decoder_only dataset must not be empty");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("evaluate_decoder_only batch_size must be positive");
    }

    const auto pairs = build_causal_samples(dataset);
    ai::TrainingModeGuard mode_guard(model, false);
    ai::NoGradGuard no_grad;
    ai::CrossEntropyLoss loss_fn(ai::Reduction::Sum, ai::kPadTokenId);

    const std::vector<std::size_t> indices = ai::models::make_indices(pairs.size());
    const auto bs = static_cast<std::size_t>(batch_size);
    double total_loss = 0.0;
    std::size_t total_tokens = 0;
    std::size_t exact_matches = 0;
    std::size_t total_samples = 0;

    for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
        const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
        const CausalBatchTensors batch = collate_causal_batch(pairs, batch_idx);

        const ai::Tensor logits = model.forward_tokens(batch.inputs, batch.input_mask, 0U);
        total_loss += static_cast<double>(loss_fn.forward(logits, batch.labels));
        total_tokens += ai::models::count_non_ignored_tokens(batch.labels, ai::kPadTokenId);

        std::vector<std::vector<std::int32_t>> prompts;
        prompts.reserve(batch_idx.size());
        for (const std::size_t idx : batch_idx) {
            prompts.push_back(pairs[idx].prompt);
        }
        const auto preds = model.decode_greedy(prompts, max_decode_len, ai::kEosTokenId);
        for (std::size_t b = 0; b < batch_idx.size(); ++b) {
            if (preds[b] == pairs[batch_idx[b]].expected_completion) {
                ++exact_matches;
            }
        }
        total_samples += batch_idx.size();
    }

    const float mean_loss = (total_tokens > 0U)
                                ? static_cast<float>(total_loss / static_cast<double>(total_tokens))
                                : 0.0f;
    const float exact_match =
        static_cast<float>(static_cast<double>(exact_matches) / static_cast<double>(total_samples));
    return TransformerEvalResult{mean_loss, exact_match};
}

TransformerTrainResult train_encoder_decoder(EncoderDecoderTransformer& model,
                                             ai::Optimizer& optimizer,
                                             const ai::SequenceDataset& train_dataset,
                                             const TransformerTrainOptions& options,
                                             ai::LRScheduler* scheduler,
                                             const ai::SequenceDataset* val_dataset,
                                             const ai::SequenceDataset* test_dataset,
                                             const TransformerEpochCallback& on_epoch) {
    validate_common_options(train_dataset, options, val_dataset, test_dataset);

    TransformerTrainResult result;
    result.best_loss = options.initial_best_loss;
    result.history.reserve(static_cast<std::size_t>(options.epochs));

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean, ai::kPadTokenId);
    const auto bs = static_cast<std::size_t>(options.batch_size);
    const auto& params = optimizer.parameters();

    for (int epoch = 1; epoch <= options.epochs; ++epoch) {
        const auto epoch_t0 = std::chrono::steady_clock::now();
        model.set_training(true);
        const int cumulative_epoch = options.start_epoch + epoch;
        const std::uint32_t epoch_seed_idx =
            static_cast<std::uint32_t>(options.start_epoch) + static_cast<std::uint32_t>(epoch);
        // Reset to identity before shuffling so resuming from epoch k matches continuous training.
        std::vector<std::size_t> indices = ai::models::make_indices(train_dataset.size());
        std::mt19937 epoch_rng(ai::models::derive_seed(options.seed, epoch_seed_idx));
        std::shuffle(indices.begin(), indices.end(), epoch_rng);

        double loss_sum = 0.0;
        std::size_t total_tokens = 0;
        double grad_norm_sum = 0.0;
        std::size_t finite_grad_batches = 0;
        std::size_t skipped_steps = 0;
        float last_lr = optimizer.lr();

        for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
            const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
            const ai::PaddedBatch batch =
                train_dataset.get_batch(batch_idx, ai::kPadTokenId, ai::kPadTokenId);
            const ai::models::DecoderBatchTensors dec = ai::models::split_decoder_targets(batch);
            const std::size_t t_tgt = batch.target_padding_mask.dim(1);
            const ai::IntTensor dec_input_mask =
                batch.target_padding_mask.slice(1, 0, t_tgt - 1U).contiguous();
            const std::size_t active_tokens =
                ai::models::count_non_ignored_tokens(dec.dec_labels, ai::kPadTokenId);

            optimizer.zero_grad();
            const ai::Tensor logits = model.forward_seq2seq(
                batch.inputs, batch.padding_mask, dec.dec_inputs, dec_input_mask);
            const float batch_loss = loss_fn.forward(logits, dec.dec_labels);
            model.backward_seq2seq(loss_fn.backward());

            bool apply_step = true;
            if (options.clip_norm.has_value()) {
                const double grad_norm = ai::clip_grad_norm(params, *options.clip_norm);
                if (std::isfinite(grad_norm)) {
                    grad_norm_sum += grad_norm;
                    ++finite_grad_batches;
                } else {
                    apply_step = false;
                    ++skipped_steps;
                }
            }
            if (apply_step) {
                last_lr = optimizer.lr();
                optimizer.step();
                if (scheduler != nullptr) {
                    scheduler->step();
                }
            }

            loss_sum += static_cast<double>(batch_loss) * static_cast<double>(active_tokens);
            total_tokens += active_tokens;
        }
        const auto train_t1 = std::chrono::steady_clock::now();
        const double train_seconds = std::chrono::duration<double>(train_t1 - epoch_t0).count();

        if (skipped_steps > 0U) {
            std::cerr << "Warning: epoch " << cumulative_epoch << " skipped " << skipped_steps
                      << " optimizer step(s) due to non-finite gradient norm.\n";
        }

        TransformerEpochMetrics metrics;
        metrics.epoch = cumulative_epoch;
        metrics.train_loss = (total_tokens > 0U)
                                 ? static_cast<float>(loss_sum / static_cast<double>(total_tokens))
                                 : 0.0f;
        metrics.grad_norm = (finite_grad_batches > 0U)
                                ? (grad_norm_sum / static_cast<double>(finite_grad_batches))
                                : 0.0;
        metrics.lr = last_lr;
        // Counts non-pad target tokens in encoder_decoder mode.
        metrics.tokens_per_sec = ai::models::compute_tok_per_sec(total_tokens, train_seconds);
        metrics.skipped_steps = skipped_steps;

        if (val_dataset != nullptr) {
            const TransformerEvalResult val = evaluate_encoder_decoder(
                model, *val_dataset, options.batch_size, options.max_decode_len);
            metrics.val_loss = val.loss;
            metrics.val_exact_match = val.exact_match;
        }
        const auto epoch_t1 = std::chrono::steady_clock::now();
        metrics.elapsed_seconds = std::chrono::duration<double>(epoch_t1 - epoch_t0).count();

        const float monitored = metrics.val_loss.value_or(metrics.train_loss);
        if (ai::models::maybe_save_best(model,
                                        optimizer,
                                        scheduler,
                                        options.save_checkpoint_path,
                                        monitored,
                                        result.best_loss,
                                        result.saved_checkpoint,
                                        [&](float best_loss) {
                                            return ai::models::build_epoch_checkpoint_metadata(
                                                options.checkpoint_metadata,
                                                metrics.epoch,
                                                best_loss,
                                                metrics.val_exact_match);
                                        })) {
            result.best_epoch = metrics.epoch;
        }
        result.history.push_back(metrics);
        if (on_epoch) {
            on_epoch(metrics);
        }
    }

    if (test_dataset != nullptr) {
        const TransformerEvalResult test = evaluate_encoder_decoder(
            model, *test_dataset, options.batch_size, options.max_decode_len);
        result.final_test_loss = test.loss;
        result.final_test_exact_match = test.exact_match;
    }
    return result;
}

TransformerTrainResult train_decoder_only(DecoderOnlyTransformer& model,
                                          ai::Optimizer& optimizer,
                                          const ai::SequenceDataset& train_dataset,
                                          const TransformerTrainOptions& options,
                                          ai::LRScheduler* scheduler,
                                          const ai::SequenceDataset* val_dataset,
                                          const ai::SequenceDataset* test_dataset,
                                          const TransformerEpochCallback& on_epoch) {
    validate_common_options(train_dataset, options, val_dataset, test_dataset);

    const auto train_pairs = build_causal_samples(train_dataset);
    TransformerTrainResult result;
    result.best_loss = options.initial_best_loss;
    result.history.reserve(static_cast<std::size_t>(options.epochs));

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean, ai::kPadTokenId);
    const auto bs = static_cast<std::size_t>(options.batch_size);
    const auto& params = optimizer.parameters();

    for (int epoch = 1; epoch <= options.epochs; ++epoch) {
        const auto epoch_t0 = std::chrono::steady_clock::now();
        model.set_training(true);
        const int cumulative_epoch = options.start_epoch + epoch;
        const std::uint32_t epoch_seed_idx =
            static_cast<std::uint32_t>(options.start_epoch) + static_cast<std::uint32_t>(epoch);
        // Reset to identity before shuffling so resuming from epoch k matches continuous training.
        std::vector<std::size_t> indices = ai::models::make_indices(train_pairs.size());
        std::mt19937 epoch_rng(ai::models::derive_seed(options.seed, epoch_seed_idx));
        std::shuffle(indices.begin(), indices.end(), epoch_rng);

        double loss_sum = 0.0;
        std::size_t total_tokens = 0;
        double grad_norm_sum = 0.0;
        std::size_t finite_grad_batches = 0;
        std::size_t skipped_steps = 0;
        float last_lr = optimizer.lr();

        for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
            const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
            const CausalBatchTensors batch = collate_causal_batch(train_pairs, batch_idx);
            const std::size_t active_tokens =
                ai::models::count_non_ignored_tokens(batch.labels, ai::kPadTokenId);

            optimizer.zero_grad();
            const ai::Tensor logits = model.forward_tokens(batch.inputs, batch.input_mask, 0U);
            const float batch_loss = loss_fn.forward(logits, batch.labels);
            model.backward_tokens(loss_fn.backward());

            bool apply_step = true;
            if (options.clip_norm.has_value()) {
                const double grad_norm = ai::clip_grad_norm(params, *options.clip_norm);
                if (std::isfinite(grad_norm)) {
                    grad_norm_sum += grad_norm;
                    ++finite_grad_batches;
                } else {
                    apply_step = false;
                    ++skipped_steps;
                }
            }
            if (apply_step) {
                last_lr = optimizer.lr();
                optimizer.step();
                if (scheduler != nullptr) {
                    scheduler->step();
                }
            }

            loss_sum += static_cast<double>(batch_loss) * static_cast<double>(active_tokens);
            total_tokens += active_tokens;
        }
        const auto train_t1 = std::chrono::steady_clock::now();
        const double train_seconds = std::chrono::duration<double>(train_t1 - epoch_t0).count();

        if (skipped_steps > 0U) {
            std::cerr << "Warning: epoch " << cumulative_epoch << " skipped " << skipped_steps
                      << " optimizer step(s) due to non-finite gradient norm.\n";
        }

        TransformerEpochMetrics metrics;
        metrics.epoch = cumulative_epoch;
        metrics.train_loss = (total_tokens > 0U)
                                 ? static_cast<float>(loss_sum / static_cast<double>(total_tokens))
                                 : 0.0f;
        metrics.grad_norm = (finite_grad_batches > 0U)
                                ? (grad_norm_sum / static_cast<double>(finite_grad_batches))
                                : 0.0;
        metrics.lr = last_lr;
        // Counts all non-pad shifted labels of packed `src + <eos> + <bos> + tgt + <eos>`.
        metrics.tokens_per_sec = ai::models::compute_tok_per_sec(total_tokens, train_seconds);
        metrics.skipped_steps = skipped_steps;

        if (val_dataset != nullptr) {
            const TransformerEvalResult val = evaluate_decoder_only(
                model, *val_dataset, options.batch_size, options.max_decode_len);
            metrics.val_loss = val.loss;
            metrics.val_exact_match = val.exact_match;
        }
        const auto epoch_t1 = std::chrono::steady_clock::now();
        metrics.elapsed_seconds = std::chrono::duration<double>(epoch_t1 - epoch_t0).count();

        const float monitored = metrics.val_loss.value_or(metrics.train_loss);
        if (ai::models::maybe_save_best(model,
                                        optimizer,
                                        scheduler,
                                        options.save_checkpoint_path,
                                        monitored,
                                        result.best_loss,
                                        result.saved_checkpoint,
                                        [&](float best_loss) {
                                            return ai::models::build_epoch_checkpoint_metadata(
                                                options.checkpoint_metadata,
                                                metrics.epoch,
                                                best_loss,
                                                metrics.val_exact_match);
                                        })) {
            result.best_epoch = metrics.epoch;
        }
        result.history.push_back(metrics);
        if (on_epoch) {
            on_epoch(metrics);
        }
    }

    if (test_dataset != nullptr) {
        const TransformerEvalResult test =
            evaluate_decoder_only(model, *test_dataset, options.batch_size, options.max_decode_len);
        result.final_test_loss = test.loss;
        result.final_test_exact_match = test.exact_match;
    }
    return result;
}

}  // namespace ai::transformer
