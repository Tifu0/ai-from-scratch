#include "rnn_trainer.hpp"

#include "ai/losses.hpp"
#include "ai/metrics.hpp"
#include "ai/module.hpp"
#include "ai/sequence_data.hpp"
#include "ai/serialization.hpp"
#include "ai/tokenizer.hpp"
#include "checkpoint_utils.hpp"
#include "rnn_data.hpp"
#include "seed_utils.hpp"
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

namespace ai::rnn {

namespace {

void validate_common_options(const ai::SequenceDataset& train_dataset,
                             const RNNTrainOptions& options,
                             const ai::SequenceDataset* val_dataset,
                             const ai::SequenceDataset* test_dataset,
                             bool check_teacher_forcing) {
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
        throw std::invalid_argument("RNNTrainOptions::epochs must be positive");
    }
    if (options.batch_size <= 0) {
        throw std::invalid_argument("RNNTrainOptions::batch_size must be positive");
    }
    if (options.start_epoch < 0) {
        throw std::invalid_argument("RNNTrainOptions::start_epoch must be non-negative");
    }
    if (options.start_epoch > std::numeric_limits<int>::max() - options.epochs) {
        throw std::invalid_argument("RNNTrainOptions::start_epoch + epochs overflows int");
    }
    if (std::isnan(options.initial_best_loss) ||
        options.initial_best_loss == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument(
            "RNNTrainOptions::initial_best_loss must be +infinity or finite");
    }
    if (options.clip_norm.has_value() &&
        (!std::isfinite(*options.clip_norm) || *options.clip_norm <= 0.0)) {
        throw std::invalid_argument("RNNTrainOptions::clip_norm must be finite and positive");
    }
    if (check_teacher_forcing &&
        (!std::isfinite(options.teacher_forcing) || options.teacher_forcing < 0.0f ||
         options.teacher_forcing > 1.0f)) {
        throw std::invalid_argument("RNNTrainOptions::teacher_forcing must be in [0.0, 1.0]");
    }
    if (options.save_checkpoint_path.has_value() && options.save_checkpoint_path->empty()) {
        throw std::invalid_argument(
            "RNNTrainOptions::save_checkpoint_path must not be empty when specified");
    }
}

ai::IntTensor make_classifier_targets(const ai::PaddedBatch& batch) {
    const std::size_t B = batch.target_lengths.size();
    ai::IntTensor labels(ai::TensorShape({B}));
    std::int32_t* dst = labels.data();
    for (std::size_t b = 0; b < B; ++b) {
        if (batch.target_lengths[b] != 1U) {
            throw std::invalid_argument(
                "Classifier target sample must contain exactly 1 class index");
        }
        const std::size_t stride = batch.targets.dim(1);
        dst[b] = batch.targets.data()[b * stride];
    }
    return labels;
}

}  // namespace

RNNEvalResult evaluate_classifier(SequenceClassifier& model,
                                  const ai::SequenceDataset& dataset,
                                  Eigen::Index batch_size) {
    if (dataset.empty()) {
        throw std::invalid_argument("evaluate_classifier dataset must not be empty");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("evaluate_classifier batch_size must be positive");
    }

    ai::TrainingModeGuard mode_guard(model, false);
    ai::NoGradGuard no_grad;
    ai::CrossEntropyLoss loss_fn(ai::Reduction::Sum);

    const std::vector<std::size_t> indices = ai::models::make_indices(dataset.size());
    const std::size_t bs = static_cast<std::size_t>(batch_size);
    double total_loss = 0.0;
    std::size_t total_correct = 0;
    std::size_t total_samples = 0;

    for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
        const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
        const ai::PaddedBatch batch =
            dataset.get_batch(batch_idx, ai::kPadTokenId, ai::kPadTokenId);
        const ai::IntTensor labels = make_classifier_targets(batch);
        const ai::Tensor logits = model.forward_tokens(batch.inputs, batch.input_lengths);
        total_loss += static_cast<double>(loss_fn.forward(logits, labels));
        total_correct += static_cast<std::size_t>(ai::count_correct(logits, labels));
        total_samples += batch_idx.size();
    }

    const double inv_n = 1.0 / static_cast<double>(total_samples);
    return RNNEvalResult{
        static_cast<float>(total_loss * inv_n),
        static_cast<float>(static_cast<double>(total_correct) * inv_n),
    };
}

RNNEvalResult evaluate_seq2seq(Seq2Seq& model,
                               const ai::SequenceDataset& dataset,
                               Eigen::Index batch_size,
                               std::size_t max_decode_len) {
    if (dataset.empty()) {
        throw std::invalid_argument("evaluate_seq2seq dataset must not be empty");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("evaluate_seq2seq batch_size must be positive");
    }

    ai::TrainingModeGuard mode_guard(model, false);
    ai::NoGradGuard no_grad;
    ai::CrossEntropyLoss loss_fn(ai::Reduction::Sum, ai::kPadTokenId);

    const std::vector<std::size_t> indices = ai::models::make_indices(dataset.size());
    const std::size_t bs = static_cast<std::size_t>(batch_size);
    double total_loss = 0.0;
    std::size_t total_tokens = 0;
    std::size_t exact_matches = 0;
    std::size_t total_samples = 0;

    for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
        const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
        const ai::PaddedBatch batch =
            dataset.get_batch(batch_idx, ai::kPadTokenId, ai::kPadTokenId);
        const DecoderBatchTensors dec = split_decoder_targets(batch);

        // val_loss strictly uses teacher forcing 1.0f.
        const Seq2SeqOutput out =
            model.forward_seq2seq(batch.inputs, batch.padding_mask, dec.dec_inputs, 1.0f, nullptr);
        total_loss += static_cast<double>(loss_fn.forward(out.logits, dec.dec_labels));
        total_tokens += ai::models::count_non_ignored_tokens(dec.dec_labels, ai::kPadTokenId);

        // exact_match strictly uses autoregressive decode_greedy (excluding <bos> and <eos>).
        const auto preds = model.decode_greedy(
            batch.inputs, batch.padding_mask, max_decode_len, ai::kBosTokenId, ai::kEosTokenId);
        for (std::size_t b = 0; b < batch_idx.size(); ++b) {
            const auto expected =
                ai::models::extract_target_content(dataset.at(batch_idx[b]).target);
            if (preds[b] == expected) {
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
    return RNNEvalResult{mean_loss, exact_match};
}

RNNTrainResult train_classifier(SequenceClassifier& model,
                                ai::Optimizer& optimizer,
                                const ai::SequenceDataset& train_dataset,
                                const RNNTrainOptions& options,
                                const ai::SequenceDataset* val_dataset,
                                const ai::SequenceDataset* test_dataset,
                                const RNNEpochCallback& on_epoch) {
    validate_common_options(train_dataset, options, val_dataset, test_dataset, false);

    RNNTrainResult result;
    result.best_loss = options.initial_best_loss;
    result.history.reserve(static_cast<std::size_t>(options.epochs));

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
    const std::size_t bs = static_cast<std::size_t>(options.batch_size);
    const auto& params = optimizer.parameters();

    for (int epoch = 1; epoch <= options.epochs; ++epoch) {
        const auto t0 = std::chrono::steady_clock::now();
        model.set_training(true);
        const int cumulative_epoch = options.start_epoch + epoch;
        const std::uint32_t epoch_seed_idx =
            static_cast<std::uint32_t>(options.start_epoch) + static_cast<std::uint32_t>(epoch);
        // Reset to identity before shuffling so resuming from epoch k matches continuous training.
        std::vector<std::size_t> indices = ai::models::make_indices(train_dataset.size());
        std::mt19937 epoch_rng(ai::models::derive_seed(options.seed, epoch_seed_idx));
        std::shuffle(indices.begin(), indices.end(), epoch_rng);

        double loss_sum = 0.0;
        std::size_t total_samples = 0;
        std::size_t total_tokens = 0;
        double grad_norm_sum = 0.0;
        std::size_t finite_grad_batches = 0;
        std::size_t skipped_steps = 0;
        float last_lr = optimizer.lr();

        for (std::size_t offset = 0; offset < indices.size(); offset += bs) {
            const auto batch_idx = ai::models::slice_batch_indices(indices, offset, bs);
            const ai::PaddedBatch batch =
                train_dataset.get_batch(batch_idx, ai::kPadTokenId, ai::kPadTokenId);
            const ai::IntTensor labels = make_classifier_targets(batch);
            const std::size_t active_tokens =
                ai::models::count_non_ignored_tokens(batch.inputs, ai::kPadTokenId);

            optimizer.zero_grad();
            const ai::Tensor logits = model.forward_tokens(batch.inputs, batch.input_lengths);
            const float batch_loss = loss_fn.forward(logits, labels);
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
            }

            loss_sum += static_cast<double>(batch_loss) * static_cast<double>(batch_idx.size());
            total_samples += batch_idx.size();
            total_tokens += active_tokens;
        }
        const auto train_t1 = std::chrono::steady_clock::now();
        const double train_seconds = std::chrono::duration<double>(train_t1 - t0).count();

        if (skipped_steps > 0U) {
            std::cerr << "Warning: epoch " << cumulative_epoch << " skipped " << skipped_steps
                      << " optimizer step(s) due to non-finite gradient norm.\n";
        }

        RNNEpochMetrics metrics;
        metrics.epoch = cumulative_epoch;
        metrics.train_loss = static_cast<float>(loss_sum / static_cast<double>(total_samples));
        metrics.grad_norm = (finite_grad_batches > 0U)
                                ? (grad_norm_sum / static_cast<double>(finite_grad_batches))
                                : 0.0;
        metrics.lr = last_lr;
        metrics.tokens_per_sec = ai::models::compute_tok_per_sec(total_tokens, train_seconds);
        metrics.skipped_steps = skipped_steps;

        if (val_dataset != nullptr) {
            const RNNEvalResult val = evaluate_classifier(model, *val_dataset, options.batch_size);
            metrics.val_loss = val.loss;
            metrics.val_metric = val.metric;
        }
        const auto t1 = std::chrono::steady_clock::now();
        metrics.elapsed_seconds = std::chrono::duration<double>(t1 - t0).count();

        const float monitored = metrics.val_loss.value_or(metrics.train_loss);
        if (ai::models::maybe_save_best(
                model,
                optimizer,
                nullptr,
                options.save_checkpoint_path,
                monitored,
                result.best_loss,
                result.saved_checkpoint,
                [&](float best_loss) {
                    return ai::models::build_epoch_checkpoint_metadata(
                        options.checkpoint_metadata, metrics.epoch, best_loss, metrics.val_metric);
                })) {
            result.best_epoch = metrics.epoch;
        }
        result.history.push_back(metrics);
        if (on_epoch) {
            on_epoch(metrics);
        }
    }

    if (test_dataset != nullptr) {
        const RNNEvalResult test = evaluate_classifier(model, *test_dataset, options.batch_size);
        result.final_test_loss = test.loss;
        result.final_test_metric = test.metric;
    }
    return result;
}

RNNTrainResult train_seq2seq(Seq2Seq& model,
                             ai::Optimizer& optimizer,
                             const ai::SequenceDataset& train_dataset,
                             const RNNTrainOptions& options,
                             const ai::SequenceDataset* val_dataset,
                             const ai::SequenceDataset* test_dataset,
                             const RNNEpochCallback& on_epoch) {
    validate_common_options(train_dataset, options, val_dataset, test_dataset, true);

    RNNTrainResult result;
    result.best_loss = options.initial_best_loss;
    result.history.reserve(static_cast<std::size_t>(options.epochs));

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean, ai::kPadTokenId);
    std::mt19937 tf_rng(ai::models::splitmix32(options.seed ^ 0x5A5A5A5AU));
    const std::size_t bs = static_cast<std::size_t>(options.batch_size);
    const auto& params = optimizer.parameters();
    const bool need_tf_rng = (options.teacher_forcing > 0.0f && options.teacher_forcing < 1.0f);

    for (int epoch = 1; epoch <= options.epochs; ++epoch) {
        const auto t0 = std::chrono::steady_clock::now();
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
            const DecoderBatchTensors dec = split_decoder_targets(batch);
            const std::size_t active_tokens =
                ai::models::count_non_ignored_tokens(dec.dec_labels, ai::kPadTokenId);

            optimizer.zero_grad();
            const Seq2SeqOutput out = model.forward_seq2seq(batch.inputs,
                                                            batch.padding_mask,
                                                            dec.dec_inputs,
                                                            options.teacher_forcing,
                                                            need_tf_rng ? &tf_rng : nullptr);
            const float batch_loss = loss_fn.forward(out.logits, dec.dec_labels);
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
            }

            loss_sum += static_cast<double>(batch_loss) * static_cast<double>(active_tokens);
            total_tokens += active_tokens;
        }
        const auto train_t1 = std::chrono::steady_clock::now();
        const double train_seconds = std::chrono::duration<double>(train_t1 - t0).count();

        if (skipped_steps > 0U) {
            std::cerr << "Warning: epoch " << cumulative_epoch << " skipped " << skipped_steps
                      << " optimizer step(s) due to non-finite gradient norm.\n";
        }

        RNNEpochMetrics metrics;
        metrics.epoch = cumulative_epoch;
        metrics.train_loss = (total_tokens > 0U)
                                 ? static_cast<float>(loss_sum / static_cast<double>(total_tokens))
                                 : 0.0f;
        metrics.grad_norm = (finite_grad_batches > 0U)
                                ? (grad_norm_sum / static_cast<double>(finite_grad_batches))
                                : 0.0;
        metrics.lr = last_lr;
        metrics.tokens_per_sec = ai::models::compute_tok_per_sec(total_tokens, train_seconds);
        metrics.skipped_steps = skipped_steps;

        if (val_dataset != nullptr) {
            const RNNEvalResult val =
                evaluate_seq2seq(model, *val_dataset, options.batch_size, options.max_decode_len);
            metrics.val_loss = val.loss;
            metrics.val_metric = val.metric;
        }
        const auto t1 = std::chrono::steady_clock::now();
        metrics.elapsed_seconds = std::chrono::duration<double>(t1 - t0).count();

        const float monitored = metrics.val_loss.value_or(metrics.train_loss);
        if (ai::models::maybe_save_best(
                model,
                optimizer,
                nullptr,
                options.save_checkpoint_path,
                monitored,
                result.best_loss,
                result.saved_checkpoint,
                [&](float best_loss) {
                    return ai::models::build_epoch_checkpoint_metadata(
                        options.checkpoint_metadata, metrics.epoch, best_loss, metrics.val_metric);
                })) {
            result.best_epoch = metrics.epoch;
        }
        result.history.push_back(metrics);
        if (on_epoch) {
            on_epoch(metrics);
        }
    }

    if (test_dataset != nullptr) {
        const RNNEvalResult test =
            evaluate_seq2seq(model, *test_dataset, options.batch_size, options.max_decode_len);
        result.final_test_loss = test.loss;
        result.final_test_metric = test.metric;
    }
    return result;
}

}  // namespace ai::rnn
