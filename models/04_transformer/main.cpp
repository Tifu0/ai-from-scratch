/**
 * @file main.cpp
 * @brief CLI entrypoint for Stage 4 (`ai_transformer`) Encoder-Decoder and Decoder-Only models.
 */

#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/serialization.hpp"
#include "checkpoint_utils.hpp"
#include "sequence_task_data.hpp"
#include "transformer_cli.hpp"
#include "transformer_model.hpp"
#include "transformer_trainer.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t kDefaultTrainSamples = 512U;
constexpr std::size_t kDefaultValSamples = 128U;
constexpr std::size_t kDefaultTestSamples = 128U;
constexpr std::size_t kDefaultMinLen = 2U;
constexpr std::size_t kDefaultMaxLen = 6U;
constexpr Eigen::Index kMinMaxSeqLen = 128;

ai::models::TaskSplits load_task_splits(const ai::transformer::CLIConfig& config) {
    if (config.task == ai::models::TaskType::File) {
        if (!config.data_file.has_value()) {
            throw std::logic_error("TaskType::File requires --data-file");
        }
        return ai::models::load_tsv_task_data(
            *config.data_file, ai::models::ModelMode::Seq2Seq, config.seed);
    }
    return ai::models::generate_task_data(config.task,
                                          ai::models::ModelMode::Seq2Seq,
                                          kDefaultTrainSamples,
                                          kDefaultValSamples,
                                          kDefaultTestSamples,
                                          config.seed,
                                          kDefaultMinLen,
                                          kDefaultMaxLen);
}

Eigen::Index compute_max_seq_len(const ai::models::TaskSplits& splits,
                                 ai::transformer::TransformerArch arch) {
    std::size_t max_len = 0;
    auto scan = [&](const ai::SequenceDataset& ds) {
        for (std::size_t i = 0; i < ds.size(); ++i) {
            const auto& sample = ds.at(i);
            if (arch == ai::transformer::TransformerArch::DecoderOnly) {
                max_len = std::max(max_len, sample.input.size() + sample.target.size());
            } else {
                max_len = std::max(max_len, std::max(sample.input.size(), sample.target.size()));
            }
        }
    };
    scan(splits.train);
    scan(splits.val);
    scan(splits.test);
    return std::max<Eigen::Index>(kMinMaxSeqLen, static_cast<Eigen::Index>(max_len + 4U));
}

ai::io::Metadata build_expected_metadata(const ai::transformer::CLIConfig& config,
                                         const ai::models::TaskSplits& splits) {
    const std::string vocab_str = std::to_string(splits.tokenizer.vocab_size());
    const Eigen::Index kv_heads = (config.n_kv_heads == 0) ? config.n_heads : config.n_kv_heads;
    return {
        {"arch", std::string(ai::transformer::to_string(config.arch))},
        {"task", std::string(ai::models::to_string(config.task))},
        {"norm", std::string(ai::transformer::to_string(config.norm))},
        {"pos", std::string(ai::transformer::to_string(config.pos))},
        {"ffn", std::string(ai::transformer::to_string(config.ffn))},
        {"layers", std::to_string(config.n_layers)},
        {"heads", std::to_string(config.n_heads)},
        {"kv_heads", std::to_string(kv_heads)},
        {"d_model", std::to_string(config.d_model)},
        {"d_ff", std::to_string(config.d_ff)},
        {"dropout", ai::models::format_float_roundtrip(config.dropout)},
        {"src_vocab_size", vocab_str},
        {"tgt_vocab_size", vocab_str},
        {"vocab_bytes_hex", ai::models::encode_vocab_bytes_hex(splits.tokenizer)},
    };
}

ai::transformer::TransformerConfig build_model_config(const ai::transformer::CLIConfig& config,
                                                      const ai::models::TaskSplits& splits) {
    const auto vocab_size = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());
    ai::transformer::TransformerConfig model_cfg;
    model_cfg.arch = config.arch;
    model_cfg.src_vocab_size = vocab_size;
    model_cfg.tgt_vocab_size =
        (config.arch == ai::transformer::TransformerArch::DecoderOnly) ? 0 : vocab_size;
    model_cfg.d_model = config.d_model;
    model_cfg.n_layers = config.n_layers;
    model_cfg.n_heads = config.n_heads;
    model_cfg.n_kv_heads = config.n_kv_heads;
    model_cfg.d_ff = config.d_ff;
    model_cfg.norm_type = config.norm;
    model_cfg.pos_type = config.pos;
    model_cfg.ffn_type = config.ffn;
    model_cfg.dropout = config.dropout;
    model_cfg.max_seq_len = compute_max_seq_len(splits, config.arch);
    model_cfg.seed = config.seed;
    return model_cfg;
}

void maybe_resume(const ai::transformer::CLIConfig& config,
                  ai::Module& model,
                  ai::Optimizer& optimizer,
                  ai::WarmupCosineLR& scheduler,
                  const ai::io::Metadata& expected_meta,
                  ai::transformer::TransformerTrainOptions& opts) {
    if (!config.resume_path.has_value()) {
        return;
    }
    ai::io::Metadata loaded;
    ai::io::load_checkpoint(*config.resume_path, model, &optimizer, &scheduler, &loaded);
    for (const auto& [key, value] : expected_meta) {
        (void)value;
        ai::models::require_metadata_match(loaded, expected_meta, key);
    }
    opts.start_epoch = ai::models::parse_metadata_epoch(loaded);
    opts.initial_best_loss = ai::models::parse_metadata_best_loss(loaded);
    if (config.lr_explicit) {
        std::cerr << "Warning: --lr specified with --resume is overridden by checkpoint optimizer "
                     "state.\n";
    }
    if (config.weight_decay_explicit) {
        std::cerr << "Warning: --weight-decay specified with --resume is overridden by checkpoint "
                     "optimizer state.\n";
    }
    if (config.warmup_steps.has_value()) {
        std::cerr << "Warning: --warmup-steps specified with --resume is overridden by checkpoint "
                     "scheduler state.\n";
    }
    if (scheduler.step_count() >= scheduler.total_steps()) {
        std::cerr << "Warning: restored WarmupCosineLR schedule has already reached total_steps ("
                  << scheduler.total_steps() << "); continuing at floor learning rate.\n";
    }
}

void print_model_header(ai::Module& model, const ai::transformer::TransformerConfig& cfg) {
    const Eigen::Index kv_heads = (cfg.n_kv_heads == 0) ? cfg.n_heads : cfg.n_kv_heads;
    std::cout << "Model: " << ai::transformer::to_string(cfg.arch)
              << " | params=" << ai::transformer::count_parameters(model)
              << " | norm=" << ai::transformer::to_string(cfg.norm_type)
              << " | pos=" << ai::transformer::to_string(cfg.pos_type)
              << " | ffn=" << ai::transformer::to_string(cfg.ffn_type)
              << " | layers=" << cfg.n_layers << " | heads=" << cfg.n_heads
              << " | kv_heads=" << kv_heads << " | d_model=" << cfg.d_model
              << " | d_ff=" << cfg.d_ff << "\n";
}

void print_epoch_metrics(const ai::transformer::TransformerEpochMetrics& m) {
    std::cout << std::fixed << std::setprecision(4) << "Epoch " << m.epoch
              << " | train_loss=" << m.train_loss;
    if (m.val_loss.has_value()) {
        std::cout << " | val_loss=" << *m.val_loss;
    }
    if (m.val_exact_match.has_value()) {
        std::cout << " | val_exact=" << *m.val_exact_match;
    }
    std::cout << " | grad_norm=" << std::setprecision(3) << m.grad_norm
              << " | lr=" << std::scientific << std::setprecision(2) << m.lr << std::fixed
              << std::setprecision(0) << " | " << m.tokens_per_sec << " tok/s"
              << " | " << std::setprecision(3) << m.elapsed_seconds << "s\n";
}

void print_sample_predictions_ed(ai::transformer::EncoderDecoderTransformer& model,
                                 const ai::models::TaskSplits& splits,
                                 std::size_t max_decode_len) {
    const std::size_t count = std::min<std::size_t>(3U, splits.test.size());
    if (count == 0U) {
        return;
    }
    std::vector<std::size_t> indices;
    indices.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        indices.push_back(i);
    }
    const ai::PaddedBatch batch = splits.test.get_batch(indices, ai::kPadTokenId, ai::kPadTokenId);
    const auto preds = model.decode_greedy(
        batch.inputs, batch.padding_mask, max_decode_len, ai::kBosTokenId, ai::kEosTokenId);
    std::cout << "Sample predictions:\n";
    for (std::size_t i = 0; i < count; ++i) {
        const auto& sample = splits.test.at(i);
        std::cout << "  " << splits.tokenizer.decode(sample.input, true) << " -> "
                  << splits.tokenizer.decode(preds[i], true) << " ["
                  << splits.tokenizer.decode(sample.target, true) << "]\n";
    }
}

void print_sample_predictions_dec(ai::transformer::DecoderOnlyTransformer& model,
                                  const ai::models::TaskSplits& splits,
                                  std::size_t max_decode_len) {
    const auto pairs = ai::transformer::build_causal_samples(splits.test);
    const std::size_t count = std::min<std::size_t>(3U, pairs.size());
    if (count == 0U) {
        return;
    }
    std::vector<std::vector<std::int32_t>> prompts;
    prompts.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        prompts.push_back(pairs[i].prompt);
    }
    const auto preds = model.decode_greedy(prompts, max_decode_len, ai::kEosTokenId);
    std::cout << "Sample predictions:\n";
    for (std::size_t i = 0; i < count; ++i) {
        const auto& sample = splits.test.at(i);
        std::cout << "  " << splits.tokenizer.decode(sample.input, true) << " -> "
                  << splits.tokenizer.decode(preds[i], true) << " ["
                  << splits.tokenizer.decode(sample.target, true) << "]\n";
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const ai::transformer::CLIConfig config = ai::transformer::parse_args(argc, argv);
        if (config.show_help) {
            const std::string_view prog =
                (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "ai_transformer";
            std::cout << ai::transformer::usage_text(prog);
            return 0;
        }

        const ai::models::TaskSplits splits = load_task_splits(config);
        const ai::io::Metadata expected_meta = build_expected_metadata(config, splits);
        const ai::transformer::TransformerConfig model_cfg = build_model_config(config, splits);

        const auto bs = static_cast<std::size_t>(config.batch_size);
        const std::size_t steps_per_epoch = (splits.train.size() + bs - 1U) / bs;
        const std::size_t total_steps = steps_per_epoch * static_cast<std::size_t>(config.epochs);
        const std::size_t warmup_steps =
            config.warmup_steps.value_or(std::max<std::size_t>(1U, total_steps / 10U));
        if (!config.resume_path.has_value() && warmup_steps > total_steps) {
            throw std::invalid_argument("--warmup-steps must be <= total training steps (" +
                                        std::to_string(total_steps) + ")");
        }
        const std::size_t init_total_steps = std::max(total_steps, warmup_steps);
        const float start_factor =
            (warmup_steps > 0U) ? (1.0f / static_cast<float>(warmup_steps)) : 0.0f;

        ai::transformer::TransformerTrainOptions opts;
        opts.epochs = config.epochs;
        opts.batch_size = config.batch_size;
        opts.seed = config.seed;
        opts.clip_norm = static_cast<double>(config.clip_norm);
        opts.max_decode_len = splits.max_target_len + 2U;
        opts.save_checkpoint_path = config.save_checkpoint_path;
        opts.checkpoint_metadata = expected_meta;

        const auto on_epoch = [&](const ai::transformer::TransformerEpochMetrics& m) {
            print_epoch_metrics(m);
        };

        if (config.arch == ai::transformer::TransformerArch::DecoderOnly) {
            ai::transformer::DecoderOnlyTransformer model(model_cfg);
            auto groups = ai::transformer::build_param_groups(model, config.weight_decay);
            ai::AdamW optimizer(ai::ParamGroups::from_vector(std::move(groups)),
                                config.lr,
                                0.9f,
                                0.999f,
                                1e-8f,
                                config.weight_decay);
            ai::WarmupCosineLR scheduler(
                optimizer, warmup_steps, init_total_steps, 0.0f, start_factor);
            maybe_resume(config, model, optimizer, scheduler, expected_meta, opts);
            print_model_header(model, model.config());

            const auto result = ai::transformer::train_decoder_only(model,
                                                                    optimizer,
                                                                    splits.train,
                                                                    opts,
                                                                    &scheduler,
                                                                    &splits.val,
                                                                    &splits.test,
                                                                    on_epoch);
            std::cout << std::fixed << std::setprecision(4)
                      << "Test | loss=" << result.final_test_loss.value_or(0.0f)
                      << " | exact=" << result.final_test_exact_match.value_or(0.0f) << "\n";
            if (result.saved_checkpoint && config.save_checkpoint_path.has_value()) {
                std::cout << "Saved best checkpoint (epoch " << result.best_epoch
                          << ", loss=" << result.best_loss << ") to "
                          << config.save_checkpoint_path->string() << "\n";
            }
            print_sample_predictions_dec(model, splits, opts.max_decode_len);
            return 0;
        }

        ai::transformer::EncoderDecoderTransformer model(model_cfg);
        auto groups = ai::transformer::build_param_groups(model, config.weight_decay);
        ai::AdamW optimizer(ai::ParamGroups::from_vector(std::move(groups)),
                            config.lr,
                            0.9f,
                            0.999f,
                            1e-8f,
                            config.weight_decay);
        ai::WarmupCosineLR scheduler(optimizer, warmup_steps, init_total_steps, 0.0f, start_factor);
        maybe_resume(config, model, optimizer, scheduler, expected_meta, opts);
        print_model_header(model, model.config());

        const auto result = ai::transformer::train_encoder_decoder(
            model, optimizer, splits.train, opts, &scheduler, &splits.val, &splits.test, on_epoch);
        std::cout << std::fixed << std::setprecision(4)
                  << "Test | loss=" << result.final_test_loss.value_or(0.0f)
                  << " | exact=" << result.final_test_exact_match.value_or(0.0f) << "\n";
        if (result.saved_checkpoint && config.save_checkpoint_path.has_value()) {
            std::cout << "Saved best checkpoint (epoch " << result.best_epoch
                      << ", loss=" << result.best_loss << ") to "
                      << config.save_checkpoint_path->string() << "\n";
        }
        print_sample_predictions_ed(model, splits, opts.max_decode_len);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
