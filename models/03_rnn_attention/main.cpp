#include "ai/optimizers.hpp"
#include "ai/serialization.hpp"
#include "rnn_cli.hpp"
#include "rnn_data.hpp"
#include "rnn_model.hpp"
#include "rnn_trainer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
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

void require_metadata_match(const ai::io::Metadata& loaded,
                            const ai::io::Metadata& expected,
                            const std::string& key) {
    const auto it = loaded.find(key);
    if (it == loaded.end()) {
        throw std::invalid_argument("Resume checkpoint is missing required metadata key '" + key +
                                    "'");
    }
    const std::string& want = expected.at(key);
    if (it->second != want) {
        throw std::invalid_argument("Resume checkpoint metadata mismatch for '" + key +
                                    "' (checkpoint='" + it->second + "', cli='" + want + "')");
    }
}

int parse_metadata_epoch(const ai::io::Metadata& loaded) {
    const auto it = loaded.find("epoch");
    if (it == loaded.end()) {
        throw std::invalid_argument("Resume checkpoint is missing required metadata key 'epoch'");
    }
    int epoch = 0;
    const std::string_view sv(it->second);
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), epoch);
    if (ec != std::errc{} || ptr != sv.data() + sv.size() || epoch < 0) {
        throw std::invalid_argument("Resume checkpoint contains invalid 'epoch' metadata: '" +
                                    it->second + "'");
    }
    return epoch;
}

float parse_metadata_best_loss(const ai::io::Metadata& loaded) {
    const auto it = loaded.find("best_loss");
    if (it == loaded.end()) {
        return std::numeric_limits<float>::infinity();
    }
    float value = std::numeric_limits<float>::infinity();
    const std::string_view sv(it->second);
    const auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), value, std::chars_format::general);
    const bool valid_subnormal =
        (ec == std::errc::result_out_of_range && value != 0.0f && std::isfinite(value));
    if ((ec != std::errc{} && !valid_subnormal) || ptr != sv.data() + sv.size() ||
        std::isnan(value) || value == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("Resume checkpoint contains invalid 'best_loss' metadata: '" +
                                    it->second + "'");
    }
    return value;
}

ai::io::Metadata build_expected_metadata(const ai::rnn::CLIConfig& config,
                                         const ai::rnn::TaskSplits& splits) {
    const std::string vocab_str = std::to_string(splits.tokenizer.vocab_size());
    ai::io::Metadata meta = {
        {"mode", std::string(ai::rnn::to_string(config.mode))},
        {"task", std::string(ai::rnn::to_string(config.task))},
        {"cell", std::string(ai::rnn::to_string(config.cell))},
        {"attention", std::string(ai::rnn::to_string(config.attention))},
        {"bidirectional", config.bidirectional ? "true" : "false"},
        {"hidden", std::to_string(config.hidden_size)},
        {"embed_dim", std::to_string(config.embed_dim)},
        {"src_vocab_size", vocab_str},
        {"tgt_vocab_size", vocab_str},
        {"vocab_bytes_hex", ai::rnn::encode_vocab_bytes_hex(splits.tokenizer)},
    };
    if (config.mode == ai::rnn::ModelMode::Classify) {
        meta["num_classes"] = std::to_string(splits.num_classes);
    }
    return meta;
}

ai::rnn::TaskSplits load_task_splits(const ai::rnn::CLIConfig& config) {
    if (config.task == ai::rnn::TaskType::File) {
        if (!config.data_file.has_value()) {
            throw std::logic_error("TaskType::File requires --data-file");
        }
        return ai::rnn::load_tsv_task_data(*config.data_file, config.mode, config.seed);
    }
    return ai::rnn::generate_task_data(config.task,
                                       config.mode,
                                       kDefaultTrainSamples,
                                       kDefaultValSamples,
                                       kDefaultTestSamples,
                                       config.seed,
                                       kDefaultMinLen,
                                       kDefaultMaxLen);
}

void maybe_resume(const ai::rnn::CLIConfig& config,
                  ai::Module& model,
                  ai::Optimizer& optimizer,
                  const ai::io::Metadata& expected_meta,
                  ai::rnn::RNNTrainOptions& opts) {
    if (!config.resume_path.has_value()) {
        return;
    }
    ai::io::Metadata loaded;
    ai::io::load_checkpoint(*config.resume_path, model, &optimizer, nullptr, &loaded);
    for (const auto& [key, value] : expected_meta) {
        (void)value;
        require_metadata_match(loaded, expected_meta, key);
    }
    opts.start_epoch = parse_metadata_epoch(loaded);
    opts.initial_best_loss = parse_metadata_best_loss(loaded);
    if (config.lr_explicit) {
        std::cerr << "Warning: --lr specified with --resume is overridden by checkpoint optimizer "
                     "state.\n";
    }
}

void print_epoch_metrics(const ai::rnn::RNNEpochMetrics& m, ai::rnn::ModelMode mode) {
    const std::string_view metric_label =
        (mode == ai::rnn::ModelMode::Classify) ? "val_acc=" : "val_exact=";
    std::cout << std::fixed << std::setprecision(4) << "Epoch " << m.epoch
              << " | train_loss=" << m.train_loss;
    if (m.val_loss.has_value()) {
        std::cout << " | val_loss=" << *m.val_loss;
    }
    if (m.val_metric.has_value()) {
        std::cout << " | " << metric_label << *m.val_metric;
    }
    std::cout << " | grad_norm=" << std::setprecision(3) << m.grad_norm
              << " | lr=" << std::scientific << std::setprecision(2) << m.lr << std::fixed
              << std::setprecision(3) << " | " << m.elapsed_seconds << "s\n";
}

void print_sample_predictions(ai::rnn::Seq2Seq& model,
                              const ai::rnn::TaskSplits& splits,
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
        const std::string src = splits.tokenizer.decode(sample.input, true);
        const std::string tgt = splits.tokenizer.decode(sample.target, true);
        const std::string pred = splits.tokenizer.decode(preds[i], true);
        std::cout << "  " << src << " -> " << pred << " [" << tgt << "]\n";
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const ai::rnn::CLIConfig config = ai::rnn::parse_args(argc, argv);
        if (config.show_help) {
            const std::string_view prog =
                (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "ai_rnn";
            std::cout << ai::rnn::usage_text(prog);
            return 0;
        }

        const ai::rnn::TaskSplits splits = load_task_splits(config);

        const ai::io::Metadata expected_meta = build_expected_metadata(config, splits);
        const auto vocab_size = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());

        ai::rnn::RNNTrainOptions opts;
        opts.epochs = config.epochs;
        opts.batch_size = config.batch_size;
        opts.seed = config.seed;
        opts.teacher_forcing = config.teacher_forcing;
        opts.clip_norm = static_cast<double>(config.clip_norm);
        opts.max_decode_len =
            (config.mode == ai::rnn::ModelMode::Seq2Seq) ? (splits.max_target_len + 2U) : 0U;
        opts.save_checkpoint_path = config.save_checkpoint_path;
        opts.checkpoint_metadata = expected_meta;

        const auto on_epoch = [&](const ai::rnn::RNNEpochMetrics& m) {
            print_epoch_metrics(m, config.mode);
        };

        if (config.mode == ai::rnn::ModelMode::Classify) {
            ai::rnn::ClassifierConfig model_cfg;
            model_cfg.vocab_size = vocab_size;
            model_cfg.embed_dim = config.embed_dim;
            model_cfg.hidden_size = config.hidden_size;
            model_cfg.num_classes = splits.num_classes;
            model_cfg.cell = config.cell;
            model_cfg.bidirectional = config.bidirectional;
            model_cfg.seed = config.seed;

            ai::rnn::SequenceClassifier model(model_cfg);
            ai::AdamW optimizer(model.parameters(), config.lr);
            maybe_resume(config, model, optimizer, expected_meta, opts);

            const auto result = ai::rnn::train_classifier(
                model, optimizer, splits.train, opts, &splits.val, &splits.test, on_epoch);
            std::cout << std::fixed << std::setprecision(4)
                      << "Test | loss=" << result.final_test_loss.value_or(0.0f)
                      << " | acc=" << result.final_test_metric.value_or(0.0f) << "\n";
            if (result.saved_checkpoint && config.save_checkpoint_path.has_value()) {
                std::cout << "Saved best checkpoint (epoch " << result.best_epoch
                          << ", loss=" << result.best_loss << ") to "
                          << config.save_checkpoint_path->string() << "\n";
            }
            return 0;
        }

        ai::rnn::Seq2SeqConfig model_cfg;
        model_cfg.src_vocab_size = vocab_size;
        model_cfg.tgt_vocab_size = vocab_size;
        model_cfg.embed_dim = config.embed_dim;
        model_cfg.hidden_size = config.hidden_size;
        model_cfg.cell = config.cell;
        model_cfg.attention = config.attention;
        model_cfg.bidirectional = config.bidirectional;
        model_cfg.seed = config.seed;

        ai::rnn::Seq2Seq model(model_cfg);
        ai::AdamW optimizer(model.parameters(), config.lr);
        maybe_resume(config, model, optimizer, expected_meta, opts);

        const auto result = ai::rnn::train_seq2seq(
            model, optimizer, splits.train, opts, &splits.val, &splits.test, on_epoch);
        std::cout << std::fixed << std::setprecision(4)
                  << "Test | loss=" << result.final_test_loss.value_or(0.0f)
                  << " | exact=" << result.final_test_metric.value_or(0.0f) << "\n";
        if (result.saved_checkpoint && config.save_checkpoint_path.has_value()) {
            std::cout << "Saved best checkpoint (epoch " << result.best_epoch
                      << ", loss=" << result.best_loss << ") to "
                      << config.save_checkpoint_path->string() << "\n";
        }
        print_sample_predictions(model, splits, opts.max_decode_len);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
