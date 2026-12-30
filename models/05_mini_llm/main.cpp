/**
 * @file main.cpp
 * @brief CLI entrypoint for Stage 5 (`ai_llm`): tokenize, train, and streaming generate.
 */

#include "ai/bpe.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/serialization.hpp"
#include "ai/token_dataset.hpp"
#include "checkpoint_utils.hpp"
#include "cli_utils.hpp"
#include "llm_cli.hpp"
#include "llm_generate.hpp"
#include "llm_model.hpp"
#include "llm_trainer.hpp"
#include "trainer_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <shellapi.h>
#endif

namespace {

[[nodiscard]] std::string read_entire_corpus(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) {
        throw std::runtime_error("Corpus path refers to a directory: " + path.string());
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open corpus file: " + path.string());
    }
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("Failed to determine corpus file size: " + path.string());
    }
    const std::size_t size = static_cast<std::size_t>(end_pos);
    if (size == 0U) {
        throw std::invalid_argument("Corpus file is empty: " + path.string());
    }
    in.seekg(0, std::ios::beg);
    std::string text(size, '\0');
    in.read(text.data(), static_cast<std::streamsize>(size));
    if (!in) {
        throw std::runtime_error("Failed to read corpus file: " + path.string());
    }
    return text;
}

[[nodiscard]] std::string require_meta_key(const ai::io::Metadata& meta, const std::string& key) {
    const auto it = meta.find(key);
    if (it == meta.end()) {
        throw std::invalid_argument("Checkpoint metadata is missing required key '" + key + "'");
    }
    return it->second;
}

[[nodiscard]] std::size_t parse_metadata_step(const ai::io::Metadata& loaded) {
    const std::string text = require_meta_key(loaded, "step");
    const std::int64_t step = ai::models::parse_integer<std::int64_t>(text, "metadata step");
    if (step < 0) {
        throw std::invalid_argument("Checkpoint metadata 'step' must be >= 0");
    }
    return static_cast<std::size_t>(step);
}

[[nodiscard]] ai::io::Metadata build_model_metadata(const ai::llm::MiniLLMConfig& cfg,
                                                    const ai::BPETokenizer& tokenizer) {
    return {
        {"arch", "mini_llm"},
        {"vocab_size", std::to_string(cfg.vocab_size)},
        {"layers", std::to_string(cfg.n_layers)},
        {"heads", std::to_string(cfg.n_heads)},
        {"kv_heads", std::to_string(cfg.n_kv_heads)},
        {"d_model", std::to_string(cfg.d_model)},
        {"d_ff", std::to_string(cfg.d_ff)},
        {"seq_len", std::to_string(cfg.max_seq_len)},
        {"norm", std::string(ai::to_string(cfg.norm_type))},
        {"ffn", std::string(ai::to_string(cfg.ffn_type))},
        {"dropout", ai::models::format_float_roundtrip(cfg.dropout)},
        {"rope_base", ai::models::format_float_roundtrip(cfg.rope_base)},
        {"tie_weights", "true"},
        {"tokenizer_hash", ai::llm::compute_tokenizer_fingerprint(tokenizer)},
    };
}

[[nodiscard]] ai::io::Metadata build_dataset_metadata(const ai::llm::TrainConfig& cfg,
                                                      const ai::TokenDataset& full_tokens,
                                                      const ai::TokenDataset* external_val) {
    ai::io::Metadata meta{
        {"val_split",
         cfg.val_tokens_path.has_value() ? "external"
                                         : ai::models::format_float_roundtrip(cfg.val_split)},
        {"num_tokens", std::to_string(full_tokens.num_tokens())},
        {"dataset_crc32", ai::llm::compute_dataset_crc32(full_tokens.tokens())},
    };
    if (external_val != nullptr) {
        meta["val_num_tokens"] = std::to_string(external_val->num_tokens());
        meta["val_dataset_crc32"] = ai::llm::compute_dataset_crc32(external_val->tokens());
    }
    return meta;
}

void warn_if_regime_mismatch(const ai::io::Metadata& loaded,
                             const std::string& key,
                             const std::string& cli_value,
                             std::string_view flag_name) {
    const auto it = loaded.find(key);
    if (it == loaded.end()) {
        std::cerr << "Warning: resume checkpoint is missing metadata key '" << key
                  << "'; deterministic continuity cannot be verified for " << flag_name << ".\n";
        return;
    }
    if (it->second != cli_value) {
        std::cerr << "Warning: " << flag_name << " (" << cli_value << ") differs from checkpoint '"
                  << key << "' (" << it->second
                  << "); deterministic training continuity is broken.\n";
    }
}

[[nodiscard]] ai::llm::MiniLLMConfig model_config_from_metadata(const ai::io::Metadata& meta) {
    if (require_meta_key(meta, "arch") != "mini_llm") {
        throw std::invalid_argument("Checkpoint 'arch' metadata is not 'mini_llm'");
    }
    if (require_meta_key(meta, "tie_weights") != "true") {
        throw std::invalid_argument("Checkpoint 'tie_weights' metadata must be 'true'");
    }

    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size =
        ai::models::parse_positive_index(require_meta_key(meta, "vocab_size"), "vocab_size");
    const std::int64_t layers =
        ai::models::parse_integer<std::int64_t>(require_meta_key(meta, "layers"), "layers");
    if (layers <= 0) {
        throw std::invalid_argument("Checkpoint metadata 'layers' must be > 0");
    }
    cfg.n_layers = static_cast<std::size_t>(layers);
    cfg.n_heads = ai::models::parse_positive_index(require_meta_key(meta, "heads"), "heads");
    cfg.n_kv_heads =
        ai::models::parse_positive_index(require_meta_key(meta, "kv_heads"), "kv_heads");
    cfg.d_model = ai::models::parse_positive_index(require_meta_key(meta, "d_model"), "d_model");
    cfg.d_ff = ai::models::parse_positive_index(require_meta_key(meta, "d_ff"), "d_ff");
    cfg.max_seq_len =
        ai::models::parse_positive_index(require_meta_key(meta, "seq_len"), "seq_len");

    const std::string norm_s = require_meta_key(meta, "norm");
    if (norm_s == "rmsnorm") {
        cfg.norm_type = ai::NormType::RMSNorm;
    } else if (norm_s == "layernorm") {
        cfg.norm_type = ai::NormType::LayerNorm;
    } else {
        throw std::invalid_argument("Unsupported checkpoint metadata 'norm': " + norm_s);
    }

    const std::string ffn_s = require_meta_key(meta, "ffn");
    if (ffn_s == "swiglu") {
        cfg.ffn_type = ai::FFNType::SwiGLU;
    } else if (ffn_s == "gelu") {
        cfg.ffn_type = ai::FFNType::GELU;
    } else {
        throw std::invalid_argument("Unsupported checkpoint metadata 'ffn': " + ffn_s);
    }

    cfg.dropout = ai::models::parse_float(require_meta_key(meta, "dropout"), "dropout");
    cfg.rope_base = ai::models::parse_float(require_meta_key(meta, "rope_base"), "rope_base");
    ai::llm::validate_config(cfg);
    return cfg;
}

void print_step_metrics(const ai::llm::LLMStepMetrics& m) {
    std::cout << "step=" << m.step << "/" << m.total_steps << std::fixed << std::setprecision(4)
              << " | loss=" << m.loss << " | val_loss=";
    if (m.val_loss.has_value()) {
        std::cout << *m.val_loss;
    } else {
        std::cout << "n/a";
    }
    std::cout << " | ppl=" << std::setprecision(2) << m.perplexity << " | lr=" << std::scientific
              << std::setprecision(2) << m.lr << " | grad_norm=" << std::fixed
              << std::setprecision(3) << m.grad_norm << " | tok/s=" << std::setprecision(0)
              << m.tokens_per_sec;
    if (m.skipped) {
        std::cout << " [skipped]";
    }
    std::cout << "\n";
}

int run_tokenize(const ai::llm::TokenizeConfig& cfg) {
    const std::string corpus = read_entire_corpus(cfg.input_path);
    ai::BPETokenizer tokenizer;
    tokenizer.train(corpus, cfg.vocab_size, cfg.min_freq);
    const std::vector<std::int32_t> ids = tokenizer.encode(corpus, false, false);
    tokenizer.save(cfg.out_tokenizer_path);
    ai::TokenDataset::save_bin(cfg.out_tokens_path, ids, cfg.dtype);

    const double ratio =
        ids.empty() ? 0.0 : static_cast<double>(corpus.size()) / static_cast<double>(ids.size());
    std::cout << "Tokenized | input_bytes=" << corpus.size()
              << " | vocab_size=" << tokenizer.vocab_size()
              << " | merges=" << tokenizer.num_merges() << " | num_tokens=" << ids.size()
              << " | bytes_per_token=" << std::fixed << std::setprecision(2) << ratio
              << " | tokenizer=" << cfg.out_tokenizer_path.string()
              << " | tokens=" << cfg.out_tokens_path.string() << "\n";
    return 0;
}

int run_train(const ai::llm::TrainConfig& cfg) {
    const ai::BPETokenizer tokenizer = ai::BPETokenizer::load(cfg.tokenizer_path);
    const auto seq_len = static_cast<std::size_t>(cfg.seq_len);

    ai::TokenDataset full_tokens = ai::TokenDataset::from_bin(cfg.tokens_path, seq_len);
    std::optional<ai::TokenDataset> train_split_ds;
    std::optional<ai::TokenDataset> val_split_ds;
    const ai::TokenDataset* train_ds = &full_tokens;
    const ai::TokenDataset* val_ds = nullptr;

    if (cfg.val_tokens_path.has_value()) {
        val_split_ds.emplace(ai::TokenDataset::from_bin(*cfg.val_tokens_path, seq_len));
        val_ds = &(*val_split_ds);
    } else if (cfg.val_split > 0.0f) {
        ai::llm::TokenSplit split =
            ai::llm::split_tokens_contiguous(full_tokens.tokens(), seq_len, cfg.val_split);
        if (!split.val.empty()) {
            train_split_ds.emplace(std::move(split.train), seq_len);
            val_split_ds.emplace(std::move(split.val), seq_len);
            train_ds = &(*train_split_ds);
            val_ds = &(*val_split_ds);
        } else {
            std::cerr << "Warning: corpus too short for contiguous --val-split " << cfg.val_split
                      << " at seq_len=" << seq_len << "; proceeding without validation split.\n";
        }
    }

    ai::llm::MiniLLMConfig model_cfg;
    model_cfg.vocab_size = static_cast<Eigen::Index>(tokenizer.vocab_size());
    model_cfg.d_model = cfg.d_model;
    model_cfg.n_layers = cfg.n_layers;
    model_cfg.n_heads = cfg.n_heads;
    model_cfg.n_kv_heads = cfg.n_kv_heads;
    model_cfg.d_ff = cfg.d_ff;
    model_cfg.max_seq_len = cfg.seq_len;
    model_cfg.norm_type = cfg.norm_type;
    model_cfg.ffn_type = cfg.ffn_type;
    model_cfg.dropout = cfg.dropout;
    model_cfg.seed = cfg.seed;

    ai::llm::MiniLLM model(model_cfg);
    const ai::llm::MiniLLMConfig& resolved = model.config();
    const ai::io::Metadata expected_meta = build_model_metadata(resolved, tokenizer);
    const ai::io::Metadata expected_dataset_meta = build_dataset_metadata(
        cfg, full_tokens, cfg.val_tokens_path.has_value() ? val_ds : nullptr);
    ai::io::Metadata full_checkpoint_meta = expected_meta;
    for (const auto& [key, value] : expected_dataset_meta) {
        full_checkpoint_meta[key] = value;
    }
    full_checkpoint_meta["seed"] = std::to_string(cfg.seed);
    full_checkpoint_meta["batch_size"] = std::to_string(cfg.batch_size);
    full_checkpoint_meta["grad_accum_steps"] = std::to_string(cfg.grad_accum_steps);

    auto groups = ai::models::build_param_groups(model, cfg.weight_decay);
    ai::AdamW optimizer(ai::ParamGroups::from_vector(std::move(groups)),
                        cfg.lr,
                        0.9f,
                        0.999f,
                        1e-8f,
                        cfg.weight_decay);

    const std::size_t default_warmup =
        std::min(cfg.steps, std::max<std::size_t>(1U, cfg.steps / 10U));
    const std::size_t warmup_steps = cfg.warmup_steps.value_or(default_warmup);
    const std::size_t init_total_steps = std::max(cfg.steps, warmup_steps);
    const float min_lr = cfg.min_lr.value_or(0.1f * cfg.lr);
    const float start_factor =
        (warmup_steps > 0U) ? (1.0f / static_cast<float>(warmup_steps)) : 0.0f;
    ai::WarmupCosineLR scheduler(optimizer, warmup_steps, init_total_steps, min_lr, start_factor);

    ai::llm::LLMTrainOptions opts;
    opts.total_steps = cfg.steps;
    opts.stop_at_step = cfg.stop_at_step;
    opts.batch_size = cfg.batch_size;
    opts.grad_accum_steps = cfg.grad_accum_steps;
    opts.clip_norm = static_cast<double>(cfg.clip_norm);
    opts.log_every = cfg.log_every;
    opts.eval_every = cfg.eval_every;
    opts.eval_batches = cfg.eval_batches;
    opts.save_every = cfg.save_every;
    opts.seed = cfg.seed;
    opts.save_dir = cfg.save_dir;
    opts.checkpoint_metadata = full_checkpoint_meta;

    if (cfg.resume_path.has_value()) {
        ai::io::Metadata loaded;
        ai::io::load_checkpoint(*cfg.resume_path, model, &optimizer, &scheduler, &loaded);
        ai::models::require_all_metadata_match(loaded, expected_meta);
        ai::models::require_all_metadata_match(loaded, expected_dataset_meta);
        if (cfg.steps != scheduler.total_steps()) {
            throw std::invalid_argument(
                "--steps (" + std::to_string(cfg.steps) +
                ") does not match checkpoint WarmupCosineLR total_steps (" +
                std::to_string(scheduler.total_steps()) +
                "); pass matching --steps to preserve the cosine schedule.");
        }
        opts.start_step = parse_metadata_step(loaded);
        opts.initial_best_loss = ai::models::parse_metadata_best_loss(loaded);

        warn_if_regime_mismatch(loaded, "seed", std::to_string(cfg.seed), "--seed");
        warn_if_regime_mismatch(
            loaded, "batch_size", std::to_string(cfg.batch_size), "--batch-size");
        warn_if_regime_mismatch(
            loaded, "grad_accum_steps", std::to_string(cfg.grad_accum_steps), "--grad-accum");

        if (cfg.lr_explicit) {
            std::cerr << "Warning: --lr with --resume is overridden by checkpoint optimizer "
                         "state.\n";
        }
        if (cfg.min_lr_explicit) {
            std::cerr << "Warning: --min-lr with --resume is overridden by checkpoint scheduler "
                         "state.\n";
        }
        if (cfg.weight_decay_explicit) {
            std::cerr << "Warning: --weight-decay with --resume is overridden by checkpoint "
                         "optimizer state.\n";
        }
        if (cfg.warmup_steps.has_value()) {
            std::cerr << "Warning: --warmup-steps with --resume is overridden by checkpoint "
                         "scheduler state.\n";
        }
        if (opts.start_step >= cfg.steps) {
            std::cout << "Checkpoint already reached target steps (" << opts.start_step << "/"
                      << cfg.steps << "); nothing to do.\n";
            return 0;
        }
        if (cfg.stop_at_step.has_value() && opts.start_step >= *cfg.stop_at_step) {
            std::cout << "Checkpoint step (" << opts.start_step << ") already reached "
                      << "--stop-at-step (" << *cfg.stop_at_step << "); nothing to do.\n";
            return 0;
        }
    }

    std::cout << "MiniLLM | params=" << ai::models::count_parameters(model)
              << " | vocab=" << resolved.vocab_size << " | layers=" << resolved.n_layers
              << " | heads=" << resolved.n_heads << " | kv_heads=" << resolved.n_kv_heads
              << " | d_model=" << resolved.d_model << " | d_ff=" << resolved.d_ff
              << " | seq_len=" << resolved.max_seq_len
              << " | norm=" << ai::to_string(resolved.norm_type)
              << " | ffn=" << ai::to_string(resolved.ffn_type)
              << " | train_tokens=" << train_ds->num_tokens()
              << " | val_tokens=" << (val_ds != nullptr ? val_ds->num_tokens() : 0U) << "\n";

    const auto result =
        ai::llm::train_llm(model,
                           optimizer,
                           *train_ds,
                           opts,
                           &scheduler,
                           val_ds,
                           [](const ai::llm::LLMStepMetrics& m) { print_step_metrics(m); });

    if (result.saved_best) {
        std::cout << "Saved best checkpoint (step " << result.best_step << ", loss=" << std::fixed
                  << std::setprecision(4) << result.best_loss << ") to "
                  << (cfg.save_dir / "best.ckpt").string() << "\n";
    }
    if (result.saved_latest) {
        std::cout << "Saved latest checkpoint (step " << result.final_step << ") to "
                  << (cfg.save_dir / "latest.ckpt").string() << "\n";
    }
    if (result.skipped_steps > 0U) {
        std::cerr << "Warning: skipped " << result.skipped_steps
                  << " optimizer step(s) due to non-finite gradient norm.\n";
    }
    return 0;
}

int run_generate(const ai::llm::GenerateConfig& cfg) {
    const ai::BPETokenizer tokenizer = ai::BPETokenizer::load(cfg.tokenizer_path);
    const ai::io::Metadata meta = ai::io::read_checkpoint_metadata(cfg.checkpoint_path);
    const ai::llm::MiniLLMConfig model_cfg = model_config_from_metadata(meta);

    if (static_cast<std::size_t>(model_cfg.vocab_size) != tokenizer.vocab_size()) {
        throw std::invalid_argument("Checkpoint vocab_size (" +
                                    std::to_string(model_cfg.vocab_size) +
                                    ") does not match tokenizer vocab_size (" +
                                    std::to_string(tokenizer.vocab_size()) + ")");
    }
    const std::string expected_hash = ai::llm::compute_tokenizer_fingerprint(tokenizer);
    const std::string ckpt_hash = require_meta_key(meta, "tokenizer_hash");
    if (ckpt_hash != expected_hash) {
        throw std::invalid_argument("Checkpoint tokenizer_hash does not match provided tokenizer");
    }

    ai::llm::MiniLLM model(model_cfg);
    ai::io::load_checkpoint(cfg.checkpoint_path, model);

    // Defer printing cfg.prompt until generate_stream passes all pre-checks (sampling, <bos>,
    // prompt_ids.size() <= max_seq_len) so error exits leave stdout completely clean.
    ai::llm::Utf8StreamBuffer utf8_buf;
    bool prompt_printed = false;
    auto emit_prompt_once = [&]() {
        if (!prompt_printed) {
            prompt_printed = true;
            if (!cfg.prompt.empty()) {
                std::cout << cfg.prompt;
            }
        }
    };
    const ai::llm::GenerateResult result = ai::llm::generate_stream(
        model,
        tokenizer,
        cfg.prompt,
        cfg.max_new_tokens,
        cfg.sampling,
        cfg.seed,
        [&utf8_buf, &emit_prompt_once](std::int32_t, std::string_view piece) {
            const std::string ready = utf8_buf.push(piece);
            if (!ready.empty()) {
                emit_prompt_once();
                std::cout << ready << std::flush;
            }
        });
    const std::string tail = utf8_buf.flush();
    emit_prompt_once();
    if (!tail.empty()) {
        std::cout << tail;
    }
    std::cout << "\n" << std::flush;

    const double prefill_tps =
        (result.prefill_seconds > 0.0)
            ? (static_cast<double>(result.prompt_tokens) / result.prefill_seconds)
            : 0.0;
    const double decode_tps =
        (result.decode_seconds > 0.0)
            ? (static_cast<double>(result.generated_tokens) / result.decode_seconds)
            : 0.0;
    std::cerr << std::fixed << std::setprecision(1)
              << "[stats] prompt_tokens=" << result.prompt_tokens << " (" << prefill_tps
              << " tok/s)"
              << " | generated_tokens=" << result.generated_tokens << " (" << decode_tps
              << " tok/s)"
              << " | stopped="
              << (result.stopped_on_eos
                      ? "eos"
                      : (result.stopped_on_max_seq_len ? "max_seq_len" : "max_new_tokens"))
              << "\n";
    return 0;
}

#ifdef _WIN32
struct WideArgvGuard {
    int argc{0};
    LPWSTR* argv{nullptr};

    WideArgvGuard() {
        argv = ::CommandLineToArgvW(::GetCommandLineW(), &argc);
    }
    ~WideArgvGuard() {
        if (argv != nullptr) {
            ::LocalFree(argv);
        }
    }

    WideArgvGuard(const WideArgvGuard&) = delete;
    WideArgvGuard& operator=(const WideArgvGuard&) = delete;
    WideArgvGuard(WideArgvGuard&&) = delete;
    WideArgvGuard& operator=(WideArgvGuard&&) = delete;
};

[[nodiscard]] std::string wide_to_utf8(const wchar_t* wide) {
    if (wide == nullptr || wide[0] == L'\0') {
        return {};
    }
    const int needed = ::WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        throw std::invalid_argument("Failed to convert Windows CLI argument from UTF-16 to UTF-8");
    }
    std::string utf8(static_cast<std::size_t>(needed), '\0');
    const int written = ::WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, utf8.data(), needed, nullptr, nullptr);
    if (written != needed) {
        throw std::runtime_error(
            "Unexpected length while converting Windows CLI argument to UTF-8");
    }
    utf8.pop_back();
    return utf8;
}

void apply_wide_paths(int wargc, LPWSTR* wargv, ai::llm::CLIConfig& config) {
    if (config.subcommand == ai::llm::Subcommand::Help || wargv == nullptr) {
        return;
    }
    for (int i = 2; i < wargc; ++i) {
        const std::string flag = wide_to_utf8(wargv[i]);
        if (flag == "-h" || flag == "--help") {
            return;
        }
        if (i + 1 >= wargc || wargv[i + 1] == nullptr) {
            return;
        }
        ++i;
        const std::filesystem::path wide_val(wargv[i]);
        switch (config.subcommand) {
            case ai::llm::Subcommand::Help:
                return;
            case ai::llm::Subcommand::Tokenize:
                if (flag == "--input") {
                    config.tokenize.input_path = wide_val;
                } else if (flag == "--out-tokenizer") {
                    config.tokenize.out_tokenizer_path = wide_val;
                } else if (flag == "--out-tokens") {
                    config.tokenize.out_tokens_path = wide_val;
                }
                break;
            case ai::llm::Subcommand::Train:
                if (flag == "--tokens") {
                    config.train.tokens_path = wide_val;
                } else if (flag == "--tokenizer") {
                    config.train.tokenizer_path = wide_val;
                } else if (flag == "--val-tokens") {
                    config.train.val_tokens_path = wide_val;
                } else if (flag == "--save-dir") {
                    config.train.save_dir = wide_val;
                } else if (flag == "--resume") {
                    config.train.resume_path = wide_val;
                }
                break;
            case ai::llm::Subcommand::Generate:
                if (flag == "--checkpoint") {
                    config.generate.checkpoint_path = wide_val;
                } else if (flag == "--tokenizer") {
                    config.generate.tokenizer_path = wide_val;
                }
                break;
        }
    }
}
#endif

int dispatch_cli(const ai::llm::CLIConfig& config, std::string_view program_name) {
    switch (config.subcommand) {
        case ai::llm::Subcommand::Help:
            std::cout << ai::llm::usage_text(program_name);
            return 0;
        case ai::llm::Subcommand::Tokenize:
            return run_tokenize(config.tokenize);
        case ai::llm::Subcommand::Train:
            return run_train(config.train);
        case ai::llm::Subcommand::Generate:
            return run_generate(config.generate);
    }
    return 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
#ifdef _WIN32
        static_cast<void>(argc);
        static_cast<void>(argv);
        const WideArgvGuard wide_args;
        if (wide_args.argv == nullptr || wide_args.argc <= 0) {
            throw std::runtime_error("Failed to retrieve UTF-16 command line arguments on Windows");
        }
        std::vector<std::string> utf8_storage;
        utf8_storage.reserve(static_cast<std::size_t>(wide_args.argc));
        for (int i = 0; i < wide_args.argc; ++i) {
            utf8_storage.push_back(wide_to_utf8(wide_args.argv[i]));
        }
        std::vector<char*> utf8_argv;
        utf8_argv.reserve(utf8_storage.size() + 1U);
        for (std::string& entry : utf8_storage) {
            utf8_argv.push_back(entry.data());
        }
        utf8_argv.push_back(nullptr);
        ai::llm::CLIConfig config = ai::llm::parse_args(wide_args.argc, utf8_argv.data());
        apply_wide_paths(wide_args.argc, wide_args.argv, config);
        const std::string_view prog = (!utf8_storage.empty() && !utf8_storage[0].empty())
                                          ? std::string_view(utf8_storage[0])
                                          : std::string_view("ai_llm");
        return dispatch_cli(config, prog);
#else
        const ai::llm::CLIConfig config = ai::llm::parse_args(argc, argv);
        const std::string_view prog =
            (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "ai_llm";
        return dispatch_cli(config, prog);
#endif
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
