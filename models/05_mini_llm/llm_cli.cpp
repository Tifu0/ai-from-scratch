/**
 * @file llm_cli.cpp
 * @brief Strict subcommand CLI parser, usage text, and tokenizer fingerprint for `ai_llm`.
 */

#include "llm_cli.hpp"
#include "cli_utils.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ai::llm {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

constexpr std::array<std::uint32_t, 256> make_crc32_table() noexcept {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0U; i < 256U; ++i) {
        std::uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            if ((c & 1U) != 0U) {
                c = 0xEDB88320U ^ (c >> 1U);
            } else {
                c >>= 1U;
            }
        }
        table[i] = c;
    }
    return table;
}

constexpr auto kCrc32Table = make_crc32_table();

void fnv1a_update(std::uint64_t& hash, std::string_view bytes) noexcept {
    for (const char ch : bytes) {
        hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
        hash *= kFnvPrime;
    }
}

void fnv1a_update_u64(std::uint64_t& hash, std::uint64_t value) noexcept {
    for (unsigned shift = 0U; shift < 64U; shift += 8U) {
        hash ^= (value >> shift) & 0xFFULL;
        hash *= kFnvPrime;
    }
}

[[nodiscard]] std::size_t parse_positive_size(std::string_view text, std::string_view flag) {
    const std::int64_t val = ai::models::parse_integer<std::int64_t>(text, flag);
    if (val <= 0) {
        throw std::invalid_argument(std::string(flag) + " must be > 0");
    }
    return static_cast<std::size_t>(val);
}

[[nodiscard]] std::size_t parse_nonneg_size(std::string_view text, std::string_view flag) {
    const std::int64_t val = ai::models::parse_integer<std::int64_t>(text, flag);
    if (val < 0) {
        throw std::invalid_argument(std::string(flag) + " must be >= 0");
    }
    return static_cast<std::size_t>(val);
}

[[nodiscard]] std::uint32_t parse_u32_seed(std::string_view text, std::string_view flag) {
    const std::int64_t val = ai::models::parse_integer<std::int64_t>(text, flag);
    if (val < 0 || val > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument(std::string(flag) + " must be in [0, UINT32_MAX]");
    }
    return static_cast<std::uint32_t>(val);
}

[[nodiscard]] ai::TokenDType parse_token_dtype(std::string_view text) {
    if (text == "uint16") {
        return ai::TokenDType::UInt16;
    }
    if (text == "uint32") {
        return ai::TokenDType::UInt32;
    }
    throw std::invalid_argument("Invalid --dtype '" + std::string(text) +
                                "' (expected uint16|uint32)");
}

[[nodiscard]] ai::NormType parse_norm(std::string_view text) {
    if (text == "rmsnorm") {
        return ai::NormType::RMSNorm;
    }
    if (text == "layernorm") {
        return ai::NormType::LayerNorm;
    }
    throw std::invalid_argument("Invalid --norm '" + std::string(text) +
                                "' (expected rmsnorm|layernorm)");
}

[[nodiscard]] ai::FFNType parse_ffn(std::string_view text) {
    if (text == "swiglu") {
        return ai::FFNType::SwiGLU;
    }
    if (text == "gelu") {
        return ai::FFNType::GELU;
    }
    throw std::invalid_argument("Invalid --ffn '" + std::string(text) + "' (expected swiglu|gelu)");
}

void parse_tokenize(int argc, char* argv[], CLIConfig& out) {
    TokenizeConfig cfg;
    bool has_input = false;
    bool has_out_tok = false;
    bool has_out_data = false;
    for (int i = 2; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            out.subcommand = Subcommand::Help;
            return;
        }
        if (arg == "--input") {
            cfg.input_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_input = true;
        } else if (arg == "--vocab-size") {
            cfg.vocab_size =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--min-freq") {
            cfg.min_freq = parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--dtype") {
            cfg.dtype = parse_token_dtype(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--out-tokenizer") {
            cfg.out_tokenizer_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_out_tok = true;
        } else if (arg == "--out-tokens") {
            cfg.out_tokens_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_out_data = true;
        } else {
            throw std::invalid_argument("Unknown or unexpected tokenize argument: " +
                                        std::string(arg));
        }
    }
    if (!has_input || !has_out_tok || !has_out_data) {
        throw std::invalid_argument("tokenize requires --input, --out-tokenizer, and --out-tokens");
    }
    out.tokenize = std::move(cfg);
}

void parse_train(int argc, char* argv[], CLIConfig& out) {
    TrainConfig cfg;
    bool has_tokens = false;
    bool has_tokenizer = false;
    for (int i = 2; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            out.subcommand = Subcommand::Help;
            return;
        }
        if (arg == "--tokens") {
            cfg.tokens_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_tokens = true;
        } else if (arg == "--tokenizer") {
            cfg.tokenizer_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_tokenizer = true;
        } else if (arg == "--val-tokens") {
            cfg.val_tokens_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--val-split") {
            const float v =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(v) || v < 0.0f || v >= 1.0f) {
                throw std::invalid_argument("--val-split must be finite and in [0.0, 1.0)");
            }
            cfg.val_split = v;
            cfg.val_split_explicit = true;
        } else if (arg == "--layers") {
            cfg.n_layers = parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--heads") {
            cfg.n_heads = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--kv-heads") {
            const std::int64_t kv = ai::models::parse_integer<std::int64_t>(
                ai::models::require_value(i, argc, argv, arg), arg);
            if (kv < 0 || !std::in_range<std::int32_t>(kv) || !std::in_range<Eigen::Index>(kv)) {
                throw std::invalid_argument("--kv-heads must be in [0, INT32_MAX]");
            }
            cfg.n_kv_heads = static_cast<Eigen::Index>(kv);
        } else if (arg == "--d-model") {
            cfg.d_model = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--d-ff") {
            const std::int64_t ff = ai::models::parse_integer<std::int64_t>(
                ai::models::require_value(i, argc, argv, arg), arg);
            if (ff < 0 || !std::in_range<std::int32_t>(ff) || !std::in_range<Eigen::Index>(ff)) {
                throw std::invalid_argument("--d-ff must be in [0, INT32_MAX]");
            }
            cfg.d_ff = static_cast<Eigen::Index>(ff);
        } else if (arg == "--seq-len") {
            cfg.seq_len = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--norm") {
            cfg.norm_type = parse_norm(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--ffn") {
            cfg.ffn_type = parse_ffn(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--dropout") {
            const float p =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(p) || p < 0.0f || p >= 1.0f) {
                throw std::invalid_argument("--dropout must be finite and in [0.0, 1.0)");
            }
            cfg.dropout = p;
        } else if (arg == "--batch-size") {
            cfg.batch_size =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--grad-accum") {
            cfg.grad_accum_steps =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--steps") {
            cfg.steps = parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--stop-at-step") {
            cfg.stop_at_step =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--lr") {
            cfg.lr = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            cfg.lr_explicit = true;
        } else if (arg == "--min-lr") {
            cfg.min_lr = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            cfg.min_lr_explicit = true;
        } else if (arg == "--weight-decay") {
            cfg.weight_decay = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            cfg.weight_decay_explicit = true;
        } else if (arg == "--warmup-steps") {
            cfg.warmup_steps =
                parse_nonneg_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--clip-norm") {
            const float c =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(c) || c <= 0.0f) {
                throw std::invalid_argument("--clip-norm must be finite and > 0.0");
            }
            cfg.clip_norm = c;
        } else if (arg == "--log-every") {
            cfg.log_every = parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--eval-every") {
            cfg.eval_every =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--eval-batches") {
            cfg.eval_batches =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--save-every") {
            cfg.save_every =
                parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--save-dir") {
            cfg.save_dir = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--resume") {
            cfg.resume_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--seed") {
            cfg.seed = parse_u32_seed(ai::models::require_value(i, argc, argv, arg), arg);
        } else {
            throw std::invalid_argument("Unknown or unexpected train argument: " +
                                        std::string(arg));
        }
    }

    if (!has_tokens || !has_tokenizer) {
        throw std::invalid_argument("train requires --tokens and --tokenizer");
    }
    if (cfg.val_tokens_path.has_value() && cfg.val_split_explicit) {
        throw std::invalid_argument("--val-split cannot be combined with --val-tokens");
    }
    if (cfg.stop_at_step.has_value() && *cfg.stop_at_step > cfg.steps) {
        throw std::invalid_argument("--stop-at-step must be <= --steps");
    }
    if (!cfg.resume_path.has_value() && cfg.warmup_steps.has_value() &&
        *cfg.warmup_steps > cfg.steps) {
        throw std::invalid_argument("--warmup-steps must be <= --steps");
    }
    if (cfg.min_lr.has_value() && *cfg.min_lr > cfg.lr &&
        (!cfg.resume_path.has_value() || cfg.lr_explicit)) {
        throw std::invalid_argument("--min-lr must be <= --lr");
    }

    MiniLLMConfig probe;
    probe.vocab_size = 1;
    probe.d_model = cfg.d_model;
    probe.n_layers = cfg.n_layers;
    probe.n_heads = cfg.n_heads;
    probe.n_kv_heads = cfg.n_kv_heads;
    probe.d_ff = cfg.d_ff;
    probe.max_seq_len = cfg.seq_len;
    probe.norm_type = cfg.norm_type;
    probe.ffn_type = cfg.ffn_type;
    probe.dropout = cfg.dropout;
    validate_config(probe);

    out.train = std::move(cfg);
}

void parse_generate(int argc, char* argv[], CLIConfig& out) {
    GenerateConfig cfg;
    bool has_ckpt = false;
    bool has_tok = false;
    bool has_prompt = false;
    for (int i = 2; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            out.subcommand = Subcommand::Help;
            return;
        }
        if (arg == "--checkpoint") {
            cfg.checkpoint_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_ckpt = true;
        } else if (arg == "--tokenizer") {
            cfg.tokenizer_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
            has_tok = true;
        } else if (arg == "--prompt") {
            cfg.prompt = std::string(ai::models::require_value(i, argc, argv, arg));
            has_prompt = true;
        } else if (arg == "--max-new-tokens") {
            cfg.max_new_tokens =
                parse_nonneg_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--temperature") {
            cfg.sampling.temperature = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--top-k") {
            cfg.sampling.top_k =
                parse_nonneg_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--top-p") {
            const float p =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(p) || p <= 0.0f || p > 1.0f) {
                throw std::invalid_argument("--top-p must be finite and in (0.0, 1.0]");
            }
            cfg.sampling.top_p = p;
        } else if (arg == "--rep-penalty") {
            const float rp =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(rp) || rp <= 0.0f) {
                throw std::invalid_argument("--rep-penalty must be finite and > 0.0");
            }
            cfg.sampling.repetition_penalty = rp;
        } else if (arg == "--seed") {
            cfg.seed = parse_u32_seed(ai::models::require_value(i, argc, argv, arg), arg);
        } else {
            throw std::invalid_argument("Unknown or unexpected generate argument: " +
                                        std::string(arg));
        }
    }
    if (!has_ckpt || !has_tok || !has_prompt) {
        throw std::invalid_argument("generate requires --checkpoint, --tokenizer, and --prompt");
    }
    out.generate = std::move(cfg);
}

}  // namespace

CLIConfig parse_args(int argc, char* argv[]) {
    if (argc <= 0 || argv == nullptr || argv[0] == nullptr) {
        throw std::invalid_argument("argc must be > 0 and argv / argv[0] must be non-null");
    }
    if (argc < 2 || argv[1] == nullptr) {
        throw std::invalid_argument(
            "Missing subcommand (expected tokenize|train|generate or --help)");
    }

    CLIConfig cfg;
    const std::string_view cmd(argv[1]);
    if (cmd == "-h" || cmd == "--help") {
        cfg.subcommand = Subcommand::Help;
        return cfg;
    }
    if (cmd == "tokenize") {
        cfg.subcommand = Subcommand::Tokenize;
        parse_tokenize(argc, argv, cfg);
        return cfg;
    }
    if (cmd == "train") {
        cfg.subcommand = Subcommand::Train;
        parse_train(argc, argv, cfg);
        return cfg;
    }
    if (cmd == "generate") {
        cfg.subcommand = Subcommand::Generate;
        parse_generate(argc, argv, cfg);
        return cfg;
    }
    throw std::invalid_argument("Unknown subcommand '" + std::string(cmd) +
                                "' (expected tokenize|train|generate)");
}

std::string usage_text(std::string_view program_name) {
    std::ostringstream oss;
    oss << "Usage:\n"
        << "  " << program_name << " tokenize [options]\n"
        << "  " << program_name << " train [options]\n"
        << "  " << program_name << " generate [options]\n"
        << "  " << program_name << " -h | --help\n\n"
        << "Global options:\n"
        << "  -h, --help                Show this help text and exit\n\n"
        << "Subcommand `tokenize`:\n"
        << "  --input <path>            Raw UTF-8/byte corpus file (required)\n"
        << "  --vocab-size <int>        Target BPE vocabulary size (default: 512)\n"
        << "  --min-freq <int>          Minimum pair frequency >= 1 (default: 2)\n"
        << "  --dtype <name>            uint16|uint32 (default: uint32)\n"
        << "  --out-tokenizer <path>    Output AIBP v1 tokenizer path (required)\n"
        << "  --out-tokens <path>       Output AITD v1 token dataset path (required)\n\n"
        << "Subcommand `train`:\n"
        << "  --tokens <path>           Pre-tokenized AITD v1 file (required)\n"
        << "  --tokenizer <path>        AIBP v1 tokenizer file (required)\n"
        << "  --val-tokens <path>       Optional separate AITD v1 validation file\n"
        << "  --val-split <p>           Contiguous suffix val fraction in [0, 1) (default: 0.1)\n"
        << "  --layers <int>            Decoder blocks > 0 (default: 4)\n"
        << "  --heads <int>             Query heads > 0 (default: 4)\n"
        << "  --kv-heads <int>          KV heads for GQA (0 = heads; default: 0)\n"
        << "  --d-model <int>           Model width > 0 (default: 128)\n"
        << "  --d-ff <int>              FFN width (0 = auto; default: 0)\n"
        << "  --seq-len <int>           Context length T > 0 (default: 128)\n"
        << "  --norm <name>             rmsnorm|layernorm (default: rmsnorm)\n"
        << "  --ffn <name>              swiglu|gelu (default: swiglu)\n"
        << "  --dropout <p>             Dropout in [0, 1) (default: 0.0)\n"
        << "  --batch-size <int>        Micro-batch size B > 0 (default: 16)\n"
        << "  --grad-accum <int>        Gradient accumulation steps > 0 (default: 1)\n"
        << "  --steps <int>             Total target optimizer steps > 0 (default: 500)\n"
        << "  --stop-at-step <int>      Optional early-stop step in [1, steps]\n"
        << "  --lr <rate>               Peak AdamW LR >= 0 (default: 3e-4)\n"
        << "  --min-lr <rate>           Cosine floor LR >= 0 (default: 0.1 * lr)\n"
        << "  --weight-decay <wd>       2D+ weight decay >= 0 (default: 0.01)\n"
        << "  --warmup-steps <int>      Linear warmup steps >= 0 (default: min(steps, max(1, "
           "steps/10)))\n"
        << "  --clip-norm <norm>        Global L2 clip norm > 0 (default: 1.0)\n"
        << "  --log-every <int>         Log interval > 0 (default: 10)\n"
        << "  --eval-every <int>        Eval interval > 0 (default: 50)\n"
        << "  --eval-batches <int>      Eval batches > 0 (default: 8)\n"
        << "  --save-every <int>        latest.ckpt interval > 0 (default: 50)\n"
        << "  --save-dir <dir>          Checkpoint output directory (default: ckpts)\n"
        << "  --resume <path>           Resume exact state from latest.ckpt\n"
        << "  --seed <uint32>           Deterministic base RNG seed (default: 42)\n\n"
        << "Subcommand `generate`:\n"
        << "  --checkpoint <path>       AICP v1 checkpoint file (required)\n"
        << "  --tokenizer <path>        Matching AIBP v1 tokenizer file (required)\n"
        << "  --prompt <text>           Prompt text (required; \"\" uses <bos>)\n"
        << "  --max-new-tokens <int>    Maximum new tokens >= 0 (default: 64)\n"
        << "  --temperature <float>     Sampling temperature >= 0 (0 = greedy; default: 0.8)\n"
        << "  --top-k <int>             Top-K filter (0 = off; default: 40)\n"
        << "  --top-p <float>           Nucleus filter in (0, 1] (default: 0.9)\n"
        << "  --rep-penalty <float>     CTRL repetition penalty > 0 (default: 1.1)\n"
        << "  --seed <uint32>           Explicit sampling RNG seed (default: 42)\n";
    return oss.str();
}

std::string compute_tokenizer_fingerprint(const ai::BPETokenizer& tokenizer) {
    std::uint64_t hash = kFnvOffset;
    const auto& specials = tokenizer.special_tokens();
    fnv1a_update_u64(hash, static_cast<std::uint64_t>(specials.size()));
    for (const std::string& tok : specials) {
        fnv1a_update_u64(hash, static_cast<std::uint64_t>(tok.size()));
        fnv1a_update(hash, tok);
    }
    const std::size_t vocab = tokenizer.vocab_size();
    fnv1a_update_u64(hash, static_cast<std::uint64_t>(vocab));
    for (std::size_t id = 0U; id < vocab; ++id) {
        const std::string_view bytes = tokenizer.id_to_token(static_cast<std::int32_t>(id));
        fnv1a_update_u64(hash, static_cast<std::uint64_t>(bytes.size()));
        fnv1a_update(hash, bytes);
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << hash;
    return oss.str();
}

std::string compute_dataset_crc32(std::span<const std::int32_t> tokens) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const std::int32_t token : tokens) {
        const auto u = static_cast<std::uint32_t>(token);
        for (unsigned shift = 0U; shift < 32U; shift += 8U) {
            const auto byte = static_cast<std::uint8_t>((u >> shift) & 0xFFU);
            crc = kCrc32Table[(crc ^ byte) & 0xFFU] ^ (crc >> 8U);
        }
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(8) << (~crc);
    return oss.str();
}

}  // namespace ai::llm
