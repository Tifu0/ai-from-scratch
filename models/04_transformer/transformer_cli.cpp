/**
 * @file transformer_cli.cpp
 * @brief Strict CLI argument parser and usage text formatter for Stage 4 (`ai_transformer`).
 */

#include "transformer_cli.hpp"
#include "cli_utils.hpp"

#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ai::transformer {
namespace {

TransformerArch parse_arch(std::string_view text) {
    if (text == "encoder_decoder") {
        return TransformerArch::EncoderDecoder;
    }
    if (text == "decoder_only") {
        return TransformerArch::DecoderOnly;
    }
    throw std::invalid_argument("Invalid --arch '" + std::string(text) +
                                "' (expected encoder_decoder|decoder_only)");
}

PositionalType parse_pos(std::string_view text) {
    if (text == "sinusoidal") {
        return PositionalType::Sinusoidal;
    }
    if (text == "rope") {
        return PositionalType::RoPE;
    }
    throw std::invalid_argument("Invalid --pos '" + std::string(text) +
                                "' (expected sinusoidal|rope)");
}

}  // namespace

CLIConfig parse_args(int argc, char* argv[]) {
    if (argc <= 0 || argv == nullptr || argv[0] == nullptr) {
        throw std::invalid_argument("argc must be > 0 and argv / argv[0] must be non-null");
    }

    CLIConfig config;
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);

        if (arg == "-h" || arg == "--help") {
            config.show_help = true;
        } else if (arg == "--task") {
            config.task = ai::models::parse_task(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--data-file") {
            config.data_file = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--arch") {
            config.arch = parse_arch(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--norm") {
            config.norm = ai::models::parse_norm(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--pos") {
            config.pos = parse_pos(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--ffn") {
            config.ffn = ai::models::parse_ffn(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--layers") {
            config.n_layers =
                ai::models::parse_positive_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--heads") {
            config.n_heads = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--kv-heads") {
            const std::int64_t kv = ai::models::parse_integer<std::int64_t>(
                ai::models::require_value(i, argc, argv, arg), arg);
            if (kv < 0) {
                throw std::invalid_argument("--kv-heads must be >= 0");
            }
            config.n_kv_heads = static_cast<Eigen::Index>(kv);
        } else if (arg == "--d-model") {
            config.d_model = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--d-ff") {
            config.d_ff = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--dropout") {
            config.dropout = ai::models::parse_unit_interval_open_right(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--epochs") {
            config.epochs =
                ai::models::parse_positive_int(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--batch-size") {
            config.batch_size = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--lr") {
            config.lr = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            config.lr_explicit = true;
        } else if (arg == "--weight-decay") {
            config.weight_decay = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            config.weight_decay_explicit = true;
        } else if (arg == "--warmup-steps") {
            config.warmup_steps =
                ai::models::parse_nonneg_size(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--clip-norm") {
            config.clip_norm = ai::models::parse_positive_float(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--save-checkpoint") {
            config.save_checkpoint_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--resume") {
            config.resume_path = ai::models::parse_non_empty_path(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--seed") {
            config.seed =
                ai::models::parse_u32_seed(ai::models::require_value(i, argc, argv, arg), arg);
        } else {
            throw std::invalid_argument("Unknown or unexpected argument: " + std::string(arg));
        }
    }

    if (config.show_help) {
        return config;
    }

    if (config.task == ai::models::TaskType::File && !config.data_file.has_value()) {
        throw std::invalid_argument("--task file requires --data-file <path>");
    }
    if (config.task != ai::models::TaskType::File && config.data_file.has_value()) {
        throw std::invalid_argument("--data-file is only valid with --task file");
    }

    TransformerConfig model_cfg;
    model_cfg.arch = config.arch;
    model_cfg.src_vocab_size = 1;
    model_cfg.tgt_vocab_size = 1;
    model_cfg.d_model = config.d_model;
    model_cfg.n_layers = config.n_layers;
    model_cfg.n_heads = config.n_heads;
    model_cfg.n_kv_heads = config.n_kv_heads;
    model_cfg.d_ff = config.d_ff;
    model_cfg.norm_type = config.norm;
    model_cfg.pos_type = config.pos;
    model_cfg.ffn_type = config.ffn;
    model_cfg.dropout = config.dropout;
    model_cfg.max_seq_len = 128;
    validate_config(model_cfg);

    return config;
}

std::string usage_text(std::string_view program_name) {
    std::ostringstream oss;
    oss << "Usage: " << program_name << " [options]\n\n"
        << "Task & data options:\n"
        << "  --task <name>             reverse|sort|add|file (default: reverse)\n"
        << "  --data-file <path>        Input .tsv/.txt file (required with --task file)\n\n"
        << "Model options:\n"
        << "  --arch <name>             encoder_decoder|decoder_only (default: encoder_decoder)\n"
        << "  --norm <name>             layernorm|rmsnorm (default: layernorm)\n"
        << "  --pos <name>              sinusoidal|rope (default: sinusoidal)\n"
        << "  --ffn <name>              gelu|swiglu (default: gelu)\n"
        << "  --layers <int>            Number of blocks per stack > 0 (default: 2)\n"
        << "  --heads <int>             Number of query attention heads > 0 (default: 4)\n"
        << "  --kv-heads <int>          Key/value heads for GQA (0 = heads; default: 0)\n"
        << "  --d-model <int>           Model width divisible by heads (default: 64)\n"
        << "  --d-ff <int>              Feed-forward hidden width > 0 (default: 128)\n"
        << "  --dropout <p>             Dropout probability in [0, 1) (default: 0.0)\n\n"
        << "Training & checkpoint options:\n"
        << "  --epochs <int>            Number of training epochs > 0 (default: 25)\n"
        << "  --batch-size <int>        Mini-batch size > 0 (default: 32)\n"
        << "  --lr <rate>               Peak AdamW learning rate >= 0 (default: 3e-3)\n"
        << "  --weight-decay <wd>       Decoupled decay for 2D weights >= 0 (default: 0.01)\n"
        << "  --warmup-steps <int>      Linear warmup steps >= 0 (default: 10% of total)\n"
        << "  --clip-norm <norm>        Global L2 gradient clipping norm > 0 (default: 1.0)\n"
        << "  --save-checkpoint <path>  Save best-loss AICP v1 checkpoint to path\n"
        << "  --resume <path>           Resume model, optimizer, and scheduler from checkpoint\n"
        << "  --seed <uint32>           Deterministic RNG seed (default: 42)\n"
        << "  -h, --help                Show this help message and exit\n";
    return oss.str();
}

}  // namespace ai::transformer
