#include "rnn_cli.hpp"
#include "cli_utils.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ai::rnn {

namespace {

std::filesystem::path parse_non_empty_path(std::string_view text, std::string_view flag) {
    if (text.empty()) {
        throw std::invalid_argument(std::string(flag) + " path must not be empty");
    }
    return std::filesystem::path(text);
}

TaskType parse_task(std::string_view text) {
    if (text == "reverse") {
        return TaskType::Reverse;
    }
    if (text == "sort") {
        return TaskType::Sort;
    }
    if (text == "add") {
        return TaskType::Add;
    }
    if (text == "file") {
        return TaskType::File;
    }
    throw std::invalid_argument("Invalid --task '" + std::string(text) +
                                "' (expected reverse|sort|add|file)");
}

ModelMode parse_mode(std::string_view text) {
    if (text == "seq2seq") {
        return ModelMode::Seq2Seq;
    }
    if (text == "classify") {
        return ModelMode::Classify;
    }
    throw std::invalid_argument("Invalid --mode '" + std::string(text) +
                                "' (expected seq2seq|classify)");
}

CellType parse_cell(std::string_view text) {
    if (text == "rnn") {
        return CellType::RNN;
    }
    if (text == "gru") {
        return CellType::GRU;
    }
    if (text == "lstm") {
        return CellType::LSTM;
    }
    throw std::invalid_argument("Invalid --cell '" + std::string(text) +
                                "' (expected rnn|gru|lstm)");
}

AttentionType parse_attention(std::string_view text) {
    if (text == "bahdanau") {
        return AttentionType::Bahdanau;
    }
    if (text == "luong") {
        return AttentionType::Luong;
    }
    if (text == "none") {
        return AttentionType::None;
    }
    throw std::invalid_argument("Invalid --attention '" + std::string(text) +
                                "' (expected bahdanau|luong|none)");
}

}  // namespace

CLIConfig parse_args(int argc, char* argv[]) {
    if (argc <= 0 || argv == nullptr || argv[0] == nullptr) {
        throw std::invalid_argument("argc must be > 0 and argv / argv[0] must be non-null");
    }

    CLIConfig config;
    bool attention_explicit = false;
    bool teacher_forcing_explicit = false;

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);

        if (arg == "-h" || arg == "--help") {
            config.show_help = true;
        } else if (arg == "--task") {
            config.task = parse_task(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--data-file") {
            config.data_file =
                parse_non_empty_path(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--mode") {
            config.mode = parse_mode(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--cell") {
            config.cell = parse_cell(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--attention") {
            config.attention = parse_attention(ai::models::require_value(i, argc, argv, arg));
            attention_explicit = true;
        } else if (arg == "--bidirectional") {
            config.bidirectional = true;
        } else if (arg == "--hidden") {
            config.hidden_size = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--embed-dim") {
            config.embed_dim = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--teacher-forcing") {
            const float value =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
                throw std::invalid_argument("--teacher-forcing must be finite and in [0.0, 1.0]");
            }
            config.teacher_forcing = value;
            teacher_forcing_explicit = true;
        } else if (arg == "--clip-norm") {
            const float value =
                ai::models::parse_float(ai::models::require_value(i, argc, argv, arg), arg);
            if (!std::isfinite(value) || value <= 0.0f) {
                throw std::invalid_argument("--clip-norm must be finite and > 0.0");
            }
            config.clip_norm = value;
        } else if (arg == "--epochs") {
            const int epochs =
                ai::models::parse_integer<int>(ai::models::require_value(i, argc, argv, arg), arg);
            if (epochs <= 0) {
                throw std::invalid_argument("--epochs must be > 0");
            }
            config.epochs = epochs;
        } else if (arg == "--batch-size") {
            config.batch_size = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--lr") {
            config.lr = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            config.lr_explicit = true;
        } else if (arg == "--save-checkpoint") {
            config.save_checkpoint_path =
                parse_non_empty_path(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--resume") {
            config.resume_path =
                parse_non_empty_path(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--seed") {
            const std::int64_t seed = ai::models::parse_integer<std::int64_t>(
                ai::models::require_value(i, argc, argv, arg), arg);
            if (seed < 0 ||
                seed > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
                throw std::invalid_argument("--seed must be in [0, UINT32_MAX]");
            }
            config.seed = static_cast<std::uint32_t>(seed);
        } else {
            throw std::invalid_argument("Unknown or unexpected argument: " + std::string(arg));
        }
    }

    if (!attention_explicit) {
        config.attention =
            (config.mode == ModelMode::Seq2Seq) ? AttentionType::Bahdanau : AttentionType::None;
    }

    if (config.show_help) {
        return config;
    }

    if (config.task == TaskType::File && !config.data_file.has_value()) {
        throw std::invalid_argument("--task file requires --data-file <path>");
    }
    if (config.task != TaskType::File && config.data_file.has_value()) {
        throw std::invalid_argument("--data-file is only valid with --task file");
    }
    if (config.mode == ModelMode::Classify && attention_explicit &&
        config.attention != AttentionType::None) {
        throw std::invalid_argument(
            "--attention " + std::string(to_string(config.attention)) +
            " is not valid with --mode classify (use --attention none or omit)");
    }
    if (config.mode == ModelMode::Classify && teacher_forcing_explicit) {
        throw std::invalid_argument("--teacher-forcing is not valid with --mode classify");
    }

    return config;
}

std::string usage_text(std::string_view program_name) {
    std::ostringstream oss;
    oss << "Usage: " << program_name << " [options]\n\n"
        << "Task & data options:\n"
        << "  --task <name>             reverse|sort|add|file (default: reverse)\n"
        << "  --data-file <path>        Input .tsv/.txt file (required with --task file)\n"
        << "  --mode <name>             seq2seq|classify (default: seq2seq)\n\n"
        << "Model options:\n"
        << "  --cell <name>             rnn|gru|lstm (default: gru)\n"
        << "  --attention <name>        bahdanau|luong|none (default: bahdanau for seq2seq, "
           "none for classify)\n"
        << "  --bidirectional           Enable bidirectional encoder (default: off)\n"
        << "  --hidden <int>            Per-direction hidden size > 0 (default: 64)\n"
        << "  --embed-dim <int>         Token embedding dimension > 0 (default: 32)\n\n"
        << "Training & checkpoint options:\n"
        << "  --teacher-forcing <p>     Teacher forcing ratio in [0, 1] (seq2seq only; "
           "default: 0.5)\n"
        << "  --clip-norm <norm>        Global L2 gradient clipping norm > 0 (default: 5.0)\n"
        << "  --epochs <int>            Number of training epochs > 0 (default: 20)\n"
        << "  --batch-size <int>        Mini-batch size > 0 (default: 32)\n"
        << "  --lr <rate>               AdamW learning rate >= 0 (default: 5e-3)\n"
        << "  --save-checkpoint <path>  Save best-loss AICP v1 checkpoint to path\n"
        << "  --resume <path>           Resume model and optimizer from AICP checkpoint\n"
        << "  --seed <uint32>           Deterministic RNG seed (default: 42)\n"
        << "  -h, --help                Show this help message and exit\n";
    return oss.str();
}

}  // namespace ai::rnn
