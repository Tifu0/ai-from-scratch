#include "mlp_cli.hpp"
#include "cli_utils.hpp"

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai::mlp {

namespace {

float parse_positive_float(std::string_view text, std::string_view flag) {
    const float value = ai::models::parse_float(text, flag);
    if (value <= 0.0f) {
        throw std::invalid_argument(
            std::string(flag) + " must be > 0.0 (got '" + std::string(text) + "')");
    }
    return value;
}

float parse_unit_interval_open_right(std::string_view text, std::string_view flag) {
    const float value = ai::models::parse_float(text, flag);
    if (value < 0.0f || value >= 1.0f) {
        throw std::invalid_argument(
            std::string(flag) + " must be in [0.0, 1.0) (got '" + std::string(text) + "')");
    }
    return value;
}

std::vector<Eigen::Index> parse_hidden_dims(std::string_view text) {
    if (text.empty()) {
        throw std::invalid_argument("--hidden value must not be empty");
    }
    if (text == "none") {
        return {};
    }

    std::vector<Eigen::Index> dims;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = text.find(',', start);
        const std::string_view token = (comma == std::string_view::npos)
                                           ? text.substr(start)
                                           : text.substr(start, comma - start);
        if (token.empty()) {
            throw std::invalid_argument(
                "Invalid --hidden list '" + std::string(text) + "' (empty dimension entry)");
        }
        dims.push_back(ai::models::parse_positive_index(token, "--hidden"));
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }
    return dims;
}

}  // namespace

DatasetPaths resolve_dataset_paths(const CLIConfig& config) {
    return DatasetPaths{
        config.train_images_path.value_or(config.data_dir / "train-images-idx3-ubyte"),
        config.train_labels_path.value_or(config.data_dir / "train-labels-idx1-ubyte"),
        config.test_images_path.value_or(config.data_dir / "t10k-images-idx3-ubyte"),
        config.test_labels_path.value_or(config.data_dir / "t10k-labels-idx1-ubyte"),
    };
}

CLIConfig parse_args(int argc, char* argv[]) {
    CLIConfig config;
    bool lr_explicit = false;
    bool momentum_explicit = false;
    bool nesterov_explicit = false;
    bool beta1_explicit = false;
    bool beta2_explicit = false;
    bool eps_explicit = false;

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);

        if (arg == "-h" || arg == "--help") {
            config.show_help = true;
        } else if (arg == "--data-dir") {
            config.data_dir = std::filesystem::path(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--train-images") {
            config.train_images_path =
                std::filesystem::path(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--train-labels") {
            config.train_labels_path =
                std::filesystem::path(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--test-images") {
            config.test_images_path =
                std::filesystem::path(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--test-labels") {
            config.test_labels_path =
                std::filesystem::path(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--hidden") {
            config.mlp.hidden_dims =
                parse_hidden_dims(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--activation") {
            config.mlp.activation =
                ai::models::parse_activation(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--dropout") {
            config.mlp.dropout =
                parse_unit_interval_open_right(ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--optimizer") {
            config.optimizer.type =
                ai::models::parse_optimizer(ai::models::require_value(i, argc, argv, arg));
        } else if (arg == "--lr") {
            config.optimizer.lr = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            lr_explicit = true;
        } else if (arg == "--momentum") {
            config.optimizer.momentum = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
            momentum_explicit = true;
        } else if (arg == "--nesterov") {
            config.optimizer.nesterov = true;
            nesterov_explicit = true;
        } else if (arg == "--weight-decay") {
            config.optimizer.weight_decay = ai::models::parse_non_negative_float(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--beta1") {
            config.optimizer.beta1 =
                parse_unit_interval_open_right(ai::models::require_value(i, argc, argv, arg), arg);
            beta1_explicit = true;
        } else if (arg == "--beta2") {
            config.optimizer.beta2 =
                parse_unit_interval_open_right(ai::models::require_value(i, argc, argv, arg), arg);
            beta2_explicit = true;
        } else if (arg == "--eps") {
            config.optimizer.eps =
                parse_positive_float(ai::models::require_value(i, argc, argv, arg), arg);
            eps_explicit = true;
        } else if (arg == "--batch-size") {
            config.train.batch_size = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--epochs") {
            const int epochs =
                ai::models::parse_integer<int>(ai::models::require_value(i, argc, argv, arg), arg);
            if (epochs <= 0) {
                throw std::invalid_argument("--epochs must be > 0");
            }
            config.train.epochs = epochs;
        } else if (arg == "--seed") {
            const std::uint32_t seed = ai::models::parse_integer<std::uint32_t>(
                ai::models::require_value(i, argc, argv, arg), arg);
            config.mlp.seed = seed;
            config.train.seed = seed;
        } else if (arg == "--max-train") {
            config.max_train_samples = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--max-test") {
            config.max_test_samples = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
        } else if (arg == "--num-classes") {
            const Eigen::Index classes = ai::models::parse_positive_index(
                ai::models::require_value(i, argc, argv, arg), arg);
            config.num_classes = classes;
            config.mlp.num_classes = classes;
        } else if (arg == "--no-shuffle") {
            config.train.shuffle = false;
        } else if (arg == "--drop-last") {
            config.train.drop_last = true;
        } else {
            throw std::invalid_argument(std::string("Unknown or unexpected argument: ") +
                                        std::string(arg));
        }
    }

    if (config.optimizer.type != OptimizerType::SGD &&
        (momentum_explicit || nesterov_explicit)) {
        throw std::invalid_argument(
            std::string("--momentum and --nesterov are only valid with --optimizer sgd (got --optimizer ") +
            std::string(to_string(config.optimizer.type)) + ")");
    }
    if (config.optimizer.type == OptimizerType::SGD &&
        (beta1_explicit || beta2_explicit || eps_explicit)) {
        throw std::invalid_argument(
            "--beta1, --beta2, and --eps are only valid with --optimizer adam or adamw (got --optimizer sgd)");
    }

    if (!lr_explicit && config.optimizer.type == OptimizerType::SGD) {
        config.optimizer.lr = 0.05f;
    }

    return config;
}

std::string usage_text(std::string_view program_name) {
    std::ostringstream oss;
    oss << "Usage: " << program_name << " [options]\n\n"
        << "Dataset options:\n"
        << "  --data-dir <path>       Directory containing IDX files (default: data)\n"
        << "  --train-images <path>   Override training idx3-ubyte file path\n"
        << "  --train-labels <path>   Override training idx1-ubyte file path\n"
        << "  --test-images <path>    Override test idx3-ubyte file path\n"
        << "  --test-labels <path>    Override test idx1-ubyte file path\n"
        << "  --max-train <N>         Cap number of loaded training samples\n"
        << "  --max-test <N>          Cap number of loaded test samples\n"
        << "  --num-classes <C>       Explicit class count (inferred from labels if omitted)\n\n"
        << "Model options:\n"
        << "  --hidden <dims|none>    Comma-separated hidden widths or 'none' (default: 256,128)\n"
        << "  --activation <name>     relu|leaky_relu|elu|sigmoid|tanh|silu|gelu (default: relu)\n"
        << "  --dropout <p>           Dropout probability in [0, 1) (default: 0.0)\n\n"
        << "Optimizer options:\n"
        << "  --optimizer <name>      sgd|adam|adamw (default: adamw)\n"
        << "  --lr <rate>             Learning rate (default: 1e-3 for adam/adamw, 0.05 for sgd)\n"
        << "  --momentum <m>          SGD momentum factor >= 0 (default: 0.0)\n"
        << "  --nesterov              Enable Nesterov momentum for SGD\n"
        << "  --weight-decay <wd>     Weight decay coefficient >= 0 (default: 0.0)\n"
        << "  --beta1 <b1>            Adam/AdamW beta1 in [0, 1) (default: 0.9)\n"
        << "  --beta2 <b2>            Adam/AdamW beta2 in [0, 1) (default: 0.999)\n"
        << "  --eps <e>               Adam/AdamW epsilon > 0 (default: 1e-8)\n\n"
        << "Training options:\n"
        << "  --batch-size <B>        Mini-batch size > 0 (default: 64)\n"
        << "  --epochs <E>            Number of training epochs > 0 (default: 10)\n"
        << "  --seed <S>              Deterministic RNG seed (default: 42)\n"
        << "  --no-shuffle            Disable per-epoch training sample shuffling\n"
        << "  --drop-last             Drop trailing partial training batch\n"
        << "  -h, --help              Show this help message and exit\n";
    return oss.str();
}

}  // namespace ai::mlp
