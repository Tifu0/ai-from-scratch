#include "cnn_cli.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ai::cnn {

namespace {

std::string_view require_value(int& index, int argc, char* argv[], std::string_view flag) {
    if (index + 1 >= argc || argv[index + 1] == nullptr) {
        throw std::invalid_argument(std::string("Missing value for flag ") + std::string(flag));
    }
    ++index;
    return std::string_view(argv[index]);
}

std::filesystem::path parse_non_empty_path(std::string_view text, std::string_view flag) {
    if (text.empty()) {
        throw std::invalid_argument(std::string(flag) + " path must not be empty");
    }
    return std::filesystem::path(text);
}

float parse_float(std::string_view text, std::string_view flag) {
    if (text.empty()) {
        throw std::invalid_argument(std::string("Empty float value for ") + std::string(flag));
    }
    float value = 0.0f;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value, std::chars_format::general);
    if (ptr != end || !std::isfinite(value)) {
        throw std::invalid_argument(std::string("Invalid finite float value '") +
                                    std::string(text) + "' for " + std::string(flag));
    }
    // Accept valid float32 subnormals while rejecting complete underflow to zero or overflow.
    if (ec != std::errc{} && !(ec == std::errc::result_out_of_range && value != 0.0f)) {
        throw std::invalid_argument(std::string("Invalid finite float value '") +
                                    std::string(text) + "' for " + std::string(flag));
    }
    return value;
}

float parse_non_negative_float(std::string_view text, std::string_view flag) {
    const float value = parse_float(text, flag);
    if (value < 0.0f) {
        throw std::invalid_argument(std::string(flag) + " must be >= 0.0 (got '" +
                                    std::string(text) + "')");
    }
    return value;
}

template <typename IntT>
IntT parse_integer(std::string_view text, std::string_view flag) {
    if (text.empty()) {
        throw std::invalid_argument(std::string("Empty integer value for ") + std::string(flag));
    }
    IntT value{};
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        throw std::invalid_argument(std::string("Invalid integer value '") + std::string(text) +
                                    "' for " + std::string(flag));
    }
    return value;
}

Eigen::Index parse_positive_index(std::string_view text, std::string_view flag) {
    const Eigen::Index value = parse_integer<Eigen::Index>(text, flag);
    if (value <= 0) {
        throw std::invalid_argument(std::string(flag) + " must be > 0 (got '" + std::string(text) +
                                    "')");
    }
    return value;
}

DatasetType parse_dataset(std::string_view text) {
    if (text == "mnist") {
        return DatasetType::MNIST;
    }
    if (text == "fashion_mnist") {
        return DatasetType::FashionMNIST;
    }
    if (text == "cifar10") {
        return DatasetType::CIFAR10;
    }
    throw std::invalid_argument("Invalid --dataset '" + std::string(text) +
                                "' (expected mnist|fashion_mnist|cifar10)");
}

CNNArch parse_arch(std::string_view text) {
    if (text == "lenet") {
        return CNNArch::LeNet;
    }
    if (text == "convnet") {
        return CNNArch::ConvNet;
    }
    if (text == "mini_resnet") {
        return CNNArch::MiniResNet;
    }
    throw std::invalid_argument("Invalid --arch '" + std::string(text) +
                                "' (expected lenet|convnet|mini_resnet)");
}

ActivationType parse_activation(std::string_view text) {
    if (text == "relu") {
        return ActivationType::ReLU;
    }
    if (text == "leaky_relu") {
        return ActivationType::LeakyReLU;
    }
    if (text == "elu") {
        return ActivationType::ELU;
    }
    if (text == "sigmoid") {
        return ActivationType::Sigmoid;
    }
    if (text == "tanh") {
        return ActivationType::Tanh;
    }
    if (text == "silu") {
        return ActivationType::SiLU;
    }
    if (text == "gelu") {
        return ActivationType::GELU;
    }
    throw std::invalid_argument("Invalid --activation '" + std::string(text) +
                                "' (expected relu|leaky_relu|elu|sigmoid|tanh|silu|gelu)");
}

OptimizerType parse_optimizer(std::string_view text) {
    if (text == "sgd") {
        return OptimizerType::SGD;
    }
    if (text == "adam") {
        return OptimizerType::Adam;
    }
    if (text == "adamw") {
        return OptimizerType::AdamW;
    }
    throw std::invalid_argument("Invalid --optimizer '" + std::string(text) +
                                "' (expected sgd|adam|adamw)");
}

SchedulerType parse_scheduler(std::string_view text) {
    if (text == "none") {
        return SchedulerType::None;
    }
    if (text == "cosine") {
        return SchedulerType::Cosine;
    }
    if (text == "step") {
        return SchedulerType::Step;
    }
    throw std::invalid_argument("Invalid --scheduler '" + std::string(text) +
                                "' (expected none|cosine|step)");
}

}  // namespace

std::string_view to_string(DatasetType dataset) noexcept {
    switch (dataset) {
        case DatasetType::MNIST:
            return "mnist";
        case DatasetType::FashionMNIST:
            return "fashion_mnist";
        case DatasetType::CIFAR10:
            return "cifar10";
    }
    return "unknown";
}

std::filesystem::path resolve_dataset_dir(const CLIConfig& config) {
    if (config.data_dir.has_value()) {
        return *config.data_dir;
    }
    return std::filesystem::path("data") / std::string(to_string(config.dataset));
}

CLIConfig parse_args(int argc, char* argv[]) {
    if (argc > 1 && argv == nullptr) {
        throw std::invalid_argument("argv must not be null when argc > 1");
    }
    CLIConfig config;
    bool lr_explicit = false;

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null argv entry");
        }
        const std::string_view arg(argv[i]);

        if (arg == "-h" || arg == "--help") {
            config.show_help = true;
        } else if (arg == "--dataset") {
            config.dataset = parse_dataset(require_value(i, argc, argv, arg));
        } else if (arg == "--data-dir") {
            config.data_dir = parse_non_empty_path(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--arch") {
            config.cnn.arch = parse_arch(require_value(i, argc, argv, arg));
        } else if (arg == "--activation") {
            config.cnn.activation = parse_activation(require_value(i, argc, argv, arg));
        } else if (arg == "--optimizer") {
            config.optimizer.type = parse_optimizer(require_value(i, argc, argv, arg));
        } else if (arg == "--lr") {
            config.optimizer.lr = parse_non_negative_float(require_value(i, argc, argv, arg), arg);
            lr_explicit = true;
        } else if (arg == "--scheduler") {
            config.scheduler = parse_scheduler(require_value(i, argc, argv, arg));
        } else if (arg == "--weight-decay") {
            config.optimizer.weight_decay =
                parse_non_negative_float(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--batch-size") {
            config.train.batch_size = parse_positive_index(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--epochs") {
            const int epochs = parse_integer<int>(require_value(i, argc, argv, arg), arg);
            if (epochs <= 0) {
                throw std::invalid_argument("--epochs must be > 0");
            }
            config.train.epochs = epochs;
        } else if (arg == "--augment") {
            config.augment = true;
        } else if (arg == "--save-checkpoint") {
            config.save_checkpoint_path =
                parse_non_empty_path(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--resume") {
            config.resume_path = parse_non_empty_path(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--seed") {
            const std::uint32_t seed =
                parse_integer<std::uint32_t>(require_value(i, argc, argv, arg), arg);
            config.cnn.seed = seed;
            config.train.seed = seed;
        } else if (arg == "--max-train") {
            config.max_train_samples = parse_positive_index(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--max-test") {
            config.max_test_samples = parse_positive_index(require_value(i, argc, argv, arg), arg);
        } else {
            throw std::invalid_argument(std::string("Unknown or unexpected argument: ") +
                                        std::string(arg));
        }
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
        << "  --dataset <name>          mnist|fashion_mnist|cifar10 (default: mnist)\n"
        << "  --data-dir <path>         Dataset directory override (default: data/<dataset>)\n"
        << "  --max-train <N>           Cap number of loaded training samples (> 0)\n"
        << "  --max-test <N>            Cap number of loaded test samples (> 0)\n"
        << "  --augment                 Enable training-only image augmentation\n\n"
        << "Model options:\n"
        << "  --arch <name>             lenet|convnet|mini_resnet (default: convnet)\n"
        << "  --activation <name>       relu|leaky_relu|elu|sigmoid|tanh|silu|gelu (default: "
           "relu)\n\n"
        << "Optimizer & scheduler options:\n"
        << "  --optimizer <name>        sgd|adam|adamw (default: adamw)\n"
        << "  --lr <rate>               Learning rate (default: 1e-3 for adam/adamw, 0.05 for "
           "sgd)\n"
        << "  --scheduler <name>        none|cosine|step (default: none)\n"
        << "  --weight-decay <wd>       Weight decay coefficient >= 0 (default: 0.0)\n\n"
        << "Training & checkpoint options:\n"
        << "  --batch-size <B>          Mini-batch size > 0 (default: 64)\n"
        << "  --epochs <E>              Number of epochs (additional epochs on --resume; default: "
           "10)\n"
        << "  --save-checkpoint <path>  Save best-loss AICP v1 checkpoint to path\n"
        << "  --resume <path>           Resume model, optimizer, and scheduler from AICP "
           "checkpoint\n"
        << "  --seed <S>                Deterministic RNG seed (default: 42)\n"
        << "  -h, --help                Show this help message and exit\n";
    return oss.str();
}

}  // namespace ai::cnn
