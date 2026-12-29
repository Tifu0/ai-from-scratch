#include "cli_utils.hpp"

#include <cmath>
#include <limits>

namespace ai::models {

std::string_view require_value(int& index, int argc, char* argv[], std::string_view flag) {
    if (index + 1 >= argc || argv[index + 1] == nullptr) {
        throw std::invalid_argument(std::string("Missing value for flag ") + std::string(flag));
    }
    ++index;
    return std::string_view(argv[index]);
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
    // Accept valid float32 subnormals (result_out_of_range with non-zero finite value)
    // while rejecting values that underflow completely to zero or overflow.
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

float parse_positive_float(std::string_view text, std::string_view flag) {
    const float value = parse_float(text, flag);
    if (value <= 0.0f) {
        throw std::invalid_argument(std::string(flag) + " must be finite and > 0.0 (got '" +
                                    std::string(text) + "')");
    }
    return value;
}

float parse_unit_interval_open_right(std::string_view text, std::string_view flag) {
    const float value = parse_float(text, flag);
    if (value < 0.0f || value >= 1.0f) {
        throw std::invalid_argument(std::string(flag) + " must be finite and in [0.0, 1.0) (got '" +
                                    std::string(text) + "')");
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

int parse_positive_int(std::string_view text, std::string_view flag) {
    const int value = parse_integer<int>(text, flag);
    if (value <= 0) {
        throw std::invalid_argument(std::string(flag) + " must be > 0");
    }
    return value;
}

std::size_t parse_positive_size(std::string_view text, std::string_view flag) {
    const std::int64_t value = parse_integer<std::int64_t>(text, flag);
    if (value <= 0) {
        throw std::invalid_argument(std::string(flag) + " must be > 0");
    }
    return static_cast<std::size_t>(value);
}

std::size_t parse_nonneg_size(std::string_view text, std::string_view flag) {
    const std::int64_t value = parse_integer<std::int64_t>(text, flag);
    if (value < 0) {
        throw std::invalid_argument(std::string(flag) + " must be >= 0");
    }
    return static_cast<std::size_t>(value);
}

std::uint32_t parse_u32_seed(std::string_view text, std::string_view flag) {
    const std::int64_t value = parse_integer<std::int64_t>(text, flag);
    if (value < 0 || value > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument(std::string(flag) + " must be in [0, UINT32_MAX]");
    }
    return static_cast<std::uint32_t>(value);
}

ai::ActivationType parse_activation(std::string_view text) {
    if (text == "relu") {
        return ai::ActivationType::ReLU;
    }
    if (text == "leaky_relu") {
        return ai::ActivationType::LeakyReLU;
    }
    if (text == "elu") {
        return ai::ActivationType::ELU;
    }
    if (text == "sigmoid") {
        return ai::ActivationType::Sigmoid;
    }
    if (text == "tanh") {
        return ai::ActivationType::Tanh;
    }
    if (text == "silu") {
        return ai::ActivationType::SiLU;
    }
    if (text == "gelu") {
        return ai::ActivationType::GELU;
    }
    throw std::invalid_argument("Invalid --activation '" + std::string(text) +
                                "' (expected relu|leaky_relu|elu|sigmoid|tanh|silu|gelu)");
}

ai::OptimizerType parse_optimizer(std::string_view text) {
    if (text == "sgd") {
        return ai::OptimizerType::SGD;
    }
    if (text == "adam") {
        return ai::OptimizerType::Adam;
    }
    if (text == "adamw") {
        return ai::OptimizerType::AdamW;
    }
    throw std::invalid_argument("Invalid --optimizer '" + std::string(text) +
                                "' (expected sgd|adam|adamw)");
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

ai::NormType parse_norm(std::string_view text) {
    if (text == "layernorm") {
        return ai::NormType::LayerNorm;
    }
    if (text == "rmsnorm") {
        return ai::NormType::RMSNorm;
    }
    throw std::invalid_argument("Invalid --norm '" + std::string(text) +
                                "' (expected layernorm|rmsnorm)");
}

ai::FFNType parse_ffn(std::string_view text) {
    if (text == "gelu") {
        return ai::FFNType::GELU;
    }
    if (text == "swiglu") {
        return ai::FFNType::SwiGLU;
    }
    throw std::invalid_argument("Invalid --ffn '" + std::string(text) + "' (expected gelu|swiglu)");
}

std::filesystem::path parse_non_empty_path(std::string_view text, std::string_view flag) {
    if (text.empty()) {
        throw std::invalid_argument(std::string(flag) + " path must not be empty");
    }
    return std::filesystem::path(text);
}

}  // namespace ai::models
