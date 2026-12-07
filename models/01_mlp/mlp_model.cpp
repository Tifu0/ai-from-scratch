#include "mlp_model.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/regularization.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ai::mlp {

namespace {

bool is_valid_activation(ActivationType activation) noexcept {
    switch (activation) {
        case ActivationType::ReLU:
        case ActivationType::LeakyReLU:
        case ActivationType::ELU:
        case ActivationType::Sigmoid:
        case ActivationType::Tanh:
        case ActivationType::SiLU:
        case ActivationType::GELU:
            return true;
    }
    return false;
}

std::uint32_t derive_seed(std::uint32_t base_seed, std::uint32_t index) noexcept {
    // Weyl sequence + SplitMix32 finalizer guarantees distinct deterministic seeds per layer.
    std::uint32_t z = base_seed + index * 0x9E3779B9U;
    z = (z ^ (z >> 16U)) * 0x85EBCA6BU;
    z = (z ^ (z >> 13U)) * 0xC2B2AE35U;
    return z ^ (z >> 16U);
}

void append_activation(ai::Sequential& model, ActivationType activation) {
    switch (activation) {
        case ActivationType::ReLU:
            model.add<ai::ReLU>();
            return;
        case ActivationType::LeakyReLU:
            model.add<ai::LeakyReLU>();
            return;
        case ActivationType::ELU:
            model.add<ai::ELU>();
            return;
        case ActivationType::Sigmoid:
            model.add<ai::Sigmoid>();
            return;
        case ActivationType::Tanh:
            model.add<ai::Tanh>();
            return;
        case ActivationType::SiLU:
            model.add<ai::SiLU>();
            return;
        case ActivationType::GELU:
            model.add<ai::GELU>(ai::GeluApproximation::Exact);
            return;
    }
    throw std::invalid_argument("Unsupported ActivationType enumerator");
}

}  // namespace

ai::InitStrategy recommended_init(ActivationType activation) noexcept {
    switch (activation) {
        case ActivationType::ReLU:
        case ActivationType::LeakyReLU:
        case ActivationType::ELU:
        case ActivationType::SiLU:
        case ActivationType::GELU:
            return ai::InitStrategy::He;
        case ActivationType::Sigmoid:
        case ActivationType::Tanh:
            return ai::InitStrategy::Xavier;
    }
    return ai::InitStrategy::Xavier;
}

std::string_view to_string(ActivationType activation) noexcept {
    switch (activation) {
        case ActivationType::ReLU:
            return "relu";
        case ActivationType::LeakyReLU:
            return "leaky_relu";
        case ActivationType::ELU:
            return "elu";
        case ActivationType::Sigmoid:
            return "sigmoid";
        case ActivationType::Tanh:
            return "tanh";
        case ActivationType::SiLU:
            return "silu";
        case ActivationType::GELU:
            return "gelu";
    }
    return "unknown";
}

std::string_view to_string(OptimizerType optimizer) noexcept {
    switch (optimizer) {
        case OptimizerType::SGD:
            return "sgd";
        case OptimizerType::Adam:
            return "adam";
        case OptimizerType::AdamW:
            return "adamw";
    }
    return "unknown";
}

std::unique_ptr<ai::Sequential> build_mlp(const MLPConfig& config) {
    if (config.input_dim <= 0) {
        throw std::invalid_argument("MLPConfig::input_dim must be > 0");
    }
    if (config.num_classes < 1) {
        throw std::invalid_argument("MLPConfig::num_classes must be >= 1");
    }
    if (!is_valid_activation(config.activation)) {
        throw std::invalid_argument("MLPConfig::activation is not a valid ActivationType");
    }
    if (!std::isfinite(config.dropout) || config.dropout < 0.0f || config.dropout >= 1.0f) {
        throw std::invalid_argument("MLPConfig::dropout must be finite and in [0.0, 1.0)");
    }
    for (const Eigen::Index hidden_dim : config.hidden_dims) {
        if (hidden_dim <= 0) {
            throw std::invalid_argument("All MLPConfig::hidden_dims entries must be > 0");
        }
    }

    auto model = std::make_unique<ai::Sequential>();
    const ai::InitStrategy hidden_init = recommended_init(config.activation);
    Eigen::Index prev_dim = config.input_dim;
    std::uint32_t seed_index = 0U;

    for (const Eigen::Index hidden_dim : config.hidden_dims) {
        model->add<ai::Linear>(
            prev_dim, hidden_dim, hidden_init, derive_seed(config.seed, seed_index++), true);
        append_activation(*model, config.activation);
        if (config.dropout > 0.0f) {
            model->add<ai::Dropout>(config.dropout, derive_seed(config.seed, seed_index++));
        }
        prev_dim = hidden_dim;
    }

    model->add<ai::Linear>(
        prev_dim, config.num_classes, ai::InitStrategy::Xavier, derive_seed(config.seed, seed_index), true);
    return model;
}

std::unique_ptr<ai::Optimizer> build_optimizer(const OptimizerConfig& config,
                                               std::vector<ai::Parameter*> parameters) {
    switch (config.type) {
        case OptimizerType::SGD:
            return std::make_unique<ai::SGD>(std::move(parameters),
                                             config.lr,
                                             config.momentum,
                                             config.weight_decay,
                                             config.nesterov);
        case OptimizerType::Adam:
            return std::make_unique<ai::Adam>(std::move(parameters),
                                              config.lr,
                                              config.beta1,
                                              config.beta2,
                                              config.eps,
                                              config.weight_decay);
        case OptimizerType::AdamW:
            return std::make_unique<ai::AdamW>(std::move(parameters),
                                               config.lr,
                                               config.beta1,
                                               config.beta2,
                                               config.eps,
                                               config.weight_decay);
    }
    throw std::invalid_argument("OptimizerConfig::type is not a valid OptimizerType");
}

}  // namespace ai::mlp
