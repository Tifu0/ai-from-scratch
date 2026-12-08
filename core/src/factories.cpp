#include "ai/factories.hpp"

#include "ai/activations.hpp"

#include <stdexcept>
#include <utility>

namespace ai {

InitStrategy recommended_init(ActivationType activation) noexcept {
    switch (activation) {
        case ActivationType::ReLU:
        case ActivationType::LeakyReLU:
        case ActivationType::ELU:
        case ActivationType::SiLU:
        case ActivationType::GELU:
            return InitStrategy::He;
        case ActivationType::Sigmoid:
        case ActivationType::Tanh:
            return InitStrategy::Xavier;
    }
    return InitStrategy::Xavier;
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

std::unique_ptr<Module> make_activation(ActivationType activation) {
    switch (activation) {
        case ActivationType::ReLU:
            return std::make_unique<ReLU>();
        case ActivationType::LeakyReLU:
            return std::make_unique<LeakyReLU>();
        case ActivationType::ELU:
            return std::make_unique<ELU>();
        case ActivationType::Sigmoid:
            return std::make_unique<Sigmoid>();
        case ActivationType::Tanh:
            return std::make_unique<Tanh>();
        case ActivationType::SiLU:
            return std::make_unique<SiLU>();
        case ActivationType::GELU:
            return std::make_unique<GELU>(GeluApproximation::Exact);
    }
    throw std::invalid_argument("Unsupported ActivationType enumerator");
}

std::unique_ptr<Optimizer> build_optimizer(const OptimizerConfig& config,
                                           std::vector<Parameter*> parameters) {
    switch (config.type) {
        case OptimizerType::SGD:
            return std::make_unique<SGD>(std::move(parameters),
                                         config.lr,
                                         config.momentum,
                                         config.weight_decay,
                                         config.nesterov);
        case OptimizerType::Adam:
            return std::make_unique<Adam>(std::move(parameters),
                                          config.lr,
                                          config.beta1,
                                          config.beta2,
                                          config.eps,
                                          config.weight_decay);
        case OptimizerType::AdamW:
            return std::make_unique<AdamW>(std::move(parameters),
                                           config.lr,
                                           config.beta1,
                                           config.beta2,
                                           config.eps,
                                           config.weight_decay);
    }
    throw std::invalid_argument("OptimizerConfig::type is not a valid OptimizerType");
}

}  // namespace ai
