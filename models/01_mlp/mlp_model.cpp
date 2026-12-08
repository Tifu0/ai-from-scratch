#include "mlp_model.hpp"

#include "ai/linear.hpp"
#include "ai/regularization.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ai::mlp {

namespace {

std::uint32_t derive_seed(std::uint32_t base_seed, std::uint32_t index) noexcept {
    // Weyl sequence + SplitMix32 finalizer guarantees distinct deterministic seeds per layer.
    std::uint32_t z = base_seed + index * 0x9E3779B9U;
    z = (z ^ (z >> 16U)) * 0x85EBCA6BU;
    z = (z ^ (z >> 13U)) * 0xC2B2AE35U;
    return z ^ (z >> 16U);
}

}  // namespace

std::unique_ptr<ai::Sequential> build_mlp(const MLPConfig& config) {
    if (config.input_dim <= 0) {
        throw std::invalid_argument("MLPConfig::input_dim must be > 0");
    }
    if (config.num_classes < 1) {
        throw std::invalid_argument("MLPConfig::num_classes must be >= 1");
    }
    if (ai::to_string(config.activation) == "unknown") {
        throw std::invalid_argument("MLPConfig::activation is not a valid ActivationType");
    }
    if (!std::isfinite(config.dropout) || config.dropout < 0.0f || config.dropout >= 1.0f) {
        throw std::invalid_argument("MLPConfig::dropout must be finite and in [0.0, 1.0)");
    }
    if (std::any_of(config.hidden_dims.begin(), config.hidden_dims.end(), [](Eigen::Index dim) {
            return dim <= 0;
        })) {
        throw std::invalid_argument("All MLPConfig::hidden_dims entries must be > 0");
    }

    auto model = std::make_unique<ai::Sequential>();
    const ai::InitStrategy hidden_init = ai::recommended_init(config.activation);
    Eigen::Index prev_dim = config.input_dim;
    std::uint32_t seed_index = 0U;

    for (const Eigen::Index hidden_dim : config.hidden_dims) {
        model->add<ai::Linear>(
            prev_dim, hidden_dim, hidden_init, derive_seed(config.seed, seed_index++), true);
        model->add(ai::make_activation(config.activation));
        if (config.dropout > 0.0f) {
            model->add<ai::Dropout>(config.dropout, derive_seed(config.seed, seed_index++));
        }
        prev_dim = hidden_dim;
    }

    model->add<ai::Linear>(
        prev_dim, config.num_classes, ai::InitStrategy::Xavier, derive_seed(config.seed, seed_index), true);
    return model;
}

}  // namespace ai::mlp
