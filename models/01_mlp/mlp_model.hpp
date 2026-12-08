/**
 * @file mlp_model.hpp
 * @brief Stage 1 MLP topology configuration and builder delegating generic factories to ai_core.
 */

#pragma once

#include "ai/factories.hpp"
#include "ai/init.hpp"
#include "ai/optimizers.hpp"
#include "ai/sequential.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <vector>

namespace ai::mlp {

/**
 * @brief Supported hidden-layer activation functions (re-exported from ai_core).
 */
using ActivationType = ai::ActivationType;

/**
 * @brief Supported decoupled parameter optimizers (re-exported from ai_core).
 */
using OptimizerType = ai::OptimizerType;

/**
 * @brief Hyperparameter configuration for building an ai::Optimizer (re-exported from ai_core).
 */
using OptimizerConfig = ai::OptimizerConfig;

using ai::build_optimizer;
using ai::recommended_init;
using ai::to_string;

/**
 * @brief Architectural and initialization configuration for an MLP built with build_mlp().
 */
struct MLPConfig {
    Eigen::Index input_dim{784};                    ///< Input feature width per sample (must be > 0).
    Eigen::Index num_classes{10};                   ///< Output logit dimension / class count (must be >= 1).
    std::vector<Eigen::Index> hidden_dims{256, 128};  ///< Hidden widths (empty for linear baseline; entries > 0).
    ActivationType activation{ActivationType::ReLU};  ///< Activation inserted after each hidden Linear layer.
    float dropout{0.0f};                            ///< Inverted dropout rate in [0.0f, 1.0f); 0 omits Dropout.
    std::uint32_t seed{42U};                        ///< Base RNG seed used to derive per-layer seeds.
};

/**
 * @brief Builds a configurable Sequential MLP producing raw class logits.
 *
 * For each hidden width h in config.hidden_dims, appends:
 *   1. ai::Linear(prev_dim, h, ai::recommended_init(config.activation), layer_seed)
 *   2. ai::make_activation(config.activation)
 *   3. ai::Dropout(config.dropout, dropout_seed) if config.dropout > 0.0f
 * Finally appends an output ai::Linear(prev_dim, config.num_classes, ai::InitStrategy::Xavier, out_seed)
 * without trailing Softmax so outputs pair directly with ai::CrossEntropyLoss.
 *
 * @param config Validated MLP architecture and RNG seed specification.
 * @return Owning unique_ptr to the constructed ai::Sequential model.
 * @throws std::invalid_argument If input_dim <= 0, num_classes < 1, any hidden width is <= 0,
 *         dropout is non-finite or outside [0.0f, 1.0f), or activation is invalid.
 */
[[nodiscard]] std::unique_ptr<ai::Sequential> build_mlp(const MLPConfig& config);

}  // namespace ai::mlp
