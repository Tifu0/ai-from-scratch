/**
 * @file mlp_model.hpp
 * @brief Declarative configuration and factory functions for Stage 1 MLP models and optimizers.
 */

#pragma once

#include "ai/init.hpp"
#include "ai/optimizers.hpp"
#include "ai/sequential.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace ai::mlp {

/**
 * @brief Supported hidden-layer activation functions for configurable MLPs.
 */
enum class ActivationType {
    ReLU,       ///< Rectified Linear Unit: max(0, x).
    LeakyReLU,  ///< Leaky ReLU with default negative slope 0.01.
    ELU,        ///< Exponential Linear Unit with default alpha 1.0.
    Sigmoid,    ///< Numerically stable logistic sigmoid.
    Tanh,       ///< Hyperbolic tangent.
    SiLU,       ///< Sigmoid Linear Unit (Swish, beta = 1).
    GELU        ///< Gaussian Error Linear Unit (exact error-function formulation).
};

/**
 * @brief Supported decoupled parameter optimizers for Stage 1 MLP training.
 */
enum class OptimizerType {
    SGD,    ///< Stochastic Gradient Descent with optional momentum, Nesterov, and L2 decay.
    Adam,   ///< Adaptive Moment Estimation with coupled L2 weight decay.
    AdamW   ///< Adaptive Moment Estimation with decoupled weight decay.
};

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
 * @brief Hyperparameter configuration for constructing an ai::Optimizer via build_optimizer().
 */
struct OptimizerConfig {
    OptimizerType type{OptimizerType::AdamW};  ///< Concrete optimizer family to instantiate.
    float lr{1e-3f};                           ///< Learning rate (must be finite and >= 0.0f).
    float momentum{0.0f};                      ///< SGD momentum coefficient (finite and >= 0.0f).
    float weight_decay{0.0f};                  ///< L2 / decoupled weight-decay coefficient (>= 0.0f).
    bool nesterov{false};                      ///< Enables Nesterov accelerated momentum for SGD.
    float beta1{0.9f};                         ///< Adam/AdamW first-moment decay rate in [0.0f, 1.0f).
    float beta2{0.999f};                       ///< Adam/AdamW second-moment decay rate in [0.0f, 1.0f).
    float eps{1e-8f};                          ///< Adam/AdamW denominator stability constant (> 0.0f).
};

/**
 * @brief Returns the recommended weight initialization strategy for a given activation.
 * @param activation Hidden activation function selected for the network.
 * @return ai::InitStrategy::He for ReLU/LeakyReLU/ELU/SiLU/GELU; ai::InitStrategy::Xavier for Sigmoid/Tanh.
 */
[[nodiscard]] ai::InitStrategy recommended_init(ActivationType activation) noexcept;

/**
 * @brief Returns a canonical lowercase name for an ActivationType enumerator.
 * @param activation Activation enumerator to format.
 * @return String view naming the activation, or "unknown" if invalid.
 */
[[nodiscard]] std::string_view to_string(ActivationType activation) noexcept;

/**
 * @brief Returns a canonical lowercase name for an OptimizerType enumerator.
 * @param optimizer Optimizer enumerator to format.
 * @return String view naming the optimizer, or "unknown" if invalid.
 */
[[nodiscard]] std::string_view to_string(OptimizerType optimizer) noexcept;

/**
 * @brief Builds a configurable Sequential MLP producing raw class logits.
 *
 * For each hidden width h in config.hidden_dims, appends:
 *   1. ai::Linear(prev_dim, h, recommended_init(config.activation), layer_seed)
 *   2. Selected activation module (using ai::GeluApproximation::Exact for GELU)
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

/**
 * @brief Builds a decoupled ai::Optimizer bound to the provided parameter pointers.
 * @param config Optimizer family and hyperparameter configuration.
 * @param parameters Non-owning Parameter pointers exposed by the target model.
 * @return Owning unique_ptr to ai::SGD, ai::Adam, or ai::AdamW.
 * @throws std::invalid_argument If config.type is invalid or any hyperparameter/parameter entry
 *         fails underlying optimizer validation.
 */
[[nodiscard]] std::unique_ptr<ai::Optimizer> build_optimizer(const OptimizerConfig& config,
                                               std::vector<ai::Parameter*> parameters);

}  // namespace ai::mlp
