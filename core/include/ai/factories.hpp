/**
 * @file factories.hpp
 * @brief Declarative activation and optimizer configuration types and factory functions.
 */

#pragma once

#include "ai/init.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace ai {

/**
 * @brief Supported element-wise hidden-layer activation functions.
 */
enum class ActivationType : std::uint8_t {
    ReLU,       ///< Rectified Linear Unit: max(0, x).
    LeakyReLU,  ///< Leaky ReLU with default negative slope 0.01.
    ELU,        ///< Exponential Linear Unit with default alpha 1.0.
    Sigmoid,    ///< Numerically stable logistic sigmoid.
    Tanh,       ///< Hyperbolic tangent.
    SiLU,       ///< Sigmoid Linear Unit (Swish, beta = 1).
    GELU        ///< Gaussian Error Linear Unit (exact error-function formulation).
};

/**
 * @brief Supported decoupled parameter optimizer families.
 */
enum class OptimizerType : std::uint8_t {
    SGD,   ///< Stochastic Gradient Descent with optional momentum, Nesterov, and L2 decay.
    Adam,  ///< Adaptive Moment Estimation with coupled L2 weight decay.
    AdamW  ///< Adaptive Moment Estimation with decoupled weight decay.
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
 * @param activation Hidden activation function selected for the layer or network.
 * @return InitStrategy::He for ReLU/LeakyReLU/ELU/SiLU/GELU; InitStrategy::Xavier for Sigmoid/Tanh
 *         or as a safe fallback for unrecognized enumerators.
 */
[[nodiscard]] InitStrategy recommended_init(ActivationType activation) noexcept;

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
 * @brief Instantiates an activation Module corresponding to the specified ActivationType.
 * @param activation Activation family selector (GELU uses GeluApproximation::Exact;
 *        LeakyReLU and ELU use their default parameters).
 * @return Owning unique_ptr to the constructed activation Module.
 * @throws std::invalid_argument If activation is not a valid ActivationType enumerator.
 */
[[nodiscard]] std::unique_ptr<Module> make_activation(ActivationType activation);

/**
 * @brief Builds a decoupled Optimizer bound to the provided parameter pointers.
 * @param config Optimizer family and hyperparameter configuration.
 * @param parameters Non-owning Parameter pointers exposed by the target model.
 * @return Owning unique_ptr to SGD, Adam, or AdamW.
 * @throws std::invalid_argument If config.type is invalid or any hyperparameter/parameter entry
 *         fails underlying optimizer validation.
 */
[[nodiscard]] std::unique_ptr<Optimizer> build_optimizer(const OptimizerConfig& config,
                                                       std::vector<Parameter*> parameters);

}  // namespace ai
