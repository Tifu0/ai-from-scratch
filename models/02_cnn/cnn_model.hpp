/**
 * @file cnn_model.hpp
 * @brief Stage 2 CNN topology configuration and builder composing ai_core spatial primitives.
 */

#pragma once

#include "ai/factories.hpp"
#include "ai/init.hpp"
#include "ai/optimizers.hpp"
#include "ai/sequential.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <string_view>

namespace ai::cnn {

/**
 * @brief Supported element-wise activation functions (re-exported from ai_core).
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
 * @brief Supported Stage 2 convolutional neural network architectures.
 */
enum class CNNArch : std::uint8_t {
    LeNet,      ///< Compact LeNet-5 style network with Conv2D, AvgPool2D, Flatten, and Linear head.
    ConvNet,    ///< Three Conv-BN-Act stages with MaxPool2D, AdaptiveAvgPool2D, and Linear head.
    MiniResNet  ///< Conv-BN-Act stem, three ResidualBlock stages, AdaptiveAvgPool2D, and Linear head.
};

/**
 * @brief Returns a canonical lowercase name for a CNNArch enumerator.
 * @param arch Architecture enumerator to format.
 * @return String view naming the architecture, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(CNNArch arch) noexcept;

/**
 * @brief Architectural and initialization configuration for a CNN built with build_cnn().
 */
struct CNNConfig {
    CNNArch arch{CNNArch::ConvNet};  ///< Architecture family selector.
    Eigen::Index in_channels{1};     ///< Input channel count C (must be > 0).
    Eigen::Index image_h{28};        ///< Input image height H (must be > 0).
    Eigen::Index image_w{28};        ///< Input image width W (must be > 0).
    Eigen::Index num_classes{10};    ///< Output logit count / classes (must be >= 1).
    ActivationType activation{ActivationType::ReLU};  ///< Activation used in hidden layers/blocks.
    std::uint32_t seed{42U};  ///< Base RNG seed for deterministic layer init.
};

/**
 * @brief Builds a configurable Sequential CNN accepting NCHW inputs and outputting raw class logits.
 *
 * All convolutions immediately preceding BatchNorm2D disable bias. The final Linear head uses
 * InitStrategy::Xavier without trailing Softmax or LogSoftmax for direct pairing with
 * ai::CrossEntropyLoss.
 *
 * - LeNet: Conv(C->6, 5x5, p=2) -> Act -> AvgPool2D(2x2) -> Conv(6->16, 5x5, p=0) -> Act ->
 *   AvgPool2D(2x2) -> Flatten -> Linear(16*h2*w2->120) -> Act -> Linear(120->84) -> Act ->
 *   Linear(84->num_classes). Requires image_h >= 12 and image_w >= 12.
 * - ConvNet: Conv-BN-Act(C->16, 3x3, p=1) -> MaxPool2D(2x2) -> Conv-BN-Act(16->32, 3x3, p=1) ->
 *   MaxPool2D(2x2) -> Conv-BN-Act(32->64, 3x3, p=1) -> AdaptiveAvgPool2D(1x1) -> Flatten ->
 *   Linear(64->num_classes). Requires image_h >= 4 and image_w >= 4.
 * - MiniResNet: Conv-BN-Act(C->16, 3x3, p=1) -> ResidualBlock(16->16, s=1) -> Act ->
 *   ResidualBlock(16->32, s=2) -> Act -> ResidualBlock(32->64, s=2) -> Act ->
 *   AdaptiveAvgPool2D(1x1) -> Flatten -> Linear(64->num_classes).
 *
 * @param config Validated CNN architecture, input shape, activation, and RNG seed specification.
 * @return Owning unique_ptr to the constructed ai::Sequential model.
 * @throws std::invalid_argument If channels, spatial extents, or num_classes are out of range,
 *         arch or activation is unrecognized, or spatial extents are too small for the selected arch.
 */
[[nodiscard]] std::unique_ptr<ai::Sequential> build_cnn(const CNNConfig& config);

}  // namespace ai::cnn
