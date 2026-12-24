/**
 * @file blocks.hpp
 * @brief Reusable composite convolutional building blocks (ResidualBlock).
 */

#pragma once

#include "ai/conv2d.hpp"
#include "ai/factories.hpp"
#include "ai/module.hpp"
#include "ai/normalization.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ai {

/**
 * @brief Two-convolution residual block: Conv -> BN -> Act -> Conv -> BN + Skip.
 *
 * Automatically instantiates a 1x1 projection convolution followed by BatchNorm2D on the skip
 * branch whenever in_channels != out_channels or stride != 1; otherwise uses an identity skip.
 * No final activation is applied after the residual addition. Inherits non-copyable, non-movable
 * semantics from Module so child Parameter and buffer addresses remain stable.
 */
class ResidualBlock final : public Module {
public:
    /**
     * @brief Constructs a ResidualBlock with deterministic child initialization.
     * @param in_channels Number of input channels (must be > 0).
     * @param out_channels Number of output channels (must be > 0).
     * @param seed Explicit RNG seed used to derive distinct seeds for child convolutions.
     * @param stride Spatial stride applied to the first 3x3 convolution and optional 1x1 skip
     *        projection (must be > 0).
     * @param activation Activation type placed between bn1 and conv2 (defaults to ReLU).
     * @param bn_eps Epsilon passed to all BatchNorm2D children (finite and > 0.0f).
     * @param bn_momentum Momentum passed to all BatchNorm2D children (finite and in [0.0f, 1.0f]).
     * @throws std::invalid_argument If channel counts or stride are <= 0, activation is invalid,
     *         or BatchNorm2D hyperparameters fail validation.
     */
    ResidualBlock(Eigen::Index in_channels,
                  Eigen::Index out_channels,
                  std::uint32_t seed,
                  Eigen::Index stride = 1,
                  ActivationType activation = ActivationType::ReLU,
                  float bn_eps = 1e-5f,
                  float bn_momentum = 0.1f);

    /**
     * @brief Computes Y = main(X) + skip(X) over an NCHW 4D batch tensor.
     * @param input Non-empty 4D NCHW Tensor of shape (B, in_channels, H, W).
     * @return Output Tensor of shape (B, out_channels, H_out, W_out).
     * @throws std::invalid_argument If input shape fails Conv2D or BatchNorm2D validation.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Propagates upstream gradients through main and skip branches and sums dX.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() output.
     * @return Input gradient Tensor matching the last grad-enabled forward() input shape.
     * @throws std::logic_error If called before a successful grad-enabled forward().
     * @throws std::invalid_argument If grad_output shape differs from last forward() output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns deduplicated non-owning pointers to all child trainable parameters.
     * @return Vector of Parameter pointers in deterministic traversal order.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns deduplicated non-owning pointers to all child BatchNorm2D buffers.
     * @return Vector of buffer Tensor pointers in deterministic traversal order.
     */
    [[nodiscard]] std::vector<Tensor*> buffers() override;

    /**
     * @brief Returns deduplicated named parameters using dotted child prefixes.
     * @return Entries under conv1.*, bn1.*, conv2.*, bn2.*, and optional downsample.*.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns deduplicated named buffers using dotted child prefixes.
     * @return Entries under bn1.*, bn2.*, and optional downsample.bn.*.
     */
    [[nodiscard]] std::vector<NamedBuffer> named_buffers() override;

    /**
     * @brief Updates the block training mode and propagates it to all child modules.
     * @param training True for training mode; false for evaluation/inference mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configured input channel count.
     * @return Input channel count.
     */
    [[nodiscard]] Eigen::Index in_channels() const noexcept;

    /**
     * @brief Returns the configured output channel count.
     * @return Output channel count.
     */
    [[nodiscard]] Eigen::Index out_channels() const noexcept;

    /**
     * @brief Returns the configured spatial stride.
     * @return Spatial stride >= 1.
     */
    [[nodiscard]] Eigen::Index stride() const noexcept;

    /**
     * @brief Reports whether the skip branch uses a 1x1 projection + BatchNorm2D.
     * @return True if in_channels() != out_channels() or stride() != 1; false for identity skip.
     */
    [[nodiscard]] bool has_projection() const noexcept;

private:
    ResidualBlock(Eigen::Index in_channels,
                  Eigen::Index out_channels,
                  std::array<std::uint32_t, 3> seeds,
                  Eigen::Index stride,
                  ActivationType activation,
                  float bn_eps,
                  float bn_momentum);

    Eigen::Index in_channels_;
    Eigen::Index out_channels_;
    Eigen::Index stride_;
    bool has_projection_;
    Conv2D conv1_;
    BatchNorm2D bn1_;
    std::unique_ptr<Module> act1_;
    Conv2D conv2_;
    BatchNorm2D bn2_;
    std::unique_ptr<Conv2D> downsample_conv_;
    std::unique_ptr<BatchNorm2D> downsample_bn_;
    TensorShape last_output_shape_;
};

}  // namespace ai
