/**
 * @file linear.hpp
 * @brief Fully connected affine layer and weight initialization strategies.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/parameter.hpp"

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace ai {

/**
 * @brief Weight initialization strategy for trainable linear projections.
 */
enum class InitStrategy {
    He,     ///< Kaiming normal initialization with stddev sqrt(2 / in_features).
    Xavier  ///< Glorot normal initialization with stddev sqrt(2 / (in_features + out_features)).
};

/**
 * @brief Batched fully connected affine transformation layer: Y = X * W^T (+ 1_B * b).
 *
 * Operates on 2D mini-batch matrices of shape (B, in_features) and produces
 * (B, out_features). Inherits non-copyable, non-movable semantics from Module
 * so Parameter addresses remain stable for external optimizers.
 */
class Linear : public Module {
public:
    /**
     * @brief Constructs a Linear layer with deterministic weight initialization.
     * @param in_features Number of input features per sample (must be > 0).
     * @param out_features Number of output features per sample (must be > 0).
     * @param init_strategy Weight initialization distribution strategy (He or Xavier).
     * @param seed Explicit RNG seed passed to std::mt19937 for reproducibility.
     * @param use_bias Whether to allocate and apply a zero-initialized bias vector.
     * @throws std::invalid_argument If in_features <= 0, out_features <= 0, or init_strategy is invalid.
     */
    Linear(Eigen::Index in_features,
           Eigen::Index out_features,
           InitStrategy init_strategy,
           std::uint32_t seed,
           bool use_bias = true);

    /**
     * @brief Computes the batched affine forward pass and caches input for backward.
     * @param input Input activation matrix of shape (B, in_features) with B >= 1.
     * @return Output activation matrix of shape (B, out_features).
     * @throws std::invalid_argument If input has zero rows or input.cols() != in_features().
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradients and accumulates weight and bias gradients.
     * @param grad_output Upstream gradient matrix of shape (B, out_features) matching last forward.
     * @return Gradient matrix with respect to input of shape (B, in_features).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from (B, out_features).
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_, &bias_} when has_bias() is true, or {&weight_} otherwise.
     */
    std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns the expected input feature dimension.
     * @return Number of input features (D_in).
     */
    Eigen::Index in_features() const noexcept;

    /**
     * @brief Returns the output feature dimension.
     * @return Number of output features (D_out).
     */
    Eigen::Index out_features() const noexcept;

    /**
     * @brief Reports whether this layer includes a trainable bias vector.
     * @return True if bias is enabled; false otherwise.
     */
    bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to the weight parameter of shape (D_out, D_in).
     * @return Const reference to the weight Parameter.
     */
    const Parameter& weight() const noexcept;

    /**
     * @brief Returns read-only access to the bias parameter.
     * @return Const reference to the bias Parameter of shape (1, D_out), or empty if !has_bias().
     */
    const Parameter& bias() const noexcept;

private:
    Eigen::Index in_features_;
    Eigen::Index out_features_;
    bool use_bias_;
    Parameter weight_;
    Parameter bias_;
    Eigen::MatrixXf cached_input_;
};

}  // namespace ai
