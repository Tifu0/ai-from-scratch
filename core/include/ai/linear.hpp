/**
 * @file linear.hpp
 * @brief Fully connected affine layer over N-D Row-Major Tensors and initialization strategies.
 */

#pragma once

#include "ai/init.hpp"
#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace ai {

/**
 * @brief Batched fully connected affine transformation layer: Y = X * W^T (+ b).
 *
 * Operates on N-D Row-Major Tensor inputs of any rank >= 2 with shape (d_0, ..., d_{k-2}, in_features)
 * by projecting leading dimensions via O(1) flatten_last_dim() and restoring the logical shape
 * (d_0, ..., d_{k-2}, out_features) on output. Inherits non-copyable, non-movable semantics from
 * Module so Parameter addresses remain stable for external optimizers.
 */
class Linear : public Module {
public:
    /**
     * @brief Constructs a Linear layer with deterministic weight initialization.
     * @param in_features Number of input features per sample (must be > 0).
     * @param out_features Number of output features per sample (must be > 0).
     * @param init_strategy Weight initialization distribution strategy (He or Xavier).
     * @param seed Explicit RNG seed passed to std::mt19937 for reproducibility.
     * @param use_bias Whether to allocate and apply a zero-initialized 1D bias vector.
     * @throws std::invalid_argument If in_features <= 0, out_features <= 0, or init_strategy is invalid.
     */
    Linear(Eigen::Index in_features,
           Eigen::Index out_features,
           InitStrategy init_strategy,
           std::uint32_t seed,
           bool use_bias = true);

    /**
     * @brief Computes the batched affine forward pass and caches input when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 2 with last dimension == in_features().
     * @return Contiguous output Tensor with leading dims preserved and last dim == out_features().
     * @throws std::invalid_argument If input is empty, rank < 2, or trailing dim != in_features().
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradients and accumulates weight and bias gradients.
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Input gradient Tensor matching the last forward() input shape.
     * @throws std::logic_error If called before a grad-enabled forward() or parameter invariants fail.
     * @throws std::invalid_argument If grad_output shape differs from the last forward() output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_, &bias_} when has_bias() is true, or {&weight_} otherwise.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns named non-owning pointers to owned trainable parameters.
     * @return {{"weight", &weight_}, {"bias", &bias_}} when has_bias(), else {{"weight", &weight_}}.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the expected input feature dimension.
     * @return Number of input features (D_in).
     */
    [[nodiscard]] Eigen::Index in_features() const noexcept;

    /**
     * @brief Returns the output feature dimension.
     * @return Number of output features (D_out).
     */
    [[nodiscard]] Eigen::Index out_features() const noexcept;

    /**
     * @brief Reports whether this layer includes a trainable bias vector.
     * @return True if bias is enabled; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to the weight parameter of shape (D_out, D_in).
     * @return Const reference to the weight Parameter.
     */
    [[nodiscard]] const Parameter& weight() const noexcept;

    /**
     * @brief Returns read-only access to the 1D bias parameter.
     * @return Const reference to the bias Parameter of shape (D_out), or empty if !has_bias().
     */
    [[nodiscard]] const Parameter& bias() const noexcept;

private:
    Eigen::Index in_features_;
    Eigen::Index out_features_;
    bool use_bias_;
    Parameter weight_;
    Parameter bias_;
    Tensor cached_input_;
};

}  // namespace ai
