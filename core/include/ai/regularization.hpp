/**
 * @file regularization.hpp
 * @brief Stochastic regularization layers (Dropout) over N-D Row-Major Tensors.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <cstdint>

namespace ai {

/**
 * @brief Inverted Dropout regularization layer operating over N-D Row-Major Tensors.
 *
 * During training mode (`is_training() == true`) with `p > 0.0f`, independently zeroes
 * each activation with probability `p` and scales retained elements by `1.0f / (1.0f - p)`
 * so expected activations remain unbiased. During evaluation mode (`is_training() == false`)
 * or when `p == 0.0f`, acts as an exact identity without advancing the RNG stream.
 *
 * Inherits non-copyable, non-movable semantics from Module, exposes an empty
 * parameter list, and leaves zero_grad() as a no-op.
 */
class Dropout final : public Module {
public:
    /**
     * @brief Constructs a Dropout layer with explicit drop probability and RNG seed.
     * @param p Probability of zeroing each activation; must be finite and in [0.0f, 1.0f).
     * @param seed Explicit RNG seed passed to the internal 32-bit PCG PRNG for reproducible masks.
     * @throws std::invalid_argument If p is non-finite (NaN/Inf), < 0.0f, or >= 1.0f.
     */
    Dropout(float p, std::uint32_t seed);

    /**
     * @brief Returns the configured dropout probability.
     * @return Drop probability p in [0.0f, 1.0f).
     */
    [[nodiscard]] float p() const noexcept;

    /**
     * @brief Returns read-only access to the internal scaled mask Tensor.
     * @return Const reference to the cached mask Tensor.
     */
    [[nodiscard]] const Tensor& cached_mask() const noexcept;

    /**
     * @brief Applies inverted dropout in training mode or identity clone in evaluation mode.
     * @param input Non-empty activation Tensor of rank >= 1.
     * @return Output Tensor matching input.shape().
     * @throws std::invalid_argument If input is empty, preserving prior cached state and RNG stream.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Propagates upstream gradients using the mask/mode captured in the last forward().
     * @param grad_output Upstream gradient Tensor matching the last forward() shape.
     * @return Input gradient Tensor matching the last forward() shape.
     * @throws std::logic_error If called before any successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from the last forward() shape.
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    float p_;
    std::uint64_t rng_state_{0};
    std::uint64_t rng_inc_{0};
    Tensor cached_mask_;
    TensorShape last_shape_;
    bool last_forward_was_training_{false};
};

}  // namespace ai
