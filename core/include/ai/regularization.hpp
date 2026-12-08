/**
 * @file regularization.hpp
 * @brief Stochastic regularization layers (Dropout) for neural network modules.
 */

#pragma once

#include "ai/module.hpp"

#include <Eigen/Core>
#include <cstdint>

namespace ai {

/**
 * @brief Inverted Dropout regularization layer operating over 2D activation batches.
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
     * @param seed Explicit RNG seed passed to the internal 32-bit PRNG for reproducible masks.
     * @throws std::invalid_argument If p is non-finite (NaN/Inf), < 0.0f, or >= 1.0f.
     */
    Dropout(float p, std::uint32_t seed);

    /**
     * @brief Returns the configured dropout probability.
     * @return Drop probability p in [0.0f, 1.0f).
     */
    [[nodiscard]] float p() const noexcept;

    /**
     * @brief Returns read-only access to the internal scaled mask buffer.
     * @return Const reference to the cached mask matrix.
     */
    [[nodiscard]] const Eigen::MatrixXf& cached_mask() const noexcept;

    /**
     * @brief Applies inverted dropout in training mode or identity in evaluation mode.
     * @param input Non-empty activation matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output activation matrix of shape (B, D).
     * @throws std::invalid_argument If input has zero rows or zero columns, preserving
     *         all prior cached state and RNG stream on failure.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Propagates upstream gradients using the mask/mode captured in the last forward().
     * @param grad_output Upstream gradient matrix matching the last forward() shape (B, D).
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before any successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from the last forward() shape.
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    float p_;
    std::uint64_t rng_state_{0};
    std::uint64_t rng_inc_{0};
    Eigen::MatrixXf cached_mask_;
    Eigen::Index last_rows_{0};
    Eigen::Index last_cols_{0};
    bool last_forward_was_training_{false};
};

}  // namespace ai
