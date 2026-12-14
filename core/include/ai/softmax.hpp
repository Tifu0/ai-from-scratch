/**
 * @file softmax.hpp
 * @brief Last-axis Softmax and LogSoftmax normalization modules over N-D Tensors.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/tensor.hpp"

namespace ai {

/**
 * @brief Batched last-axis Softmax normalization layer over N-D Row-Major Tensors.
 *
 * Maps a Tensor of rank >= 2 with shape (d_0, ..., d_{k-2}, C) to probabilities P of the
 * same shape via O(1) flatten_last_dim() projection and max-shift stabilization along C.
 * Inherits non-copyable, non-movable semantics and empty trainable parameters from Module.
 */
class Softmax : public Module {
public:
    /**
     * @brief Computes numerically stable last-axis Softmax and caches output P when grad is enabled.
     * @param input Non-empty logit Tensor of rank >= 2.
     * @return Probability Tensor P matching input.shape() whose last-axis slices sum to 1.0f.
     * @throws std::invalid_argument If input is empty or rank < 2.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes last-axis Jacobian-vector product dX = P * (dY - sum(dY * P)).
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Input gradient Tensor matching the last forward() input shape.
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    Tensor cached_output_;
};

class CrossEntropyLoss;

/**
 * @brief Batched last-axis LogSoftmax normalization layer over N-D Row-Major Tensors.
 *
 * Maps a Tensor of rank >= 2 with shape (d_0, ..., d_{k-2}, C) to log-probabilities
 * Y = log(Softmax(X)) via max-shifted log-sum-exp along the last axis.
 */
class LogSoftmax : public Module {
public:
    /**
     * @brief Computes numerically stable last-axis LogSoftmax and caches Y when grad is enabled.
     * @param input Non-empty logit Tensor of rank >= 2.
     * @return Log-probability Tensor Y matching input.shape() with entries <= 0.0f.
     * @throws std::invalid_argument If input is empty or rank < 2.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes last-axis Jacobian-vector product dX = dY - exp(Y) * sum(dY).
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Input gradient Tensor matching the last forward() input shape.
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    friend class CrossEntropyLoss;

    Tensor forward_unchecked(const Tensor& input);

    Tensor cached_output_;
};

}  // namespace ai
