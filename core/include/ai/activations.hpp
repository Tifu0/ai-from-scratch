/**
 * @file activations.hpp
 * @brief Batched element-wise activation modules for neural network layers.
 */

#pragma once

#include "ai/module.hpp"

#include <Eigen/Dense>

namespace ai {

/**
 * @brief Batched Rectified Linear Unit activation: Y = max(0, X).
 *
 * Operates element-wise on 2D mini-batch matrices of shape (B, D) with B >= 1
 * and D >= 1. Inherits non-copyable, non-movable semantics from Module and
 * exposes no trainable parameters.
 */
class ReLU : public Module {
public:
    /**
     * @brief Constructs a ReLU activation module.
     */
    ReLU() = default;

    /**
     * @brief Computes element-wise max(0, input) and caches input for backward.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Activated batch matrix of shape (B, D).
     * @throws std::invalid_argument If input.rows() == 0 or input.cols() == 0.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Propagates upstream gradients through the cached ReLU mask (X > 0).
     * @param grad_output Upstream gradient matrix matching the last forward() shape (B, D).
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from the last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_input_;
};

/**
 * @brief Batched numerically stable logistic sigmoid activation: Y = 1 / (1 + exp(-X)).
 *
 * Evaluates positive and negative inputs via branch-stabilized exponential expressions
 * to prevent floating-point overflow on extreme magnitudes. Inherits non-copyable,
 * non-movable semantics from Module and exposes no trainable parameters.
 */
class Sigmoid : public Module {
public:
    /**
     * @brief Constructs a Sigmoid activation module.
     */
    Sigmoid() = default;

    /**
     * @brief Computes numerically stable sigmoid outputs and caches them for backward.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Activated batch matrix of shape (B, D) with entries in [0, 1].
     * @throws std::invalid_argument If input.rows() == 0 or input.cols() == 0.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradients as dY * Y * (1 - Y) from cached forward outputs.
     * @param grad_output Upstream gradient matrix matching the last forward() shape (B, D).
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from the last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_output_;
};

/**
 * @brief Batched hyperbolic tangent activation: Y = tanh(X).
 *
 * Operates element-wise on 2D mini-batch matrices of shape (B, D) with B >= 1
 * and D >= 1. Inherits non-copyable, non-movable semantics from Module and
 * exposes no trainable parameters.
 */
class Tanh : public Module {
public:
    /**
     * @brief Constructs a Tanh activation module.
     */
    Tanh() = default;

    /**
     * @brief Computes element-wise tanh(input) and caches the output for backward.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Activated batch matrix of shape (B, D) with entries in [-1, 1].
     * @throws std::invalid_argument If input.rows() == 0 or input.cols() == 0.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradients as dY * (1 - Y^2) from cached forward outputs.
     * @param grad_output Upstream gradient matrix matching the last forward() shape (B, D).
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from the last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_output_;
};

/**
 * @brief Batched identity activation: Y = X (functional equivalent of linear activation).
 *
 * Validates input shapes and caches batch dimensions for uniform composition in
 * sequential pipelines or dynamic activation selectors. Inherits non-copyable,
 * non-movable semantics from Module and exposes no trainable parameters.
 */
class Identity : public Module {
public:
    /**
     * @brief Constructs an Identity activation module.
     */
    Identity() = default;

    /**
     * @brief Validates dimensions, records shape state, and returns a copy of input.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Copy of input with shape (B, D).
     * @throws std::invalid_argument If input.rows() == 0 or input.cols() == 0.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Validates state and shape, returning grad_output unchanged.
     * @param grad_output Upstream gradient matrix matching the last forward() shape (B, D).
     * @return Copy of grad_output with shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from the last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::Index cached_rows_{0};
    Eigen::Index cached_cols_{0};
};

}  // namespace ai
