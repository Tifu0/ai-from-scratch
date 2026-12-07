/**
 * @file activations.hpp
 * @brief Batched element-wise activation modules for neural networks.
 */

#pragma once

#include "ai/module.hpp"

#include <Eigen/Core>

namespace ai {

/**
 * @brief Approximation mode selector for the GELU activation module.
 */
enum class GeluApproximation {
    Exact,  ///< Exact Gaussian error function formulation: 0.5 * x * (1 + erf(x / sqrt(2))).
    Tanh    ///< Hendrycks & Gimpel tanh approximation using sqrt(2 / pi) * (x + 0.044715 * x^3).
};

/**
 * @brief Batched Rectified Linear Unit activation: Y = max(0, X).
 *
 * Operates element-wise on 2D mini-batch matrices of shape (B, D) with B >= 1
 * and D >= 1. Inherits non-copyable, non-movable semantics and empty trainable
 * parameters from Module.
 */
class ReLU : public Module {
public:
    /**
     * @brief Computes element-wise ReLU forward pass and caches input for backward.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D) where entries are max(0, X).
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradient dX = dY * (X > 0) using cached forward input.
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_input_;
};

/**
 * @brief Batched numerically stable logistic Sigmoid activation.
 *
 * Evaluates branch-stabilized sigmoid element-wise on 2D matrices of shape
 * (B, D) without overflow for extreme magnitudes, caching the output y for
 * backward differentiation.
 */
class Sigmoid : public Module {
public:
    /**
     * @brief Computes branch-stabilized Sigmoid forward pass and caches output y.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D) with values in [0, 1].
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradient dX = dY * y * (1 - y) from cached output y.
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_output_;
};

/**
 * @brief Batched hyperbolic tangent activation: Y = tanh(X).
 *
 * Operates element-wise on 2D mini-batch matrices of shape (B, D) and caches
 * the forward output y for backward differentiation.
 */
class Tanh : public Module {
public:
    /**
     * @brief Computes vectorized tanh forward pass and caches output y.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D) with values in [-1, 1].
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradient dX = dY * (1 - y^2) from cached output y.
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_output_;
};

/**
 * @brief Batched identity activation module: Y = X.
 *
 * Functional equivalent of a linear/pass-through activation for uniform
 * composition in sequential containers or dynamic activation selectors.
 */
class Identity : public Module {
public:
    /**
     * @brief Validates dimensions, records shape state, and returns a copy of input.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Copy of input matrix of shape (B, D).
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Validates state and shape, returning grad_output unchanged.
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Copy of grad_output matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::Index cached_rows_{0};
    Eigen::Index cached_cols_{0};
};

/**
 * @brief Batched Leaky Rectified Linear Unit activation: Y = x > 0 ? x : negative_slope * x.
 *
 * Operates element-wise on 2D mini-batch matrices of shape (B, D) with a fixed
 * non-negative slope for negative inputs.
 */
class LeakyReLU : public Module {
public:
    /**
     * @brief Constructs a LeakyReLU activation with the specified negative slope.
     * @param negative_slope Slope multiplier applied to inputs <= 0 (must be finite and >= 0.0f).
     * @throws std::invalid_argument If negative_slope is non-finite or < 0.0f.
     */
    explicit LeakyReLU(float negative_slope = 0.01f);

    /**
     * @brief Computes element-wise LeakyReLU forward pass and caches input for backward.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D).
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradient dX = dY * (X > 0 ? 1 : negative_slope).
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

    /**
     * @brief Returns the configured negative-half slope multiplier.
     * @return Non-negative finite slope coefficient.
     */
    [[nodiscard]] float negative_slope() const noexcept;

private:
    float negative_slope_;
    Eigen::MatrixXf cached_input_;
};

/**
 * @brief Batched Exponential Linear Unit activation: Y = x > 0 ? x : alpha * (exp(x) - 1).
 *
 * Operates element-wise on 2D mini-batch matrices of shape (B, D) and caches
 * the forward output y for backward differentiation.
 */
class ELU : public Module {
public:
    /**
     * @brief Constructs an ELU activation with the specified positive alpha scale.
     * @param alpha Scale parameter for negative inputs (must be finite and > 0.0f).
     * @throws std::invalid_argument If alpha is non-finite or <= 0.0f.
     */
    explicit ELU(float alpha = 1.0f);

    /**
     * @brief Computes overflow-safe ELU forward pass and caches output y.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D).
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradient dX = dY * (y > 0 ? 1 : y + alpha) using cached y.
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

    /**
     * @brief Returns the configured ELU alpha scale parameter.
     * @return Positive finite alpha coefficient.
     */
    [[nodiscard]] float alpha() const noexcept;

private:
    float alpha_;
    Eigen::MatrixXf cached_output_;
};

/**
 * @brief Batched Sigmoid Linear Unit (Swish, beta=1) activation: Y = X * sigmoid(X).
 *
 * Uses the branch-stabilized logistic sigmoid formulation so forward and
 * backward passes remain finite across extreme input magnitudes.
 */
class SiLU : public Module {
public:
    /**
     * @brief Computes SiLU forward pass and caches input X and sigmoid(X).
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D).
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes input gradient dX = dY * (s + X * s * (1 - s)), where s = sigmoid(X).
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_input_;
    Eigen::MatrixXf cached_sigmoid_;
};

/**
 * @brief Batched Gaussian Error Linear Unit (GELU) activation.
 *
 * Supports both the exact error-function formulation (GeluApproximation::Exact)
 * and the tanh approximation (GeluApproximation::Tanh).
 */
class GELU : public Module {
public:
    /**
     * @brief Constructs a GELU activation with the chosen formulation mode.
     * @param approximation Formulation mode (Exact or Tanh).
     * @throws std::invalid_argument If approximation is not a valid GeluApproximation value.
     */
    explicit GELU(GeluApproximation approximation = GeluApproximation::Exact);

    /**
     * @brief Computes vectorized GELU forward pass and caches input for backward.
     * @param input Input batch matrix of shape (B, D) with B >= 1 and D >= 1.
     * @return Output batch matrix of shape (B, D).
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes the exact analytic GELU gradient for the active formulation mode.
     * @param grad_output Upstream gradient matrix of shape (B, D) matching last forward.
     * @return Input gradient matrix of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

    /**
     * @brief Returns the configured GELU formulation mode.
     * @return Active GeluApproximation enum value.
     */
    [[nodiscard]] GeluApproximation approximation() const noexcept;

private:
    GeluApproximation approximation_;
    Eigen::MatrixXf cached_input_;
};

}  // namespace ai
