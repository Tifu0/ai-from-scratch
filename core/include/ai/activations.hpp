/**
 * @file activations.hpp
 * @brief Batched element-wise activation modules over N-D Row-Major Tensors.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <cstdint>

namespace ai {

/**
 * @brief Approximation mode selector for the GELU activation module.
 */
enum class GeluApproximation : std::uint8_t {
    Exact,  ///< Exact Gaussian error function formulation: 0.5 * x * (1 + erf(x / sqrt(2))).
    Tanh    ///< Hendrycks & Gimpel tanh approximation using sqrt(2 / pi) * (x + 0.044715 * x^3).
};

/**
 * @brief Element-wise Rectified Linear Unit activation: Y = max(0, X).
 *
 * Operates element-wise on non-empty N-D Row-Major Tensor inputs of any rank >= 1.
 * Inherits non-copyable, non-movable semantics and empty trainable parameters from Module.
 */
class ReLU : public Module {
public:
    /**
     * @brief Computes element-wise ReLU forward pass and caches contiguous input when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape() and entries max(0, X).
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradient dX = dY * (X > 0) using cached forward input.
     * @param grad_output Upstream gradient Tensor matching the last forward() input shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    Tensor cached_input_;
};

/**
 * @brief Numerically stable logistic Sigmoid activation.
 *
 * Evaluates branch-stabilized sigmoid element-wise on non-empty N-D Row-Major Tensor
 * inputs of rank >= 1 without overflow for extreme magnitudes, caching the output y
 * when gradient caching is enabled.
 */
class Sigmoid : public Module {
public:
    /**
     * @brief Computes branch-stabilized Sigmoid forward pass and caches output y when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape() and values in [0, 1].
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradient dX = dY * y * (1 - y) from cached output y.
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    Tensor cached_output_;
};

/**
 * @brief Element-wise hyperbolic tangent activation: Y = tanh(X).
 *
 * Operates element-wise on non-empty N-D Row-Major Tensor inputs of rank >= 1 and caches
 * the forward output y when gradient caching is enabled.
 */
class Tanh : public Module {
public:
    /**
     * @brief Computes vectorized tanh forward pass and caches output y when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape() and values in [-1, 1].
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradient dX = dY * (1 - y^2) from cached output y.
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    Tensor cached_output_;
};

/**
 * @brief Identity pass-through activation module: Y = X.
 *
 * Functional equivalent of a linear/pass-through activation for uniform
 * composition in sequential containers or dynamic activation selectors.
 */
class Identity : public Module {
public:
    /**
     * @brief Validates dimensions, records shape state when grad is enabled, and returns a cloned copy.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Isolated contiguous clone of input with shape equal to input.shape().
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Validates cached shape state and returns an isolated clone of grad_output.
     * @param grad_output Upstream gradient Tensor matching the last forward() shape.
     * @return Isolated contiguous clone of grad_output with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    TensorShape cached_shape_;
};

/**
 * @brief Element-wise Leaky Rectified Linear Unit activation: Y = x > 0 ? x : negative_slope * x.
 *
 * Operates element-wise on non-empty N-D Row-Major Tensor inputs of rank >= 1 with a fixed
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
     * @brief Computes element-wise LeakyReLU forward pass and caches input when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape().
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradient dX = dY * (X > 0 ? 1 : negative_slope).
     * @param grad_output Upstream gradient Tensor matching the last forward() input shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the configured negative-half slope multiplier.
     * @return Non-negative finite slope coefficient.
     */
    [[nodiscard]] float negative_slope() const noexcept;

private:
    float negative_slope_;
    Tensor cached_input_;
};

/**
 * @brief Element-wise Exponential Linear Unit activation: Y = x > 0 ? x : alpha * (exp(x) - 1).
 *
 * Operates element-wise on non-empty N-D Row-Major Tensor inputs of rank >= 1 and caches
 * the forward output y when gradient caching is enabled.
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
     * @brief Computes overflow-safe ELU forward pass and caches output y when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape().
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradient dX = dY * (y > 0 ? 1 : y + alpha) using cached y.
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the configured ELU alpha scale parameter.
     * @return Positive finite alpha coefficient.
     */
    [[nodiscard]] float alpha() const noexcept;

private:
    float alpha_;
    Tensor cached_output_;
};

/**
 * @brief Element-wise Sigmoid Linear Unit (Swish, beta=1) activation: Y = X * sigmoid(X).
 *
 * Uses the branch-stabilized logistic sigmoid formulation so forward and
 * backward passes remain finite across extreme input magnitudes.
 */
class SiLU : public Module {
public:
    /**
     * @brief Computes SiLU forward pass and caches input X and sigmoid(X) when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape().
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradient dX = dY * (s + X * s * (1 - s)), where s = sigmoid(X).
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    Tensor cached_input_;
    Tensor cached_sigmoid_;
};

/**
 * @brief Element-wise Gaussian Error Linear Unit (GELU) activation.
 *
 * Supports both the exact error-function formulation (GeluApproximation::Exact)
 * and the tanh approximation (GeluApproximation::Tanh) over N-D Tensors of rank >= 1.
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
     * @brief Computes vectorized GELU forward pass and caches input when grad is enabled.
     * @param input Non-empty input Tensor of rank >= 1.
     * @return Contiguous output Tensor with shape equal to input.shape().
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes the exact analytic GELU gradient for the active formulation mode.
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Contiguous input gradient Tensor with shape equal to grad_output.shape().
     * @throws std::logic_error If called before a successful grad-enabled forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the configured GELU formulation mode.
     * @return Active GeluApproximation enum value.
     */
    [[nodiscard]] GeluApproximation approximation() const noexcept;

private:
    GeluApproximation approximation_;
    Tensor cached_input_;
};

}  // namespace ai
