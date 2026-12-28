/**
 * @file normalization.hpp
 * @brief Spatial batch normalization (BatchNorm2D) and last-axis normalizations
 *        (LayerNorm, RMSNorm) over Row-Major Tensors.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <vector>

namespace ai {

/**
 * @brief 2D spatial batch normalization layer operating on rank-4 NCHW tensors.
 *
 * Normalizes each channel across the batch and spatial dimensions `(B, H, W)` using
 * IEEE-754 `double`-precision reductions for mean, two-pass centered variance, running
 * statistics updates, and backward gradient sums. Exposes trainable affine parameters
 * `gamma` (initialized to 1.0f) and `beta` (initialized to 0.0f), and persistent buffers
 * `running_mean` (initialized to 0.0f) and `running_var` (initialized to 1.0f).
 *
 * Inherits non-copyable, non-movable semantics from Module so Parameter and buffer
 * addresses remain stable across external optimizers and checkpoint serialization.
 */
class BatchNorm2D final : public Module {
public:
    /**
     * @brief Constructs a BatchNorm2D layer with default affine parameters and running statistics.
     * @param num_features Number of channels `C` in NCHW inputs (must be > 0).
     * @param eps Positive stability constant added to variance (must be finite and > 0.0f).
     * @param momentum Exponential moving-average factor in [0.0f, 1.0f] (must be finite).
     * @throws std::invalid_argument If num_features <= 0, eps is non-finite or <= 0.0f, or
     *         momentum is non-finite or outside [0.0f, 1.0f].
     */
    explicit BatchNorm2D(Eigen::Index num_features, float eps = 1e-5f, float momentum = 0.1f);

    /**
     * @brief Computes spatial batch normalization over a rank-4 NCHW tensor.
     *
     * In training mode, normalizes with biased batch variance, updates `running_mean` and
     * `running_var` using unbiased batch variance (`M / (M - 1)`), and requires `B * H * W > 1`
     * even when called under a NoGradGuard. In evaluation mode, allows `B * H * W == 1` and
     * normalizes with frozen running statistics without mutating either buffer. Populates the
     * backward cache only when `is_grad_enabled()` is true.
     *
     * @param input Non-empty rank-4 NCHW tensor with `dim(1) == num_features()`.
     * @return Contiguous Row-Major output tensor matching `input.shape()`.
     * @throws std::invalid_argument If input is empty, rank != 4, `dim(1) != num_features()`,
     *         or `B * H * W == 1` in training mode.
     * @throws std::logic_error If parameters or buffers violate shape/contiguity invariants, or
     *         in evaluation mode if running statistics are non-finite or
     *         `running_var[c] + eps <= 0`.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradients and additively accumulates `gamma` and `beta` gradients.
     *
     * Always honors the training/evaluation mode active during the preceding grad-enabled
     * forward() call, regardless of subsequent set_training() changes.
     *
     * @param grad_output Upstream gradient tensor matching the last grad-enabled forward() shape.
     * @return Contiguous Row-Major input gradient tensor matching the forward input shape.
     * @throws std::logic_error If called before any grad-enabled forward(), or if cached state,
     *         `gamma`, or `beta` invariants are violated (validated before mutating gradients).
     * @throws std::invalid_argument If `grad_output.shape()` differs from the cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable affine parameters.
     * @return Vector containing `{&gamma_, &beta_}`.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns mutable non-owning pointers to persistent running-statistics buffers.
     * @return Vector containing `{&running_mean_, &running_var_}`.
     */
    [[nodiscard]] std::vector<Tensor*> buffers() override;

    /**
     * @brief Returns named non-owning pointers to owned trainable affine parameters.
     * @return Vector containing `{{"gamma", &gamma_}, {"beta", &beta_}}`.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns named non-owning pointers to persistent running-statistics buffers.
     * @return Vector containing `{"running_mean", &running_mean_}` and
     *         `{"running_var", &running_var_}`.
     */
    [[nodiscard]] std::vector<NamedBuffer> named_buffers() override;

    /**
     * @brief Returns the configured number of NCHW channels.
     * @return Channel count `C`.
     */
    [[nodiscard]] Eigen::Index num_features() const noexcept;

    /**
     * @brief Returns the numerical stability constant added to variance.
     * @return Positive epsilon value.
     */
    [[nodiscard]] float eps() const noexcept;

    /**
     * @brief Returns the exponential moving-average update momentum.
     * @return Momentum factor in `[0.0f, 1.0f]`.
     */
    [[nodiscard]] float momentum() const noexcept;

    /**
     * @brief Returns read-only access to the learnable scale parameter `gamma`.
     * @return Const reference to `gamma_` of shape `(num_features)`.
     */
    [[nodiscard]] const Parameter& gamma() const noexcept;

    /**
     * @brief Returns read-only access to the learnable shift parameter `beta`.
     * @return Const reference to `beta_` of shape `(num_features)`.
     */
    [[nodiscard]] const Parameter& beta() const noexcept;

    /**
     * @brief Returns read-only access to the running mean buffer.
     * @return Const reference to `running_mean_` of shape `(num_features)`.
     */
    [[nodiscard]] const Tensor& running_mean() const noexcept;

    /**
     * @brief Returns read-only access to the running variance buffer.
     * @return Const reference to `running_var_` of shape `(num_features)`.
     */
    [[nodiscard]] const Tensor& running_var() const noexcept;

private:
    Eigen::Index num_features_;
    float eps_;
    float momentum_;
    Parameter gamma_;
    Parameter beta_;
    Tensor running_mean_;
    Tensor running_var_;
    Tensor cached_x_hat_;
    std::vector<double> cached_inv_std_;
    std::vector<double> inv_std_scratch_;
    TensorShape cached_shape_;
    bool last_forward_was_training_{false};
};

/**
 * @brief Layer normalization operating over the trailing feature dimension D.
 *
 * Views any non-empty rank >= 1 Tensor as a contiguous Row-Major matrix `(N_leading, D)`
 * and normalizes each row using IEEE-754 `double`-precision mean and two-pass centered
 * variance. Supports optional learnable per-feature affine parameters `gamma` (initialized
 * to 1.0f) and `beta` (initialized to 0.0f). Maintains no running-statistics buffers.
 *
 * Inherits non-copyable, non-movable semantics from Module so Parameter addresses remain stable.
 */
class LayerNorm final : public Module {
public:
    /**
     * @brief Constructs a LayerNorm layer over the last tensor dimension.
     * @param normalized_dim Expected trailing feature width D (must be > 0).
     * @param eps Positive stability constant added to variance (must be finite and > 0.0f).
     * @param use_affine Whether to allocate trainable `gamma` and `beta` parameters.
     * @throws std::invalid_argument If normalized_dim <= 0 or eps is non-finite or <= 0.0f.
     */
    explicit LayerNorm(Eigen::Index normalized_dim, float eps = 1e-5f, bool use_affine = true);

    /**
     * @brief Normalizes each trailing-dimension slice in double precision.
     * @param input Non-empty Tensor of rank >= 1 with `dim(rank - 1) == normalized_dim()`.
     * @return Contiguous Row-Major output Tensor matching `input.shape()`.
     * @throws std::invalid_argument If input is empty or trailing dim != normalized_dim().
     * @throws std::logic_error If affine parameters violate shape/contiguity invariants.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes analytical input gradients and accumulates affine parameter gradients.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Contiguous Row-Major input gradient Tensor matching the forward input shape.
     * @throws std::logic_error If called before a grad-enabled forward(), or if cached state or
     *         affine parameter invariants fail (validated atomically before mutating gradients).
     * @throws std::invalid_argument If grad_output.shape() differs from cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable affine parameters.
     * @return `{&gamma_, &beta_}` when has_affine() is true; empty otherwise.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns named non-owning pointers to owned trainable affine parameters.
     * @return `{{"gamma", &gamma_}, {"beta", &beta_}}` when has_affine(); empty otherwise.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the configured trailing feature dimension D.
     * @return Normalized dimension width D.
     */
    [[nodiscard]] Eigen::Index normalized_dim() const noexcept;

    /**
     * @brief Returns the numerical stability constant added to variance.
     * @return Positive finite epsilon value.
     */
    [[nodiscard]] float eps() const noexcept;

    /**
     * @brief Reports whether learnable `gamma` and `beta` parameters are enabled.
     * @return True if affine parameters are allocated; false otherwise.
     */
    [[nodiscard]] bool has_affine() const noexcept;

    /**
     * @brief Returns read-only access to `gamma` of shape `(normalized_dim)`, or empty if non-affine.
     * @return Const reference to the `gamma` Parameter.
     */
    [[nodiscard]] const Parameter& gamma() const noexcept;

    /**
     * @brief Returns read-only access to `beta` of shape `(normalized_dim)`, or empty if non-affine.
     * @return Const reference to the `beta` Parameter.
     */
    [[nodiscard]] const Parameter& beta() const noexcept;

private:
    Eigen::Index normalized_dim_;
    float eps_;
    bool use_affine_;
    Parameter gamma_;
    Parameter beta_;
    Tensor cached_x_hat_;
    std::vector<double> cached_inv_std_;
    std::vector<double> dgamma_scratch_;
    std::vector<double> dbeta_scratch_;
    TensorShape cached_shape_;
};

/**
 * @brief Root Mean Square Layer Normalization (RMSNorm) over the trailing feature dimension D.
 *
 * Views any non-empty rank >= 1 Tensor as `(N_leading, D)` and scales each row by
 * `1 / sqrt(mean(x^2) + eps)` accumulated in IEEE-754 `double` precision (cast before squaring
 * to avoid float overflow). Supports an optional learnable scale `gamma` (no bias `beta`).
 *
 * Inherits non-copyable, non-movable semantics from Module so Parameter addresses remain stable.
 */
class RMSNorm final : public Module {
public:
    /**
     * @brief Constructs an RMSNorm layer over the last tensor dimension.
     * @param normalized_dim Expected trailing feature width D (must be > 0).
     * @param eps Positive stability constant added to mean square (must be finite and > 0.0f).
     * @param use_affine Whether to allocate the trainable `gamma` scale parameter.
     * @throws std::invalid_argument If normalized_dim <= 0 or eps is non-finite or <= 0.0f.
     */
    explicit RMSNorm(Eigen::Index normalized_dim, float eps = 1e-6f, bool use_affine = true);

    /**
     * @brief Applies RMS normalization along the trailing dimension in double precision.
     * @param input Non-empty Tensor of rank >= 1 with `dim(rank - 1) == normalized_dim()`.
     * @return Contiguous Row-Major output Tensor matching `input.shape()`.
     * @throws std::invalid_argument If input is empty or trailing dim != normalized_dim().
     * @throws std::logic_error If the affine `gamma` parameter violates shape/contiguity invariants.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes analytical input gradients and accumulates `gamma` gradient when affine.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Contiguous Row-Major input gradient Tensor matching the forward input shape.
     * @throws std::logic_error If called before a grad-enabled forward(), or if cached state or
     *         `gamma` invariants fail (validated atomically before mutating gradients).
     * @throws std::invalid_argument If grad_output.shape() differs from cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return `{&gamma_}` when has_affine() is true; empty otherwise.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns named non-owning pointers to owned trainable parameters.
     * @return `{{"gamma", &gamma_}}` when has_affine() is true; empty otherwise.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the configured trailing feature dimension D.
     * @return Normalized dimension width D.
     */
    [[nodiscard]] Eigen::Index normalized_dim() const noexcept;

    /**
     * @brief Returns the numerical stability constant added to mean square.
     * @return Positive finite epsilon value.
     */
    [[nodiscard]] float eps() const noexcept;

    /**
     * @brief Reports whether the learnable `gamma` scale parameter is enabled.
     * @return True if `gamma` is allocated; false otherwise.
     */
    [[nodiscard]] bool has_affine() const noexcept;

    /**
     * @brief Returns read-only access to `gamma` of shape `(normalized_dim)`, or empty if non-affine.
     * @return Const reference to the `gamma` Parameter.
     */
    [[nodiscard]] const Parameter& gamma() const noexcept;

private:
    Eigen::Index normalized_dim_;
    float eps_;
    bool use_affine_;
    Parameter gamma_;
    Tensor cached_x_hat_;
    std::vector<double> cached_inv_rms_;
    std::vector<double> dgamma_scratch_;
    TensorShape cached_shape_;
};

}  // namespace ai
