/**
 * @file normalization.hpp
 * @brief 2D spatial batch normalization layer over contiguous Row-Major NCHW tensors.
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

}  // namespace ai
