/**
 * @file conv2d.hpp
 * @brief NCHW 2D convolution layer, options, and reusable im2col/col2im kernels.
 */

#pragma once

#include "ai/init.hpp"
#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/spatial.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace ai {

/**
 * @brief Spatial hyperparameters and bias toggle for constructing an ai::Conv2D layer.
 *
 * Designed as a C++20 aggregate so callers can use designated initializers while
 * keeping weight initialization strategy and RNG seed explicitly required on Conv2D.
 */
struct Conv2DOptions {
    Size2D stride{1};     ///< Vertical and horizontal convolution stride (must be > 0).
    Size2D padding{0};    ///< Zero-padding applied symmetrically to each axis (must be >= 0).
    Size2D dilation{1};   ///< Spacing between kernel elements along each axis (must be > 0).
    bool use_bias{true};  ///< Whether to allocate and add a learnable per-channel bias vector.
};

namespace detail {

/**
 * @brief Reusable 64-byte-aligned scratch storage for Conv2D backward gradient accumulation.
 *
 * Per-thread slices are padded to kTensorAlignment-byte boundaries when executing across
 * multiple OpenMP threads to prevent false sharing while enabling monotonic buffer reuse.
 */
struct Conv2DBackwardWorkspace {
    /// Contiguous float scratch tensor storing per-thread dW slices.
    Tensor dw_scratch;
    /// Contiguous 64-byte-aligned double buffer storing per-thread db slices.
    std::vector<double, AlignedAllocator<double, kTensorAlignment>> db_scratch;
};

/**
 * @brief Computes NCHW 2D convolution forward pass using a per-thread reusable im2col workspace.
 *
 * Materializes non-contiguous read-only inputs internally. Sizes or reuses @p workspace to
 * O(num_threads * K * S) floats where K = C_in * K_h * K_w and S = H_out * W_out.
 *
 * @param input Rank-4 input tensor of shape (B, C_in, H_in, W_in).
 * @param weight Rank-4 kernel tensor of shape (C_out, C_in, K_h, K_w).
 * @param bias Optional 1D bias tensor of shape (C_out), or nullptr to omit bias addition.
 * @param stride Positive vertical and horizontal stride.
 * @param padding Non-negative vertical and horizontal zero-padding.
 * @param dilation Positive vertical and horizontal kernel dilation.
 * @param workspace Caller-owned scratch tensor resized or reused in place for im2col buffers.
 * @return Contiguous Row-Major output tensor of shape (B, C_out, H_out, W_out).
 * @throws std::invalid_argument If tensors are empty or have invalid ranks/shapes, channel counts
 *         mismatch, hyperparameters are out of range, or spatial/size arithmetic overflows.
 */
[[nodiscard]] Tensor conv2d_forward_im2col(const Tensor& input,
                                           const Tensor& weight,
                                           const Tensor* bias,
                                           Size2D stride,
                                           Size2D padding,
                                           Size2D dilation,
                                           Tensor& workspace);

/**
 * @brief Computes NCHW 2D convolution backward pass via im2col/col2im with additive grad updates.
 *
 * Materializes non-contiguous read-only inputs internally and validates all tensors and
 * hyperparameters atomically before mutating @p weight_grad or @p bias_grad. Accumulates
 * weight gradients via deterministic thread-index reduction under OpenMP and sums bias
 * gradients in double precision before adding once into @p bias_grad.
 *
 * @param grad_output Rank-4 upstream gradient tensor of shape (B, C_out, H_out, W_out).
 * @param input Rank-4 forward input tensor of shape (B, C_in, H_in, W_in).
 * @param weight Rank-4 kernel tensor of shape (C_out, C_in, K_h, K_w).
 * @param weight_grad Contiguous gradient accumulator matching @p weight shape (updated via +=).
 * @param bias_grad Optional contiguous 1D gradient accumulator of shape (C_out), or nullptr.
 * @param stride Positive vertical and horizontal stride.
 * @param padding Non-negative vertical and horizontal zero-padding.
 * @param dilation Positive vertical and horizontal kernel dilation.
 * @param workspace Caller-owned scratch tensor resized or reused in place for im2col/col2im.
 * @param grad_workspace Optional reusable backward scratch storage for per-thread dW/db slices;
 *        when nullptr, transient local storage is used.
 * @return Contiguous Row-Major input gradient tensor of shape (B, C_in, H_in, W_in).
 * @throws std::invalid_argument If tensors are empty or have invalid ranks/shapes, gradient
 *         accumulators are non-contiguous, hyperparameters are out of range, or arithmetic
 *         overflows.
 */
[[nodiscard]] Tensor conv2d_backward_im2col(const Tensor& grad_output,
                                            const Tensor& input,
                                            const Tensor& weight,
                                            Tensor& weight_grad,
                                            Tensor* bias_grad,
                                            Size2D stride,
                                            Size2D padding,
                                            Size2D dilation,
                                            Tensor& workspace,
                                            Conv2DBackwardWorkspace* grad_workspace = nullptr);

}  // namespace detail

/**
 * @brief Differentiable 2D convolution layer operating strictly on Row-Major NCHW tensors.
 *
 * Uses a direct Row-Major GEMM fast-path with zero workspace allocation when
 * kernel_size == {1, 1}, stride == {1, 1}, padding == {0, 0}, and dilation == {1, 1}.
 * All other configurations delegate to the reusable per-thread im2col/col2im kernels in
 * ai::detail. Inherits non-copyable, non-movable semantics from Module so Parameter
 * addresses remain stable for external optimizers.
 */
class Conv2D : public Module {
public:
    /**
     * @brief Constructs a Conv2D layer with deterministic weight initialization.
     * @param in_channels Number of input channels C_in (must be > 0).
     * @param out_channels Number of output channels C_out (must be > 0).
     * @param kernel_size Kernel spatial extent (K_h, K_w), both > 0.
     * @param init_strategy Weight initialization distribution strategy (He or Xavier).
     * @param seed Explicit RNG seed passed to std::mt19937 for reproducible initialization.
     * @param options Stride, padding, dilation, and bias configuration.
     * @throws std::invalid_argument If channels, kernel_size, stride, or dilation are <= 0,
     *         padding is < 0, init_strategy is invalid, or fan/shape arithmetic overflows.
     */
    Conv2D(Eigen::Index in_channels,
           Eigen::Index out_channels,
           Size2D kernel_size,
           InitStrategy init_strategy,
           std::uint32_t seed,
           const Conv2DOptions& options = {});

    /**
     * @brief Computes the batched NCHW 2D convolution forward pass.
     *
     * Caches a contiguous copy of @p input only when is_grad_enabled() is true. Inside a
     * NoGradGuard scope, leaves cached state untouched and uses a transient workspace if
     * the persistent workspace has not already been allocated.
     *
     * @param input Non-empty rank-4 tensor of shape (B, C_in, H_in, W_in).
     * @return Contiguous Row-Major output tensor of shape (B, C_out, H_out, W_out).
     * @throws std::invalid_argument If input is empty, rank != 4, channel count mismatches
     *         in_channels(), or output spatial dimensions are invalid or overflow.
     * @throws std::logic_error If weight or bias parameter data violates layer shape invariants.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradients and additively accumulates weight and bias gradients.
     *
     * Validates cached state, @p grad_output shape, and parameter invariants atomically
     * before mutating any gradient tensor.
     *
     * @param grad_output Upstream gradient tensor matching the last grad-enabled forward output.
     * @return Contiguous Row-Major input gradient tensor matching the cached input shape.
     * @throws std::logic_error If called before a grad-enabled forward() or if weight/bias
     *         parameter invariants are violated.
     * @throws std::invalid_argument If grad_output shape mismatches the forward output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_, &bias_} when has_bias() is true, or {&weight_} otherwise.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns named non-owning pointers to owned trainable parameters.
     * @return {{"weight", &weight_}, {"bias", &bias_}} when has_bias(), else
     *         {{"weight", &weight_}}.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the expected input channel count C_in.
     * @return Number of input channels.
     */
    [[nodiscard]] Eigen::Index in_channels() const noexcept;

    /**
     * @brief Returns the output channel count C_out.
     * @return Number of output channels.
     */
    [[nodiscard]] Eigen::Index out_channels() const noexcept;

    /**
     * @brief Returns the convolution kernel extent (K_h, K_w).
     * @return Kernel Size2D.
     */
    [[nodiscard]] Size2D kernel_size() const noexcept;

    /**
     * @brief Returns the convolution stride (s_h, s_w).
     * @return Stride Size2D.
     */
    [[nodiscard]] Size2D stride() const noexcept;

    /**
     * @brief Returns the symmetric zero-padding (p_h, p_w).
     * @return Padding Size2D.
     */
    [[nodiscard]] Size2D padding() const noexcept;

    /**
     * @brief Returns the kernel dilation factor (d_h, d_w).
     * @return Dilation Size2D.
     */
    [[nodiscard]] Size2D dilation() const noexcept;

    /**
     * @brief Reports whether this layer includes a trainable bias vector.
     * @return True if bias is enabled; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Reports whether the layer uses the zero-workspace 1x1 direct-GEMM fast-path.
     * @return True iff kernel_size == {1, 1}, stride == {1, 1}, padding == {0, 0}, and
     *         dilation == {1, 1}.
     */
    [[nodiscard]] bool is_1x1_fast_path() const noexcept;

    /**
     * @brief Returns read-only access to the weight parameter of shape (C_out, C_in, K_h, K_w).
     * @return Const reference to the weight Parameter.
     */
    [[nodiscard]] const Parameter& weight() const noexcept;

    /**
     * @brief Returns read-only access to the 1D bias parameter.
     * @return Const reference to the bias Parameter of shape (C_out), or empty if !has_bias().
     */
    [[nodiscard]] const Parameter& bias() const noexcept;

private:
    Eigen::Index in_channels_;
    Eigen::Index out_channels_;
    Size2D kernel_size_;
    Size2D stride_;
    Size2D padding_;
    Size2D dilation_;
    bool use_bias_;
    bool is_1x1_fast_path_;
    Parameter weight_;
    Parameter bias_;
    Tensor cached_input_;
    Tensor col_workspace_;
    detail::Conv2DBackwardWorkspace grad_workspace_;
};

}  // namespace ai
