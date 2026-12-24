/**
 * @file pooling.hpp
 * @brief Spatial 2D pooling layers (MaxPool2D, AvgPool2D, AdaptiveAvgPool2D) and Flatten.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/spatial.hpp"
#include "ai/tensor.hpp"

#include <optional>

namespace ai {

/**
 * @brief 2D max-pooling layer operating on Row-Major NCHW tensors.
 *
 * Applies sliding-window maximum reduction over the spatial axes (H, W) of each (batch, channel)
 * plane. Ties are broken deterministically in Row-Major scan order (the first maximum wins).
 * When gradient caching is enabled, compact std::int32_t plane argmax indices are stored for
 * O(1)-per-output-element backward scatter with additive accumulation for overlapping windows.
 */
class MaxPool2D final : public Module {
public:
    /**
     * @brief Constructs a MaxPool2D layer.
     * @param kernel_size Pooling window extent (h, w); both axes must be > 0.
     * @param stride Step size (h, w); defaults to kernel_size when std::nullopt. Both axes must be > 0.
     * @param padding Spatial padding width (h, w); out-of-bounds positions are excluded from the
     *        maximum (equivalent to `-inf` padding, matching PyTorch). Each axis must satisfy
     *        `0 <= padding <= kernel_size / 2`.
     * @throws std::invalid_argument If kernel_size <= 0, stride <= 0, padding < 0, or
     *         padding > kernel_size / 2 on either spatial axis.
     */
    MaxPool2D(Size2D kernel_size, std::optional<Size2D> stride = std::nullopt, Size2D padding = 0);

    /**
     * @brief Computes the 2D max-pooling forward pass over an NCHW tensor.
     *
     * Non-contiguous inputs are materialized internally. When is_grad_enabled() is false,
     * neither argmax_indices_ nor cached shapes are populated.
     *
     * @param input Non-empty rank-4 tensor of shape (B, C, H, W).
     * @return Contiguous output tensor of shape (B, C, H_out, W_out).
     * @throws std::invalid_argument If input is empty, rank != 4, padded spatial extent is smaller
     *         than kernel_size, or output shape calculation overflows.
     * @throws std::overflow_error If gradient caching is enabled and H * W > INT32_MAX.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Scatters upstream gradients back to the winning input positions.
     *
     * Accumulates (+=) into zero-initialized input gradients to handle overlapping pooling windows.
     *
     * @param grad_output Upstream gradient tensor matching the last grad-enabled forward output shape.
     * @return Contiguous input gradient tensor matching the cached forward input shape.
     * @throws std::logic_error If called before a grad-enabled forward() or cache invariants fail.
     * @throws std::invalid_argument If grad_output shape does not match the cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the pooling window extent (h, w).
     * @return Kernel size pair.
     */
    [[nodiscard]] Size2D kernel_size() const noexcept;

    /**
     * @brief Returns the pooling stride (h, w).
     * @return Stride pair.
     */
    [[nodiscard]] Size2D stride() const noexcept;

    /**
     * @brief Returns the spatial padding (h, w).
     * @return Padding pair.
     */
    [[nodiscard]] Size2D padding() const noexcept;

private:
    Size2D kernel_size_;
    Size2D stride_;
    Size2D padding_;
    IntTensor argmax_indices_;
    TensorShape cached_input_shape_;
    TensorShape cached_output_shape_;
};

/**
 * @brief 2D average-pooling layer operating on Row-Major NCHW tensors.
 *
 * Accumulates valid in-bounds window elements in double precision during forward and distributes
 * scaled upstream gradients in double precision during backward. Supports both full-kernel
 * division (including zero-padding) and valid-element-only division.
 */
class AvgPool2D final : public Module {
public:
    /**
     * @brief Constructs an AvgPool2D layer.
     * @param kernel_size Pooling window extent (h, w); both axes must be > 0.
     * @param stride Step size (h, w); defaults to kernel_size when std::nullopt. Both axes must be > 0.
     * @param padding Zero-padding width (h, w); each axis must satisfy 0 <= padding <= kernel_size / 2.
     * @param count_include_pad If true, divides by kernel_size.h * kernel_size.w; if false,
     *        divides by the count of valid in-bounds pixels in each window.
     * @throws std::invalid_argument If kernel_size <= 0, stride <= 0, padding < 0, or
     *         padding > kernel_size / 2 on either spatial axis.
     */
    AvgPool2D(Size2D kernel_size,
              std::optional<Size2D> stride = std::nullopt,
              Size2D padding = 0,
              bool count_include_pad = true);

    /**
     * @brief Computes the 2D average-pooling forward pass over an NCHW tensor.
     *
     * Non-contiguous inputs are materialized internally. When is_grad_enabled() is false,
     * cached shapes are not updated.
     *
     * @param input Non-empty rank-4 tensor of shape (B, C, H, W).
     * @return Contiguous output tensor of shape (B, C, H_out, W_out).
     * @throws std::invalid_argument If input is empty, rank != 4, padded spatial extent is smaller
     *         than kernel_size, or output shape calculation overflows.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Distributes upstream gradients uniformly across each pooling window's valid pixels.
     * @param grad_output Upstream gradient tensor matching the last grad-enabled forward output shape.
     * @return Contiguous input gradient tensor matching the cached forward input shape.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output shape does not match the cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the pooling window extent (h, w).
     * @return Kernel size pair.
     */
    [[nodiscard]] Size2D kernel_size() const noexcept;

    /**
     * @brief Returns the pooling stride (h, w).
     * @return Stride pair.
     */
    [[nodiscard]] Size2D stride() const noexcept;

    /**
     * @brief Returns the spatial padding (h, w).
     * @return Padding pair.
     */
    [[nodiscard]] Size2D padding() const noexcept;

    /**
     * @brief Reports whether zero-padded positions are included in the averaging divisor.
     * @return True if dividing by full kernel area; false if dividing by valid pixel count.
     */
    [[nodiscard]] bool count_include_pad() const noexcept;

private:
    Size2D kernel_size_;
    Size2D stride_;
    Size2D padding_;
    bool count_include_pad_;
    TensorShape cached_input_shape_;
    TensorShape cached_output_shape_;
};

/**
 * @brief 2D adaptive average-pooling layer targeting a fixed spatial output size (H_out, W_out).
 *
 * Uses overflow-safe integer bin boundaries [floor(o * H / H_out), ceil((o + 1) * H / H_out))
 * covering downsampling, global average pooling (1, 1), and upsampling. Sums and gradient scaling
 * are computed in double precision; (1, 1) uses a dedicated vectorized plane-mean fast-path.
 */
class AdaptiveAvgPool2D final : public Module {
public:
    /**
     * @brief Constructs an AdaptiveAvgPool2D layer.
     * @param output_size Desired spatial output extent (h, w); both axes must be > 0.
     * @throws std::invalid_argument If output_size.h <= 0 or output_size.w <= 0.
     */
    explicit AdaptiveAvgPool2D(Size2D output_size);

    /**
     * @brief Computes adaptive 2D average pooling over an NCHW tensor.
     *
     * Non-contiguous inputs are materialized internally. When is_grad_enabled() is false,
     * cached shapes are not updated.
     *
     * @param input Non-empty rank-4 tensor of shape (B, C, H, W).
     * @return Contiguous output tensor of shape (B, C, output_size().h, output_size().w).
     * @throws std::invalid_argument If input is empty, rank != 4, or output shape overflows.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Distributes upstream gradients uniformly across each adaptive pooling bin.
     * @param grad_output Upstream gradient tensor matching the last grad-enabled forward output shape.
     * @return Contiguous input gradient tensor matching the cached forward input shape.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output shape does not match the cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the configured target spatial output size (h, w).
     * @return Output size pair.
     */
    [[nodiscard]] Size2D output_size() const noexcept;

private:
    Size2D output_size_;
    TensorShape cached_input_shape_;
    TensorShape cached_output_shape_;
};

/**
 * @brief Reshapes tensors by collapsing all axes after the batch dimension into a single axis.
 *
 * Maps (d_0, d_1, ..., d_{k-1}) to (d_0, prod_{i>=1} d_i) for any tensor with rank >= 2 via
 * Tensor::reshape(). Returns an O(1) zero-copy view sharing storage when the input is contiguous;
 * callers must not mutate the returned tensor in place while the original tensor is still in use.
 */
class Flatten final : public Module {
public:
    /**
     * @brief Default-constructs a Flatten module.
     */
    Flatten() = default;

    /**
     * @brief Collapses trailing axes [1, rank - 1] into a single feature axis.
     *
     * Returns a zero-copy view on contiguous inputs and safely materializes strided inputs.
     * When is_grad_enabled() is false, cached shapes are not updated.
     *
     * @param input Non-empty tensor of rank >= 2.
     * @return 2D tensor of shape (input.dim(0), prod_{i>=1} input.dim(i)).
     * @throws std::invalid_argument If input is empty or rank < 2.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Reshapes upstream gradients back to the cached forward input shape.
     *
     * Returns a zero-copy view when grad_output is contiguous and safely materializes otherwise.
     *
     * @param grad_output Upstream gradient tensor matching the last grad-enabled forward output shape.
     * @return Gradient tensor reshaped to the cached forward input shape.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output shape does not match the cached output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

private:
    TensorShape cached_input_shape_;
    TensorShape cached_output_shape_;
};

}  // namespace ai
