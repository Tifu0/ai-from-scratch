/**
 * @file positional.hpp
 * @brief Sinusoidal additive positional encoding and Rotary Positional Embedding (RoPE).
 */

#pragma once

#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace ai {

/**
 * @brief Fixed sinusoidal positional encoding added to rank-3 `(B, T, D)` embeddings.
 *
 * Precomputes the deterministic sine/cosine table of shape `(max_len, d_model)` in IEEE-754
 * `double` precision at construction and stores it as `float`. Because the table is immutable
 * and fully determined by constructor arguments, `buffers()` remains empty to keep AICP
 * checkpoints compact. Supports both even and odd `d_model`.
 */
class SinusoidalPositionalEncoding final : public Module {
public:
    /**
     * @brief Constructs a SinusoidalPositionalEncoding table.
     * @param d_model Embedding feature width `D` (must be > 0).
     * @param max_len Maximum supported sequence length (must be > 0).
     * @param base Wavelength base constant (must be finite and > 1.0f).
     * @throws std::invalid_argument If d_model <= 0, max_len <= 0, or base is non-finite or <= 1.0f.
     */
    SinusoidalPositionalEncoding(Eigen::Index d_model, Eigen::Index max_len, float base = 10000.0f);

    /**
     * @brief Adds positional encodings starting at offset 0 to a `(B, T, D)` tensor.
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())` with `T <= max_len()`.
     * @return Contiguous Row-Major Tensor of shape `(B, T, d_model())`.
     * @throws std::invalid_argument If input is empty, rank != 3, or `dim(2) != d_model()`.
     * @throws std::out_of_range If `T > max_len()`.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Adds positional encodings starting at @p position_offset using an O(1) table slice.
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())`.
     * @param position_offset Starting sequence index (requires `position_offset + T <= max_len()`).
     * @return Contiguous Row-Major Tensor of shape `(B, T, d_model())`.
     * @throws std::invalid_argument If input is empty, rank != 3, or `dim(2) != d_model()`.
     * @throws std::out_of_range If `position_offset > max_len()` or `T > max_len() - position_offset`.
     */
    Tensor forward(const Tensor& input, std::size_t position_offset);

    /**
     * @brief Propagates upstream gradients unchanged through the additive constant encoding.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Isolated contiguous clone of `grad_output`.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output.shape() differs from cached forward shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns the configured embedding width `D`.
     * @return Model feature dimension.
     */
    [[nodiscard]] Eigen::Index d_model() const noexcept;

    /**
     * @brief Returns the maximum precomputed sequence length.
     * @return Maximum sequence length.
     */
    [[nodiscard]] Eigen::Index max_len() const noexcept;

    /**
     * @brief Returns the configured wavelength base constant.
     * @return Base constant (> 1.0f).
     */
    [[nodiscard]] float base() const noexcept;

    /**
     * @brief Returns read-only access to the precomputed `(max_len, d_model)` encoding table.
     * @return Const reference to the table Tensor.
     */
    [[nodiscard]] const Tensor& table() const noexcept;

private:
    Eigen::Index d_model_;
    Eigen::Index max_len_;
    float base_;
    Tensor table_;
    TensorShape cached_shape_;
};

/**
 * @brief Rotary Positional Embedding (RoPE) applying pairwise `(2i, 2i + 1)` 2D rotations.
 *
 * Precomputes immutable `cos` and `sin` tables of shape `(max_seq_len, head_dim / 2)` in
 * IEEE-754 `double` precision at construction and stores them as `float`. Both `forward()`
 * and `backward()` are stateless and `const` (requiring no activation cache because the
 * Jacobian is the exact transpose/inverse orthogonal rotation), so a single instance safely
 * rotates both `Q` and `K` even under GQA (`H != H_kv`) or incremental KV-cache offsets.
 *
 * Non-copyable and non-movable to match `ai_core` layer ownership conventions.
 */
class RotaryPositionalEmbedding {
public:
    /**
     * @brief Constructs a RotaryPositionalEmbedding table.
     * @param head_dim Per-head feature dimension `d_k` (must be > 0 and even).
     * @param max_seq_len Maximum precomputed sequence length (must be > 0).
     * @param base Frequency base constant (must be finite and > 1.0f).
     * @throws std::invalid_argument If head_dim <= 0 or odd, max_seq_len <= 0, or base is
     *         non-finite or <= 1.0f.
     */
    RotaryPositionalEmbedding(Eigen::Index head_dim,
                              Eigen::Index max_seq_len,
                              float base = 10000.0f);

    RotaryPositionalEmbedding(const RotaryPositionalEmbedding&) = delete;
    RotaryPositionalEmbedding& operator=(const RotaryPositionalEmbedding&) = delete;
    RotaryPositionalEmbedding(RotaryPositionalEmbedding&&) = delete;
    RotaryPositionalEmbedding& operator=(RotaryPositionalEmbedding&&) = delete;

    /**
     * @brief Applies forward pairwise `(2i, 2i + 1)` rotary embedding to `(B, H, T, head_dim)`.
     * @param x Non-empty rank-4 Tensor with `dim(3) == head_dim()`.
     * @param position_offset Starting position index (`position_offset + T <= max_seq_len()`).
     * @return Contiguous Row-Major rotated Tensor matching `x.shape()`.
     * @throws std::invalid_argument If x is empty, rank != 4, or `dim(3) != head_dim()`.
     * @throws std::out_of_range If `position_offset > max_seq_len()` or
     *         `T > max_seq_len() - position_offset`.
     */
    [[nodiscard]] Tensor forward(const Tensor& x, std::size_t position_offset = 0) const;

    /**
     * @brief Applies the exact inverse pairwise rotation for backward propagation.
     * @param grad_output Non-empty rank-4 upstream gradient Tensor with `dim(3) == head_dim()`.
     * @param position_offset Position offset used in the matching forward() call.
     * @return Contiguous Row-Major input gradient Tensor matching `grad_output.shape()`.
     * @throws std::invalid_argument If grad_output is empty, rank != 4, or `dim(3) != head_dim()`.
     * @throws std::out_of_range If `position_offset > max_seq_len()` or
     *         `T > max_seq_len() - position_offset`.
     */
    [[nodiscard]] Tensor backward(const Tensor& grad_output, std::size_t position_offset = 0) const;

    /**
     * @brief Returns the configured per-head dimension `d_k`.
     * @return Even positive head dimension.
     */
    [[nodiscard]] Eigen::Index head_dim() const noexcept;

    /**
     * @brief Returns the maximum precomputed sequence length.
     * @return Maximum sequence length.
     */
    [[nodiscard]] Eigen::Index max_seq_len() const noexcept;

    /**
     * @brief Returns the configured frequency base constant.
     * @return Base constant (> 1.0f).
     */
    [[nodiscard]] float base() const noexcept;

    /**
     * @brief Returns read-only access to the `(max_seq_len, head_dim / 2)` cosine table.
     * @return Const reference to the cosine table Tensor.
     */
    [[nodiscard]] const Tensor& cos_table() const noexcept;

    /**
     * @brief Returns read-only access to the `(max_seq_len, head_dim / 2)` sine table.
     * @return Const reference to the sine table Tensor.
     */
    [[nodiscard]] const Tensor& sin_table() const noexcept;

private:
    Tensor apply_rotation(const Tensor& src, std::size_t position_offset, bool inverse) const;

    Eigen::Index head_dim_;
    Eigen::Index max_seq_len_;
    float base_;
    Tensor cos_table_;
    Tensor sin_table_;
};

}  // namespace ai
