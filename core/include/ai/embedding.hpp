/**
 * @file embedding.hpp
 * @brief Trainable token embedding lookup table with sparse scatter-add backward.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <optional>
#include <vector>

namespace ai {

/**
 * @brief Trainable lookup table mapping discrete integer token IDs to dense float32 vectors.
 *
 * Maps an IntTensor of arbitrary rank >= 1 with shape (d_0, ..., d_{k-1}) to a contiguous
 * Row-Major Tensor of shape (d_0, ..., d_{k-1}, D) via row-wise contiguous copies. Backward
 * performs sparse row-wise scatter-add directly into weight_.grad without constructing a dense
 * one-hot matrix.
 *
 * Does not inherit from ai::Module because forward() consumes discrete ai::IntTensor indices
 * and backward() returns void (integer IDs are non-differentiable). Exposes parameters(),
 * named_parameters(), and zero_grad() for seamless Optimizer and ai::io integration inside
 * enclosing Module subclasses. Non-copyable and non-movable to keep Parameter* addresses stable.
 */
class Embedding {
public:
    /**
     * @brief Constructs an Embedding table with deterministic normal initialization.
     *
     * Initializes weight_ of shape (num_embeddings, embedding_dim) from std::mt19937(seed)
     * using N(0, 1 / sqrt(embedding_dim)) in deterministic row-major order. When padding_idx
     * is provided, row *padding_idx is explicitly set to 0.0f.
     *
     * @param num_embeddings Vocabulary size V (must be > 0).
     * @param embedding_dim Vector width D per embedding entry (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937 for reproducibility.
     * @param padding_idx Optional token index in [0, V - 1] pinned to zero value and gradient.
     * @throws std::invalid_argument If num_embeddings <= 0, embedding_dim <= 0, or padding_idx
     *         lies outside [0, num_embeddings - 1].
     */
    Embedding(Eigen::Index num_embeddings,
              Eigen::Index embedding_dim,
              std::uint32_t seed,
              std::optional<std::int32_t> padding_idx = std::nullopt);

    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    Embedding(Embedding&&) = delete;
    Embedding& operator=(Embedding&&) = delete;

    /**
     * @brief Looks up embedding rows for all indices in an arbitrary rank >= 1 IntTensor.
     *
     * Validates every index lies in [0, num_embeddings() - 1] atomically before updating the
     * internal cache. Records an exclusive contiguous copy of indices only when
     * is_grad_enabled() is true.
     *
     * @param indices Non-empty IntTensor of rank >= 1 with values in [0, num_embeddings() - 1].
     * @return Contiguous Row-Major Tensor of shape (...indices.shape(), embedding_dim()).
     * @throws std::invalid_argument If indices is empty or any index is negative or >= V.
     * @throws std::logic_error If the internal weight_ Parameter violates shape or contiguity
     *         invariants.
     */
    Tensor forward(const IntTensor& indices);

    /**
     * @brief Accumulates upstream gradients into weight_.grad via sparse row-wise scatter-add.
     *
     * Repeated indices in the same batch accumulate additively. When padding_idx() is set,
     * its row is skipped and explicitly zeroed in weight_.grad.
     *
     * @param grad_output Upstream gradient Tensor matching (...cached_indices.shape(), D).
     * @throws std::logic_error If called before a grad-enabled forward() or if weight_ violates
     *         shape or contiguity invariants (atomic failure before mutating weight_.grad).
     * @throws std::invalid_argument If grad_output shape differs from the last forward() output.
     */
    void backward(const Tensor& grad_output);

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return Vector containing {&weight_}.
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Vector containing {{"weight", &weight_}}.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets weight_.grad to zero.
     */
    void zero_grad();

    /**
     * @brief Returns the configured vocabulary size V.
     * @return Number of embedding rows.
     */
    [[nodiscard]] Eigen::Index num_embeddings() const noexcept;

    /**
     * @brief Returns the configured embedding vector dimension D.
     * @return Embedding vector width.
     */
    [[nodiscard]] Eigen::Index embedding_dim() const noexcept;

    /**
     * @brief Returns the configured padding token index, if any.
     * @return Optional padding index in [0, num_embeddings() - 1], or std::nullopt.
     */
    [[nodiscard]] std::optional<std::int32_t> padding_idx() const noexcept;

    /**
     * @brief Returns read-only access to the embedding weight Parameter of shape (V, D).
     * @return Const reference to the weight Parameter.
     */
    [[nodiscard]] const Parameter& weight() const noexcept;

private:
    Eigen::Index num_embeddings_;
    Eigen::Index embedding_dim_;
    std::optional<std::int32_t> padding_idx_;
    Parameter weight_;
    IntTensor cached_indices_;
};

}  // namespace ai
