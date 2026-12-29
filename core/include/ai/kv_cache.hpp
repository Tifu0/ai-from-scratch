/**
 * @file kv_cache.hpp
 * @brief Preallocated per-layer KV-cache for incremental autoregressive attention decoding.
 */

#pragma once

#include "ai/tensor.hpp"

#include <cstddef>
#include <vector>

namespace ai {

/**
 * @brief Preallocated contiguous per-layer key/value cache supporting zero-copy prefix views.
 *
 * Allocates one contiguous 64-byte-aligned key Tensor and one value Tensor of shape
 * `(batch_size, n_kv_heads, max_seq_len, head_dim)` per layer at construction time, together
 * with an independent sequence length cursor per layer initialized to `0`. Calling `reset()`
 * restores every cursor to `0` without freeing or reallocating storage buffers.
 *
 * Views returned by `keys()` and `values()` slice axis 2 to `[0, seq_len(layer_idx))` in O(1)
 * without copying, preserving `strides[1] == max_seq_len * head_dim` and contiguous inner
 * `(seq_len, head_dim)` planes consumed directly by ScaledDotProductAttention.
 *
 * Standalone non-copyable, noexcept-movable class.
 */
class KVCache {
public:
    /**
     * @brief Allocates preallocated per-layer key and value storage buffers initialized to length 0.
     * @param num_layers Number of transformer layers owning independent cursors (must be > 0).
     * @param batch_size Fixed batch size `B` (must be > 0).
     * @param n_kv_heads Number of key/value attention heads `H_kv` (must be > 0).
     * @param max_seq_len Maximum cached sequence length capacity per layer (must be > 0).
     * @param head_dim Per-head vector width `d_k` (must be > 0).
     * @throws std::invalid_argument If any dimension is 0 or total storage size overflows.
     */
    KVCache(std::size_t num_layers,
            std::size_t batch_size,
            std::size_t n_kv_heads,
            std::size_t max_seq_len,
            std::size_t head_dim);

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    /**
     * @brief Moves cache storage ownership and per-layer cursors without reallocating buffers.
     * @param other Source cache left in a valid empty state with `num_layers() == 0`.
     */
    KVCache(KVCache&& other) noexcept;

    /**
     * @brief Move-assigns cache storage ownership and per-layer cursors without reallocating.
     * @param other Source cache left in a valid empty state with `num_layers() == 0`.
     * @return Reference to `*this`.
     */
    KVCache& operator=(KVCache&& other) noexcept;

    /**
     * @brief Releases owned per-layer storage tensors.
     */
    ~KVCache() = default;

    /**
     * @brief Resets every layer sequence cursor to `0` without reallocating underlying buffers.
     *
     * Calling `reset()` on an already-empty cache is a safe no-op. All `key_storage()` and
     * `value_storage()` base pointers remain unchanged.
     */
    void reset() noexcept;

    /**
     * @brief Appends new key and value tensors into the specified layer's next sequence slots.
     *
     * Validates all preconditions atomically before modifying cache memory or advancing the
     * cursor. Copies each `(b, kv_h)` slice with `std::memcpy` directly from contiguous inner
     * `(T_new, head_dim)` planes, materializing inputs only when inner planes are non-contiguous.
     *
     * @param layer_idx Zero-based layer index in `[0, num_layers() - 1]`.
     * @param k Non-empty rank-4 key Tensor of shape `(batch_size, n_kv_heads, T_new, head_dim)`.
     * @param v Non-empty rank-4 value Tensor of shape `(batch_size, n_kv_heads, T_new, head_dim)`.
     * @throws std::out_of_range If @p layer_idx >= `num_layers()`.
     * @throws std::invalid_argument If @p k or @p v is empty, not rank-4, mismatches cache
     *         `(batch_size, n_kv_heads, head_dim)`, differs in `T_new`, or overflows `max_seq_len`.
     */
    void append(std::size_t layer_idx, const Tensor& k, const Tensor& v);

    /**
     * @brief Returns an O(1) zero-copy view of cached keys `[0, seq_len(layer_idx))`.
     * @param layer_idx Zero-based layer index in `[0, num_layers() - 1]`.
     * @return Sliced view of shape `(batch_size, n_kv_heads, seq_len, head_dim)` sharing
     *         `key_storage(layer_idx)` (with `strides[1] == max_seq_len * head_dim`), or an empty
     *         Tensor when `seq_len(layer_idx) == 0`.
     * @throws std::out_of_range If @p layer_idx >= `num_layers()`.
     */
    [[nodiscard]] Tensor keys(std::size_t layer_idx) const;

    /**
     * @brief Returns an O(1) zero-copy view of cached values `[0, seq_len(layer_idx))`.
     * @param layer_idx Zero-based layer index in `[0, num_layers() - 1]`.
     * @return Sliced view of shape `(batch_size, n_kv_heads, seq_len, head_dim)` sharing
     *         `value_storage(layer_idx)` (with `strides[1] == max_seq_len * head_dim`), or an empty
     *         Tensor when `seq_len(layer_idx) == 0`.
     * @throws std::out_of_range If @p layer_idx >= `num_layers()`.
     */
    [[nodiscard]] Tensor values(std::size_t layer_idx) const;

    /**
     * @brief Returns read-only access to the full preallocated key storage buffer for a layer.
     * @param layer_idx Zero-based layer index in `[0, num_layers() - 1]`.
     * @return Const reference to the `(batch_size, n_kv_heads, max_seq_len, head_dim)` Tensor.
     * @throws std::out_of_range If @p layer_idx >= `num_layers()`.
     */
    [[nodiscard]] const Tensor& key_storage(std::size_t layer_idx) const;

    /**
     * @brief Returns read-only access to the full preallocated value storage buffer for a layer.
     * @param layer_idx Zero-based layer index in `[0, num_layers() - 1]`.
     * @return Const reference to the `(batch_size, n_kv_heads, max_seq_len, head_dim)` Tensor.
     * @throws std::out_of_range If @p layer_idx >= `num_layers()`.
     */
    [[nodiscard]] const Tensor& value_storage(std::size_t layer_idx) const;

    /**
     * @brief Returns the number of cached sequence positions stored for the specified layer.
     * @param layer_idx Zero-based layer index in `[0, num_layers() - 1]` (defaults to `0`).
     * @return Current sequence cursor in `[0, max_seq_len()]`.
     * @throws std::out_of_range If @p layer_idx >= `num_layers()`.
     */
    [[nodiscard]] std::size_t seq_len(std::size_t layer_idx = 0) const;

    /**
     * @brief Returns the number of layers allocated in this cache.
     * @return Layer count.
     */
    [[nodiscard]] std::size_t num_layers() const noexcept;

    /**
     * @brief Returns the fixed batch size `B` configured for this cache.
     * @return Batch size `B`.
     */
    [[nodiscard]] std::size_t batch_size() const noexcept;

    /**
     * @brief Returns the fixed key/value attention head count `H_kv`.
     * @return Number of KV heads `H_kv`.
     */
    [[nodiscard]] std::size_t n_kv_heads() const noexcept;

    /**
     * @brief Returns the maximum sequence length capacity per layer.
     * @return Maximum sequence length `max_seq_len`.
     */
    [[nodiscard]] std::size_t max_seq_len() const noexcept;

    /**
     * @brief Returns the per-head vector width `d_k`.
     * @return Head dimension `d_k`.
     */
    [[nodiscard]] std::size_t head_dim() const noexcept;

private:
    void check_layer_index(std::size_t layer_idx, const char* caller) const;

    std::size_t num_layers_{0};
    std::size_t batch_size_{0};
    std::size_t n_kv_heads_{0};
    std::size_t max_seq_len_{0};
    std::size_t head_dim_{0};
    std::vector<Tensor> key_storage_;
    std::vector<Tensor> value_storage_;
    std::vector<std::size_t> seq_lens_;
};

}  // namespace ai
