/**
 * @file mha.hpp
 * @brief Scaled dot-product attention and Multi-Head / Grouped-Query Attention (MHA/GQA)
 *        with optional fused QKV projections, RoPE, causal masking, and strict padding isolation.
 */

#pragma once

#include "ai/linear.hpp"
#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/positional.hpp"
#include "ai/regularization.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ai {

class KVCache;

/**
 * @brief Output context and optional applied attention weights returned by ScaledDotProductAttention.
 */
struct SDPAOutput {
    Tensor output;  ///< Output context Tensor of shape `(B, H, T_q, d_v)`.
    Tensor
        weights;  ///< Applied (post-dropout) attention weights `(B, H, T_q, T_k)`, or empty when `need_weights == false`.
};

/**
 * @brief Input gradients returned by ScaledDotProductAttention::backward().
 */
struct SDPABackward {
    Tensor grad_query;  ///< Gradient with respect to query of shape `(B, H, T_q, d_k)`.
    Tensor grad_key;    ///< Gradient with respect to key of shape `(B, H_kv, T_k, d_k)`.
    Tensor grad_value;  ///< Gradient with respect to value of shape `(B, H_kv, T_k, d_v)`.
};

/**
 * @brief Input gradients returned by MultiHeadAttention::backward_cross().
 */
struct MHACrossBackward {
    Tensor grad_query;  ///< Gradient with respect to query of shape `(B, T_q, D)`.
    Tensor grad_key;    ///< Gradient with respect to key of shape `(B, T_k, D)`.
    Tensor grad_value;  ///< Gradient with respect to value of shape `(B, T_k, D)`.
};

/**
 * @brief Configuration parameters for constructing a MultiHeadAttention layer.
 */
struct MultiHeadAttentionConfig {
    Eigen::Index embed_dim{
        0};                   ///< Model embedding width `D` (must be > 0 and divisible by n_heads).
    Eigen::Index n_heads{0};  ///< Number of query heads `H` (must be > 0).
    Eigen::Index n_kv_heads{
        0};  ///< Key/value heads `H_kv` (`0` defaults to `n_heads`; must divide `n_heads`).
    bool is_cross_attention{
        false};  ///< False for fused QKV self-attention; true for separate Q/K/V projections.
    bool is_causal{false};     ///< Enables causal lower-triangular masking in SDPA.
    float attn_dropout{0.0f};  ///< Attention weight dropout probability in `[0.0f, 1.0f)`.
    bool use_bias{false};      ///< Whether linear projections include bias terms.
    bool use_rope{
        false};  ///< Enables owned RotaryPositionalEmbedding on Q and K (self-attention only).
    Eigen::Index rope_max_seq_len{
        0};  ///< Maximum sequence length for RoPE (required > 0 when use_rope is true).
    float rope_base{
        10000.0f};  ///< Frequency base for RoPE (finite and > 1.0f when use_rope is true).
    std::uint32_t seed{
        0};  ///< Explicit RNG seed for deterministic child initialization and dropout.
};

/**
 * @brief Scaled Dot-Product Attention supporting native GQA, causal masking, padding masking,
 *        and race-free attention dropout.
 *
 * Operates on rank-4 tensors `query (B, H, T_q, d_k)`, `key (B, H_kv, T_k, d_k)`, and
 * `value (B, H_kv, T_k, d_v)` with `H % H_kv == 0`. Uses IEEE-754 `double`-precision softmax
 * and Jacobian reductions, strict prefix slicing for causal isolation, and valid-index
 * skipping for padding masks (`1` = `<pad>`, `0` = valid) so `<pad>` entries leak strictly
 * `0.0f` delta even under `±Inf` or `NaN` perturbations.
 *
 * When attention dropout is active, Dropout::forward() and Dropout::backward() run serially
 * outside the OpenMP head loops so outputs and gradients are bitwise deterministic regardless
 * of thread count. Standalone non-copyable, non-movable class.
 */
class ScaledDotProductAttention {
public:
    /**
     * @brief Constructs ScaledDotProductAttention with optional inverted attention dropout.
     * @param attn_dropout Drop probability applied to softmax weights (finite in `[0.0f, 1.0f)`).
     * @param seed Explicit RNG seed passed to the internal Dropout PRNG.
     * @throws std::invalid_argument If attn_dropout is non-finite or outside `[0.0f, 1.0f)`.
     */
    explicit ScaledDotProductAttention(float attn_dropout = 0.0f, std::uint32_t seed = 0);

    ScaledDotProductAttention(const ScaledDotProductAttention&) = delete;
    ScaledDotProductAttention& operator=(const ScaledDotProductAttention&) = delete;
    ScaledDotProductAttention(ScaledDotProductAttention&&) = delete;
    ScaledDotProductAttention& operator=(ScaledDotProductAttention&&) = delete;

    /**
     * @brief Releases retained forward/backward caches and persistent per-thread scratch buffers.
     */
    ~ScaledDotProductAttention();

    /**
     * @brief Computes scaled dot-product attention with optional causal and padding masks.
     *
     * @p query_position_offset expresses the position of `Q[0]` relative to `K[0]`. When
     * @p is_causal is true, requires `query_position_offset + T_q <= T_k` (overflow-safe) and
     * allows key `j` for query `i` iff `j <= query_position_offset + i`. All-masked query rows
     * safely emit strictly `0.0f` weights and outputs without `NaN` or `Inf`.
     *
     * Rank-4 views whose inner `(T, d)` planes are contiguous (such as `KVCache` slices along
     * `axis = 2` where `strides[1] = max_seq_len * d != T_k * d`) are read directly via their
     * outer batch/head strides without calling `.contiguous()`.
     *
     * Under `NoGradGuard`, existing backward caches are intentionally left untouched so
     * evaluation helpers (for example `decode_greedy()`) can run during training without
     * corrupting an active forward pass. Call `clear_cache()` explicitly to release retained
     * `(B, H, T_q, T_k)` buffers when they are no longer needed.
     *
     * @param query Non-empty rank-4 Tensor of shape `(B, H, T_q, d_k)`.
     * @param key Non-empty rank-4 Tensor of shape `(B, H_kv, T_k, d_k)`.
     * @param value Non-empty rank-4 Tensor of shape `(B, H_kv, T_k, d_v)`.
     * @param is_causal Whether to enforce causal lower-triangular masking.
     * @param key_padding_mask Optional IntTensor of shape `(B, T_k)` with values strictly in
     *        `{0, 1}` (`1` = `<pad>`, `0` = valid).
     * @param query_position_offset Position of `Q[0]` relative to `K[0]` (validated when causal).
     * @param need_weights When true, returns applied `(B, H, T_q, T_k)` weights; when false,
     *        returns an empty `weights` tensor, avoids defensive cloning during grad-enabled
     *        passes, and fuses row-wise softmax + context under `NoGradGuard` when dropout is
     *        inactive to avoid allocating `(B, H, T_q, T_k)`.
     * @return SDPAOutput holding output `(B, H, T_q, d_v)` and applied weights `(B, H, T_q, T_k)`
     *         (or an empty `weights` tensor when @p need_weights is false).
     * @throws std::invalid_argument If shapes mismatch, `H % H_kv != 0`, mask entries are invalid,
     *         or `is_causal` with `query_position_offset + T_q > T_k`.
     */
    SDPAOutput forward(const Tensor& query,
                       const Tensor& key,
                       const Tensor& value,
                       bool is_causal = false,
                       const std::optional<IntTensor>& key_padding_mask = std::nullopt,
                       std::size_t query_position_offset = 0,
                       bool need_weights = true);

    /**
     * @brief Computes exact analytical gradients with respect to query, key, and value.
     *
     * In causal and padding-masked paths, query rows whose upstream @p grad_output row is
     * identically zero are skipped so `0.0f * NaN`/`±Inf` from unpadded future tokens outside
     * loss support cannot contaminate earlier key/value gradients.
     *
     * @param grad_output Upstream gradient Tensor matching `(B, H, T_q, d_v)`.
     * @return SDPABackward containing `grad_query`, `grad_key`, and `grad_value`.
     * @throws std::logic_error If called before a grad-enabled forward() or after clear_cache().
     * @throws std::invalid_argument If grad_output.shape() differs from cached output shape.
     */
    SDPABackward backward(const Tensor& grad_output);

    /**
     * @brief Explicitly releases cached attention tensors and persistent per-thread scratch memory.
     *
     * Does not alter training mode or dropout probability. Calling `backward()` after
     * `clear_cache()` without a new grad-enabled `forward()` throws `std::logic_error`.
     */
    void clear_cache() noexcept;

    /**
     * @brief Switches attention dropout between training and evaluation modes.
     * @param training True for training mode; false to disable dropout.
     */
    void set_training(bool training);

    /**
     * @brief Reports whether attention dropout is currently in training mode.
     * @return True if in training mode; false in evaluation mode.
     */
    [[nodiscard]] bool is_training() const noexcept;

    /**
     * @brief Returns the configured attention dropout probability.
     * @return Dropout probability in `[0.0f, 1.0f)`.
     */
    [[nodiscard]] float attn_dropout() const noexcept;

private:
    friend class MultiHeadAttention;
    struct ScratchState;

    SDPAOutput forward_validated(const Tensor& query,
                                 const Tensor& key,
                                 const Tensor& value,
                                 bool is_causal,
                                 const IntTensor* validated_mask,
                                 std::size_t query_position_offset,
                                 bool need_weights);

    SDPAOutput forward_impl(const Tensor& query,
                            const Tensor& key,
                            const Tensor& value,
                            bool is_causal,
                            const IntTensor* validated_mask,
                            std::size_t query_position_offset,
                            bool need_weights);

    float attn_dropout_p_;
    bool training_{true};
    Dropout attn_dropout_;
    std::unique_ptr<ScratchState> scratch_;
    Tensor cached_q_;
    Tensor cached_k_;
    Tensor cached_v_;
    Tensor cached_probs_;
    Tensor cached_weights_;
    IntTensor cached_mask_;
    TensorShape cached_output_shape_;
    bool has_cached_mask_{false};
    bool cached_is_causal_{false};
    bool cached_had_active_dropout_{false};
    std::size_t cached_query_position_offset_{0};
};

/**
 * @brief Multi-Head and Grouped-Query Attention (MHA/GQA) over rank-3 `(B, T, D)` tensors.
 *
 * Uses a single fused `Linear(D, (H + 2 * H_kv) * d_k)` projection for self-attention and
 * separate `q_proj`, `k_proj`, and `v_proj` linear layers for cross-attention. Self-attention
 * supports both full-sequence `forward()` (applying @p position_offset to RoPE for both `Q` and
 * `K` with relative query offset `0`) and incremental `forward_cached()` backed by `KVCache`
 * (requiring `NoGradGuard`, evaluation mode, and causal masking).
 *
 * Standalone non-copyable, non-movable class exposing `parameters()`, `named_parameters()`,
 * `zero_grad()`, `set_training()`, and `is_training()`.
 */
class MultiHeadAttention {
public:
    /**
     * @brief Constructs a MultiHeadAttention layer from validated configuration.
     * @param config Attention dimensions, GQA factor, masking, dropout, bias, RoPE, and seed.
     * @throws std::invalid_argument If dimensions, divisibility, dropout, or RoPE options are invalid.
     */
    explicit MultiHeadAttention(const MultiHeadAttentionConfig& config);

    MultiHeadAttention(const MultiHeadAttention&) = delete;
    MultiHeadAttention& operator=(const MultiHeadAttention&) = delete;
    MultiHeadAttention(MultiHeadAttention&&) = delete;
    MultiHeadAttention& operator=(MultiHeadAttention&&) = delete;

    /**
     * @brief Computes self-attention over `(B, T, D)` using fused QKV projection.
     *
     * Validates @p key_padding_mask once against `(B, T_k)` (`T_k == T` without a `KVCache`)
     * and validates RoPE position bounds before invoking `qkv_proj_`, ensuring validation
     * errors leave projection backward caches intact. Applies @p position_offset to RoPE (when
     * enabled) and passes `0` as SDPA relative query offset with `need_weights = false`.
     *
     * @param input Non-empty rank-3 Tensor of shape `(B, T, embed_dim())`.
     * @param key_padding_mask Optional IntTensor `(B, T_k)` with values in `{0, 1}` (`1` = `<pad>`).
     * @param position_offset Starting global sequence index for RoPE (ignored if !has_rope()).
     * @return Contiguous Row-Major output Tensor of shape `(B, T, embed_dim())`.
     * @throws std::logic_error If `is_cross_attention()` is true or parameter invariants fail.
     * @throws std::invalid_argument If input or mask shapes/values are invalid.
     * @throws std::out_of_range If RoPE position bounds are exceeded.
     */
    Tensor forward(const Tensor& input,
                   const std::optional<IntTensor>& key_padding_mask = std::nullopt,
                   std::size_t position_offset = 0);

    /**
     * @brief Computes cross-attention from query `(B, T_q, D)` over key/value `(B, T_k, D)`.
     *
     * Validates @p key_padding_mask once against `(B, T_k)` before running projections and
     * invokes SDPA with `need_weights = false`.
     *
     * @param query Non-empty rank-3 query Tensor of shape `(B, T_q, embed_dim())`.
     * @param key Non-empty rank-3 key Tensor of shape `(B, T_k, embed_dim())`.
     * @param value Non-empty rank-3 value Tensor of shape `(B, T_k, embed_dim())`.
     * @param key_padding_mask Optional IntTensor `(B, T_k)` with values in `{0, 1}` (`1` = `<pad>`).
     * @return Contiguous Row-Major output Tensor of shape `(B, T_q, embed_dim())`.
     * @throws std::logic_error If `!is_cross_attention()` or parameter invariants fail.
     * @throws std::invalid_argument If input or mask shapes/values are invalid.
     */
    Tensor forward_cross(const Tensor& query,
                         const Tensor& key,
                         const Tensor& value,
                         const std::optional<IntTensor>& key_padding_mask = std::nullopt);

    /**
     * @brief Computes incremental self-attention using a preallocated KVCache under NoGradGuard.
     *
     * Validates all preconditions atomically before mutating @p kv_cache or executing projections.
     * Applies RoPE (when enabled) at `position_offset = kv_cache.seq_len(layer_idx)` to both `Q`
     * and `K`, appends rotated `K` and raw `V` into @p kv_cache, consumes zero-copy prefix views
     * via `sdpa_.forward_validated` with `query_position_offset = pos_offset` and
     * `need_weights = false`, and leaves all backward activation caches untouched.
     *
     * @param input Non-empty rank-3 Tensor of shape `(B, T, embed_dim())`.
     * @param kv_cache Preallocated KVCache matching `(B, n_kv_heads(), head_dim())`.
     * @param layer_idx Zero-based layer index in `[0, kv_cache.num_layers() - 1]`.
     * @param key_padding_mask Optional IntTensor `(B, pos_offset + T)` with values strictly in
     *        `{0, 1}` (`1` = `<pad>`, `0` = valid).
     * @return Contiguous Row-Major output Tensor of shape `(B, T, embed_dim())`.
     * @throws std::logic_error If called outside NoGradGuard, while `is_training()` is true, when
     *         `is_cross_attention()` is true, or when `is_causal()` is false.
     * @throws std::out_of_range If @p layer_idx is out of bounds or RoPE bounds are exceeded.
     * @throws std::invalid_argument If shapes mismatch, cache capacity overflows, or mask is invalid.
     */
    Tensor forward_cached(const Tensor& input,
                          KVCache& kv_cache,
                          std::size_t layer_idx,
                          const std::optional<IntTensor>& key_padding_mask = std::nullopt);

    /**
     * @brief Computes self-attention input gradients and accumulates projection gradients.
     * @param grad_output Upstream gradient Tensor matching `(B, T, embed_dim())`.
     * @return Contiguous Row-Major input gradient Tensor of shape `(B, T, embed_dim())`.
     * @throws std::logic_error If called before a grad-enabled self-attention forward().
     * @throws std::invalid_argument If grad_output.shape() differs from cached output shape.
     */
    Tensor backward(const Tensor& grad_output);

    /**
     * @brief Computes cross-attention input gradients and accumulates projection gradients.
     * @param grad_output Upstream gradient Tensor matching `(B, T_q, embed_dim())`.
     * @return MHACrossBackward holding `grad_query`, `grad_key`, and `grad_value`.
     * @throws std::logic_error If called before a grad-enabled forward_cross().
     * @throws std::invalid_argument If grad_output.shape() differs from cached output shape.
     */
    MHACrossBackward backward_cross(const Tensor& grad_output);

    /**
     * @brief Returns mutable non-owning pointers to all owned trainable parameters.
     * @return Deduplicated vector of Parameter pointers in deterministic traversal order.
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical dotted names paired with owned trainable parameter pointers.
     * @return Entries under `qkv_proj.*`, `o_proj.*` (self) or `q_proj.*`, `k_proj.*`,
     *         `v_proj.*`, `o_proj.*` (cross).
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets gradients to zero across all owned projection parameters.
     */
    void zero_grad();

    /**
     * @brief Explicitly releases internal SDPA attention caches/scratch buffers and resets mode.
     *
     * Leaves trainable parameters and training mode untouched. Calling `backward()` or
     * `backward_cross()` afterwards without a new grad-enabled forward throws `std::logic_error`.
     */
    void clear_cache() noexcept;

    /**
     * @brief Propagates training/evaluation mode to internal ScaledDotProductAttention dropout.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training);

    /**
     * @brief Reports whether attention dropout is currently in training mode.
     * @return True if in training mode; false in evaluation mode.
     */
    [[nodiscard]] bool is_training() const noexcept;

    /**
     * @brief Returns the configured embedding width `D`.
     * @return Embedding dimension `D`.
     */
    [[nodiscard]] Eigen::Index embed_dim() const noexcept;

    /**
     * @brief Returns the number of query attention heads `H`.
     * @return Query head count `H`.
     */
    [[nodiscard]] Eigen::Index n_heads() const noexcept;

    /**
     * @brief Returns the resolved number of key/value attention heads `H_kv`.
     * @return Key/value head count `H_kv`.
     */
    [[nodiscard]] Eigen::Index n_kv_heads() const noexcept;

    /**
     * @brief Returns the per-head dimension `d_k = D / H`.
     * @return Head dimension `d_k`.
     */
    [[nodiscard]] Eigen::Index head_dim() const noexcept;

    /**
     * @brief Reports whether this layer is configured for cross-attention.
     * @return True for separate Q/K/V cross-attention; false for fused self-attention.
     */
    [[nodiscard]] bool is_cross_attention() const noexcept;

    /**
     * @brief Reports whether causal masking is enabled in SDPA.
     * @return True if causal masking is active.
     */
    [[nodiscard]] bool is_causal() const noexcept;

    /**
     * @brief Reports whether linear projections include bias vectors.
     * @return True if biases are enabled; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Reports whether Rotary Positional Embedding (RoPE) is enabled.
     * @return True if RoPE is allocated and applied to Q and K.
     */
    [[nodiscard]] bool has_rope() const noexcept;

    /**
     * @brief Returns the configured attention dropout probability.
     * @return Dropout probability in `[0.0f, 1.0f)`.
     */
    [[nodiscard]] float attn_dropout() const noexcept;

private:
    enum class CachedMode : std::uint8_t { None, Self, Cross };

    Eigen::Index embed_dim_;
    Eigen::Index n_heads_;
    Eigen::Index n_kv_heads_;
    Eigen::Index head_dim_;
    bool is_cross_attention_;
    bool is_causal_;
    bool use_bias_;
    std::unique_ptr<Linear> qkv_proj_;
    std::unique_ptr<Linear> q_proj_;
    std::unique_ptr<Linear> k_proj_;
    std::unique_ptr<Linear> v_proj_;
    Linear o_proj_;
    std::unique_ptr<RotaryPositionalEmbedding> rope_;
    ScaledDotProductAttention sdpa_;
    CachedMode cached_mode_{CachedMode::None};
    TensorShape cached_output_shape_;
    std::size_t cached_batch_{0};
    std::size_t cached_seq_q_{0};
    std::size_t cached_seq_k_{0};
    std::size_t cached_position_offset_{0};
};

}  // namespace ai
