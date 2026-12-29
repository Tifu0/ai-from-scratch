/**
 * @file transformer.hpp
 * @brief FeedForward (GELU), SwiGLU, and Pre-Norm Transformer encoder and decoder blocks.
 */

#pragma once

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/mha.hpp"
#include "ai/module.hpp"
#include "ai/regularization.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace ai {

class KVCache;

/**
 * @brief Normalization layer selector for Pre-Norm Transformer blocks.
 */
enum class NormType : std::uint8_t {
    LayerNorm,  ///< Standard mean-centered LayerNorm with gamma and beta.
    RMSNorm     ///< Root Mean Square Layer Normalization with gamma only.
};

/**
 * @brief Feed-forward sublayer selector for Pre-Norm Transformer blocks.
 */
enum class FFNType : std::uint8_t {
    GELU,   ///< Two-layer FeedForward block with GELU activation.
    SwiGLU  ///< Three-layer gated SwiGLU block reusing ai::SiLU.
};

/**
 * @brief Returns a canonical lowercase name for a NormType enumerator.
 * @param norm Normalization layer enumerator to format.
 * @return String view naming the normalization layer ("layernorm" or "rmsnorm"), or "unknown"
 *         if invalid.
 */
[[nodiscard]] std::string_view to_string(NormType norm) noexcept;

/**
 * @brief Returns a canonical lowercase name for an FFNType enumerator.
 * @param ffn Feed-forward sublayer enumerator to format.
 * @return String view naming the feed-forward block ("gelu" or "swiglu"), or "unknown" if
 *         invalid.
 */
[[nodiscard]] std::string_view to_string(FFNType ffn) noexcept;

/**
 * @brief Configuration for constructing TransformerEncoderBlock or TransformerDecoderBlock.
 */
struct TransformerBlockConfig {
    Eigen::Index d_model{0};     ///< Model width `D` (must be > 0 and divisible by n_heads).
    Eigen::Index n_heads{0};     ///< Number of query heads `H` (must be > 0).
    Eigen::Index n_kv_heads{0};  ///< Key/value heads `H_kv` (`0` defaults to `n_heads`).
    Eigen::Index d_ff{0};        ///< Hidden width of FFN / SwiGLU (must be > 0).
    NormType norm_type{NormType::LayerNorm};  ///< Pre-norm normalization type.
    FFNType ffn_type{FFNType::GELU};          ///< Feed-forward network type.
    GeluApproximation gelu_approx{
        GeluApproximation::Exact};  ///< GELU mode when ffn_type == FFNType::GELU.
    float norm_eps{1e-5f};          ///< Stability epsilon passed to normalization layers.
    float attn_dropout{0.0f};       ///< Attention dropout probability in `[0.0f, 1.0f)`.
    float ffn_dropout{0.0f};    ///< Feed-forward internal dropout probability in `[0.0f, 1.0f)`.
    float resid_dropout{0.0f};  ///< Post-sublayer residual dropout probability in `[0.0f, 1.0f)`.
    bool use_bias{false};       ///< Whether attention and FFN projections include bias terms.
    bool use_rope{false};       ///< Enables RoPE inside self-attention.
    Eigen::Index rope_max_seq_len{
        0};                     ///< Maximum sequence length for RoPE (required > 0 if use_rope).
    float rope_base{10000.0f};  ///< Frequency base for RoPE (finite and > 1.0f if use_rope).
    bool has_cross_attention{false};  ///< Enables encoder-decoder cross-attention (decoder only).
    std::uint32_t seed{0};            ///< Explicit RNG seed for deterministic child initialization.
};

/**
 * @brief Gradient pair returned by TransformerDecoderBlock::backward_cross().
 */
struct TransformerDecoderBackward {
    Tensor grad_input;   ///< Gradient with respect to decoder input `(B, T_q, D)`.
    Tensor grad_memory;  ///< Gradient with respect to encoder memory `(B, T_k, D)`.
};

/**
 * @brief Standard two-layer Transformer Feed-Forward Network: Linear -> GELU -> [Dropout] -> Linear.
 *
 * Operates on non-empty rank >= 2 Row-Major Tensors with trailing dimension `d_model()`.
 * Inherits non-copyable, non-movable semantics from Module.
 */
class FeedForward final : public Module {
public:
    /**
     * @brief Constructs a FeedForward module with deterministic child seeds.
     * @param d_model Input and output feature width (must be > 0).
     * @param d_ff Intermediate hidden width (must be > 0).
     * @param seed Explicit RNG seed deriving distinct seeds for projections and dropout.
     * @param dropout Hidden dropout probability (finite in `[0.0f, 1.0f)`).
     * @param use_bias Whether Linear layers include trainable bias vectors.
     * @param gelu_approx GELU formulation (`Exact` or `Tanh`).
     * @throws std::invalid_argument If dimensions <= 0, dropout is invalid, or gelu_approx is invalid.
     */
    FeedForward(Eigen::Index d_model,
                Eigen::Index d_ff,
                std::uint32_t seed,
                float dropout = 0.0f,
                bool use_bias = true,
                GeluApproximation gelu_approx = GeluApproximation::Exact);

    /**
     * @brief Computes the batched feed-forward pass.
     * @param input Non-empty Tensor of rank >= 2 with trailing dim == `d_model()`.
     * @return Output Tensor matching `input.shape()`.
     * @throws std::invalid_argument If input shape fails Linear validation.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes input gradients and accumulates child Linear parameter gradients.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Input gradient Tensor matching the last grad-enabled forward() shape.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output.shape() differs from cached shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Resets cached forward shape state without modifying parameters or training mode.
     *
     * Calling `backward()` after `clear_cache()` without a new grad-enabled `forward()` throws
     * `std::logic_error`. Child layers (`Linear`, `GELU`, `Dropout`) do not yet expose
     * `clear_cache()`, so their internal buffers remain until overwritten or destroyed.
     */
    void clear_cache() noexcept;

    /**
     * @brief Returns mutable non-owning pointers to child Linear parameters.
     * @return Deduplicated vector of Parameter pointers.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical dotted names paired with child Linear parameter pointers.
     * @return Entries under `fc1.*` and `fc2.*`.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to the internal Dropout layer.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configured input/output feature width.
     * @return Model dimension `d_model`.
     */
    [[nodiscard]] Eigen::Index d_model() const noexcept;

    /**
     * @brief Returns the configured intermediate hidden width.
     * @return Hidden dimension `d_ff`.
     */
    [[nodiscard]] Eigen::Index d_ff() const noexcept;

    /**
     * @brief Returns the configured internal dropout probability.
     * @return Dropout probability in `[0.0f, 1.0f)`.
     */
    [[nodiscard]] float dropout() const noexcept;

    /**
     * @brief Reports whether Linear projections include bias vectors.
     * @return True if bias is enabled; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns the configured GELU approximation mode.
     * @return Active GeluApproximation enumerator.
     */
    [[nodiscard]] GeluApproximation gelu_approx() const noexcept;

private:
    Eigen::Index d_model_;
    Eigen::Index d_ff_;
    float dropout_p_;
    bool use_bias_;
    Linear fc1_;
    GELU act_;
    Dropout dropout_;
    Linear fc2_;
    TensorShape cached_shape_;
};

/**
 * @brief Gated SwiGLU Feed-Forward Network: `fc_down([Dropout](SiLU(fc_gate(x)) * fc_up(x)))`.
 *
 * Reuses `ai::Linear`, `ai::SiLU`, and `ai::Dropout`. Derives strictly distinct RNG seeds
 * for sibling `fc_gate` and `fc_up` projections (as well as `fc_down` and `dropout`).
 * Inherits non-copyable, non-movable semantics from Module.
 */
class SwiGLU final : public Module {
public:
    /**
     * @brief Constructs a SwiGLU module with deterministic distinct child seeds.
     * @param d_model Input and output feature width (must be > 0).
     * @param d_ff Intermediate gated hidden width (must be > 0).
     * @param seed Explicit RNG seed deriving distinct seeds for sibling projections and dropout.
     * @param dropout Hidden dropout probability (finite in `[0.0f, 1.0f)`).
     * @param use_bias Whether Linear layers include trainable bias vectors.
     * @throws std::invalid_argument If dimensions <= 0 or dropout is non-finite or out of range.
     */
    SwiGLU(Eigen::Index d_model,
           Eigen::Index d_ff,
           std::uint32_t seed,
           float dropout = 0.0f,
           bool use_bias = false);

    /**
     * @brief Computes the batched gated SwiGLU forward pass.
     * @param input Non-empty Tensor of rank >= 2 with trailing dim == `d_model()`.
     * @return Output Tensor matching `input.shape()`.
     * @throws std::invalid_argument If input shape fails Linear validation.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes exact product-rule gradients and accumulates child Linear gradients.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Input gradient Tensor matching the last grad-enabled forward() shape.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output.shape() differs from cached shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Explicitly releases cached forward/backward activations without modifying parameters.
     *
     * Leaves trainable parameters and training mode untouched. Calling `backward()` after
     * `clear_cache()` without a new grad-enabled `forward()` throws `std::logic_error`.
     */
    void clear_cache() noexcept;

    /**
     * @brief Returns mutable non-owning pointers to child Linear parameters.
     * @return Deduplicated vector of Parameter pointers.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical dotted names paired with child Linear parameter pointers.
     * @return Entries under `fc_gate.*`, `fc_up.*`, and `fc_down.*`.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to the internal Dropout layer.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configured input/output feature width.
     * @return Model dimension `d_model`.
     */
    [[nodiscard]] Eigen::Index d_model() const noexcept;

    /**
     * @brief Returns the configured intermediate gated hidden width.
     * @return Hidden dimension `d_ff`.
     */
    [[nodiscard]] Eigen::Index d_ff() const noexcept;

    /**
     * @brief Returns the configured internal dropout probability.
     * @return Dropout probability in `[0.0f, 1.0f)`.
     */
    [[nodiscard]] float dropout() const noexcept;

    /**
     * @brief Reports whether Linear projections include bias vectors.
     * @return True if bias is enabled; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

private:
    Eigen::Index d_model_;
    Eigen::Index d_ff_;
    float dropout_p_;
    bool use_bias_;
    Linear fc_gate_;
    Linear fc_up_;
    Dropout dropout_;
    Linear fc_down_;
    Tensor cached_input_;
    Tensor cached_gate_;
    Tensor cached_up_;
    Tensor cached_h_;
    TensorShape cached_shape_;
};

/**
 * @brief Pre-Norm Transformer Encoder Block: `x + Drop(MHA(Norm(x)))` then `h + Drop(FFN(Norm(h)))`.
 *
 * Supports configurable `LayerNorm` vs `RMSNorm`, `GELU` vs `SwiGLU`, GQA, and optional RoPE.
 * Propagates `set_training(bool)`, `parameters()`, `named_parameters()`, and `zero_grad()` to
 * all child modules including the standalone `MultiHeadAttention`.
 */
class TransformerEncoderBlock final : public Module {
public:
    /**
     * @brief Constructs a Pre-Norm non-causal TransformerEncoderBlock.
     * @param config Block architecture, normalization, FFN, dropout, RoPE, and seed settings.
     * @throws std::invalid_argument If config.has_cross_attention is true or any hyperparameter
     *         fails validation.
     */
    explicit TransformerEncoderBlock(const TransformerBlockConfig& config);

    /**
     * @brief Runs unmasked encoder block forward pass at position offset 0.
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())`.
     * @return Contiguous Row-Major Tensor of shape `(B, T, d_model())`.
     * @throws std::invalid_argument If input is empty, rank != 3, or `dim(2) != d_model()`.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Runs encoder block forward pass with optional padding mask and RoPE offset.
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())`.
     * @param padding_mask Optional IntTensor `(B, T)` (`1` = `<pad>`, `0` = valid).
     * @param position_offset Starting position offset forwarded to RoPE in self-attention.
     * @return Contiguous Row-Major Tensor of shape `(B, T, d_model())`.
     * @throws std::invalid_argument If input or mask shapes/values are invalid.
     * @throws std::out_of_range If RoPE position bounds are exceeded.
     */
    Tensor forward(const Tensor& input,
                   const std::optional<IntTensor>& padding_mask,
                   std::size_t position_offset = 0);

    /**
     * @brief Propagates upstream gradients through both Pre-Norm residual sublayers.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Contiguous Row-Major input gradient Tensor of shape `(B, T, d_model())`.
     * @throws std::logic_error If called before a grad-enabled forward().
     * @throws std::invalid_argument If grad_output.shape() differs from cached shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to all child trainable parameters.
     * @return Deduplicated vector of Parameter pointers.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical dotted names paired with all child trainable parameter pointers.
     * @return Entries under `norm1.*`, `self_attn.*`, `norm2.*`, and `ffn.*`.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to all children including standalone self-attention.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configured model width `d_model`.
     * @return Model dimension `D`.
     */
    [[nodiscard]] Eigen::Index d_model() const noexcept;

    /**
     * @brief Returns the configured FFN hidden width `d_ff`.
     * @return Hidden dimension `d_ff`.
     */
    [[nodiscard]] Eigen::Index d_ff() const noexcept;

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
     * @brief Returns the configured normalization layer type.
     * @return NormType enumerator.
     */
    [[nodiscard]] NormType norm_type() const noexcept;

    /**
     * @brief Returns the configured feed-forward sublayer type.
     * @return FFNType enumerator.
     */
    [[nodiscard]] FFNType ffn_type() const noexcept;

    /**
     * @brief Reports whether RoPE is enabled in self-attention.
     * @return True if RoPE is active.
     */
    [[nodiscard]] bool has_rope() const noexcept;

private:
    Eigen::Index d_model_;
    Eigen::Index d_ff_;
    NormType norm_type_;
    FFNType ffn_type_;
    float resid_dropout_p_;
    std::unique_ptr<Module> norm1_;
    MultiHeadAttention self_attn_;
    Dropout resid_drop1_;
    std::unique_ptr<Module> norm2_;
    std::unique_ptr<Module> ffn_;
    Dropout resid_drop2_;
    TensorShape cached_shape_;
};

/**
 * @brief Pre-Norm causal Transformer Decoder Block supporting decoder-only and cross-attention modes.
 *
 * Self-attention is always causal. When `config.has_cross_attention` is false (default, used
 * by Stage 5 Mini-LLM), no cross-attention modules are allocated. When true, adds a Pre-Norm
 * non-causal, non-RoPE cross-attention sublayer invoked via `forward_cross()` / `backward_cross()`.
 * Propagates `set_training(bool)`, `parameters()`, `named_parameters()`, and `zero_grad()` to
 * all child modules including standalone `MultiHeadAttention` instances.
 */
class TransformerDecoderBlock final : public Module {
public:
    /**
     * @brief Constructs a Pre-Norm causal TransformerDecoderBlock.
     * @param config Block architecture, normalization, FFN, dropout, RoPE, cross-attention, and seed.
     * @throws std::invalid_argument If any hyperparameter fails validation.
     */
    explicit TransformerDecoderBlock(const TransformerBlockConfig& config);

    /**
     * @brief Runs unmasked decoder-only causal forward pass at position offset 0.
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())`.
     * @return Contiguous Row-Major Tensor of shape `(B, T, d_model())`.
     * @throws std::logic_error If `has_cross_attention()` is true.
     * @throws std::invalid_argument If input is empty, rank != 3, or `dim(2) != d_model()`.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Runs decoder-only causal forward pass with optional padding mask and RoPE offset.
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())`.
     * @param padding_mask Optional IntTensor `(B, T)` (`1` = `<pad>`, `0` = valid).
     * @param position_offset Starting position offset forwarded to RoPE in self-attention.
     * @return Contiguous Row-Major Tensor of shape `(B, T, d_model())`.
     * @throws std::logic_error If `has_cross_attention()` is true.
     * @throws std::invalid_argument If input or mask shapes/values are invalid.
     * @throws std::out_of_range If RoPE position bounds are exceeded.
     */
    Tensor forward(const Tensor& input,
                   const std::optional<IntTensor>& padding_mask,
                   std::size_t position_offset = 0);

    /**
     * @brief Runs encoder-decoder forward pass with causal self-attention and cross-attention.
     * @param input Non-empty rank-3 decoder Tensor of shape `(B, T_q, d_model())`.
     * @param memory Non-empty rank-3 encoder output Tensor of shape `(B, T_k, d_model())`.
     * @param self_padding_mask Optional IntTensor `(B, T_q)` (`1` = `<pad>`, `0` = valid).
     * @param memory_padding_mask Optional IntTensor `(B, T_k)` (`1` = `<pad>`, `0` = valid).
     * @param position_offset Starting position offset forwarded to RoPE in causal self-attention.
     * @return Contiguous Row-Major Tensor of shape `(B, T_q, d_model())`.
     * @throws std::logic_error If `!has_cross_attention()`.
     * @throws std::invalid_argument If input, memory, or mask shapes/values are invalid.
     * @throws std::out_of_range If RoPE position bounds are exceeded.
     */
    Tensor forward_cross(const Tensor& input,
                         const Tensor& memory,
                         const std::optional<IntTensor>& self_padding_mask = std::nullopt,
                         const std::optional<IntTensor>& memory_padding_mask = std::nullopt,
                         std::size_t position_offset = 0);

    /**
     * @brief Runs incremental decoder-only causal inference using a preallocated KVCache.
     *
     * Must be invoked under NoGradGuard on a decoder-only block (`!has_cross_attention()`).
     * Leaves all backward activation caches untouched and avoids allocating `(B, H, T_q, T_k)`
     * attention weight tensors when evaluation mode disables dropout.
     *
     * @param input Non-empty rank-3 Tensor of shape `(B, T, d_model())`.
     * @param kv_cache Preallocated KVCache matching `(B, n_kv_heads(), head_dim)`.
     * @param layer_idx Zero-based layer index in `[0, kv_cache.num_layers() - 1]`.
     * @param key_padding_mask Optional IntTensor `(B, kv_cache.seq_len(layer_idx) + T)` with
     *        values strictly in `{0, 1}` (`1` = `<pad>`, `0` = valid).
     * @return Contiguous Row-Major output Tensor of shape `(B, T, d_model())`.
     * @throws std::logic_error If called outside NoGradGuard or when `has_cross_attention()` is true.
     * @throws std::out_of_range If @p layer_idx is out of bounds or RoPE bounds are exceeded.
     * @throws std::invalid_argument If shapes mismatch, cache capacity overflows, or mask is invalid.
     */
    Tensor forward_cached(const Tensor& input,
                          KVCache& kv_cache,
                          std::size_t layer_idx,
                          const std::optional<IntTensor>& key_padding_mask = std::nullopt);

    /**
     * @brief Computes decoder-only backward gradients.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward() shape.
     * @return Contiguous Row-Major input gradient Tensor of shape `(B, T, d_model())`.
     * @throws std::logic_error If called before a grad-enabled decoder-only forward().
     * @throws std::invalid_argument If grad_output.shape() differs from cached shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Computes encoder-decoder backward gradients including memory gradient.
     * @param grad_output Upstream gradient Tensor matching the last grad-enabled forward_cross() shape.
     * @return TransformerDecoderBackward containing `grad_input` and `grad_memory`.
     * @throws std::logic_error If called before a grad-enabled forward_cross().
     * @throws std::invalid_argument If grad_output.shape() differs from cached shape.
     */
    TransformerDecoderBackward backward_cross(const Tensor& grad_output);

    /**
     * @brief Returns mutable non-owning pointers to all child trainable parameters.
     * @return Deduplicated vector of Parameter pointers.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical dotted names paired with all child trainable parameter pointers.
     * @return Entries under `norm1.*`, `self_attn.*`, optional `cross_norm.*` and
     *         `cross_attn.*`, `norm2.*`, and `ffn.*`.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to all children including standalone attention layers.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configured model width `d_model`.
     * @return Model dimension `D`.
     */
    [[nodiscard]] Eigen::Index d_model() const noexcept;

    /**
     * @brief Returns the configured FFN hidden width `d_ff`.
     * @return Hidden dimension `d_ff`.
     */
    [[nodiscard]] Eigen::Index d_ff() const noexcept;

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
     * @brief Reports whether encoder-decoder cross-attention sublayers are allocated.
     * @return True if cross-attention is enabled; false for decoder-only blocks.
     */
    [[nodiscard]] bool has_cross_attention() const noexcept;

    /**
     * @brief Returns the configured normalization layer type.
     * @return NormType enumerator.
     */
    [[nodiscard]] NormType norm_type() const noexcept;

    /**
     * @brief Returns the configured feed-forward sublayer type.
     * @return FFNType enumerator.
     */
    [[nodiscard]] FFNType ffn_type() const noexcept;

    /**
     * @brief Reports whether RoPE is enabled in causal self-attention.
     * @return True if RoPE is active.
     */
    [[nodiscard]] bool has_rope() const noexcept;

private:
    enum class CachedMode : std::uint8_t { None, DecoderOnly, Cross };

    Eigen::Index d_model_;
    Eigen::Index d_ff_;
    NormType norm_type_;
    FFNType ffn_type_;
    bool has_cross_attention_;
    float resid_dropout_p_;
    std::unique_ptr<Module> norm1_;
    MultiHeadAttention self_attn_;
    Dropout resid_drop1_;
    std::unique_ptr<Module> cross_norm_;
    std::unique_ptr<MultiHeadAttention> cross_attn_;
    std::unique_ptr<Dropout> resid_drop_cross_;
    std::unique_ptr<Module> norm2_;
    std::unique_ptr<Module> ffn_;
    Dropout resid_drop2_;
    CachedMode cached_mode_{CachedMode::None};
    TensorShape cached_shape_;
};

}  // namespace ai
