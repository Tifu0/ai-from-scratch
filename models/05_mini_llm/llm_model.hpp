/**
 * @file llm_model.hpp
 * @brief Stage 5 decoder-only Mini-LLM architecture with RoPE, GQA, weight tying, and KVCache.
 */

#pragma once

#include "ai/kv_cache.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"
#include "ai/transformer.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace ai::llm {

/**
 * @brief Returns a canonical lowercase string for an ai::NormType enumerator.
 * @param norm Normalization enumerator to format.
 * @return `"rmsnorm"`, `"layernorm"`, or `"unknown"`.
 */
[[nodiscard]] std::string_view to_string(ai::NormType norm) noexcept;

/**
 * @brief Returns a canonical lowercase string for an ai::FFNType enumerator.
 * @param ffn Feed-forward network enumerator to format.
 * @return `"swiglu"`, `"gelu"`, or `"unknown"`.
 */
[[nodiscard]] std::string_view to_string(ai::FFNType ffn) noexcept;

/**
 * @brief Computes the default FFN hidden width when `MiniLLMConfig::d_ff == 0`.
 *
 * Returns `4 * d_model` for `FFNType::GELU`, and `((8 * d_model / 3 + 7) / 8) * 8` (minimum `8`)
 * rounded up to a multiple of `8` for `FFNType::SwiGLU`.
 *
 * @param d_model Model width `D` (must be > 0).
 * @param ffn_type Feed-forward network type (`GELU` or `SwiGLU`).
 * @return Default positive FFN hidden width.
 * @throws std::invalid_argument If @p d_model <= 0 or @p ffn_type is invalid.
 */
[[nodiscard]] Eigen::Index default_d_ff(Eigen::Index d_model, ai::FFNType ffn_type);

/**
 * @brief Hyperparameters defining a weight-tied RoPE decoder-only `MiniLLM` model.
 */
struct MiniLLMConfig {
    Eigen::Index vocab_size{0};     ///< Vocabulary size V (must be in `[1, INT32_MAX]`).
    Eigen::Index d_model{128};      ///< Model width D (must be > 0, divisible by n_heads).
    std::size_t n_layers{4};        ///< Number of causal decoder blocks (must be > 0).
    Eigen::Index n_heads{4};        ///< Query attention head count H (must be > 0).
    Eigen::Index n_kv_heads{0};     ///< KV head count H_kv (0 defaults to n_heads).
    Eigen::Index d_ff{0};           ///< FFN hidden width (0 resolves via default_d_ff()).
    Eigen::Index max_seq_len{128};  ///< Maximum sequence length for RoPE (must be > 0).
    ai::NormType norm_type{ai::NormType::RMSNorm};  ///< Pre-Norm normalization layer type.
    ai::FFNType ffn_type{ai::FFNType::SwiGLU};      ///< Feed-forward sublayer type.
    float dropout{0.0f};                            ///< Dropout probability in `[0.0f, 1.0f)`.
    float rope_base{10000.0f};                      ///< RoPE frequency base (finite and `> 1.0f`).
    std::uint32_t seed{42U};                        ///< Explicit deterministic base RNG seed.
};

/**
 * @brief Validates `MiniLLMConfig` dimensions, head divisibility, even RoPE `head_dim`, and bounds.
 * @param config Configuration to validate.
 * @throws std::invalid_argument If any enum, dimension, divisibility, RoPE parity, dropout, or
 *         `rope_base` invariant is violated.
 */
void validate_config(const MiniLLMConfig& config);

/**
 * @brief Splits module parameters into `decay` (2D+) and `no_decay` (1D/bias) AdamW groups.
 *
 * Places every parameter named `"bias"`, ending with `".bias"`, or having `data.rank() == 1` into
 * `no_decay` (`weight_decay = 0.0f`). All remaining 2D+ matrices (including the single tied
 * `"embedding.weight"` parameter) are placed into `decay` (`weight_decay = @p weight_decay`).
 * Preserves first-appearance order and omits empty groups.
 *
 * @param model Target Module whose unique named parameters are partitioned.
 * @param weight_decay Finite non-negative weight decay applied only to the `decay` group.
 * @return Ordered vector of non-empty `ai::ParamGroup` entries (`decay` then `no_decay`).
 * @throws std::invalid_argument If @p weight_decay is non-finite or negative.
 * @throws std::logic_error If `model.named_parameters()` reports null pointers or invalid names.
 */
[[nodiscard]] std::vector<ai::ParamGroup> build_param_groups(ai::Module& model, float weight_decay);

/**
 * @brief Modern decoder-only Mini-LLM with RoPE, MHA/GQA, SwiGLU/GELU, and weight tying.
 *
 * Architecture:
 * `TokenEmbedding -> [Dropout] -> N x TransformerDecoderBlock -> FinalNorm -> Tied LMHead`.
 *
 * The `(V, D)` embedding weight (`padding_idx = std::nullopt`) is shared directly with the
 * bias-free output projection `logits = h * W^T`. Consequently, `parameters()` and
 * `named_parameters()` expose `"embedding.weight"` exactly once, and `backward_tokens()`
 * accumulates both output-projection and lookup gradients into that single `Parameter`.
 *
 * Non-copyable and non-movable (via `ai::Module`) so `Parameter*` addresses remain stable.
 */
class MiniLLM final : public ai::Module {
public:
    /**
     * @brief Constructs a weight-tied `MiniLLM` from a validated configuration.
     * @param config Model architecture, vocabulary size, RoPE, normalization, FFN, and seed.
     * @throws std::invalid_argument If @p config fails `validate_config()`.
     */
    explicit MiniLLM(const MiniLLMConfig& config);

    /**
     * @brief Destroys the model and owned child layers.
     */
    ~MiniLLM() override;

    /**
     * @brief Runs parallel causal forward pass returning raw `(B, T, V)` logits.
     *
     * Caches post-norm hidden states in a reusable contiguous buffer only when
     * `ai::is_grad_enabled()` is true.
     *
     * @param input_ids Non-empty rank-2 integer token IDs of shape `(B, T)`.
     * @return Contiguous Row-Major raw logit Tensor of shape `(B, T, vocab_size)`.
     * @throws std::invalid_argument If @p input_ids is empty, not rank-2, or contains IDs outside
     *         `[0, vocab_size - 1]`.
     * @throws std::out_of_range If `T > config().max_seq_len`.
     * @throws std::logic_error If the tied weight parameter invariant is violated.
     */
    [[nodiscard]] ai::Tensor forward_tokens(const ai::IntTensor& input_ids);

    /**
     * @brief Propagates upstream logit gradients backward, accumulating tied embedding+head grads.
     *
     * Computes `d_h = dy_2d * W`, accumulates `dW += dy_2d^T * h_2d` directly into the tied
     * `(V, D)` parameter gradient, backpropagates through `final_norm_`, decoder blocks, and
     * optional embedding dropout, and calls `embedding_.backward(d_h)` which scatter-adds into
     * the same `(V, D)` gradient buffer without zeroing any row.
     *
     * @param grad_logits Upstream gradient Tensor matching the last grad-enabled forward shape
     *        `(B, T, vocab_size)`.
     * @throws std::logic_error If called before grad-enabled `forward_tokens()`, under
     *         `NoGradGuard`, or if the tied weight invariant is violated.
     * @throws std::invalid_argument If @p grad_logits shape differs from cached output shape.
     */
    void backward_tokens(const ai::Tensor& grad_logits);

    /**
     * @brief Runs incremental causal forward pass using a preallocated `KVCache` under
     *        `NoGradGuard` and evaluation mode.
     *
     * Validates all preconditions atomically before mutating @p kv_cache and leaves all backward
     * activation caches untouched.
     *
     * @param input_ids Non-empty rank-2 token IDs of shape `(B, T)` (prefill `T > 1` or decode
     *        `T == 1`).
     * @param kv_cache Preallocated `KVCache` matching `(n_layers, B, n_kv_heads, head_dim)` with
     *        uniform sequence length cursor across all layers.
     * @return Contiguous Row-Major raw logit Tensor of shape `(B, T, vocab_size)`.
     * @throws std::logic_error If called outside `NoGradGuard`, while `is_training()` is true, or
     *         if the tied weight invariant is violated.
     * @throws std::invalid_argument If @p input_ids is invalid, @p kv_cache dimensions mismatch,
     *         layer cursors are non-uniform, or `pos_offset + T > kv_cache.max_seq_len()`.
     * @throws std::out_of_range If `pos_offset + T > config().max_seq_len`.
     */
    [[nodiscard]] ai::Tensor forward_cached(const ai::IntTensor& input_ids, ai::KVCache& kv_cache);

    /**
     * @brief Allocates a `KVCache` matching this model's layer count, KV heads, and head width.
     * @param batch_size Fixed batch size `B` (must be > 0).
     * @param max_seq_len Cache sequence capacity per layer (`0` defaults to `config().max_seq_len`).
     * @return Newly allocated `ai::KVCache` initialized at sequence length `0`.
     * @throws std::invalid_argument If @p batch_size is 0 or cache storage size overflows.
     */
    [[nodiscard]] ai::KVCache make_kv_cache(std::size_t batch_size = 1U,
                                            std::size_t max_seq_len = 0U) const;

    /**
     * @brief Unsupported tensor-input Module overload (use `forward_tokens()`).
     * @param input Unused floating-point tensor input.
     * @return Never returns.
     * @throws std::logic_error Always thrown directing callers to `forward_tokens()`.
     */
    ai::Tensor forward(const ai::Tensor& input) override;

    /**
     * @brief Unsupported tensor-input Module overload (use `backward_tokens()`).
     * @param grad_output Unused floating-point gradient tensor.
     * @return Never returns.
     * @throws std::logic_error Always thrown directing callers to `backward_tokens()`.
     */
    ai::Tensor backward(const ai::Tensor& grad_output) override;

    /**
     * @brief Returns deduplicated mutable non-owning pointers to all trainable parameters.
     * @return Vector containing each unique `Parameter*` (tied weight appears exactly once).
     */
    [[nodiscard]] std::vector<ai::Parameter*> parameters() override;

    /**
     * @brief Returns deduplicated dotted-name parameter pointers for `AICP` v1 checkpoints.
     * @return Entries prefixed with `"embedding."`, `"blocks.<i.>."`, and `"final_norm."`.
     */
    [[nodiscard]] std::vector<ai::NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to embedding dropout, all blocks, and final norm.
     * @param training True for training mode; false for evaluation/inference mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the resolved model configuration (with `n_kv_heads` and `d_ff` resolved).
     * @return Const reference to the resolved `MiniLLMConfig`.
     */
    [[nodiscard]] const MiniLLMConfig& config() const noexcept;

    /**
     * @brief Returns the resolved number of key/value attention heads `H_kv`.
     * @return Positive key/value head count dividing `config().n_heads`.
     */
    [[nodiscard]] Eigen::Index resolved_kv_heads() const noexcept;

    /**
     * @brief Returns the per-head vector width `d_k = d_model / n_heads`.
     * @return Even positive head dimension.
     */
    [[nodiscard]] Eigen::Index head_dim() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ai::llm
