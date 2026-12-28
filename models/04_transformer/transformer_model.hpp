/**
 * @file transformer_model.hpp
 * @brief Stage 4 Encoder-Decoder and Decoder-Only Transformer models built on ai_core.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"
#include "ai/tokenizer.hpp"
#include "ai/transformer.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace ai::transformer {

/**
 * @brief Supported Stage 4 Transformer macro-architectures.
 */
enum class TransformerArch {
    EncoderDecoder,  ///< Pre-Norm Encoder + causal/cross-attention Pre-Norm Decoder.
    DecoderOnly      ///< Pure causal Pre-Norm Decoder sequence model (bridge to Stage 5).
};

/**
 * @brief Supported positional encoding strategies.
 */
enum class PositionalType {
    Sinusoidal,  ///< Additive fixed sinusoidal encoding with sqrt(d_model) embedding scaling.
    RoPE         ///< Rotary Positional Embedding applied inside self-attention.
};

/**
 * @brief Returns a canonical lowercase name for a TransformerArch enumerator.
 * @param arch Architecture enumerator to format.
 * @return String view naming the architecture, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(TransformerArch arch) noexcept;

/**
 * @brief Returns a canonical lowercase name for a PositionalType enumerator.
 * @param pos Positional encoding enumerator to format.
 * @return String view naming the positional encoding, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(PositionalType pos) noexcept;

/**
 * @brief Returns a canonical lowercase name for an ai::NormType enumerator.
 * @param norm Normalization enumerator to format.
 * @return String view naming the normalization layer, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(ai::NormType norm) noexcept;

/**
 * @brief Returns a canonical lowercase name for an ai::FFNType enumerator.
 * @param ffn Feed-forward network enumerator to format.
 * @return String view naming the FFN type, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(ai::FFNType ffn) noexcept;

/**
 * @brief Structural hyperparameters for Stage 4 Transformer models.
 */
struct TransformerConfig {
    TransformerArch arch{TransformerArch::EncoderDecoder};  ///< Macro-architecture selector.
    Eigen::Index src_vocab_size{0};  ///< Source vocabulary size (must be > 0).
    Eigen::Index tgt_vocab_size{0};  ///< Target vocabulary size (0 matches src in DecoderOnly).
    Eigen::Index d_model{64};        ///< Model feature width (divisible by n_heads).
    std::size_t n_layers{2};         ///< Block count (per stack in EncoderDecoder).
    Eigen::Index n_heads{4};         ///< Number of query attention heads (> 0).
    Eigen::Index n_kv_heads{0};      ///< Key/value heads (0 defaults to n_heads; divides H).
    Eigen::Index d_ff{128};          ///< Hidden width of FFN / SwiGLU (> 0).
    ai::NormType norm_type{ai::NormType::LayerNorm};      ///< Pre-Norm layer selection.
    PositionalType pos_type{PositionalType::Sinusoidal};  ///< Positional encoding strategy.
    ai::FFNType ffn_type{ai::FFNType::GELU};              ///< Feed-forward sublayer selection.
    float dropout{0.0f};                                  ///< Dropout probability in [0.0f, 1.0f).
    Eigen::Index max_seq_len{128};  ///< Maximum precomputed sequence length (> 0).
    std::uint32_t seed{42U};        ///< Explicit base seed for deterministic initialization.
};

/**
 * @brief Validates architectural hyperparameters, head divisibility, and RoPE constraints.
 * @param config Configuration struct to inspect.
 * @throws std::invalid_argument If any enum, dimension, divisibility, RoPE parity, or dropout
 *         invariant is violated.
 */
void validate_config(const TransformerConfig& config);

/**
 * @brief Splits module parameters into decay and no_decay AdamW parameter groups.
 *
 * Places every parameter whose name equals `"bias"` or ends with `".bias"`, or whose
 * `data.rank() == 1` (capturing LayerNorm `gamma`/`beta` and RMSNorm `gamma`), into the
 * `no_decay` group with `weight_decay = 0.0f`. All remaining parameters (2D weight matrices)
 * go into the `decay` group with `weight_decay = @p weight_decay`. Preserves first-appearance
 * order and omits a group only if empty.
 *
 * @param model Target Module whose named_parameters() are partitioned.
 * @param weight_decay Finite non-negative weight decay applied only to the decay group.
 * @return Ordered vector of non-empty ai::ParamGroup definitions (`decay` then `no_decay`).
 * @throws std::invalid_argument If @p weight_decay is non-finite or negative.
 * @throws std::logic_error If model.named_parameters() reports null pointers or empty/colliding
 *         names.
 */
[[nodiscard]] std::vector<ai::ParamGroup> build_param_groups(ai::Module& model, float weight_decay);

/**
 * @brief Counts the total scalar parameter elements exposed by a module.
 * @param model Target Module to inspect.
 * @return Sum of `param->data.numel()` across all unique parameters.
 */
[[nodiscard]] std::size_t count_parameters(ai::Module& model);

/**
 * @brief Pre-Norm Encoder-Decoder Transformer with causal decoder self-attention and cross-attn.
 *
 * Inherits from ai::Module for Optimizer and AICP v1 checkpoint compatibility. Non-copyable
 * and non-movable so Parameter* addresses stay stable.
 */
class EncoderDecoderTransformer final : public ai::Module {
public:
    /**
     * @brief Constructs an EncoderDecoderTransformer from validated configuration.
     * @param config Architecture, vocabulary sizes, widths, norm/pos/FFN selectors, and seed.
     * @throws std::invalid_argument If config fails validate_config() or arch != EncoderDecoder.
     */
    explicit EncoderDecoderTransformer(const TransformerConfig& config);

    /**
     * @brief Destroys the model and owned child layers.
     */
    ~EncoderDecoderTransformer() override;

    /**
     * @brief Runs batched encoder-decoder forward pass returning raw decoder logits.
     * @param src_ids Non-empty rank-2 source token IDs (B, T_src).
     * @param src_padding_mask Optional IntTensor (B, T_src) in {0, 1} (1 = `<pad>`, 0 = valid).
     * @param dec_inputs Non-empty rank-2 decoder input token IDs (B, T_tgt).
     * @param dec_padding_mask Optional IntTensor (B, T_tgt) in {0, 1} (1 = `<pad>`, 0 = valid).
     * @return Raw logits Tensor of shape (B, T_tgt, tgt_vocab_size).
     * @throws std::invalid_argument If shapes, masks, or token IDs are invalid.
     * @throws std::out_of_range If T_src or T_tgt exceeds max_seq_len.
     */
    ai::Tensor forward_seq2seq(const ai::IntTensor& src_ids,
                               const std::optional<ai::IntTensor>& src_padding_mask,
                               const ai::IntTensor& dec_inputs,
                               const std::optional<ai::IntTensor>& dec_padding_mask = std::nullopt);

    /**
     * @brief Propagates upstream decoder-logit gradients through decoder and encoder stacks.
     * @param grad_logits Upstream gradient Tensor of shape (B, T_tgt, tgt_vocab_size).
     * @throws std::logic_error If called before grad-enabled forward_seq2seq() or under
     *         NoGradGuard.
     * @throws std::invalid_argument If grad_logits shape differs from the last forward output.
     */
    void backward_seq2seq(const ai::Tensor& grad_logits);

    /**
     * @brief Autoregressively decodes target sequences under eval mode and NoGradGuard.
     *
     * Restores the caller's training mode on exit and leaves backward caches untouched.
     * Excludes both @p bos_id and @p eos_id (and any token generated after @p eos_id).
     *
     * @param src_ids Non-empty rank-2 source token IDs (B, T_src).
     * @param src_padding_mask Optional IntTensor (B, T_src) in {0, 1} (1 = `<pad>`, 0 = valid).
     * @param max_len Maximum generated decoding steps (0 returns empty vectors).
     * @param bos_id Beginning-of-sequence seed token (default ai::kBosTokenId).
     * @param eos_id End-of-sequence stop token (default ai::kEosTokenId).
     * @return Vector of size B holding predicted target token IDs per sequence.
     * @throws std::invalid_argument If shapes, masks, bos_id, or eos_id are invalid.
     * @throws std::out_of_range If T_src or max_len exceeds max_seq_len.
     */
    [[nodiscard]] std::vector<std::vector<std::int32_t>> decode_greedy(
        const ai::IntTensor& src_ids,
        const std::optional<ai::IntTensor>& src_padding_mask,
        std::size_t max_len,
        std::int32_t bos_id = ai::kBosTokenId,
        std::int32_t eos_id = ai::kEosTokenId);

    /**
     * @brief Unsupported tensor-input Module overload (use forward_seq2seq()).
     * @param input Unused floating-point tensor input.
     * @return Never returns.
     * @throws std::logic_error Always thrown directing callers to forward_seq2seq().
     */
    ai::Tensor forward(const ai::Tensor& input) override;

    /**
     * @brief Unsupported tensor-input Module overload (use backward_seq2seq()).
     * @param grad_output Unused floating-point gradient tensor.
     * @return Never returns.
     * @throws std::logic_error Always thrown directing callers to backward_seq2seq().
     */
    ai::Tensor backward(const ai::Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to all trainable parameters.
     * @return Deduplicated vector of Parameter pointers in deterministic order.
     */
    [[nodiscard]] std::vector<ai::Parameter*> parameters() override;

    /**
     * @brief Returns canonical dotted-name Parameter pointers for checkpoint serialization.
     * @return Entries prefixed with src_embedding., tgt_embedding., encoder.<i.>.,
     *         encoder_norm., decoder.<i.>., decoder_norm., and lm_head..
     */
    [[nodiscard]] std::vector<ai::NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to all child layers and blocks.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the resolved configuration used to construct this model.
     * @return Const reference to TransformerConfig.
     */
    [[nodiscard]] const TransformerConfig& config() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Pure causal Pre-Norm Decoder-Only Transformer serving as the direct bridge to Stage 5.
 *
 * Inherits from ai::Module for Optimizer and AICP v1 checkpoint compatibility. Non-copyable
 * and non-movable so Parameter* addresses stay stable.
 */
class DecoderOnlyTransformer final : public ai::Module {
public:
    /**
     * @brief Constructs a DecoderOnlyTransformer from validated configuration.
     * @param config Architecture, vocabulary size, widths, norm/pos/FFN selectors, and seed.
     * @throws std::invalid_argument If config fails validate_config() or arch != DecoderOnly.
     */
    explicit DecoderOnlyTransformer(const TransformerConfig& config);

    /**
     * @brief Destroys the model and owned child layers.
     */
    ~DecoderOnlyTransformer() override;

    /**
     * @brief Runs batched causal forward pass over discrete token IDs.
     * @param token_ids Non-empty rank-2 token IDs (B, T).
     * @param padding_mask Optional IntTensor (B, T) in {0, 1} (1 = `<pad>`, 0 = valid).
     * @param position_offset Starting position index for positional encoding.
     * @return Raw logits Tensor of shape (B, T, vocab_size).
     * @throws std::invalid_argument If shapes, masks, or token IDs are invalid.
     * @throws std::out_of_range If position_offset + T exceeds max_seq_len.
     */
    ai::Tensor forward_tokens(const ai::IntTensor& token_ids,
                              const std::optional<ai::IntTensor>& padding_mask = std::nullopt,
                              std::size_t position_offset = 0);

    /**
     * @brief Propagates upstream logit gradients backward through decoder blocks and embedding.
     * @param grad_logits Upstream gradient Tensor of shape (B, T, vocab_size).
     * @throws std::logic_error If called before grad-enabled forward_tokens() or under
     *         NoGradGuard.
     * @throws std::invalid_argument If grad_logits shape differs from the last forward output.
     */
    void backward_tokens(const ai::Tensor& grad_logits);

    /**
     * @brief Autoregressively completes prompts under eval mode and NoGradGuard.
     *
     * Groups prompts by equal length to execute vectorized batched decoding with zero padding
     * position shift for both Sinusoidal and RoPE encodings. Stops each sequence upon emitting
     * @p eos_id (excluding @p eos_id and subsequent tokens), omits `ai::kBosTokenId` if emitted,
     * and restores original prompt order.
     *
     * @param prompts Non-empty token ID prompt vectors (each non-empty).
     * @param max_new_tokens Maximum new tokens to generate per prompt (0 returns empty vectors).
     * @param eos_id End-of-sequence stop token (default ai::kEosTokenId).
     * @return Vector of size `prompts.size()` holding generated completion tokens per prompt.
     * @throws std::invalid_argument If any prompt is empty or contains invalid token IDs, or
     *         eos_id is out of vocabulary range.
     * @throws std::out_of_range If `prompt.size() + max_new_tokens > max_seq_len` (when > 0).
     */
    [[nodiscard]] std::vector<std::vector<std::int32_t>> decode_greedy(
        const std::vector<std::vector<std::int32_t>>& prompts,
        std::size_t max_new_tokens,
        std::int32_t eos_id = ai::kEosTokenId);

    /**
     * @brief Unsupported tensor-input Module overload (use forward_tokens()).
     * @param input Unused floating-point tensor input.
     * @return Never returns.
     * @throws std::logic_error Always thrown directing callers to forward_tokens().
     */
    ai::Tensor forward(const ai::Tensor& input) override;

    /**
     * @brief Unsupported tensor-input Module overload (use backward_tokens()).
     * @param grad_output Unused floating-point gradient tensor.
     * @return Never returns.
     * @throws std::logic_error Always thrown directing callers to backward_tokens().
     */
    ai::Tensor backward(const ai::Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to all trainable parameters.
     * @return Deduplicated vector of Parameter pointers in deterministic order.
     */
    [[nodiscard]] std::vector<ai::Parameter*> parameters() override;

    /**
     * @brief Returns canonical dotted-name Parameter pointers for checkpoint serialization.
     * @return Entries prefixed with embedding., blocks.<i.>., final_norm., and lm_head..
     */
    [[nodiscard]] std::vector<ai::NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to all child layers and blocks.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the resolved configuration used to construct this model.
     * @return Const reference to TransformerConfig.
     */
    [[nodiscard]] const TransformerConfig& config() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ai::transformer
