/**
 * @file rnn_model.hpp
 * @brief Stage 3 SequenceClassifier and attention-enabled Seq2Seq models built on ai_core.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"
#include "ai/tokenizer.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string_view>
#include <vector>

namespace ai::rnn {

/**
 * @brief Supported recurrent cell/layer families for Stage 3 models.
 */
enum class CellType : std::uint8_t {
    RNN,  ///< Elman tanh recurrent unit.
    GRU,  ///< Gated Recurrent Unit.
    LSTM  ///< Long Short-Term Memory unit.
};

/**
 * @brief Supported attention alignment mechanisms for Seq2Seq decoding.
 */
enum class AttentionType : std::uint8_t {
    None,      ///< No attention (decoder conditions only on final encoder state).
    Bahdanau,  ///< Additive Bahdanau attention over encoder outputs.
    Luong      ///< Multiplicative Luong attention using LuongScore::General for uni/bidir support.
};

/**
 * @brief Returns a canonical lowercase name for a CellType enumerator.
 * @param cell Cell enumerator to format.
 * @return String view naming the cell, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(CellType cell) noexcept;

/**
 * @brief Returns a canonical lowercase name for an AttentionType enumerator.
 * @param attention Attention enumerator to format.
 * @return String view naming the attention mechanism, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(AttentionType attention) noexcept;

/**
 * @brief Structural hyperparameters for SequenceClassifier.
 */
struct ClassifierConfig {
    Eigen::Index vocab_size{0};    ///< Input vocabulary size V (must be > 0).
    Eigen::Index embed_dim{32};    ///< Token embedding dimension (must be > 0).
    Eigen::Index hidden_size{64};  ///< Per-direction recurrent hidden width (must be > 0).
    Eigen::Index num_classes{2};   ///< Number of output classes C (must be >= 1).
    CellType cell{CellType::GRU};  ///< Recurrent encoder layer family.
    bool bidirectional{false};     ///< Enables bidirectional encoder when true.
    std::uint32_t seed{42U};       ///< Explicit base seed for deterministic initialization.
};

/**
 * @brief Structural hyperparameters for Seq2Seq.
 */
struct Seq2SeqConfig {
    Eigen::Index src_vocab_size{0};  ///< Source vocabulary size (must be > 0).
    Eigen::Index tgt_vocab_size{0};  ///< Target vocabulary size (must be > 0).
    Eigen::Index embed_dim{32};      ///< Source/target embedding width (must be > 0).
    Eigen::Index hidden_size{64};    ///< Per-direction hidden width (must be > 0).
    CellType cell{CellType::GRU};    ///< Encoder and decoder recurrent family.
    AttentionType attention{AttentionType::Bahdanau};  ///< Attention mechanism for decoder.
    bool bidirectional{false};  ///< Enables bidirectional encoder and bridge.
    std::uint32_t seed{42U};    ///< Explicit base seed for initialization.
};

/**
 * @brief Forward outputs produced by Seq2Seq::forward_seq2seq().
 */
struct Seq2SeqOutput {
    ai::Tensor logits;                       ///< Raw decoder logits of shape (B, T_tgt, V_tgt).
    std::optional<ai::Tensor> attn_weights;  ///< Attention weights (B, T_tgt, T_src) if enabled.
};

/**
 * @brief Sequence classification model: Embedding -> RNN/GRU/LSTM -> valid gather -> Linear.
 *
 * Inherits from ai::Module for Optimizer and ai::io checkpoint interoperability. For
 * unidirectional encoders, trailing `<pad>` timesteps do not affect gathered logits or gradients.
 * For bidirectional encoders, the backward branch runs over trailing `<pad>` timesteps with
 * non-zero biases (without modifying ai_core), so backward step 0 is not strictly pad-invariant.
 */
class SequenceClassifier final : public ai::Module {
public:
    /**
     * @brief Constructs a SequenceClassifier from validated configuration.
     * @param config Architecture dimensions, cell selector, directionality, and explicit seed.
     * @throws std::invalid_argument If any dimension is <= 0 or cell enumerator is invalid.
     */
    explicit SequenceClassifier(const ClassifierConfig& config);

    /**
     * @brief Destroys the classifier and owned child layers.
     */
    ~SequenceClassifier() override;

    /**
     * @brief Runs batched token classification gathering each sequence's last valid hidden state.
     * @param token_ids Non-empty 2D IntTensor of shape (B, T_src) with IDs in [0, vocab_size - 1].
     * @param lengths Original unpadded sequence lengths of size B, each in [1, T_src].
     * @return Raw class logits Tensor of shape (B, num_classes).
     * @throws std::invalid_argument If shapes, lengths, or token IDs are invalid.
     */
    ai::Tensor forward_tokens(const ai::IntTensor& token_ids,
                              const std::vector<std::size_t>& lengths);

    /**
     * @brief Accumulates parameter gradients from upstream class-logit gradients.
     *
     * Requires a prior grad-enabled forward_tokens() and active gradient tracking
     * (`ai::is_grad_enabled() == true`, i.e. no active NoGradGuard).
     *
     * @param grad_logits Upstream gradient Tensor of shape (B, num_classes).
     * @throws std::logic_error If called before grad-enabled forward_tokens() or under NoGradGuard.
     * @throws std::invalid_argument If grad_logits shape differs from (B, num_classes).
     */
    void backward_tokens(const ai::Tensor& grad_logits);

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
     * @return Entries prefixed with "embedding.", "encoder.", and "head.".
     */
    [[nodiscard]] std::vector<ai::NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to child modules.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configuration used to build this classifier.
     * @return Const reference to ClassifierConfig.
     */
    [[nodiscard]] const ClassifierConfig& config() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Encoder-decoder Seq2Seq model with optional Bahdanau/Luong attention and BPTT.
 *
 * Uses exact single-step rematerialization during backward_seq2seq() so ai_core single-step
 * recurrent and attention cells require zero modifications. Bidirectional LSTM encoders bridge
 * `h` via `tanh(Linear(2H, H))` and `c` via linear `Linear(2H, H)` (without tanh).
 */
class Seq2Seq final : public ai::Module {
public:
    /**
     * @brief Constructs a Seq2Seq encoder-decoder model from validated configuration.
     * @param config Vocabulary sizes, widths, cell, attention mode, directionality, and seed.
     * @throws std::invalid_argument If any dimension is <= 0 or enum values are invalid.
     */
    explicit Seq2Seq(const Seq2SeqConfig& config);

    /**
     * @brief Destroys the Seq2Seq model and owned child layers.
     */
    ~Seq2Seq() override;

    /**
     * @brief Runs batched encoder-decoder forward pass with configurable teacher forcing.
     *
     * At step t == 0, always consumes dec_inputs[:, 0]. At step t >= 1, draws a batch-level
     * Bernoulli coin flip at probability @p teacher_forcing_ratio (never advancing @p rng when
     * the ratio is exactly 0.0f or 1.0f) to choose dec_inputs[:, t] or argmax(logits_{t-1}).
     *
     * @param src_ids Non-empty 2D source token IDs of shape (B, T_src).
     * @param src_padding_mask Optional IntTensor (B, T_src) in {0, 1} (1 = `<pad>`, 0 = valid).
     * @param dec_inputs Non-empty 2D decoder input IDs of shape (B, T_tgt).
     * @param teacher_forcing_ratio Finite probability in [0.0f, 1.0f] (default 1.0f).
     * @param rng Explicit RNG pointer required only when 0.0f < teacher_forcing_ratio < 1.0f.
     * @return Seq2SeqOutput holding raw logits (B, T_tgt, V_tgt) and optional attention weights.
     * @throws std::invalid_argument If shapes, token IDs, mask, ratio, or rng pointer are invalid.
     */
    Seq2SeqOutput forward_seq2seq(const ai::IntTensor& src_ids,
                                  const std::optional<ai::IntTensor>& src_padding_mask,
                                  const ai::IntTensor& dec_inputs,
                                  float teacher_forcing_ratio = 1.0f,
                                  std::mt19937* rng = nullptr);

    /**
     * @brief Executes exact BPTT across all decoder steps via single-step rematerialization.
     *
     * Requires a prior grad-enabled forward_seq2seq() and active gradient tracking
     * (`ai::is_grad_enabled() == true`, i.e. no active NoGradGuard) so single-step caches are
     * repopulated faithfully during reverse-order recomputation.
     *
     * @param grad_logits Upstream gradient Tensor of shape (B, T_tgt, V_tgt).
     * @throws std::logic_error If called before grad-enabled forward_seq2seq() or under NoGradGuard.
     * @throws std::invalid_argument If grad_logits shape differs from (B, T_tgt, V_tgt).
     */
    void backward_seq2seq(const ai::Tensor& grad_logits);

    /**
     * @brief Decodes target sequences autoregressively under NoGradGuard until `<eos>` or max_len.
     *
     * Excludes both @p bos_id and @p eos_id (and any token generated after @p eos_id) from each
     * returned sequence vector. Leaves training backward caches untouched.
     *
     * @param src_ids Non-empty 2D source token IDs of shape (B, T_src).
     * @param src_padding_mask Optional IntTensor (B, T_src) in {0, 1} (1 = `<pad>`, 0 = valid).
     * @param max_len Maximum number of decoding steps to execute (0 returns empty vectors).
     * @param bos_id Beginning-of-sequence seed token fed at step 0 (default ai::kBosTokenId).
     * @param eos_id End-of-sequence stop token (default ai::kEosTokenId).
     * @return Vector of size B holding predicted target content token IDs for each sample.
     * @throws std::invalid_argument If shapes, mask, bos_id, or eos_id are invalid.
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
     * @return Entries prefixed with src_embedding., tgt_embedding., encoder., optional bridge,
     *         decoder_cell., optional attention., and output_proj..
     */
    [[nodiscard]] std::vector<ai::NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to child modules.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configuration used to build this Seq2Seq model.
     * @return Const reference to Seq2SeqConfig.
     */
    [[nodiscard]] const Seq2SeqConfig& config() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ai::rnn
