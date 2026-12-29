/**
 * @file attention.hpp
 * @brief Classical additive (Bahdanau) and multiplicative (Luong) attention with strict padding
 *        mask isolation.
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
 * @brief Alignment scoring function selector for LuongAttention.
 */
enum class LuongScore : std::uint8_t {
    Dot,     ///< Unparameterized dot product: score(q, k) = q^T k (requires D_q == D_k).
    General  ///< Bilinear score: score(q, k) = q^T W_a k with W_a of shape (D_q, D_k).
};

/**
 * @brief Context vector and normalized attention weights returned by attention forward passes.
 */
struct AttentionOutput {
    Tensor context;  ///< Context vector Tensor of shape (B, D_v).
    Tensor weights;  ///< Attention weights Tensor of shape (B, T_src); strictly 0.0f on `<pad>`.
};

/**
 * @brief Input gradients returned by attention backward passes.
 */
struct AttentionBackward {
    Tensor grad_query;   ///< Gradient d_query of shape (B, D_q).
    Tensor grad_keys;    ///< Gradient d_keys of shape (B, T_src, D_k); strictly 0.0f on `<pad>`.
    Tensor grad_values;  ///< Gradient d_values of shape (B, T_src, D_v); strictly 0.0f on `<pad>`.
};

/**
 * @brief Additive Bahdanau attention: score(q, k) = v^T tanh(W_q q + W_k k).
 *
 * Operates on single-step decoder queries (B, D_q) attending to keys (B, T_src, D_k) and values
 * (B, T_src, D_v). When padding_mask (1 = `<pad>`, 0 = valid) is supplied, masked entries are
 * skipped completely in both forward and backward passes so arbitrary or non-finite perturbations
 * at `<pad>` positions produce strictly 0.0f delta in context, weights, parameter gradients,
 * grad_query, and all valid positions of grad_keys and grad_values. All-padded rows safely emit
 * zero weights, context, and gradients without NaN/Inf.
 *
 * Standalone non-copyable, non-movable class exposing parameters(), named_parameters(), and
 * zero_grad() homogeneously with Embedding and Module subclasses. Both forward() and backward()
 * are non-const and reuse internal scratch buffers (monotonically grown with T_src, plus fixed
 * attn_dim scratch), following the single-threaded per-instance convention of ai_core (as in
 * Conv2D and BatchNorm2D).
 */
class BahdanauAttention {
public:
    /**
     * @brief Constructs BahdanauAttention with deterministic Xavier normal initialization.
     * @param query_dim Query feature width D_q (must be > 0).
     * @param key_dim Key feature width D_k (must be > 0).
     * @param attn_dim Internal alignment projection width A (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @throws std::invalid_argument If query_dim <= 0, key_dim <= 0, or attn_dim <= 0.
     */
    BahdanauAttention(Eigen::Index query_dim,
                      Eigen::Index key_dim,
                      Eigen::Index attn_dim,
                      std::uint32_t seed);

    BahdanauAttention(const BahdanauAttention&) = delete;
    BahdanauAttention& operator=(const BahdanauAttention&) = delete;
    BahdanauAttention(BahdanauAttention&&) = delete;
    BahdanauAttention& operator=(BahdanauAttention&&) = delete;

    /**
     * @brief Computes masked additive attention context and weights.
     * @param query Non-empty 2D query Tensor of shape (B, D_q).
     * @param keys Non-empty 3D key Tensor of shape (B, T_src, D_k).
     * @param values Non-empty 3D value Tensor of shape (B, T_src, D_v).
     * @param padding_mask Optional IntTensor of shape (B, T_src) with values strictly in {0, 1}
     *        where 1 marks `<pad>` (masked out) and 0 marks valid positions.
     * @return AttentionOutput holding context (B, D_v) and weights (B, T_src).
     * @throws std::invalid_argument If tensor shapes mismatch or padding_mask has invalid entries.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    AttentionOutput forward(const Tensor& query,
                            const Tensor& keys,
                            const Tensor& values,
                            const std::optional<IntTensor>& padding_mask = std::nullopt);

    /**
     * @brief Computes input gradients and accumulates w_q, w_k, and v gradients.
     * @param grad_context Upstream gradient on context of shape (B, D_v).
     * @param grad_weights Optional upstream gradient on weights of shape (B, T_src).
     * @return AttentionBackward holding grad_query, grad_keys, and grad_values.
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_context or grad_weights shapes mismatch.
     */
    AttentionBackward backward(const Tensor& grad_context,
                               const std::optional<Tensor>& grad_weights = std::nullopt);

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&w_q_, &w_k_, &v_}.
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return {{"w_q", &w_q_}, {"w_k", &w_k_}, {"v", &v_}}.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets w_q, w_k, and v gradients to zero.
     */
    void zero_grad();

    /**
     * @brief Returns the configured query feature width D_q.
     * @return Query feature dimension.
     */
    [[nodiscard]] Eigen::Index query_dim() const noexcept;

    /**
     * @brief Returns the configured key feature width D_k.
     * @return Key feature dimension.
     */
    [[nodiscard]] Eigen::Index key_dim() const noexcept;

    /**
     * @brief Returns the configured internal alignment dimension A.
     * @return Alignment hidden dimension.
     */
    [[nodiscard]] Eigen::Index attn_dim() const noexcept;

    /**
     * @brief Returns read-only access to w_q of shape (A, D_q).
     * @return Const reference to w_q Parameter.
     */
    [[nodiscard]] const Parameter& w_q() const noexcept;

    /**
     * @brief Returns read-only access to w_k of shape (A, D_k).
     * @return Const reference to w_k Parameter.
     */
    [[nodiscard]] const Parameter& w_k() const noexcept;

    /**
     * @brief Returns read-only access to v of shape (A).
     * @return Const reference to v Parameter.
     */
    [[nodiscard]] const Parameter& v() const noexcept;

private:
    Eigen::Index query_dim_;
    Eigen::Index key_dim_;
    Eigen::Index attn_dim_;
    Parameter w_q_;
    Parameter w_k_;
    Parameter v_;
    Tensor cached_query_;
    Tensor cached_keys_;
    Tensor cached_values_;
    Tensor cached_energies_;
    Tensor cached_weights_;
    IntTensor cached_mask_;
    bool has_cached_mask_{false};
    std::vector<double> exp_buf_;
    std::vector<float> dw_buf_;
    Eigen::VectorXf e_scratch_;
    Eigen::VectorXf d_v_scratch_;
};

/**
 * @brief Multiplicative Luong attention supporting Dot (q^T k) and General (q^T W_a k) scoring.
 *
 * Operates on single-step decoder queries (B, D_q) attending to keys (B, T_src, D_k) and values
 * (B, T_src, D_v) with strict padding mask isolation (1 = `<pad>`, 0 = valid) identical to
 * BahdanauAttention. Standalone non-copyable, non-movable class exposing parameters(),
 * named_parameters(), and zero_grad(). Both forward() and backward() are non-const and reuse
 * internal scratch buffers (monotonically grown with T_src), following the single-threaded
 * per-instance convention of ai_core (as in Conv2D and BatchNorm2D).
 */
class LuongAttention {
public:
    /**
     * @brief Constructs LuongAttention with the chosen scoring function.
     * @param query_dim Query feature width D_q (must be > 0).
     * @param key_dim Key feature width D_k (must be > 0; must equal query_dim for Dot mode).
     * @param score Alignment mode (LuongScore::Dot or LuongScore::General).
     * @param seed Explicit RNG seed used to initialize w_a in General mode.
     * @throws std::invalid_argument If dimensions <= 0, score is invalid, or Dot mode receives
     *         query_dim != key_dim.
     */
    LuongAttention(Eigen::Index query_dim,
                   Eigen::Index key_dim,
                   LuongScore score = LuongScore::Dot,
                   std::uint32_t seed = 0);

    LuongAttention(const LuongAttention&) = delete;
    LuongAttention& operator=(const LuongAttention&) = delete;
    LuongAttention(LuongAttention&&) = delete;
    LuongAttention& operator=(LuongAttention&&) = delete;

    /**
     * @brief Computes masked multiplicative attention context and weights.
     * @param query Non-empty 2D query Tensor of shape (B, D_q).
     * @param keys Non-empty 3D key Tensor of shape (B, T_src, D_k).
     * @param values Non-empty 3D value Tensor of shape (B, T_src, D_v).
     * @param padding_mask Optional IntTensor of shape (B, T_src) with values strictly in {0, 1}
     *        where 1 marks `<pad>` (masked out) and 0 marks valid positions.
     * @return AttentionOutput holding context (B, D_v) and weights (B, T_src).
     * @throws std::invalid_argument If tensor shapes mismatch or padding_mask has invalid entries.
     * @throws std::logic_error If owned Parameter invariants fail in General mode.
     */
    AttentionOutput forward(const Tensor& query,
                            const Tensor& keys,
                            const Tensor& values,
                            const std::optional<IntTensor>& padding_mask = std::nullopt);

    /**
     * @brief Computes input gradients and (in General mode) accumulates w_a gradients.
     * @param grad_context Upstream gradient on context of shape (B, D_v).
     * @param grad_weights Optional upstream gradient on weights of shape (B, T_src).
     * @return AttentionBackward holding grad_query, grad_keys, and grad_values.
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_context or grad_weights shapes mismatch.
     */
    AttentionBackward backward(const Tensor& grad_context,
                               const std::optional<Tensor>& grad_weights = std::nullopt);

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return Empty vector in Dot mode, or {&w_a_} in General mode.
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Empty vector in Dot mode, or {{"w_a", &w_a_}} in General mode.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets owned parameter gradients to zero (no-op in Dot mode).
     */
    void zero_grad();

    /**
     * @brief Returns the configured query feature width D_q.
     * @return Query feature dimension.
     */
    [[nodiscard]] Eigen::Index query_dim() const noexcept;

    /**
     * @brief Returns the configured key feature width D_k.
     * @return Key feature dimension.
     */
    [[nodiscard]] Eigen::Index key_dim() const noexcept;

    /**
     * @brief Returns the configured scoring function selector.
     * @return Active LuongScore enumerator.
     */
    [[nodiscard]] LuongScore score() const noexcept;

    /**
     * @brief Returns read-only access to w_a of shape (D_q, D_k), or empty in Dot mode.
     * @return Const reference to w_a Parameter.
     */
    [[nodiscard]] const Parameter& w_a() const noexcept;

private:
    Eigen::Index query_dim_;
    Eigen::Index key_dim_;
    LuongScore score_;
    Parameter w_a_;
    Tensor cached_query_;
    Tensor cached_q_proj_;
    Tensor cached_keys_;
    Tensor cached_values_;
    Tensor cached_weights_;
    IntTensor cached_mask_;
    bool has_cached_mask_{false};
    std::vector<double> exp_buf_;
    std::vector<float> dw_buf_;
};

}  // namespace ai
