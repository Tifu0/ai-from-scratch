/**
 * @file rnn.hpp
 * @brief Single-step recurrent cells, batched sequence RNN/GRU/LSTM layers, and Bidirectional
 *        wrapper with fused input GEMMs and packed gate matrices.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/parameter.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <array>
#include <concepts>
#include <cstdint>
#include <optional>
#include <vector>

namespace ai {

/**
 * @brief Paired LSTM hidden and cell states, each of shape (B, H).
 */
struct LSTMState {
    Tensor h;  ///< Hidden state tensor of shape (B, H).
    Tensor c;  ///< Cell state tensor of shape (B, H).
};

/**
 * @brief Forward output pair returned by RNN, GRU, and Bidirectional<RNN/GRU>.
 */
struct RNNOutput {
    Tensor output;  ///< Sequence (B, T, H) if return_sequences, else final (B, H) copy.
    Tensor h_n;     ///< Final hidden state tensor of shape (B, H) (or (B, 2*H) if bidirectional).
};

/**
 * @brief Forward output pair returned by LSTM and Bidirectional<LSTM>.
 */
struct LSTMOutput {
    Tensor output;    ///< Sequence (B, T, H) if return_sequences, else final (B, H) copy.
    LSTMState state;  ///< Final (h_n, c_n) states, each (B, H) (or (B, 2*H) if bidirectional).
};

/**
 * @brief Input and previous hidden state gradients returned by RNNCell and GRUCell backward.
 */
struct RNNCellBackward {
    Tensor grad_input;  ///< Gradient dX of shape (B, D_in).
    Tensor grad_h;      ///< Gradient d_h_prev of shape (B, H).
};

/**
 * @brief Input and previous state gradients returned by LSTMCell backward.
 */
struct LSTMCellBackward {
    Tensor grad_input;     ///< Gradient dX of shape (B, D_in).
    LSTMState grad_state;  ///< Gradients (d_h_prev, d_c_prev), each of shape (B, H).
};

/**
 * @brief Input and initial hidden state gradients returned by RNN, GRU, and Bidirectional
 *        backward_seq().
 */
struct RNNBackward {
    Tensor grad_input;  ///< Gradient dX of shape (B, T, D_in).
    Tensor grad_h0;     ///< Gradient d_h0 of shape (B, H) (or (B, 2*H) if bidirectional).
};

/**
 * @brief Input and initial state gradients returned by LSTM and Bidirectional<LSTM>
 *        backward_seq().
 */
struct LSTMBackward {
    Tensor grad_input;      ///< Gradient dX of shape (B, T, D_in).
    LSTMState grad_state0;  ///< Gradients (d_h0, d_c0), each (B, H) (or (B, 2*H) if bidirectional).
};

/**
 * @brief Single-step tanh Elman RNN cell: h_t = tanh(x_t W_ih^T + b_ih + h_{t-1} W_hh^T + b_hh).
 *
 * Standalone non-copyable, non-movable class exposing parameters(), named_parameters(), and
 * zero_grad() homogeneously with Embedding and Module subclasses.
 */
class RNNCell {
public:
    /**
     * @brief Constructs an RNNCell with deterministic Xavier normal initialization.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Hidden state width H (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @param use_bias Whether to allocate and apply zero-initialized bias_ih and bias_hh.
     * @throws std::invalid_argument If input_size <= 0 or hidden_size <= 0.
     */
    RNNCell(Eigen::Index input_size,
            Eigen::Index hidden_size,
            std::uint32_t seed,
            bool use_bias = true);

    RNNCell(const RNNCell&) = delete;
    RNNCell& operator=(const RNNCell&) = delete;
    RNNCell(RNNCell&&) = delete;
    RNNCell& operator=(RNNCell&&) = delete;

    /**
     * @brief Advances the RNN cell by one batched step.
     * @param input Non-empty 2D input Tensor of shape (B, D_in).
     * @param h_prev Optional previous hidden state Tensor of shape (B, H); defaults to zeros.
     * @return Next hidden state Tensor h_next of shape (B, H).
     * @throws std::invalid_argument If input or h_prev shapes are invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    Tensor forward(const Tensor& input, const std::optional<Tensor>& h_prev = std::nullopt);

    /**
     * @brief Computes step gradients and accumulates weight/bias gradients.
     * @param grad_h_next Upstream gradient Tensor of shape (B, H).
     * @return RNNCellBackward holding dX (B, D_in) and d_h_prev (B, H).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_h_next shape differs from (B, H).
     */
    RNNCellBackward backward(const Tensor& grad_h_next);

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_ih_, &weight_hh_} plus {&bias_ih_, &bias_hh_} when has_bias().
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Named entries for weight_ih, weight_hh, and optional bias_ih, bias_hh.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets all owned parameter gradients to zero.
     */
    void zero_grad();

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the configured hidden state width H.
     * @return Hidden state dimension.
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled.
     * @return True if bias_ih and bias_hh are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to weight_ih of shape (H, D_in).
     * @return Const reference to weight_ih Parameter.
     */
    [[nodiscard]] const Parameter& weight_ih() const noexcept;

    /**
     * @brief Returns read-only access to weight_hh of shape (H, H).
     * @return Const reference to weight_hh Parameter.
     */
    [[nodiscard]] const Parameter& weight_hh() const noexcept;

    /**
     * @brief Returns read-only access to bias_ih of shape (H), or empty if !has_bias().
     * @return Const reference to bias_ih Parameter.
     */
    [[nodiscard]] const Parameter& bias_ih() const noexcept;

    /**
     * @brief Returns read-only access to bias_hh of shape (H), or empty if !has_bias().
     * @return Const reference to bias_hh Parameter.
     */
    [[nodiscard]] const Parameter& bias_hh() const noexcept;

private:
    Eigen::Index input_size_;
    Eigen::Index hidden_size_;
    bool use_bias_;
    Parameter weight_ih_;
    Parameter weight_hh_;
    Parameter bias_ih_;
    Parameter bias_hh_;
    Tensor cached_input_;
    Tensor cached_h_prev_;
    Tensor cached_h_next_;
};

/**
 * @brief Single-step Gated Recurrent Unit (GRU) cell with packed [r, z, n] gates (3 * H).
 *
 * Uses separate bias_ih and bias_hh so reset gate r_t scales only the hidden projection
 * (h_{t-1} W_hh_n^T + b_hh_n), matching standard PyTorch GRU equations.
 */
class GRUCell {
public:
    /**
     * @brief Constructs a GRUCell with deterministic per-gate Xavier normal initialization.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Hidden state width H (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @param use_bias Whether to allocate and apply zero-initialized bias_ih and bias_hh.
     * @throws std::invalid_argument If input_size <= 0, hidden_size <= 0, or 3 * hidden_size
     *         overflows Eigen::Index.
     */
    GRUCell(Eigen::Index input_size,
            Eigen::Index hidden_size,
            std::uint32_t seed,
            bool use_bias = true);

    GRUCell(const GRUCell&) = delete;
    GRUCell& operator=(const GRUCell&) = delete;
    GRUCell(GRUCell&&) = delete;
    GRUCell& operator=(GRUCell&&) = delete;

    /**
     * @brief Advances the GRU cell by one batched step.
     * @param input Non-empty 2D input Tensor of shape (B, D_in).
     * @param h_prev Optional previous hidden state Tensor of shape (B, H); defaults to zeros.
     * @return Next hidden state Tensor h_next of shape (B, H).
     * @throws std::invalid_argument If input or h_prev shapes are invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    Tensor forward(const Tensor& input, const std::optional<Tensor>& h_prev = std::nullopt);

    /**
     * @brief Computes step gradients and accumulates packed weight/bias gradients.
     * @param grad_h_next Upstream gradient Tensor of shape (B, H).
     * @return RNNCellBackward holding dX (B, D_in) and d_h_prev (B, H).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_h_next shape differs from (B, H).
     */
    RNNCellBackward backward(const Tensor& grad_h_next);

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_ih_, &weight_hh_} plus {&bias_ih_, &bias_hh_} when has_bias().
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Named entries for weight_ih, weight_hh, and optional bias_ih, bias_hh.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets all owned parameter gradients to zero.
     */
    void zero_grad();

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the configured hidden state width H.
     * @return Hidden state dimension.
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled.
     * @return True if bias_ih and bias_hh are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to weight_ih of shape (3 * H, D_in).
     * @return Const reference to weight_ih Parameter.
     */
    [[nodiscard]] const Parameter& weight_ih() const noexcept;

    /**
     * @brief Returns read-only access to weight_hh of shape (3 * H, H).
     * @return Const reference to weight_hh Parameter.
     */
    [[nodiscard]] const Parameter& weight_hh() const noexcept;

    /**
     * @brief Returns read-only access to bias_ih of shape (3 * H), or empty if !has_bias().
     * @return Const reference to bias_ih Parameter.
     */
    [[nodiscard]] const Parameter& bias_ih() const noexcept;

    /**
     * @brief Returns read-only access to bias_hh of shape (3 * H), or empty if !has_bias().
     * @return Const reference to bias_hh Parameter.
     */
    [[nodiscard]] const Parameter& bias_hh() const noexcept;

private:
    Eigen::Index input_size_;
    Eigen::Index hidden_size_;
    bool use_bias_;
    Parameter weight_ih_;
    Parameter weight_hh_;
    Parameter bias_ih_;
    Parameter bias_hh_;
    Tensor cached_input_;
    Tensor cached_h_prev_;
    Tensor cached_gh_;
    Tensor cached_gates_;
};

/**
 * @brief Single-step Long Short-Term Memory (LSTM) cell with packed [i, f, g, o] gates (4 * H).
 *
 * When use_bias is true, initializes the forget-gate slice bias_ih[H : 2 * H] to 1.0f and all
 * remaining bias entries to 0.0f. When use_bias is false, no bias parameters are allocated.
 */
class LSTMCell {
public:
    /**
     * @brief Constructs an LSTMCell with deterministic per-gate Xavier normal initialization.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Hidden state width H (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @param use_bias Whether to allocate and apply bias_ih (forget slice 1.0f) and bias_hh.
     * @throws std::invalid_argument If input_size <= 0, hidden_size <= 0, or 4 * hidden_size
     *         overflows Eigen::Index.
     */
    LSTMCell(Eigen::Index input_size,
             Eigen::Index hidden_size,
             std::uint32_t seed,
             bool use_bias = true);

    LSTMCell(const LSTMCell&) = delete;
    LSTMCell& operator=(const LSTMCell&) = delete;
    LSTMCell(LSTMCell&&) = delete;
    LSTMCell& operator=(LSTMCell&&) = delete;

    /**
     * @brief Advances the LSTM cell by one batched step.
     * @param input Non-empty 2D input Tensor of shape (B, D_in).
     * @param prev_state Optional previous (h, c) state pair, each (B, H); defaults to zeros.
     * @return Next LSTMState (h_next, c_next), each of shape (B, H).
     * @throws std::invalid_argument If input or prev_state shapes are invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    LSTMState forward(const Tensor& input,
                      const std::optional<LSTMState>& prev_state = std::nullopt);

    /**
     * @brief Computes step gradients and accumulates packed weight/bias gradients.
     * @param grad_next_state Upstream (d_h_next, d_c_next) state gradients, each of shape (B, H).
     * @return LSTMCellBackward holding dX (B, D_in) and (d_h_prev, d_c_prev) (B, H).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_next_state tensors differ from (B, H).
     */
    LSTMCellBackward backward(const LSTMState& grad_next_state);

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_ih_, &weight_hh_} plus {&bias_ih_, &bias_hh_} when has_bias().
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Named entries for weight_ih, weight_hh, and optional bias_ih, bias_hh.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Resets all owned parameter gradients to zero.
     */
    void zero_grad();

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the configured hidden state width H.
     * @return Hidden state dimension.
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled.
     * @return True if bias_ih and bias_hh are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to weight_ih of shape (4 * H, D_in).
     * @return Const reference to weight_ih Parameter.
     */
    [[nodiscard]] const Parameter& weight_ih() const noexcept;

    /**
     * @brief Returns read-only access to weight_hh of shape (4 * H, H).
     * @return Const reference to weight_hh Parameter.
     */
    [[nodiscard]] const Parameter& weight_hh() const noexcept;

    /**
     * @brief Returns read-only access to bias_ih of shape (4 * H), or empty if !has_bias().
     * @return Const reference to bias_ih Parameter.
     */
    [[nodiscard]] const Parameter& bias_ih() const noexcept;

    /**
     * @brief Returns read-only access to bias_hh of shape (4 * H), or empty if !has_bias().
     * @return Const reference to bias_hh Parameter.
     */
    [[nodiscard]] const Parameter& bias_hh() const noexcept;

private:
    Eigen::Index input_size_;
    Eigen::Index hidden_size_;
    bool use_bias_;
    Parameter weight_ih_;
    Parameter weight_hh_;
    Parameter bias_ih_;
    Parameter bias_hh_;
    Tensor cached_input_;
    Tensor cached_h_prev_;
    Tensor cached_c_prev_;
    Tensor cached_gates_;
    Tensor cached_tanh_c_;
};

/**
 * @brief Batched single-layer tanh RNN sequence module with fused input GEMM and BPTT.
 *
 * Accepts batch-first inputs (B, T, D_in), transposes once internally to time-major (T, B, D_in),
 * and precomputes X * W_ih^T + b_ih in one GEMM over (T * B, D_in) before the temporal loop.
 */
class RNN final : public Module {
public:
    /// Output bundle type produced by forward_seq().
    using OutputType = RNNOutput;
    /// Hidden state type consumed by forward_seq() and returned as final state.
    using StateType = Tensor;
    /// Gradient bundle type produced by backward_seq().
    using BackwardType = RNNBackward;

    /**
     * @brief Constructs an RNN sequence layer with deterministic Xavier normal initialization.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Hidden state width H (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @param return_sequences True to emit (B, T, H); false to emit final step (B, H).
     * @param use_bias Whether to allocate and apply zero-initialized bias_ih and bias_hh.
     * @throws std::invalid_argument If input_size <= 0 or hidden_size <= 0.
     */
    RNN(Eigen::Index input_size,
        Eigen::Index hidden_size,
        std::uint32_t seed,
        bool return_sequences = true,
        bool use_bias = true);

    /**
     * @brief Runs sequence forward pass with optional initial hidden state h0.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @param h0 Optional initial hidden state Tensor of shape (B, H); defaults to zeros.
     * @return RNNOutput containing output and an independent final hidden state h_n (B, H).
     * @throws std::invalid_argument If input or h0 shapes are invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    RNNOutput forward_seq(const Tensor& input, const std::optional<Tensor>& h0 = std::nullopt);

    /**
     * @brief Runs full BPTT with optional upstream gradient on the final hidden state h_n.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @param grad_h_n Optional upstream gradient on h_n of shape (B, H).
     * @return RNNBackward containing dX (B, T, D_in) and d_h0 (B, H).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_output or grad_h_n shapes mismatch.
     */
    RNNBackward backward_seq(const Tensor& grad_output,
                             const std::optional<Tensor>& grad_h_n = std::nullopt);

    /**
     * @brief Computes forward_seq(input, std::nullopt).output.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @return Output Tensor of shape (B, T, H) or (B, H).
     * @throws std::invalid_argument If input shape is invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes backward_seq(grad_output, std::nullopt).grad_input.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @return Input gradient Tensor dX of shape (B, T, D_in).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail.
     * @throws std::invalid_argument If grad_output shape mismatches.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_ih_, &weight_hh_} plus {&bias_ih_, &bias_hh_} when has_bias().
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Named entries for weight_ih, weight_hh, and optional bias_ih, bias_hh.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the configured hidden state width H.
     * @return Hidden state dimension.
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether forward returns the full sequence (B, T, H) or final step (B, H).
     * @return True if full sequences are returned; false otherwise.
     */
    [[nodiscard]] bool return_sequences() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled.
     * @return True if bias_ih and bias_hh are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to weight_ih of shape (H, D_in).
     * @return Const reference to weight_ih Parameter.
     */
    [[nodiscard]] const Parameter& weight_ih() const noexcept;

    /**
     * @brief Returns read-only access to weight_hh of shape (H, H).
     * @return Const reference to weight_hh Parameter.
     */
    [[nodiscard]] const Parameter& weight_hh() const noexcept;

    /**
     * @brief Returns read-only access to bias_ih of shape (H), or empty if !has_bias().
     * @return Const reference to bias_ih Parameter.
     */
    [[nodiscard]] const Parameter& bias_ih() const noexcept;

    /**
     * @brief Returns read-only access to bias_hh of shape (H), or empty if !has_bias().
     * @return Const reference to bias_hh Parameter.
     */
    [[nodiscard]] const Parameter& bias_hh() const noexcept;

private:
    Eigen::Index input_size_;
    Eigen::Index hidden_size_;
    bool return_sequences_;
    bool use_bias_;
    Parameter weight_ih_;
    Parameter weight_hh_;
    Parameter bias_ih_;
    Parameter bias_hh_;
    Tensor cached_x_tm_;
    Tensor cached_h_prev_tm_;
    Tensor cached_h_all_tm_;
};

/**
 * @brief Batched single-layer GRU sequence module with packed 3*H gates and fused input GEMM.
 *
 * Precomputes X * W_ih^T + b_ih in a single GEMM over (T * B, D_in) prior to the time loop
 * using an internal time-major (T, B, ...) execution layout.
 */
class GRU final : public Module {
public:
    /// Output bundle type produced by forward_seq().
    using OutputType = RNNOutput;
    /// Hidden state type consumed by forward_seq() and returned as final state.
    using StateType = Tensor;
    /// Gradient bundle type produced by backward_seq().
    using BackwardType = RNNBackward;

    /**
     * @brief Constructs a GRU sequence layer with deterministic per-gate Xavier initialization.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Hidden state width H (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @param return_sequences True to emit (B, T, H); false to emit final step (B, H).
     * @param use_bias Whether to allocate and apply zero-initialized bias_ih and bias_hh.
     * @throws std::invalid_argument If input_size <= 0, hidden_size <= 0, or 3 * hidden_size
     *         overflows Eigen::Index.
     */
    GRU(Eigen::Index input_size,
        Eigen::Index hidden_size,
        std::uint32_t seed,
        bool return_sequences = true,
        bool use_bias = true);

    /**
     * @brief Runs sequence forward pass with optional initial hidden state h0.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @param h0 Optional initial hidden state Tensor of shape (B, H); defaults to zeros.
     * @return RNNOutput containing output and an independent final hidden state h_n (B, H).
     * @throws std::invalid_argument If input or h0 shapes are invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    RNNOutput forward_seq(const Tensor& input, const std::optional<Tensor>& h0 = std::nullopt);

    /**
     * @brief Runs full BPTT with optional upstream gradient on the final hidden state h_n.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @param grad_h_n Optional upstream gradient on h_n of shape (B, H).
     * @return RNNBackward containing dX (B, T, D_in) and d_h0 (B, H).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_output or grad_h_n shapes mismatch.
     */
    RNNBackward backward_seq(const Tensor& grad_output,
                             const std::optional<Tensor>& grad_h_n = std::nullopt);

    /**
     * @brief Computes forward_seq(input, std::nullopt).output.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @return Output Tensor of shape (B, T, H) or (B, H).
     * @throws std::invalid_argument If input shape is invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes backward_seq(grad_output, std::nullopt).grad_input.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @return Input gradient Tensor dX of shape (B, T, D_in).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail.
     * @throws std::invalid_argument If grad_output shape mismatches.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_ih_, &weight_hh_} plus {&bias_ih_, &bias_hh_} when has_bias().
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Named entries for weight_ih, weight_hh, and optional bias_ih, bias_hh.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the configured hidden state width H.
     * @return Hidden state dimension.
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether forward returns the full sequence (B, T, H) or final step (B, H).
     * @return True if full sequences are returned; false otherwise.
     */
    [[nodiscard]] bool return_sequences() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled.
     * @return True if bias_ih and bias_hh are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to weight_ih of shape (3 * H, D_in).
     * @return Const reference to weight_ih Parameter.
     */
    [[nodiscard]] const Parameter& weight_ih() const noexcept;

    /**
     * @brief Returns read-only access to weight_hh of shape (3 * H, H).
     * @return Const reference to weight_hh Parameter.
     */
    [[nodiscard]] const Parameter& weight_hh() const noexcept;

    /**
     * @brief Returns read-only access to bias_ih of shape (3 * H), or empty if !has_bias().
     * @return Const reference to bias_ih Parameter.
     */
    [[nodiscard]] const Parameter& bias_ih() const noexcept;

    /**
     * @brief Returns read-only access to bias_hh of shape (3 * H), or empty if !has_bias().
     * @return Const reference to bias_hh Parameter.
     */
    [[nodiscard]] const Parameter& bias_hh() const noexcept;

private:
    Eigen::Index input_size_;
    Eigen::Index hidden_size_;
    bool return_sequences_;
    bool use_bias_;
    Parameter weight_ih_;
    Parameter weight_hh_;
    Parameter bias_ih_;
    Parameter bias_hh_;
    Tensor cached_x_tm_;
    Tensor cached_h_prev_tm_;
    Tensor cached_gh_tm_;
    Tensor cached_gates_tm_;
};

/**
 * @brief Batched single-layer LSTM sequence module with packed 4*H gates and fused input GEMM.
 *
 * Precomputes X * W_ih^T + b_ih in a single GEMM over (T * B, D_in) prior to the time loop
 * using an internal time-major (T, B, ...) execution layout. When use_bias is true, initializes
 * forget-gate slice bias_ih[H : 2 * H] to 1.0f and all remaining bias entries to 0.0f.
 */
class LSTM final : public Module {
public:
    /// Output bundle type produced by forward_seq().
    using OutputType = LSTMOutput;
    /// State pair type consumed by forward_seq() and returned as final state.
    using StateType = LSTMState;
    /// Gradient bundle type produced by backward_seq().
    using BackwardType = LSTMBackward;

    /**
     * @brief Constructs an LSTM sequence layer with deterministic per-gate Xavier initialization.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Hidden state width H (must be > 0).
     * @param seed Explicit RNG seed passed to std::mt19937.
     * @param return_sequences True to emit (B, T, H); false to emit final step (B, H).
     * @param use_bias Whether to allocate and apply bias_ih (forget slice 1.0f) and bias_hh.
     * @throws std::invalid_argument If input_size <= 0, hidden_size <= 0, or 4 * hidden_size
     *         overflows Eigen::Index.
     */
    LSTM(Eigen::Index input_size,
         Eigen::Index hidden_size,
         std::uint32_t seed,
         bool return_sequences = true,
         bool use_bias = true);

    /**
     * @brief Runs sequence forward pass with optional initial (h0, c0) state pair.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @param initial_state Optional initial LSTMState, each (B, H); defaults to zeros.
     * @return LSTMOutput containing output and independent final (h_n, c_n) states (B, H).
     * @throws std::invalid_argument If input or initial_state shapes are invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    LSTMOutput forward_seq(const Tensor& input,
                           const std::optional<LSTMState>& initial_state = std::nullopt);

    /**
     * @brief Runs full BPTT with optional upstream gradients on final (h_n, c_n) states.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @param grad_final_state Optional upstream (d_h_n, d_c_n) gradients, each of shape (B, H).
     * @return LSTMBackward containing dX (B, T, D_in) and (d_h0, d_c0) (B, H).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail (atomic check before gradient mutation).
     * @throws std::invalid_argument If grad_output or grad_final_state shapes mismatch.
     */
    LSTMBackward backward_seq(const Tensor& grad_output,
                              const std::optional<LSTMState>& grad_final_state = std::nullopt);

    /**
     * @brief Computes forward_seq(input, std::nullopt).output.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @return Output Tensor of shape (B, T, H) or (B, H).
     * @throws std::invalid_argument If input shape is invalid.
     * @throws std::logic_error If owned Parameter invariants fail.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes backward_seq(grad_output, std::nullopt).grad_input.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @return Input gradient Tensor dX of shape (B, T, D_in).
     * @throws std::logic_error If called before a grad-enabled forward() or Parameter invariants
     *         fail.
     * @throws std::invalid_argument If grad_output shape mismatches.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return {&weight_ih_, &weight_hh_} plus {&bias_ih_, &bias_hh_} when has_bias().
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Returns canonical named pointers to owned trainable parameters.
     * @return Named entries for weight_ih, weight_hh, and optional bias_ih, bias_hh.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the configured hidden state width H.
     * @return Hidden state dimension.
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether forward returns the full sequence (B, T, H) or final step (B, H).
     * @return True if full sequences are returned; false otherwise.
     */
    [[nodiscard]] bool return_sequences() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled.
     * @return True if bias_ih and bias_hh are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to weight_ih of shape (4 * H, D_in).
     * @return Const reference to weight_ih Parameter.
     */
    [[nodiscard]] const Parameter& weight_ih() const noexcept;

    /**
     * @brief Returns read-only access to weight_hh of shape (4 * H, H).
     * @return Const reference to weight_hh Parameter.
     */
    [[nodiscard]] const Parameter& weight_hh() const noexcept;

    /**
     * @brief Returns read-only access to bias_ih of shape (4 * H), or empty if !has_bias().
     * @return Const reference to bias_ih Parameter.
     */
    [[nodiscard]] const Parameter& bias_ih() const noexcept;

    /**
     * @brief Returns read-only access to bias_hh of shape (4 * H), or empty if !has_bias().
     * @return Const reference to bias_hh Parameter.
     */
    [[nodiscard]] const Parameter& bias_hh() const noexcept;

private:
    Eigen::Index input_size_;
    Eigen::Index hidden_size_;
    bool return_sequences_;
    bool use_bias_;
    Parameter weight_ih_;
    Parameter weight_hh_;
    Parameter bias_ih_;
    Parameter bias_hh_;
    Tensor cached_x_tm_;
    Tensor cached_h_prev_tm_;
    Tensor cached_c_prev_tm_;
    Tensor cached_gates_tm_;
    Tensor cached_tanh_c_tm_;
};

/**
 * @brief Bidirectional encoder wrapper running independent forward and time-reversed LayerT
 *        instances and concatenating outputs and final states along the last dimension (2 * H).
 *
 * Strictly restricted to RNN, GRU, or LSTM and explicitly instantiated in the library translation
 * unit so no implementation leaks into public headers. Distinct deterministic child seeds are
 * derived from seed via std::mt19937 to avoid symmetric initialization.
 *
 * @tparam LayerT Wrapped recurrent sequence layer (strictly RNN, GRU, or LSTM).
 */
template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
class Bidirectional final : public Module {
public:
    /// Output bundle type produced by forward_seq().
    using OutputType = typename LayerT::OutputType;
    /// State type consumed by forward_seq() and returned as final state (width 2 * H).
    using StateType = typename LayerT::StateType;
    /// Gradient bundle type produced by backward_seq().
    using BackwardType = typename LayerT::BackwardType;

    /**
     * @brief Constructs a Bidirectional wrapper with distinct derived seeds for fwd and bwd.
     * @param input_size Input feature width D_in (must be > 0).
     * @param hidden_size Per-direction hidden width H (must be > 0); concatenated output is 2*H.
     * @param seed Explicit RNG seed used to derive distinct deterministic child seeds.
     * @param return_sequences True to emit (B, T, 2 * H); false to emit [h_fwd[T-1], h_bwd[0]].
     * @param use_bias Whether both directions allocate trainable bias vectors.
     * @throws std::invalid_argument If input_size <= 0, hidden_size <= 0, or gate_multiplier *
     *         hidden_size overflows Eigen::Index.
     */
    Bidirectional(Eigen::Index input_size,
                  Eigen::Index hidden_size,
                  std::uint32_t seed,
                  bool return_sequences = true,
                  bool use_bias = true);

    /**
     * @brief Runs forward and time-reversed passes and concatenates aligned outputs and states.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @param initial_state Optional concatenated initial state of trailing width 2 * H.
     * @return LayerT::OutputType with output width 2 * H and final state(s) of shape (B, 2 * H).
     * @throws std::invalid_argument If input or initial_state shapes are invalid.
     * @throws std::logic_error If child Parameter invariants fail.
     */
    OutputType forward_seq(const Tensor& input,
                           const std::optional<StateType>& initial_state = std::nullopt);

    /**
     * @brief Propagates upstream gradients through both directions and sums dX.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @param grad_final_state Optional upstream gradient on concatenated final state(s) (B, 2*H).
     * @return LayerT::BackwardType holding dX (B, T, D_in) and concatenated initial-state grads.
     * @throws std::logic_error If called before a grad-enabled forward() or child invariants fail.
     * @throws std::invalid_argument If grad_output or grad_final_state shapes mismatch.
     */
    BackwardType backward_seq(const Tensor& grad_output,
                              const std::optional<StateType>& grad_final_state = std::nullopt);

    /**
     * @brief Computes forward_seq(input, std::nullopt).output.
     * @param input Non-empty 3D batch-first Tensor of shape (B, T, D_in).
     * @return Output Tensor of shape (B, T, 2 * H) or (B, 2 * H).
     * @throws std::invalid_argument If input shape is invalid.
     * @throws std::logic_error If child Parameter invariants fail.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes backward_seq(grad_output, std::nullopt).grad_input.
     * @param grad_output Upstream gradient Tensor matching forward output shape.
     * @return Input gradient Tensor dX of shape (B, T, D_in).
     * @throws std::logic_error If called before a grad-enabled forward() or child invariants fail.
     * @throws std::invalid_argument If grad_output shape mismatches.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Collects deduplicated mutable Parameter pointers from forward and backward layers.
     * @return Vector of Parameter pointers in deterministic (fwd, bwd) order.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Collects canonical named Parameter pointers prefixed with "fwd." and "bwd.".
     * @return Vector of NamedParameter entries.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Propagates training/evaluation mode to both directional child layers.
     * @param training True for training mode; false for evaluation mode.
     */
    void set_training(bool training) override;

    /**
     * @brief Returns the configured input feature width D_in.
     * @return Input feature dimension.
     */
    [[nodiscard]] Eigen::Index input_size() const noexcept;

    /**
     * @brief Returns the per-direction hidden state width H.
     * @return Per-direction hidden dimension (concatenated output width is 2 * H).
     */
    [[nodiscard]] Eigen::Index hidden_size() const noexcept;

    /**
     * @brief Reports whether forward emits full sequences (B, T, 2*H) or final states (B, 2*H).
     * @return True if full sequences are returned; false otherwise.
     */
    [[nodiscard]] bool return_sequences() const noexcept;

    /**
     * @brief Reports whether trainable bias vectors are enabled in both directions.
     * @return True if bias vectors are allocated; false otherwise.
     */
    [[nodiscard]] bool has_bias() const noexcept;

    /**
     * @brief Returns read-only access to the forward-direction child layer.
     * @return Const reference to fwd_.
     */
    [[nodiscard]] const LayerT& forward_layer() const noexcept;

    /**
     * @brief Returns read-only access to the backward-direction child layer.
     * @return Const reference to bwd_.
     */
    [[nodiscard]] const LayerT& backward_layer() const noexcept;

private:
    Bidirectional(Eigen::Index input_size,
                  Eigen::Index hidden_size,
                  const std::array<std::uint32_t, 2>& seeds,
                  bool return_sequences,
                  bool use_bias);

    LayerT fwd_;
    LayerT bwd_;
    bool has_cached_forward_{false};
    TensorShape cached_output_shape_;
    TensorShape cached_state_shape_;
};

extern template class Bidirectional<RNN>;
extern template class Bidirectional<GRU>;
extern template class Bidirectional<LSTM>;

}  // namespace ai
