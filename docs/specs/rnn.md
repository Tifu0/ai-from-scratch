# Feature: Recurrent Layers (RNN, GRU, LSTM, Bidirectional)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/rnn.hpp`
- **Target Sources:** `core/src/rnn_common.hpp` (internal helper), `core/src/rnn.cpp`, `core/src/lstm.cpp`
- **Target Tests:** `tests/test_rnn_gru.cpp`, `tests/test_lstm_bidir.cpp`

## 1. Overview & Scope
This feature implements single-layer recurrent neural network primitives and cells in `ai_core`: `RNNCell`, `RNN`, `GRUCell`, `GRU`, `LSTMCell`, `LSTM`, and the `Bidirectional<LayerT>` wrapper over `RNN`, `GRU`, or `LSTM`. Sequence modules perform batched Backpropagation Through Time (BPTT) with CPU-oriented GEMM fusion: all input-to-hidden projections across `(B * T, D_in)` are computed in a single GEMM before entering the temporal loop, and all gate matrices per layer are packed (`3 * H` for GRU, `4 * H` for LSTM).

- **In scope (`core/`):**
  - Single-step cells (`RNNCell`, `GRUCell`, `LSTMCell`) for step-by-step decoding and teacher-forcing/autoregressive loops.
  - Sequence modules (`RNN`, `GRU`, `LSTM`) inheriting from `ai::Module`, supporting optional initial state `(h_0)` or `(h_0, c_0)`, `return_sequences` (`(B, T, H)` vs `(B, H)`), and returning final states `(h_n)` or `(h_n, c_n)` for Encoder-to-Decoder chaining.
  - `Bidirectional<LayerT>` (`LayerT` strictly constrained to `RNN`, `GRU`, or `LSTM`) inheriting from `ai::Module`, concatenating forward and backward outputs and final states along the last dimension (`2 * H`).
  - Full `named_parameters()` exposure compatible with `ai::io::save_checkpoint` / `load_checkpoint`.
- **Out of scope:**
  - Multi-layer stacked `num_layers` constructor arguments (callers compose separate layers), recurrent dropout, packed variable-length sequences, peephole connections, coupled forget/input LSTM variants, or `ReLU` nonlinearity option on `RNN`.

## 2. Public API & Contracts
Namespace: `ai`

### 2.1 Shared Value Structs
- `LSTMState`: `Tensor h` `(B, H)` and `Tensor c` `(B, H)`.
- `RNNOutput`: `Tensor output` (`(B, T, H)` if `return_sequences`, else `(B, H)`) and `Tensor h_n` `(B, H)`.
- `LSTMOutput`: `Tensor output` (`(B, T, H)` if `return_sequences`, else `(B, H)`) and `LSTMState state` (`h_n`, `c_n` each `(B, H)`).
- `RNNCellBackward`: `Tensor grad_input` `(B, D_in)` and `Tensor grad_h` `(B, H)`.
- `LSTMCellBackward`: `Tensor grad_input` `(B, D_in)` and `LSTMState grad_state` (`d_h`, `d_c` each `(B, H)`).
- `RNNBackward`: `Tensor grad_input` `(B, T, D_in)` and `Tensor grad_h0` `(B, H)`.
- `LSTMBackward`: `Tensor grad_input` `(B, T, D_in)` and `LSTMState grad_state0` (`d_h0`, `d_c0` each `(B, H)`).

### 2.2 Single-Step Cells (`RNNCell`, `GRUCell`, `LSTMCell`)
Standalone, non-copyable, non-movable classes (do not inherit from `ai::Module` because they take explicit recurrent state tensors).
- **Constructors:** `(Eigen::Index input_size, Eigen::Index hidden_size, std::uint32_t seed, bool use_bias = true)`. Validate `input_size > 0`, `hidden_size > 0`, and that `gate_multiplier * hidden_size` does not overflow `Eigen::Index` before constructing `TensorShape` or `Parameter`.
- **Forward / Backward:**
  - `RNNCell` and `GRUCell`:
    - `forward(const Tensor& input, const std::optional<Tensor>& h_prev = std::nullopt) -> Tensor`: returns `h_next` `(B, H)`. Missing `h_prev` defaults to zeros `(B, H)`.
    - `backward(const Tensor& grad_h_next) -> RNNCellBackward`: accumulates parameter gradients and returns `{dX, d_h_prev}`.
  - `LSTMCell`:
    - `forward(const Tensor& input, const std::optional<LSTMState>& prev_state = std::nullopt) -> LSTMState`: returns `{h_next, c_next}`. Missing `prev_state` defaults to zero `(h, c)`.
    - `backward(const LSTMState& grad_next_state) -> LSTMCellBackward`: accumulates parameter gradients and returns `{dX, {d_h_prev, d_c_prev}}`.
- **Parameter & inspection methods:** `parameters()`, `named_parameters()`, `zero_grad()`, `input_size()`, `hidden_size()`, `has_bias()`, `weight_ih()`, `weight_hh()`, `bias_ih()`, `bias_hh()`.

### 2.3 Sequence Modules (`RNN`, `GRU`, `LSTM`)
All three inherit from `ai::Module` (non-copyable, non-movable) and expose type aliases `OutputType`, `StateType`, and `BackwardType` (`RNNOutput`/`Tensor`/`RNNBackward` for `RNN` and `GRU`; `LSTMOutput`/`LSTMState`/`LSTMBackward` for `LSTM`).
- **Constructors:** `(Eigen::Index input_size, Eigen::Index hidden_size, std::uint32_t seed, bool return_sequences = true, bool use_bias = true)`. Validate `input_size > 0`, `hidden_size > 0`, and that `gate_multiplier * hidden_size` does not overflow `Eigen::Index` before constructing `TensorShape` or `Parameter`.
- **Sequence API (explicit state chaining & BPTT gradients):**
  - `RNN` and `GRU`:
    - `forward_seq(const Tensor& input, const std::optional<Tensor>& h0 = std::nullopt) -> RNNOutput`
    - `backward_seq(const Tensor& grad_output, const std::optional<Tensor>& grad_h_n = std::nullopt) -> RNNBackward`
  - `LSTM`:
    - `forward_seq(const Tensor& input, const std::optional<LSTMState>& initial_state = std::nullopt) -> LSTMOutput`
    - `backward_seq(const Tensor& grad_output, const std::optional<LSTMState>& grad_final_state = std::nullopt) -> LSTMBackward`
- **`Module` overrides:**
  - `forward(const Tensor& input) -> Tensor`: delegates to `forward_seq(input, std::nullopt).output`.
  - `backward(const Tensor& grad_output) -> Tensor`: delegates to `backward_seq(grad_output, std::nullopt).grad_input`.
  - `parameters() -> std::vector<Parameter*>`: `{&weight_ih_, &weight_hh_}` plus `{&bias_ih_, &bias_hh_}` when `has_bias()`.
  - `named_parameters() -> std::vector<NamedParameter>`: canonical keys `"weight_ih"`, `"weight_hh"`, and optional `"bias_ih"`, `"bias_hh"`.
- **Gradient combination rule at final step `t = T - 1`:**
  - When `return_sequences` is `true`, `grad_h_n` (if provided) is added to `grad_output[:, T - 1, :]`.
  - When `return_sequences` is `false`, `grad_h_n` (if provided) is added to `grad_output`.
  - For `LSTM`, `grad_final_state->c` (if provided) enters `c_{T - 1}` directly; otherwise defaults to zero.
  - `backward_seq` always computes and returns `grad_h0` (and `grad_c0` for `LSTM`) of shape `(B, H)`, even when initial state was omitted in `forward_seq`.
- **Const getters (`const noexcept`):** `input_size()`, `hidden_size()`, `return_sequences()`, `has_bias()`, `weight_ih()`, `weight_hh()`, `bias_ih()`, `bias_hh()`.

### 2.4 `Bidirectional<LayerT>`
Class template restricted via C++20 `requires` strictly to `LayerT` in `{RNN, GRU, LSTM}`, inheriting from `ai::Module`, explicitly instantiated in `core/src/lstm.cpp` with `extern template` declarations in `core/include/ai/rnn.hpp` so no implementation leaks into public headers.
- **Constructor:** `Bidirectional(Eigen::Index input_size, Eigen::Index hidden_size, std::uint32_t seed, bool return_sequences = true, bool use_bias = true)`. Calls the seed-pair derivation helper once from `std::mt19937(seed)` and forwards the two distinct deterministic child seeds as a pair to a private delegating constructor to build owned forward (`fwd_`) and backward (`bwd_`) `LayerT` instances (preventing symmetric initialization).
- **Sequence API:**
  - `forward_seq(const Tensor& input, const std::optional<typename LayerT::StateType>& initial_state = std::nullopt) -> typename LayerT::OutputType`: runs `fwd_` on `input` and `bwd_` on the time-reversed input. When `initial_state` is supplied, splits along the last dimension `[0:H]` for `fwd_` and `[H:2*H]` for `bwd_`. Reverses `bwd_` time outputs back to original time order and concatenates `[fwd, bwd]` along the last dimension (`2 * H`). When `return_sequences` is `false`, `output` concatenates `[h_fwd[T - 1], h_bwd[0]]` matching `h_n`. Final state `h_n` (and `c_n` for `Bidirectional<LSTM>`) is concatenated `[fwd_final, bwd_final]` (`(B, 2 * H)`).
  - `backward_seq(const Tensor& grad_output, const std::optional<typename LayerT::StateType>& grad_final_state = std::nullopt) -> typename LayerT::BackwardType`: splits upstream gradients along the last dimension, reverses backward sequence gradients back into `bwd_` time order, invokes `backward_seq` on both children, sums `dX_fwd + reverse_time(dX_bwd_rev)`, and concatenates initial-state gradients `[d_s0_fwd, d_s0_bwd]`.
- **`Module` overrides:** `forward`, `backward`, `parameters`, `named_parameters` (keys prefixed `"fwd."` and `"bwd."`), `set_training` (propagates to both children).
- **Const getters (`const noexcept`):** `input_size()`, `hidden_size()`, `return_sequences()`, `has_bias()`, `forward_layer() -> const LayerT&`, `backward_layer() -> const LayerT&`.

## 3. Tensor / Matrix Shapes & Memory Layout
Let `G` be the gate multiplier: `G = 1` for `RNN`, `G = 3` for `GRU`, `G = 4` for `LSTM`.
- **Cell input / output:** `x_t` `(B, D_in)`, `h_t` `(B, H)`, `c_t` `(B, H)`.
- **Sequence input / output (batch-first external API):** `X` `(B, T, D_in)`, `output` `(B, T, H)` when `return_sequences == true` or `(B, H)` when `false`, `h_n` / `c_n` `(B, H)`. For `Bidirectional`, output and state trailing widths are `2 * H`.
- **Parameters (Row-Major `Parameter`):**
  - `weight_ih`: `(G * H, D_in)`.
  - `weight_hh`: `(G * H, H)`.
  - `bias_ih`, `bias_hh`: `(G * H)` when `use_bias == true`, empty rank-0 `Parameter` otherwise.
- **Internal time-major execution layout:**
  - Sequence modules transpose `X` once from `(B, T, D_in)` to internal time-major `(T, B, D_in)`.
  - A single GEMM over the contiguous `(T * B, D_in)` view computes `x_proj_tm` of shape `(T, B, G * H)` (plus `bias_ih` broadcast) before the temporal loop `t = 0 .. T - 1`.
  - Per-step activations (`h_all`, `c_all`, gate caches) are stored in time-major `(T, B, ...)` layout so every time step operates on a contiguous `(B, H)` or `(B, G * H)` Row-Major slice with zero gather/scatter or per-sample loops.
  - When `return_sequences == true`, `h_all` is transposed once to batch-first `(B, T, H)`; when `false`, the final slice `h_all[T - 1]` is copied directly to `(B, H)` without transposing.
  - During `backward_seq`, pre-activation gradient buffers `(T, B, G * H)` allow `dW_ih`, `dW_hh`, `db_ih`, `db_hh`, and `dX_tm` to be evaluated via single `(T * B, ...)` GEMMs after the reverse time loop `t = T - 1 .. 0`, transposing `dX_tm` back to `(B, T, D_in)` once.
  - Under `NoGradGuard`, sequence forward executes with single-step rolling local scratch buffers (allocating full `(T, B, H)` output storage only when `return_sequences == true`) and leaves member caches untouched so a subsequent `backward_seq` throws `std::logic_error`.
  - In `LSTMCell::forward`, owned `h_prev` and `c_prev` state buffers are mutable locals accessed through read-only matrix views during the forward computation and moved (O(1)) into cell caches when gradients are enabled, avoiding deep copies.

## 4. Mathematical Formulation & Numerical Invariants
All operations are vectorized over mini-batches `B` with zero per-sample loops. Logistic sigmoid uses the branch-stabilized form (`x >= 0`: `1 / (1 + exp(-x))`; `x < 0`: `exp(x) / (1 + exp(x))`).

- **`RNN` (tanh):**
  - Forward: `a_t = (x_t W_ih^T + b_ih) + (h_{t-1} W_hh^T + b_hh)`, `h_t = tanh(a_t)`.
  - Backward: `da_t = dh_t * (1 - h_t^2)`, `dh_{t-1} = da_t W_hh`, `dW_ih += sum_t da_t^T x_t`, `dW_hh += sum_t da_t^T h_{t-1}`, `db_ih += sum_{t,b} da_t`, `db_hh += sum_{t,b} da_t`, `dx_t = da_t W_ih`.
- **`GRU` (packed gate order `[r, z, n]`):**
  - Forward: let `g_x = x_t W_ih^T + b_ih` and `g_h = h_{t-1} W_hh^T + b_hh` (each `(B, 3 * H)`).
    - `r_t = sigmoid(g_x_r + g_h_r)`
    - `z_t = sigmoid(g_x_z + g_h_z)`
    - `n_t = tanh(g_x_n + r_t * g_h_n)`
    - `h_t = (1 - z_t) * n_t + z_t * h_{t-1}`
  - Backward: given total `dh` arriving at `h_t`:
    - `dn = dh * (1 - z_t)`, `dz = dh * (h_{t-1} - n_t)`, `dh_{t-1} += dh * z_t`
    - `da_n = dn * (1 - n_t^2)`, `dg_x_n = da_n`, `dg_h_n = da_n * r_t`, `dr = da_n * g_h_n`
    - `da_z = dz * z_t * (1 - z_t)`, `dg_x_z = dg_h_z = da_z`
    - `da_r = dr * r_t * (1 - r_t)`, `dg_x_r = dg_h_r = da_r`
    - `dh_{t-1} += dg_h W_hh`, `dW_ih += sum_t dg_x^T x_t`, `dW_hh += sum_t dg_h^T h_{t-1}`, `db_ih += sum_{t,b} dg_x`, `db_hh += sum_{t,b} dg_h`, `dx_t = dg_x W_ih`.
  - Note: `bias_ih` and `bias_hh` remain distinct because `r_t` scales `g_h_n` (including `b_hh_n`) but not `b_ih_n`.
- **`LSTM` (packed gate order `[i, f, g, o]`):**
  - Forward: `a_t = (x_t W_ih^T + b_ih) + (h_{t-1} W_hh^T + b_hh)` (shape `(B, 4 * H)`).
    - `i_t = sigmoid(a_i)`, `f_t = sigmoid(a_f)`, `g_t = tanh(a_g)`, `o_t = sigmoid(a_o)`
    - `c_t = f_t * c_{t-1} + i_t * g_t`, `tc_t = tanh(c_t)`, `h_t = o_t * tc_t`.
  - Backward: given total `dh` at `h_t` and `dc` at `c_t`:
    - `do = dh * tc_t`
    - `dc_total = dc + dh * o_t * (1 - tc_t^2)`
    - `df = dc_total * c_{t-1}`, `di = dc_total * g_t`, `dg = dc_total * i_t`, `dc_{t-1} = dc_total * f_t`
    - `da_i = di * i_t * (1 - i_t)`, `da_f = df * f_t * (1 - f_t)`, `da_g = dg * (1 - g_t^2)`, `da_o = do * o_t * (1 - o_t)`
    - `dh_{t-1} = da W_hh`, `dW_ih += sum_t da^T x_t`, `dW_hh += sum_t da^T h_{t-1}`, `db_ih += sum_{t,b} da`, `db_hh += sum_{t,b} da`, `dx_t = da W_ih`.
- **Initialization & RNG:**
  - Single `std::mt19937(seed)` samples `weight_ih` first and `weight_hh` second in deterministic row-major order.
  - Per-gate Xavier normal scaling: `weight_ih` uses `sigma = sqrt(2 / (D_in + H))` and `weight_hh` uses `sigma = sqrt(1 / H)`.
  - Biases (when `use_bias == true`): zero-initialized for `RNN` and `GRU`; for `LSTM`, the forget-gate slice `bias_ih[H : 2 * H]` is initialized to `1.0f` and all remaining bias entries (`bias_ih` `i, g, o` slices and all of `bias_hh`) are initialized to `0.0f`. When `use_bias == false`, no bias parameters are allocated or initialized.
- **Numerical stability:** Single-pass branch-stabilized sigmoid avoids overflow/`NaN` on large magnitudes; repeated `backward` / `backward_seq` calls additively accumulate parameter gradients. Return buffers for `output` and `h_n` when `return_sequences == false` are independent clones so mutating one cannot alias the other.

## 5. Error Handling & Edge Cases
- **Constructors:** throw `std::invalid_argument` if `input_size <= 0`, `hidden_size <= 0`, or `gate_multiplier * hidden_size` overflows `Eigen::Index` (checked via signed-safe multiplication before constructing any `TensorShape` or `Parameter`). Internal recurrent weight initialization and parameter validation reuse the same checked multiplication helper (handling zero operands safely and rejecting negative operands).
- **Cell `forward`:** throws `std::invalid_argument` if `input` is empty, `rank != 2`, `dim(1) != input_size`, or supplied `h_prev` / `c_prev` is empty, `rank != 2`, or shape differs from `(B, H)`.
- **Sequence `forward_seq`:** throws `std::invalid_argument` if `input` is empty, `rank != 3`, `dim(2) != input_size`, or supplied `h0` / `c0` differs from `(B, H)` (`(B, 2 * H)` for `Bidirectional`). Supports `B == 1` and `T == 1`.
- **`backward` / `backward_seq`:**
  - Throws `std::logic_error` if called before a grad-enabled `forward` / `forward_seq` (including after `NoGradGuard`), or if any owned `Parameter` (`weight_ih`, `weight_hh`, and optional `bias_ih`, `bias_hh`) violates shape/contiguity invariants (validated atomically before mutating any gradient).
  - Throws `std::invalid_argument` if `grad_output` shape mismatches the forward output shape, or optional `grad_h_n` / `grad_c_n` mismatches `(B, H)` (`(B, 2 * H)` for `Bidirectional`).
- **Exception safety:** validation executes before modifying caches or parameter gradients, leaving prior valid state untouched on error.
- **Checkpoints (`ai::io`):** `RNN`, `GRU`, `LSTM`, and `Bidirectional<LayerT>` round-trip all weights and biases byte-for-byte via `named_parameters()`.

## 6. Verification Plan (Spec-TDD)
- **Unit tests:**
  - `tests/test_rnn_gru.cpp`: `RNNCell`, `RNN`, `GRUCell`, `GRU` construction, getters, RNG determinism, `use_bias = false`, `return_sequences` true/false (verifying `output` and `h_n` independence), `B = 1` / `T = 1`, sequence vs repeated cell step equivalence, non-contiguous inputs, `NoGradGuard`, repeated backward accumulation, `zero_grad()`, checkpoint round-trip, atomic corrupted-parameter failure, extreme `hidden_size` overflow checks, and central finite-difference checks (for `T >= 4`, `B >= 2`) over `X`, `h_0`, `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh` (plus optional `grad_h_n`!).
  - `tests/test_lstm_bidir.cpp`: `LSTMCell`, `LSTM` (including forget-gate bias `1.0f` check), cell vs sequence equivalence, `Bidirectional<RNN>`, `Bidirectional<GRU>`, `Bidirectional<LSTM>` output/state alignment, single-derivation seed determinism, time-reversal correctness, `NoGradGuard`, checkpoint round-trip, error paths, extreme `hidden_size` overflow checks, and central finite-difference checks (for `T >= 4`, `B >= 2`) over `X`, `h_0`, `c_0`, and all parameters (with both `return_sequences = true` and `false`, and non-zero `grad_h_n`/`grad_c_n`).
- **Quality gate:** Debug strict `-Werror`, Release `-DAI_ENABLE_NATIVE_ARCH=ON`, core-only `-DAI_BUILD_MODELS=OFF`, ASan + UBSan over BPTT loops (where toolchain supports sanitizers), `doxygen Doxyfile` (0 warnings), `clang-format` on changed lines, and 100% `ctest --output-on-failure`.
