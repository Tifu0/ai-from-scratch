# Feature: Classical Attention (Bahdanau and Luong)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/attention.hpp`
- **Target Source:** `core/src/attention.cpp`
- **Target Tests:** `tests/test_attention.cpp`

## 1. Overview & Scope
This feature implements classical encoder-decoder cross-attention mechanisms in `ai_core`: additive `ai::BahdanauAttention` and multiplicative `ai::LuongAttention` (`Dot` and `General`). Both mechanisms operate over single-step decoder queries `(B, D_q)` attending to encoder keys `(B, T_src, D_k)` and values `(B, T_src, D_v)` with strict padding-mask isolation so `<pad>` entries receive strictly `0.0f` weight and leak zero gradients even under arbitrary or non-finite perturbations (`±Inf`, `NaN`, extreme magnitudes).

- **In scope (`core/`):**
  - `ai::BahdanauAttention`: additive alignment `v^T tanh(W_q q + W_k k)`.
  - `ai::LuongAttention`: `LuongScore::Dot` (`q^T k`) and `LuongScore::General` (`q^T W_a k`).
  - Optional `padding_mask` (`IntTensor` of shape `(B, T_src)`, `1` = `<pad>`, `0` = valid) with masked max-shift softmax accumulated in `double` and full mask isolation in both forward and backward passes.
  - Optional upstream `grad_weights` in `backward` so callers and tests can differentiate through `context`, `weights`, or both.
  - `parameters()`, `named_parameters()`, and `zero_grad()` compatibility with enclosing `ai::Module` models and `ai::io` checkpoints.
- **Out of scope:**
  - Multi-head scaled dot-product self-attention over `(B, T_q, D)` (Stage 4 Transformer), causal look-ahead masks, dropout on attention weights, or bias terms inside Bahdanau/Luong alignment projections.

## 2. Public API & Contracts
Namespace: `ai`

### 2.1 Shared Types
- `enum class LuongScore`: `Dot` (requires `query_dim == key_dim`), `General` (learnable matrix `W_a` of shape `(query_dim, key_dim)`).
- `struct AttentionOutput`: `Tensor context` `(B, D_v)` and `Tensor weights` `(B, T_src)`.
- `struct AttentionBackward`: `Tensor grad_query` `(B, D_q)`, `Tensor grad_keys` `(B, T_src, D_k)`, and `Tensor grad_values` `(B, T_src, D_v)`.

### 2.2 `BahdanauAttention`
Standalone, non-copyable, non-movable class (does not inherit from `ai::Module` because `forward` consumes `(query, keys, values, optional padding_mask)` and returns `AttentionOutput`).
- **Constructor:** `BahdanauAttention(Eigen::Index query_dim, Eigen::Index key_dim, Eigen::Index attn_dim, std::uint32_t seed)`: validates all three dimensions are `> 0`. Initializes `w_q_` `(attn_dim, query_dim)`, `w_k_` `(attn_dim, key_dim)`, and `v_` `(attn_dim)` deterministically using `std::mt19937(seed)`.
- **Methods:**
  - `forward(const Tensor& query, const Tensor& keys, const Tensor& values, const std::optional<IntTensor>& padding_mask = std::nullopt) -> AttentionOutput`
  - `backward(const Tensor& grad_context, const std::optional<Tensor>& grad_weights = std::nullopt) -> AttentionBackward`
  - `parameters() -> std::vector<Parameter*>`: `{&w_q_, &w_k_, &v_}`.
  - `named_parameters() -> std::vector<NamedParameter>`: `{{"w_q", &w_q_}, {"w_k", &w_k_}, {"v", &v_}}`.
  - `zero_grad() -> void`.
- **Const getters (`const noexcept`):** `query_dim()`, `key_dim()`, `attn_dim()`, `w_q()`, `w_k()`, `v()`.

### 2.3 `LuongAttention`
Standalone, non-copyable, non-movable class.
- **Constructor:** `LuongAttention(Eigen::Index query_dim, Eigen::Index key_dim, LuongScore score = LuongScore::Dot, std::uint32_t seed = 0)`: validates `query_dim > 0`, `key_dim > 0`, valid `score` enumerator, and `query_dim == key_dim` when `score == LuongScore::Dot`. Allocates and initializes `w_a_` `(query_dim, key_dim)` only when `score == LuongScore::General`.
- **Methods:**
  - `forward(const Tensor& query, const Tensor& keys, const Tensor& values, const std::optional<IntTensor>& padding_mask = std::nullopt) -> AttentionOutput`
  - `backward(const Tensor& grad_context, const std::optional<Tensor>& grad_weights = std::nullopt) -> AttentionBackward`
  - `parameters() -> std::vector<Parameter*>`: `{}` for `Dot`, `{&w_a_}` for `General`.
  - `named_parameters() -> std::vector<NamedParameter>`: `{}` for `Dot`, `{{"w_a", &w_a_}}` for `General`.
  - `zero_grad() -> void`.
- **Const getters (`const noexcept`):** `query_dim()`, `key_dim()`, `score()`, `w_a()` (empty rank-0 `Parameter` in `Dot` mode).

## 3. Tensor / Matrix Shapes & Memory Layout
- **`query`:** `(B, D_q)` where `D_q == query_dim()`.
- **`keys`:** `(B, T_src, D_k)` where `D_k == key_dim()`.
- **`values`:** `(B, T_src, D_v)` with matching leading `(B, T_src)` and arbitrary `D_v >= 1`.
- **`padding_mask` (optional):** `IntTensor` of shape `(B, T_src)` where `1` denotes `<pad>` (masked out) and `0` denotes a valid position. Matches `ai::pad_collate()` verbatim.
- **`AttentionOutput`:** `context` `(B, D_v)` and `weights` `(B, T_src)`.
- **`AttentionBackward`:** `grad_query` `(B, D_q)`, `grad_keys` `(B, T_src, D_k)`, `grad_values` `(B, T_src, D_v)`.
- **Parameters (Row-Major `Parameter`):**
  - `BahdanauAttention`: `w_q_` `(A, D_q)`, `w_k_` `(A, D_k)`, `v_` `(A)`.
  - `LuongAttention::General`: `w_a_` `(D_q, D_k)`.
- **Cache, scratch reuse & `NoGradGuard`:** Non-contiguous inputs are materialized via `.contiguous()`. Member caches are updated only when `is_grad_enabled()` is `true`; under `NoGradGuard`, member caches are untouched and a subsequent `backward()` throws `std::logic_error`. Reusable internal scratch buffers (growing monotonically when `T_src` increases and fixed-width `attn_dim` scratch in `BahdanauAttention`) avoid per-call heap allocations for softmax/backward temporaries and follow the single-threaded per-instance convention of `ai_core` (non-`const` `forward()`/`backward()` as in `Conv2D`/`BatchNorm2D`).

## 4. Mathematical Formulation & Numerical Invariants
All softmax denominators and weighted reductions avoid `NaN` propagation across masked entries.

### 4.1 Safe Masked Softmax and Context Reduction
For each batch row `b` in `[0, B - 1]`:
- Let `V_b = {t in [0, T_src - 1] : mask[b, t] == 0}` (all positions when no mask is provided).
- **All-padded row (`V_b` empty):** `weights[b, :] = 0.0f` and `context[b, :] = 0.0f` strictly, with zero `NaN`/`Inf`.
- **Non-empty `V_b`:**
  - `m_b = max_{t in V_b} score[b, t]` (never reads `<pad>` entries).
  - For `t in V_b`: `e[t] = exp(double(score[b, t]) - double(m_b))`; for `t not in V_b`: skipped (`weights[b, t] = 0.0f`).
  - `Z_b = sum_{t in V_b} e[t]` accumulated in `double`.
  - For `t in V_b`: `weights[b, t] = float(e[t] / Z_b)`; for `t not in V_b`: strictly `0.0f`.
- **Context:** `context[b, :] = sum_{t in V_b} weights[b, t] * values[b, t, :]` (explicitly skipping `<pad>` rows so `0.0f * NaN` cannot occur).

### 4.2 Masked Backward Through Context and Softmax
Given `grad_context` `(B, D_v)` and optional `grad_weights` `(B, T_src)`:
- For `t not in V_b`: `dw[b, t] = 0.0f`, `grad_values[b, t, :] = 0.0f`, and `d_score[b, t] = 0.0f` strictly (never reads `values[b, t, :]`).
- For `t in V_b`:
  - `dw[b, t] = dot(grad_context[b, :], values[b, t, :]) + (grad_weights ? grad_weights[b, t] : 0.0f)`.
  - `grad_values[b, t, :] = weights[b, t] * grad_context[b, :]`.
- If `V_b` is empty: `d_score[b, :] = 0.0f`. Otherwise `dot_b = sum_{t in V_b} double(weights[b, t]) * double(dw[b, t])`, and for `t in V_b`, `d_score[b, t] = float(double(weights[b, t]) * (double(dw[b, t]) - dot_b))`.

### 4.3 Alignment Equations
- **`BahdanauAttention`:**
  - Forward: `proj_q = query W_q^T` `(B, A)`, `proj_k = keys W_k^T` `(B, T_src, A)` (computed via a single `(B * T_src, D_k)` GEMM when unmasked, or skipping/gathering only valid rows when masked so non-finite `<pad>` keys never poison finite valid rows). For `t in V_b`, `e[b, t, :] = tanh(proj_q[b, :] + proj_k[b, t, :])` and `score[b, t] = dot(v, e[b, t, :])`.
  - Backward: strictly over `t in V_b`, accumulates `dv += d_score[b, t] * e[b, t, :]`, forms `d_pre[b, t, :] = (d_score[b, t] * v) * (1 - e[b, t, :]^2)`, sums `d_proj_q[b, :] += d_pre[b, t, :]`, accumulates `dW_k += sum_{b, t in V_b} d_pre[b, t]^T * keys[b, t]`, and sets `grad_keys[b, t, :] = d_pre[b, t] * W_k` (strictly `0.0f` for `t not in V_b`). Accumulates `dW_q += d_proj_q^T * query` and outputs `grad_query = d_proj_q * W_q`.
- **`LuongAttention::Dot`:**
  - Forward: for `t in V_b`, `score[b, t] = dot(query[b, :], keys[b, t, :])` (via `batched_matmul` when unmasked, or masked valid-only dot products when masked).
  - Backward: strictly over `t in V_b`, accumulates `grad_query[b, :] += d_score[b, t] * keys[b, t, :]` and sets `grad_keys[b, t, :] = d_score[b, t] * query[b, :]` (strictly `0.0f` for `t not in V_b`).
- **`LuongAttention::General`:**
  - Forward: `q_proj = query * W_a` `(B, D_k)`; for `t in V_b`, `score[b, t] = dot(q_proj[b, :], keys[b, t, :])`.
  - Backward: strictly over `t in V_b`, accumulates `d_q_proj[b, :] += d_score[b, t] * keys[b, t, :]` and sets `grad_keys[b, t, :] = d_score[b, t] * q_proj[b, :]` (strictly `0.0f` for `t not in V_b`). Accumulates `dW_a += query^T * d_q_proj` and outputs `grad_query = d_q_proj * W_a^T`.

### 4.4 Initialization & RNG
- Single `std::mt19937(seed)` in deterministic row-major order:
  - `BahdanauAttention`: `w_q_` Xavier normal `sqrt(2 / (D_q + A))`, `w_k_` Xavier normal `sqrt(2 / (D_k + A))`, `v_` Xavier normal `sqrt(2 / (A + 1))`.
  - `LuongAttention::General`: `w_a_` Xavier normal `sqrt(2 / (D_q + D_k))`.

### 4.5 Mask Isolation Invariant
Because every forward reduction and backward accumulation skips entries where `mask[b, t] == 1` without reading `keys[b, t, :]` or `values[b, t, :]`, arbitrarily perturbing `<pad>` positions (including to `±1e30f`, `±Inf`, or `NaN`) yields a **strictly `0.0f` delta** in `context`, `weights`, all parameter gradients, `grad_query`, and every valid entry of `grad_keys` and `grad_values`, while padded entries of `grad_keys` and `grad_values` remain strictly `0.0f`.

## 5. Error Handling & Edge Cases
- **Constructors:** throw `std::invalid_argument` on non-positive dimensions, invalid `LuongScore` value, or `query_dim != key_dim` in `LuongScore::Dot` mode.
- **`forward`:** throws `std::invalid_argument` if `query` is empty or `rank != 2` or `dim(1) != query_dim`; `keys` is empty or `rank != 3` or `dim(0) != B` or `dim(2) != key_dim`; `values` is empty or `rank != 3` or `dim(0) != B` or `dim(1) != T_src`; or `padding_mask` shape differs from `(B, T_src)` or contains any integer outside `{0, 1}`. Throws `std::logic_error` on violated parameter invariants. Validation completes before modifying cached state.
- **`backward`:** throws `std::logic_error` if called before a grad-enabled `forward()` (including after `NoGradGuard`), or if any parameter violates shape/contiguity invariants (atomic check before mutating any gradient). Throws `std::invalid_argument` if `grad_context` shape differs from `(B, D_v)` or optional `grad_weights` differs from `(B, T_src)`.
- **All-padded batch rows:** handled safely with zero weights, zero context, zero gradients, and zero `NaN`/`Inf`.

## 6. Verification Plan (Spec-TDD)
- **Unit & property tests (`tests/test_attention.cpp`, registered in `tests/CMakeLists.txt`):**
  - Construction, getters, RNG determinism, `Dot` dimension mismatch rejection, `General` and `Bahdanau` parameter lists and `named_parameters()`, `NoGradGuard`, non-contiguous inputs, repeated backward accumulation, `zero_grad()`, `T_src == 1`, all-padded row safety, and invalid mask value rejection (`-1`, `2`).
  - **Mask isolation property test (multiple seeded random trials):** for `BahdanauAttention`, `LuongAttention::Dot`, and `LuongAttention::General`, compare forward outputs and backward gradients before and after perturbing `<pad>` entries in `keys` and `values` with random large magnitudes, `±Inf`, and `NaN`; assert **strict bitwise equality (delta == `0.0f`)** on `context`, `weights`, all parameter gradients, `grad_query`, and valid positions of `grad_keys`/`grad_values`, and assert padded positions of `weights`, `grad_keys`, and `grad_values` are strictly `0.0f`.
  - **Finite-difference gradient checks (`tests/grad_check.hpp`):** verify `query`, `keys`, `values`, and all trainable parameters (`w_q`, `w_k`, `v`, `w_a`) both unmasked and with mixed `<pad>` masks (using both `grad_context` and non-zero `grad_weights`).
- **Quality gate:** Debug strict `-Werror`, Release `-DAI_ENABLE_NATIVE_ARCH=ON`, core-only `-DAI_BUILD_MODELS=OFF`, `doxygen Doxyfile` (0 warnings), `clang-format` on changed lines, and 100% `ctest --test-dir build --output-on-failure`.
