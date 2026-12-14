# Feature: Softmax and LogSoftmax Modules

- **Status:** `In Progress`
- **Target Header:** `core/include/ai/softmax.hpp`
- **Target Source:** `core/src/softmax.cpp`
- **Target Tests:** `tests/test_softmax.cpp`

## 1. Overview & Scope
`ai_core` provides row-wise probability normalization (`ai::Softmax`) and log-probability normalization (`ai::LogSoftmax`) modules inheriting from `ai::Module`. Separating them into `softmax.hpp` / `softmax.cpp` keeps cross-feature reductions distinct from element-wise activations in `activations.hpp` while preserving full `ai::Module` polymorphism.

- **In scope (`core/`):** Batched vectorized last-axis `forward` and `backward` passes over Row-Major `ai::Tensor` logit inputs of any rank `>= 2` `(d_0, ..., d_{k-2}, C)` projected O(1) via `flatten_last_dim()`, numerically stabilized log-sum-exp / max-shift evaluation, internal output caching (respecting `NoGradGuard`), dynamic shape adaptation across consecutive `forward()` calls, and shape/state validation.
- **Out of scope:** Trainable parameters (`parameters()` remains empty via `ai::Module`), loss computation (handled by NLL / Cross-Entropy losses), temperature scaling hyperparameters, and reductions along arbitrary axes beyond row-wise class/feature normalization.

## 2. Public API & Contracts
Namespace: `ai` | Types: `class Softmax : public Module`, `class LogSoftmax : public Module`

- **Lifecycle & ownership semantics:**
  - Both `Softmax` and `LogSoftmax` are default-constructible and inherit non-copyable, non-movable semantics from `ai::Module`.
  - Neither class owns trainable `Parameter` instances; `parameters()` returns an empty `std::vector<Parameter*>` and `zero_grad()` is a safe no-op.
- **Overridden `Module` interface:**
  - `Softmax::forward(const Tensor& input) -> Tensor`: validates `!input.empty()` and `input.rank() >= 2`, projects via `flatten_last_dim()` O(1) (materializing `.contiguous()` if non-contiguous), shifts each row by its maximum value to avoid overflow, normalizes exponentials along the last axis so each slice sums to `1.0f`, caches `P` when `is_grad_enabled()`, and returns `P` with `input.shape()`.
  - `Softmax::backward(const Tensor& grad_output) -> Tensor`: validates cached state and matching `grad_output.shape()`, then returns the last-axis Jacobian-vector product `dX` restoring the cached logical shape.
  - `LogSoftmax::forward(const Tensor& input) -> Tensor`: validates `!input.empty()` and `input.rank() >= 2`, computes max-shifted log-probabilities along the last axis via `flatten_last_dim()`, caches `Y` when `is_grad_enabled()`, and returns `Y` with `input.shape()`.
  - `LogSoftmax::backward(const Tensor& grad_output) -> Tensor`: validates cached state and matching `grad_output.shape()`, then returns the last-axis Jacobian-vector product `dX` restoring the cached logical shape.

## 3. Tensor / Matrix Shapes & Memory Layout
- All runtime tensors use Row-Major `ai::Tensor` (32-bit float, ranks `2..8`), ensuring each class-axis vector of length `C` is contiguous in memory for cache-local reductions.
- **Input (`X`) / Output (`P` or `Y`) / Gradients (`dY`, `dX`):** `(d_0, ..., d_{k-2}, C)` where `k >= 2`, all dimensions `>= 1`, projected O(1) to `(N_leading, C)`.
- **Dynamic shape adaptation:** Consecutive `forward()` calls may change leading dimensions, rank (`>= 2`), or `C` arbitrarily; each successful `forward()` updates `cached_output_` (reusing buffer capacity when exclusive owner).
- **Cache & ownership lifetimes:** Both `Softmax` and `LogSoftmax` own `cached_output_` (`ai::Tensor`, empty prior to first `forward()`) by value.

## 4. Mathematical Formulation & Numerical Invariants
All operations are vectorized across rows and columns using Eigen matrix/array expressions with zero per-sample loops.

- **`Softmax`:**
  - Forward (row $i$, column $j$): let $m_i = \max_{k} X_{i,k}$ and $Z_{i,j} = X_{i,j} - m_i \le 0$. Then:
    $$P_{i,j} = \frac{\exp(Z_{i,j})}{\sum_{k=0}^{C-1} \exp(Z_{i,k})}$$
  - Backward: given upstream gradient $dY \in \mathbb{R}^{B \times C}$ and cached $P \in \mathbb{R}^{B \times C}$:
    $$dX_{i,j} = P_{i,j} \left(dY_{i,j} - \sum_{k=0}^{C-1} dY_{i,k} P_{i,k}\right)$$
- **`LogSoftmax`:**
  - Forward (row $i$, column $j$): let $m_i = \max_{k} X_{i,k}$ and $Z_{i,j} = X_{i,j} - m_i \le 0$. Then:
    $$Y_{i,j} = Z_{i,j} - \log\left(\sum_{k=0}^{C-1} \exp(Z_{i,k})\right)$$
  - Backward: given upstream gradient $dY \in \mathbb{R}^{B \times C}$ and cached $Y \in \mathbb{R}^{B \times C}$:
    $$dX_{i,j} = dY_{i,j} - \exp(Y_{i,j}) \sum_{k=0}^{C-1} dY_{i,k}$$
- **Numerical invariants & `NaN` / `±Inf` policy:**
  - Because $Z_{i,j} \le 0$ and at least one entry per row equals $0$ for finite inputs, every $\exp(Z_{i,j}) \in (0, 1]$ and $\sum_k \exp(Z_{i,k}) \in [1, C]$, preventing exponential overflow and division-by-zero / `log(0)`.
  - Row sums of `Softmax(X)` and `exp(LogSoftmax(X))` equal `1.0f` within floating-point precision, and every entry of `LogSoftmax(X)` is `<= 0.0f`.
  - Both layers satisfy row-wise shift invariance: adding any finite constant $c$ (including large magnitudes such as $+10^4$ or $-10^4$) to a row leaves `Softmax(X)` and `LogSoftmax(X)` invariant up to float32 representation precision, without `NaN` or `Inf`.
  - For $C = 1$, `Softmax` yields `1.0f`, `LogSoftmax` yields `0.0f`, and `backward()` yields `0.0f` for both.
  - `forward()` and `backward()` do not perform full-matrix `std::isfinite` validation scans on hot paths. Row-wise max reduction propagates `NaN` deterministically per row (via row-wise `isNaN().any()` masking on `row_max`) so any `NaN` entry in a row deterministically propagates `NaN` across that row while keeping non-`NaN` rows unaffected. Rows containing `+Inf` (or all `-Inf`) yield `NaN` in `Softmax` and `LogSoftmax` due to IEEE-754 `(±Inf) - (±Inf)` during max-shift; `NaN` upstream gradients propagate as `NaN` in `backward()`.

## 5. Error Handling & Edge Cases
- **Empty or under-ranked inputs in `forward()`:** Throws `std::invalid_argument` if `input.empty()` or `input.rank() < 2`. On failure, any previously cached output remains intact (or empty if no prior `forward()` succeeded).
- **`backward()` before `forward()`:** Throws `std::logic_error` if called before any successful `forward()` call.
- **Shape mismatch in `backward()`:** Throws `std::invalid_argument` if `grad_output.shape()` does not match the logical `TensorShape` of the most recent successful `forward()` call (including empty tensors).

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_softmax.cpp`, registered in `tests/CMakeLists.txt` as `softmax`):**
  - Compile-time `static_assert` checks confirming `ai::Module` inheritance and deleted copy/move semantics for `Softmax` and `LogSoftmax`, plus empty `parameters()` and `zero_grad()` via `std::unique_ptr<ai::Module>`.
  - Exact analytical value and last-axis sum checks (`sum(Softmax) == 1.0f`, `sum(exp(LogSoftmax)) == 1.0f`, `LogSoftmax == log(Softmax)`) for `C = 1`, `B = 1`, `B > 1`, and 3D `(B, T, C)` tensors.
  - Row-wise constant-shift invariance and extreme-value stability checks with large positive/negative shifts (`1e4f`, `-1e4f`) and mixed extreme spreads without `NaN` or `Inf`, plus explicit `NaN` propagation (isolated to slices containing `NaN`) and `±Inf` behavior checks.
  - Dynamic 2D/3D shape transitions across consecutive `forward()` / `backward()` calls.
  - Error-path tests for empty and rank-1 `forward()` inputs, `backward()` before `forward()` (`std::logic_error`), and `backward()` shape mismatches (`std::invalid_argument`).
- **Finite-difference gradient checks (`tests/grad_check.hpp`):**
  - Central finite differences ($\varepsilon = 10^{-3}$) verifying `dX` on 2D `(B, C)` and 3D `(B, T, C)` inputs (including `C = 1` and `B = 1`) for both `Softmax` and `LogSoftmax`.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
