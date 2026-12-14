# Feature: Linear Layer

- **Status:** `In Progress`
- **Target Header:** `core/include/ai/linear.hpp`, `core/include/ai/init.hpp`
- **Target Source:** `core/src/linear.cpp`
- **Target Tests:** `tests/test_linear.cpp`

## 1. Overview & Scope
`ai::Linear` implements a fully connected affine transformation layer in `ai_core`, inheriting from `ai::Module`. It maps arbitrary rank `>= 2` N-D input tensors `(d_0, ..., d_{k-2}, D_in)` to `(d_0, ..., d_{k-2}, D_out)` via O(1) `flatten_last_dim()` projection, a learnable weight matrix, and an optional 1D bias vector.

- **In scope (`core/`):** Batched vectorized affine `forward` and `backward` passes over `ai::Tensor` of any rank `>= 2`, deterministic `He` and `Xavier` weight initialization with an explicit RNG seed, zero-initialized optional 1D bias, `Parameter` exposure (`weight_` and optional `bias_`), and shape/state validation.
- **Out of scope:** Non-linear activations (`ReLU`, `GELU`, `Softmax`), parameter update rules (handled externally by `Optimizer`), regularization/dropout, and rank-1 unbatched vectors.

## 2. Public API & Contracts
Namespace: `ai` | Types: `enum class InitStrategy`, `class Linear : public Module`

- **Initialization strategy enum (`InitStrategy` in `core/include/ai/init.hpp`, re-exported by `core/include/ai/linear.hpp`):**
  - `He`: Kaiming normal initialization scaled for ReLU-family activations.
  - `Xavier`: Glorot normal initialization scaled for linear, tanh, or sigmoid activations.
- **Constructor:**
  - `Linear(Eigen::Index in_features, Eigen::Index out_features, InitStrategy init_strategy, std::uint32_t seed, bool use_bias = true)`: validates dimensions, allocates `weight_` and (when `use_bias` is `true`) `bias_`, initializes weights deterministically from `std::mt19937(seed)`, and zero-initializes `bias_` when enabled.
- **Lifecycle:**
  - Inherits non-copyable, non-movable semantics from `ai::Module`, preserving stable addresses for `weight_` and `bias_` across external optimizers.
- **Overridden `Module` interface:**
  - `forward(const Tensor& input) -> Tensor`: validates `!input.empty()`, `input.rank() >= 2`, and `input.dim(rank - 1) == in_features_`, projects contiguous input via `flatten_last_dim()` O(1) (materializing `.contiguous()` only if non-contiguous), caches contiguous input in `cached_input_` via reusable `copy_from` when `is_grad_enabled()`, and returns the affine output `Y` with the leading logical dimensions preserved and last dimension `out_features_`.
  - `backward(const Tensor& grad_output) -> Tensor`: validates that a prior `forward()` call cached `cached_input_`, that `grad_output` matches the forward output shape, and atomically pre-validates both `weight_` and (when `use_bias` is `true`) `bias_` parameter invariants before mutating any gradient; then projects `grad_output` and `cached_input_` via `flatten_last_dim()`, accumulates `dW` directly into `weight_.grad` and (when `use_bias` is `true`) `db` directly into `bias_.grad` via `.noalias()` without temporary heap matrix allocations, and returns `dX` matching `cached_input_.shape()`.
  - `parameters() -> std::vector<Parameter*>`: returns `{&weight_, &bias_}` when `has_bias()` is `true`, or `{&weight_}` when `has_bias()` is `false`.
- **Const inspection getters (`const noexcept`):**
  - `in_features() -> Eigen::Index`: returns `D_in`.
  - `out_features() -> Eigen::Index`: returns `D_out`.
  - `has_bias() -> bool`: returns whether the bias parameter is enabled.
  - `weight() -> const Parameter&`: returns a const reference to `weight_`.
  - `bias() -> const Parameter&`: returns a const reference to `bias_` (which is an empty rank-0 `Parameter` when `has_bias()` is `false`).

## 3. Tensor / Matrix Shapes & Memory Layout
- All runtime activations and parameters use Row-Major `ai::Tensor` (`Eigen::Map<RowMajorMatrixXf>` for O(1) GEMM views).
- **Input (`X`):** `(d_0, ..., d_{k-2}, D_in)` with `k >= 2`, all dimensions `>= 1`, and `D_in == in_features()`, projected O(1) to `(N_leading, D_in)` where `N_leading = prod_{a=0}^{k-2} d_a`.
- **Output (`Y`):** `(d_0, ..., d_{k-2}, D_out)` where `D_out == out_features()`.
- **Weight (`weight_` / `W`):** `Parameter` of shape `(D_out, D_in)` (`data` and `grad`).
- **Bias (`bias_` / `b`):** `Parameter` of 1D shape `(D_out)` when `use_bias == true`, or default-constructed empty `Parameter` when `use_bias == false`.
- **Upstream gradient (`grad_output` / `dY`):** `(d_0, ..., d_{k-2}, D_out)` matching the most recent `forward()` output shape.
- **Input gradient (`dX`):** `(d_0, ..., d_{k-2}, D_in)` returned by `backward()`.
- **Cache & ownership lifetimes:** `Linear` owns `weight_`, `bias_`, and `cached_input_` by value (`cached_input_` reuses buffer capacity across calls via `copy_from` without reallocating when size does not grow). Non-owning `Parameter*` pointers returned by `parameters()` remain valid for the lifetime of the `Linear` instance.

## 4. Mathematical Formulation & Numerical Invariants
- **Forward pass (vectorized across mini-batch `B`, no per-sample loops):**
  - Without bias: $Y = X W^T$
  - With bias: $Y = X W^T + \mathbf{1}_B b$, evaluated via Eigen rowwise vector addition of `b.row(0)` to each row of $X W^T$.
- **Backward pass (vectorized across mini-batch `B`, no per-sample loops):**
  - Given $dY \in \mathbb{R}^{B \times D_{\text{out}}}$ and cached $X \in \mathbb{R}^{B \times D_{\text{in}}}$:
  - Weight gradient: $dW = dY^T X \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$, accumulated directly into `weight_.grad` via `weight_.accumulate_grad_noalias(...)` without temporary heap matrix allocation.
  - Bias gradient (when `has_bias()` is `true`): $db = \mathbf{1}_B^T dY = \text{colwise\_sum}(dY) \in \mathbb{R}^{1 \times D_{\text{out}}}$, accumulated directly into `bias_.grad` via `bias_.accumulate_grad_noalias(...)` without temporary heap matrix allocation.
  - Input gradient: $dX = dY W \in \mathbb{R}^{B \times D_{\text{in}}}$, returned to the caller.
  - **Batch-averaging convention:** `Linear` computes unscaled sums across the batch in `dW` and `db`; any $1/B$ loss normalization is carried inside `dY` from the upstream loss module.
- **Initialization & RNG:**
  - Driven exclusively by `std::mt19937` seeded with the explicit constructor `seed` and sampled with `std::normal_distribution<float>(0.0f, sigma)` in deterministic `(row, col)` traversal order.
  - `InitStrategy::He`: $\sigma = \sqrt{2.0 / D_{\text{in}}}$.
  - `InitStrategy::Xavier`: $\sigma = \sqrt{2.0 / (D_{\text{in}} + D_{\text{out}})}$.
  - Bias values (`bias_.data`) are initialized deterministically to `0.0f` when `use_bias` is `true`.
- **Numerical invariants:**
  - Identical `(in_features, out_features, init_strategy, seed, use_bias)` tuples produce identical initial parameters on the same platform/standard library.
  - Repeated `backward()` calls without `zero_grad()` additively accumulate `weight_.grad` and `bias_.grad` while preserving `Parameter::shapes_match()`.
  - Consecutive `forward()` calls may vary batch size `B >= 1`; `cached_input_` updates to the latest `(B, D_in)` batch.

## 5. Error Handling & Edge Cases
- **Invalid constructor dimensions:** Throws `std::invalid_argument` if `in_features <= 0` or `out_features <= 0`.
- **Invalid initialization strategy:** Throws `std::invalid_argument` if `init_strategy` is not a supported `InitStrategy` enumerator (`He` or `Xavier`).
- **Empty or under-ranked input in `forward`:** Throws `std::invalid_argument` if `input.empty()` or `input.rank() < 2`.
- **Input feature mismatch in `forward`:** Throws `std::invalid_argument` if `input.dim(input.rank() - 1) != in_features()`.
- **`backward` before `forward`:** Throws `std::logic_error` if `cached_input_` is empty (no prior successful `forward()` call).
- **Gradient shape mismatch in `backward`:** Throws `std::invalid_argument` if `grad_output.shape()` differs from `(leading_dims..., out_features())` (including empty `grad_output`).
- **Corrupted parameter invariants in `backward` (atomic failure):** Throws `std::logic_error` before modifying `weight_.grad` or `bias_.grad` if either `weight_` or (when `use_bias == true`) `bias_` is empty, fails `shapes_match()`, is non-contiguous, or no longer matches its expected `(D_out, D_in)` / `(D_out)` shape, leaving all gradients intact.
- **Bias disabled (`use_bias == false`):** `bias_` remains empty, `parameters()` returns `{&weight_}`, `forward()` skips bias addition, and `backward()` skips bias gradient accumulation.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_linear.cpp`, registered in `tests/CMakeLists.txt`):**
  - Construction, getters (`in_features()`, `out_features()`, `has_bias()`, `weight()`, `bias()`), and `parameters()` membership with `use_bias = true` and `use_bias = false`.
  - RNG determinism (same seed matches bitwise; different seeds differ), zero-initialized bias, and empirical variance sanity checks for both `InitStrategy::He` and `InitStrategy::Xavier`.
  - Analytical `forward` and `backward` outputs for 2D `(B, D_in)`, 3D `(B, T, D_in)`, and 4D `(B, H, T, D_in)` inputs (including non-contiguous permuted inputs), with and without bias, and consecutive calls with differing shapes.
  - Analytical `backward` outputs (`dX`), `weight_.grad`, `bias_.grad`, multi-step gradient accumulation across consecutive `backward()` calls, and `zero_grad()` reset.
  - Error paths: `in_features <= 0`, `out_features <= 0`, invalid `InitStrategy`, empty or rank-1 input `forward`, wrong trailing feature dimension, `backward()` before `forward()`, mismatched `grad_output` shape, and atomic gradient preservation when `weight_` or `bias_` shapes are externally corrupted prior to `backward()`.
- **Finite-difference gradient checks (`tests/grad_check.hpp`):**
  - Evaluate scalar objective $L(X, W, b) = \sum U \odot Y$ with fixed non-uniform upstream tensor $U$ across 2D and 3D `(B, T, D)` inputs, both `use_bias = true` and `use_bias = false`, verifying `X`, `W`, and `b` via central finite differences ($\varepsilon = 10^{-3}$).
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
