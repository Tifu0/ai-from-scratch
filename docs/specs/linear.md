# Feature: Linear Layer

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/linear.hpp`, `core/include/ai/init.hpp`
- **Target Source:** `core/src/linear.cpp`
- **Target Tests:** `tests/test_linear.cpp`

## 1. Overview & Scope
`ai::Linear` implements a fully connected affine transformation layer in `ai_core`, inheriting from `ai::Module`. It maps batched input feature matrices to output feature matrices via a learnable weight matrix and an optional bias row vector.

- **In scope (`core/`):** Batched vectorized affine `forward` and `backward` passes over `Eigen::MatrixXf`, deterministic `He` and `Xavier` weight initialization with an explicit RNG seed, zero-initialized optional bias, `Parameter` exposure (`weight_` and optional `bias_`), and shape/state validation.
- **Out of scope:** Non-linear activations (`ReLU`, `GELU`, `Softmax`), parameter update rules (handled externally by `Optimizer`), regularization/dropout, and reshaping higher-rank tensors outside 2D `(B, D_in)` matrices.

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
  - `forward(const Eigen::MatrixXf& input) -> Eigen::MatrixXf`: validates `input` shape `(B, D_in)`, stores `input` in `cached_input_`, and returns the batched affine output `Y` of shape `(B, D_out)`.
  - `backward(const Eigen::MatrixXf& grad_output) -> Eigen::MatrixXf`: validates that a prior `forward` call cached `input`, that `grad_output` matches `(B, D_out)`, and atomically pre-validates both `weight_` and (when `use_bias` is `true`) `bias_` parameter invariants before mutating any gradient; then accumulates `dW` directly into `weight_.grad` and (when `use_bias` is `true`) `db` directly into `bias_.grad` via `Parameter::accumulate_grad_noalias` without temporary matrix allocations, and returns `dX` of shape `(B, D_in)`.
  - `parameters() -> std::vector<Parameter*>`: returns `{&weight_, &bias_}` when `has_bias()` is `true`, or `{&weight_}` when `has_bias()` is `false`.
- **Const inspection getters (`const noexcept`):**
  - `in_features() -> Eigen::Index`: returns `D_in`.
  - `out_features() -> Eigen::Index`: returns `D_out`.
  - `has_bias() -> bool`: returns whether the bias parameter is enabled.
  - `weight() -> const Parameter&`: returns a const reference to `weight_`.
  - `bias() -> const Parameter&`: returns a const reference to `bias_` (which is an empty `0 x 0` `Parameter` when `has_bias()` is `false`).

## 3. Tensor / Matrix Shapes & Memory Layout
- All runtime tensors use `Eigen::MatrixXf` (32-bit float, column-major default).
- **Input (`X`):** `(B, D_in)` where `B >= 1` is the mini-batch size and `D_in == in_features()`.
- **Output (`Y`):** `(B, D_out)` where `D_out == out_features()`.
- **Weight (`weight_` / `W`):** `Parameter` of shape `(D_out, D_in)` (`data` and `grad`).
- **Bias (`bias_` / `b`):** `Parameter` of shape `(1, D_out)` when `use_bias == true`, or default-constructed empty `(0, 0)` `Parameter` when `use_bias == false`.
- **Upstream gradient (`grad_output` / `dY`):** `(B, D_out)` matching the batch size `B` of the most recent `forward()` call.
- **Input gradient (`dX`):** `(B, D_in)` returned by `backward()`.
- **Cache & ownership lifetimes:** `Linear` owns `weight_`, `bias_`, and `cached_input_` (`(B, D_in)`) by value. Non-owning `Parameter*` pointers returned by `parameters()` remain valid for the lifetime of the `Linear` instance.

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
- **Empty batch in `forward`:** Throws `std::invalid_argument` if `input.rows() == 0`.
- **Input feature mismatch in `forward`:** Throws `std::invalid_argument` if `input.cols() != in_features()`.
- **`backward` before `forward`:** Throws `std::logic_error` if `cached_input_` is empty (no prior successful `forward()` call).
- **Gradient shape mismatch in `backward`:** Throws `std::invalid_argument` if `grad_output.rows() != cached_input_.rows()` or `grad_output.cols() != out_features()` (including empty `grad_output`).
- **Corrupted parameter invariants in `backward` (atomic failure):** Throws `std::logic_error` before modifying `weight_.grad` or `bias_.grad` if either `weight_` or (when `use_bias == true`) `bias_` is empty, fails `shapes_match()`, or no longer matches its expected `(D_out, D_in)` / `(1, D_out)` dimensions, leaving all gradients intact.
- **Bias disabled (`use_bias == false`):** `bias_` remains empty `(0, 0)`, `parameters()` returns `{&weight_}`, `forward()` skips bias addition, and `backward()` skips bias gradient accumulation.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_linear.cpp`, registered in `tests/CMakeLists.txt`):**
  - Construction, getters (`in_features()`, `out_features()`, `has_bias()`, `weight()`, `bias()`), and `parameters()` membership with `use_bias = true` and `use_bias = false`.
  - RNG determinism (same seed matches bitwise; different seeds differ), zero-initialized bias, and empirical variance sanity checks for both `InitStrategy::He` and `InitStrategy::Xavier`.
  - Analytical `forward` outputs for single-sample and multi-sample batches (`B > 1`), with and without bias, and consecutive calls with differing batch sizes.
  - Analytical `backward` outputs (`dX`), `weight_.grad`, `bias_.grad`, multi-step gradient accumulation across consecutive `backward()` calls, and `zero_grad()` reset.
  - Error paths: `in_features <= 0`, `out_features <= 0`, invalid `InitStrategy`, empty batch `forward`, wrong `input.cols()`, `backward()` before `forward()`, mismatched `grad_output` rows or columns, and atomic gradient preservation when `weight_` or `bias_` shapes are externally corrupted prior to `backward()`.
- **Finite-difference gradient checks:**
  - Evaluate scalar objective $L(X, W, b) = \sum_{i,j} Y_{i,j} U_{i,j}$ with fixed non-uniform upstream matrix $U$ (so `dY = U`) across both `use_bias = true` and `use_bias = false`.
  - Perturb every entry of `X`, `W`, and `b` using central finite differences ($\varepsilon = 10^{-3}$) and assert agreement between analytic and numerical gradients within relative tolerance `1e-3` and absolute tolerance `1e-4` (32-bit float precision).
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
