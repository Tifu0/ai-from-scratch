# Feature: Core Activation Modules

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/activations.hpp`
- **Target Source:** `core/src/activations.cpp`
- **Target Tests:** `tests/test_activations.cpp`

## 1. Overview & Scope
`ai_core` provides four batched, parameterless element-wise activation modules inheriting from `ai::Module`: `ReLU`, `Sigmoid`, `Tanh`, and `Identity`. These modules migrate and vectorize the hidden/output activation primitives from the reference `Neural_Network_(MLP)` design into the `ai::Module` abstraction so they compose uniformly in sequential pipelines and dynamic activation selectors.

- **In scope (`core/`):** Batched vectorized `forward` and `backward` passes over 2D `Eigen::MatrixXf` inputs for `ReLU`, `Sigmoid`, `Tanh`, and `Identity`; internal state caching for backpropagation; dynamic `(B, D)` shape flexibility across consecutive `forward()` calls; and input/state validation.
- **Out of scope:** Trainable parameters (`parameters()` remains empty via `ai::Module`), output probability/loss activations (`Softmax`, `LogSoftmax`), parameterized activations (`LeakyReLU`, `ELU`, `GELU`), and optimizer logic.

## 2. Public API & Contracts
Namespace: `ai` | Types: `class ReLU : public Module`, `class Sigmoid : public Module`, `class Tanh : public Module`, `class Identity : public Module`

- **Lifecycle & ownership semantics:**
  - All four classes are default-constructible and inherit non-copyable, non-movable semantics from `ai::Module`.
  - None of the activation classes own trainable `Parameter` instances; `parameters()` returns an empty `std::vector<Parameter*>` and `zero_grad()` is a safe no-op.
- **Overridden `Module` interface (common to all four classes):**
  - `forward(const Eigen::MatrixXf& input) -> Eigen::MatrixXf`: validates that `input` has `rows() >= 1` and `cols() >= 1`, updates internal cached state for backpropagation, and returns the element-wise transformed matrix of identical shape `(B, D)`.
  - `backward(const Eigen::MatrixXf& grad_output) -> Eigen::MatrixXf`: validates that a prior `forward()` call has cached state and that `grad_output` matches the shape `(B, D)` of the most recent `forward()` call, then returns the input gradient `dX` of shape `(B, D)`.
- **Per-class behavior:**
  - `ReLU`: computes element-wise rectified linear activation and caches `input` (or its positive mask) for `backward`.
  - `Sigmoid`: computes numerically stable element-wise logistic sigmoid and caches the forward output `y` for `backward`.
  - `Tanh`: computes element-wise hyperbolic tangent and caches the forward output `y` for `backward`.
  - `Identity`: returns a copy of `input` in `forward`, records `(B, D)` dimensions for state/shape validation, and returns `grad_output` unchanged in `backward` (functional equivalent of `ActivationType::Linear`).

## 3. Tensor / Matrix Shapes & Memory Layout
- All runtime tensors use `Eigen::MatrixXf` (32-bit float, column-major default).
- **Input (`X`):** `(B, D)` where `B >= 1` is the mini-batch size and `D >= 1` is the feature dimension.
- **Output (`Y`):** `(B, D)` matching the exact input dimensions.
- **Upstream gradient (`grad_output` / `dY`):** `(B, D)` matching the most recent `forward()` dimensions.
- **Input gradient (`dX`):** `(B, D)` returned by `backward()`.
- **Dynamic shape adaptation:** Consecutive `forward()` calls may change `B`, `D`, or both freely (provided `B >= 1` and `D >= 1`); each `forward()` overwrites the cached state to match the new `(B, D)`.
- **Cache & ownership lifetimes:**
  - `ReLU` owns a cached `Eigen::MatrixXf` of shape `(B, D)` (empty prior to the first `forward()`).
  - `Sigmoid` and `Tanh` each own a cached output `Eigen::MatrixXf` of shape `(B, D)` (empty prior to the first `forward()`).
  - `Identity` stores only the cached row and column counts (`0, 0` prior to the first `forward()`), avoiding redundant matrix allocation.

## 4. Mathematical Formulation & Numerical Invariants
All operations are fully vectorized over `(B, D)` matrices using Eigen array expressions, with zero per-sample loops.

- **`ReLU`:**
  - Forward: $Y_{i,j} = \max(0, X_{i,j})$
  - Backward: $dX_{i,j} = dY_{i,j} \cdot \mathbb{I}(X_{i,j} > 0)$ (subgradient is $0$ at $X_{i,j} = 0$).
- **`Sigmoid`:**
  - Forward (branch-stabilized): for $X_{i,j} \ge 0$, $Y_{i,j} = \frac{1}{1 + \exp(-X_{i,j})}$; for $X_{i,j} < 0$, $Y_{i,j} = \frac{\exp(X_{i,j})}{1 + \exp(X_{i,j})}$. Equivalently computed using $\exp(-|X_{i,j}|) \in (0, 1]$ so no intermediate exponential ever overflows in scalar or SIMD lanes.
  - Backward: $dX_{i,j} = dY_{i,j} \cdot Y_{i,j} \cdot (1 - Y_{i,j})$ using cached $Y$.
- **`Tanh`:**
  - Forward: $Y_{i,j} = \tanh(X_{i,j})$
  - Backward: $dX_{i,j} = dY_{i,j} \cdot (1 - Y_{i,j}^2)$ using cached $Y$.
- **`Identity`:**
  - Forward: $Y = X$
  - Backward: $dX = dY$
- **Numerical invariants:**
  - `Sigmoid` produces finite outputs in $[0, 1]$ without `NaN` or `Inf` even for extreme inputs such as `-1000.0f` and `+1000.0f`.
  - `Tanh` produces finite outputs in $[-1, 1]$ without `NaN` or `Inf` for large-magnitude inputs.
  - All four activations are deterministic and side-effect-free on `parameters()`.

## 5. Error Handling & Edge Cases
- **Invalid dimensions in `forward()`:** Throws `std::invalid_argument` if `input.rows() == 0` or `input.cols() == 0`. On failure, previously cached state is left unmodified (or remains uninitialized if no prior `forward()` succeeded).
- **`backward()` before `forward()`:** Throws `std::logic_error` if called before any successful `forward()` call.
- **Shape mismatch in `backward()`:** Throws `std::invalid_argument` if `grad_output.rows()` or `grad_output.cols()` does not match the `(B, D)` shape of the most recent successful `forward()` call (including empty `grad_output` with zero rows or zero columns).
- **`ReLU` non-differentiable point at `0`:** Analytic derivative uses strict `x > 0` (`0` at `x == 0`); finite-difference gradient tests avoid `x == 0` within the perturbation radius.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_activations.cpp`, registered in `tests/CMakeLists.txt` as `activations`):**
  - Compile-time `static_assert` checks confirming `ai::Module` inheritance and deleted copy/move semantics for all four classes, plus empty `parameters()` and safe `zero_grad()` via `std::unique_ptr<ai::Module>`.
  - Exact analytical forward and backward value checks for single-sample (`B = 1`) and multi-sample (`B > 1`) batches across `ReLU`, `Sigmoid`, `Tanh`, and `Identity`.
  - Dynamic shape adaptation checks varying both `B` and `D` across consecutive `forward()` / `backward()` calls.
  - Extreme-value numerical stability checks for `Sigmoid` (including `-1000.0f` and `+1000.0f`) verifying finite outputs and finite gradients without `NaN` or `Inf`.
  - Error-path checks for empty `forward()` inputs (`0 x D`, `B x 0`, `0 x 0`), `backward()` before `forward()` (`std::logic_error`), and `backward()` shape mismatches (`std::invalid_argument`).
- **Finite-difference gradient checks:**
  - Evaluate scalar objective $L(X) = \sum_{i,j} Y_{i,j} U_{i,j}$ with fixed non-uniform upstream matrix $U$ across all four activations.
  - Perturb each entry of $X$ using central finite differences ($\varepsilon = 10^{-3}$, avoiding $X_{i,j} = 0$ for `ReLU`) and verify agreement with analytic `dX` within relative tolerance `1e-3` and absolute tolerance `1e-4`.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
