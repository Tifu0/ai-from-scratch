# Feature: Core Activation Modules

- **Status:** `In Progress`
- **Target Header:** `core/include/ai/activations.hpp`
- **Target Source:** `core/src/activations.cpp`
- **Target Tests:** `tests/test_activations.cpp`

## 1. Overview & Scope
`ai_core` provides batched, parameterless element-wise activation modules inheriting from `ai::Module`: the base set (`ReLU`, `Sigmoid`, `Tanh`, `Identity`) and the extended set (`LeakyReLU`, `ELU`, `SiLU`, `GELU`). Together they provide uniform differentiable primitives for MLPs, CNNs, and Transformer blocks inside sequential containers or dynamic activation selectors.

- **In scope (`core/`):** Batched vectorized `forward` and `backward` passes over Row-Major `ai::Tensor` inputs of any rank `>= 1` (covering 2D `(B, D)`, 3D `(B, T, D)`, 4D `(B, C, H, W)`), preserving logical shape across output and gradient tensors; hyperparameter validation and inspection getters; buffer-reusing internal state caching; and input/state validation.
- **Out of scope:** Trainable parameters (`parameters()` remains empty via `ai::Module`), output probability/loss activations (`Softmax`, `LogSoftmax`), learnable activations (`PReLU` with trainable slope), and optimizer logic.

## 2. Public API & Contracts
Namespace: `ai` | Types: `enum class GeluApproximation`, `class ReLU`, `class Sigmoid`, `class Tanh`, `class Identity`, `class LeakyReLU`, `class ELU`, `class SiLU`, `class GELU` (all classes inherit publicly from `ai::Module`)

- **Lifecycle & ownership semantics:**
  - All activation classes inherit non-copyable, non-movable semantics from `ai::Module`.
  - None of the activation classes own trainable `Parameter` instances; `parameters()` returns an empty `std::vector<Parameter*>` and `zero_grad()` is a safe no-op.
- **Constructors & hyperparameter getters:**
  - `ReLU()`, `Sigmoid()`, `Tanh()`, `Identity()`, `SiLU()`: default-constructible with no hyperparameters.
  - `LeakyReLU(float negative_slope = 0.01f)`: validates that `negative_slope` is finite and `>= 0.0f`; exposes `negative_slope() const noexcept -> float`.
  - `ELU(float alpha = 1.0f)`: validates that `alpha` is finite and `> 0.0f`; exposes `alpha() const noexcept -> float`.
  - `enum class GeluApproximation { Exact, Tanh }`: selects between the exact `erf`-based formulation and the `tanh` approximation (explicitly typed enum chosen over a raw boolean flag for call-site clarity, consistent with `InitStrategy`).
  - `GELU(GeluApproximation approximation = GeluApproximation::Exact)`: validates the enum value (`Exact` or `Tanh`); exposes `approximation() const noexcept -> GeluApproximation`.
- **Overridden `Module` interface (common to all eight classes):**
  - `forward(const Tensor& input) -> Tensor`: validates `!input.empty()` (rank `>= 1` with positive dimensions), updates internal cached state via buffer-reusing `copy_from` / `resize_in_place` when `is_grad_enabled()` is true (leaving caches untouched under `NoGradGuard`), and returns the element-wise transformed `Tensor` preserving `input.shape()`.
  - `backward(const Tensor& grad_output) -> Tensor`: validates that a prior `forward()` call cached state and that `grad_output.shape()` matches the cached logical shape, then returns the input gradient `dX` preserving that shape.
- **Per-class caching behavior:**
  - `ReLU`, `LeakyReLU`, `GELU`: cache the forward input `X` in a contiguous `Tensor`.
  - `Sigmoid`, `Tanh`, `ELU`: cache the forward output `Y` in a contiguous `Tensor`.
  - `SiLU`: caches the forward input `X` and intermediate `sigmoid(X)` as contiguous `Tensor` buffers.
  - `Identity`: caches only `cached_shape_` (`TensorShape`), avoiding redundant tensor buffer allocation, and returns `input.clone()` so mutating the output never aliases caller input.

## 3. Tensor / Matrix Shapes & Memory Layout
- All runtime tensors use Row-Major `ai::Tensor` (32-bit float, ranks `1..8`), mapped O(1) via `Eigen::Map` over contiguous elements (or materializing `.contiguous()` for non-contiguous views).
- **Input (`X`) / Output (`Y`) / Gradients (`dY`, `dX`):** Any non-empty shape `(d_0, ..., d_{k-1})` with `k >= 1` and all dimensions `>= 1`; output and gradient shapes always equal input shape identically.
- **Dynamic shape adaptation:** Consecutive `forward()` calls may change rank or dimensions freely (provided `!empty()`); each `forward()` reuses existing cache buffer capacity when the element count does not exceed capacity.

## 4. Mathematical Formulation & Numerical Invariants
All operations are fully vectorized over `(B, D)` matrices using Eigen array expressions, with zero per-sample loops.

- **`ReLU`:**
  - Forward: $Y = \max(0, X)$
  - Backward: $dX = dY \odot \mathbb{I}(X > 0)$ (subgradient is $0$ at $X = 0$).
- **`Sigmoid`:**
  - Forward (branch-stabilized): for $X \ge 0$, $\sigma(X) = \frac{1}{1 + \exp(-X)}$; for $X < 0$, $\sigma(X) = \frac{\exp(X)}{1 + \exp(X)}$. Evaluated via $\exp(-|X|) \in (0, 1]$ so no intermediate exponential overflows in scalar or SIMD lanes.
  - Backward: $dX = dY \odot Y \odot (1 - Y)$.
- **`Tanh`:**
  - Forward: $Y = \tanh(X)$
  - Backward: $dX = dY \odot (1 - Y^2)$.
- **`Identity`:**
  - Forward: $Y = X$
  - Backward: $dX = dY$.
- **`LeakyReLU` (parameter $\gamma = \text{negative\_slope} \ge 0$):**
  - Forward: $Y_{i,j} = X_{i,j}$ if $X_{i,j} > 0$, else $\gamma X_{i,j}$.
  - Backward: $dX_{i,j} = dY_{i,j}$ if $X_{i,j} > 0$, else $\gamma dY_{i,j}$.
- **`ELU` (parameter $\alpha > 0$):**
  - Forward: $Y_{i,j} = X_{i,j}$ if $X_{i,j} > 0$, else $\alpha \operatorname{expm1}(\min(X_{i,j}, 0))$. Clamping the exponential argument at $0$ prevents overflow in SIMD lanes for large positive $X$, while evaluating $\exp(X) - 1$ via `expm1` avoids catastrophic cancellation for negative inputs near $0^-$.
  - Backward: since $\alpha > 0$, $X_{i,j} > 0 \iff Y_{i,j} > 0$; thus $dX_{i,j} = dY_{i,j}$ if $Y_{i,j} > 0$, else $dY_{i,j} (Y_{i,j} + \alpha)$.
- **`SiLU` (Swish with $\beta = 1$):**
  - Forward: $S = \sigma(X)$ using the branch-stabilized sigmoid formulation, and $Y = X \odot S$.
  - Backward: $dX = dY \odot (S + X \odot S \odot (1 - S))$.
- **`GELU`:**
  - Exact mode (`GeluApproximation::Exact`):
    - Forward: $Y = \frac{1}{2} X \odot \left(1 + \operatorname{erf}\left(\frac{X}{\sqrt{2}}\right)\right)$.
    - Backward: $dX = dY \odot \left(\frac{1}{2}\left(1 + \operatorname{erf}\left(\frac{X}{\sqrt{2}}\right)\right) + \frac{X}{\sqrt{2\pi}} \odot \exp\left(-\frac{1}{2} X^2\right)\right)$.
  - Tanh approximate mode (`GeluApproximation::Tanh`, with $c = \sqrt{2/\pi}$ and $k = 0.044715$):
    - Forward: $U = c (X + k X^3)$, $T = \tanh(U)$, $Y = \frac{1}{2} X \odot (1 + T)$.
    - Backward: $dX = dY \odot \left(\frac{1}{2}(1 + T) + \frac{1}{2} X \odot (1 - T^2) \odot c (1 + 3 k X^2)\right)$, guarding the saturation regime $1 - T^2 = 0$ (such as $|X| \ge 10^{20}$ where $X^2$ overflows to $+\infty$) so the second term evaluates to $0$ rather than $0 \cdot \infty = \text{NaN}$.
- **Numerical invariants & `NaN` / `±Inf` policy:**
  - `Sigmoid`, `Tanh`, `ELU`, `SiLU`, and both `GELU` modes produce finite outputs and finite gradients without `NaN` or `Inf` for extreme finite inputs such as `-1000.0f` and `+1000.0f`; `GELU(Tanh)::backward` additionally produces finite gradients (`0` for negative extreme inputs, `1` for positive extreme inputs, scaled by `dY`) at extreme finite magnitudes such as `±1e20f` and `±1e30f`.
  - `forward()` and `backward()` assume finite runtime tensors and do not perform full-matrix `std::isfinite` / `isNaN` validation scans on hot paths.
  - On `NaN` inputs or upstream gradients, IEEE-754 `NaN` propagation applies consistently across all eight activations (comparison masks preserve `NaN` rather than silently clamping `NaN` to `0`; `Identity::backward` equals `dY`, so `NaN` in `X` propagates to `Y` in `forward()` and `NaN` in `dY` propagates to `dX` in `backward()`).
  - On `±Inf` inputs, bounded/piecewise activations follow their IEEE-754 limits (`Sigmoid` saturates to `1`/`0`, `Tanh` to `±1`, `ELU` to `+Inf`/`-alpha`, `ReLU` to `+Inf`/`0`), whereas unbounded products `SiLU(-Inf)` and `GELU(-Inf)` yield `NaN` via IEEE-754 `(-Inf) * 0`.
  - All activations are deterministic and leave `parameters()` empty.

## 5. Error Handling & Edge Cases
- **Invalid constructor hyperparameters:**
  - `LeakyReLU`: throws `std::invalid_argument` if `negative_slope < 0.0f` or `!std::isfinite(negative_slope)` (`NaN`, `+Inf`, `-Inf`).
  - `ELU`: throws `std::invalid_argument` if `alpha <= 0.0f` or `!std::isfinite(alpha)` (`0.0f`, negative, `NaN`, `+Inf`, `-Inf`).
  - `GELU`: throws `std::invalid_argument` if `approximation` is not `GeluApproximation::Exact` or `GeluApproximation::Tanh`.
- **Invalid dimensions in `forward()`:** Throws `std::invalid_argument` if `input.empty()` (rank 0 or any dimension equals `0`). On failure, previously cached state is left unmodified (or remains uninitialized if no prior `forward()` succeeded).
- **`backward()` before `forward()`:** Throws `std::logic_error` if called before any successful `forward()` call.
- **Shape mismatch in `backward()`:** Throws `std::invalid_argument` if `grad_output.shape()` does not match the logical `TensorShape` of the most recent successful `forward()` call (including empty tensors).
- **Non-differentiable point at `0` (`ReLU`, `LeakyReLU`, and `ELU` for $\alpha \neq 1$):** Analytic derivative uses strict `x > 0` (`0` for `ReLU`, `negative_slope` for `LeakyReLU`, and `alpha` for `ELU` at `x == 0`); finite-difference gradient checks avoid `x == 0` within the perturbation radius when a slope discontinuity exists (`ReLU`, `LeakyReLU`, and `ELU` with $\alpha \neq 1$).

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_activations.cpp`, registered in `tests/CMakeLists.txt` as `activations`):**
  - Compile-time `static_assert` checks confirming `ai::Module` inheritance and deleted copy/move semantics for all eight classes, plus empty `parameters()` and safe `zero_grad()` via `std::unique_ptr<ai::Module>`.
  - Constructor validation and getter checks for `LeakyReLU`, `ELU`, and `GELU` (defaults, valid custom values, and invalid/non-finite arguments throwing `std::invalid_argument`).
  - Exact analytical forward and backward value checks for single-sample (`B = 1`) and multi-sample (`B > 1`) batches across all eight activations (including both `GELU` modes).
  - Dynamic shape and rank adaptation checks varying dimensions and rank (`2D`, `3D`, `4D`) across consecutive `forward()` / `backward()` calls (including non-contiguous inputs).
  - Extreme-value numerical stability checks (`-1000.0f` and `+1000.0f`) for `Sigmoid`, `ELU`, `SiLU`, and both `GELU` modes verifying finite outputs and finite gradients without `NaN` or `Inf`, `ELU::forward` near `0^-` (e.g., `-1e-8f`) verified against `double` `std::expm1`, `GELU(Tanh)::backward` at `±1e20f` and `±1e30f` verifying finite `0`/`1` gradients without `0 * Inf` `NaN`, and explicit `NaN` / `±Inf` propagation checks.
  - Error-path checks for empty `forward()` inputs (`0 x D`, `B x 0`, `0 x 0`), `backward()` before `forward()` (`std::logic_error`), and `backward()` shape mismatches (`std::invalid_argument`).
- **Finite-difference gradient checks:**
  - Evaluate scalar objective $L(X) = \sum_{i,j} Y_{i,j} U_{i,j}$ with fixed non-uniform upstream matrix $U$ across all eight activations (and both `GELU` modes).
  - Perturb each entry of $X$ using central finite differences ($\varepsilon = 10^{-3}$, avoiding $X_{i,j} = 0$ for `ReLU`, `LeakyReLU`, and `ELU` with $\alpha \neq 1$) and verify agreement with analytic `dX` within relative tolerance `1e-3` and absolute tolerance `1e-4`.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
