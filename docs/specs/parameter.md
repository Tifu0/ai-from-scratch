# Feature: Parameter

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/parameter.hpp`
- **Target Source:** `core/src/parameter.cpp`
- **Target Tests:** `tests/test_parameter.cpp`

## 1. Overview & Scope
`ai::Parameter` is the unified trainable state container in `ai_core`. It pairs a value matrix (`data`) with its accumulated gradient matrix (`grad`) of matching dimensions.

- **In scope (`core/`):** Uniform storage and checked gradient accumulation/reset for all `Module` implementations (`Linear`, `Conv2D`, `LayerNorm`, `Embedding`) and external `Optimizer` implementations (`SGD`, `SGDMomentum`, `Adam`).
- **Out of scope:** Optimization state (momentum, Adam moments), weight initialization strategies, and per-batch activation caches.

## 2. Public API & Contracts
Namespace: `ai` | Type: `struct Parameter`

- **Public fields:** `data` and `grad` (`Eigen::MatrixXf`), exposed directly so layers and optimizers operate on Eigen expressions without wrapper overhead.
- **Construction decisions:**
  - Default constructor: creates an empty `0 x 0` parameter.
  - Sized constructor `(rows, cols)`: allocates zero-initialized `data` and `grad` of shape `(rows, cols)`.
  - Initial-data constructor `(initial_data)`: explicit, takes `Eigen::MatrixXf` by value and moves it into `data` (avoiding deep copies for rvalues), allocating matching zero-initialized `grad`.
- **Queries (`const noexcept`):** `rows()`, `cols()`, `size()`, `empty()`, and `shapes_match()`.
- **Gradient operations:**
  - `zero_grad()`: resets `grad` to `0.0f` via `setZero()` in place when `shapes_match()` holds (avoiding heap reallocation); if `grad` dimensions were altered externally, reallocates `grad` to `(data.rows(), data.cols())` zeros.
  - `accumulate_grad(delta)` (templated on `Eigen::MatrixBase<Derived>`): verifies non-empty state, internal shape invariant, and `delta` shape match, then performs `grad += delta` without materializing an intermediate `Eigen::MatrixXf` for expression arguments.
  - `accumulate_grad_noalias(delta)` (templated on `Eigen::MatrixBase<Derived>`): performs the same validations as `accumulate_grad` and executes `grad.noalias() += delta` for non-aliasing matrix products (such as GEMM accumulations) without temporary heap allocations. Precondition: `delta` must not alias `grad`.

## 3. Tensor / Matrix Shapes & Memory Layout
- Both `data` and `grad` use `Eigen::MatrixXf` (32-bit float, column-major default).
- Representative shapes: `(D_out, D_in)` for `Linear` weights, `(1, D_out)` for `Linear` biases, `(1, D)` for normalization scale/shift.
- **Address stability:** Modules own `Parameter` members by value and expose `Parameter*` views to optimizers; owning modules must not be relocated in memory (e.g., stored via `std::unique_ptr<Module>`) while an optimizer holds pointers to their parameters.

## 4. Mathematical Formulation & Numerical Invariants
- **Shape invariant:** `data.rows() == grad.rows()` and `data.cols() == grad.cols()`.
- **Zero-gradient invariant:** `zero_grad()` guarantees `grad(i, j) == 0.0f` before the next backward pass.
- **Additive accumulation:** $\text{grad} \leftarrow \text{grad} + \Delta$.
- **Gradient check:** Not applicable directly to `Parameter` (no differentiable transform); tested on modules that own `Parameter`.

## 5. Error Handling & Edge Cases
- Sized and initial-data constructors throw `std::invalid_argument` if `rows <= 0` or `cols <= 0`.
- `accumulate_grad(delta)` and `accumulate_grad_noalias(delta)` throw:
  - `std::invalid_argument` if `empty()` is `true` or `delta` dimensions differ from `data`.
  - `std::logic_error` if `!shapes_match()` (corrupted internal invariant).

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_parameter.cpp`):** Default construction, sized allocation, move/value construction from initial data, additive accumulation (including Eigen expression arguments and `accumulate_grad_noalias`), `zero_grad()` in-place reset and shape-repair fallback, and all error paths.
- **Quality gate:** Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
