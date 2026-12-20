# Feature: Structural Module Containers (`ModuleList`, `Sequential`, `Residual`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/sequential.hpp`
- **Target Source:** `core/src/sequential.cpp`
- **Target Tests:** `tests/test_sequential.cpp`

## 1. Overview & Scope
`core/include/ai/sequential.hpp` provides the structural module containers of `ai_core`: `ai::ModuleList` (an indexed, iterable module collection without a fixed forward graph), `ai::Sequential` (ordered feed-forward composition inheriting `ai::Module`), and `ai::Residual` (skip-connection wrapper computing $X + F(X)$ inheriting `ai::Module`). All three enforce exclusive `std::unique_ptr<Module>` ownership, deterministic `Parameter*` deduplication, and recursive `set_training` propagation.

- **In scope (`core/`):**
  - `ai::ModuleList`: non-copyable, non-movable indexed container managing `std::vector<std::unique_ptr<Module>>`, bounds-checked `at()` / unchecked `operator[]`, range iteration, deduplicated `parameters()`, `zero_grad()`, and `set_training()`.
  - `ai::Sequential`: composes `ModuleList` internally to execute ordered `forward` and reverse-order `backward` over `ai::Tensor` of arbitrary shape, tracking `last_output_shape_` under `NoGradGuard` rules.
  - `ai::Residual`: wraps a single `std::unique_ptr<Module>` block $F$, verifies $F(X)$ matches $X$'s shape, computes $Y = X + F(X)$ and $dX = dY + dF(X)$, deduplicates parameters, and propagates training mode.
- **Out of scope:** Arbitrary runtime computation graphs/autograd tapes, dynamic layer removal/reordering after insertion, and model serialization/checkpointing.

## 2. Public API & Contracts
Namespace: `ai` | Types: `class ModuleList final`, `class Sequential : public Module`, `class Residual final : public Module`

- **`ai::ModuleList`:**
  - Does not inherit from `ai::Module` because it intentionally defines no `forward` or `backward` graph.
  - Non-copyable and non-movable (`= delete`), preserving child and `Parameter*` pointer stability.
  - `ModuleList() = default` and `explicit ModuleList(std::vector<std::unique_ptr<Module>> modules)` (validates all pointers non-null atomically before moving into state and syncing `is_training()`).
  - Registration: `add(std::unique_ptr<Module> module)` and `add<ModuleT>(Args&&... args) -> ModuleT&` (constrained by `std::derived_from<ModuleT, Module>`).
  - Inspection & iteration: `size()`, `empty()`, `at(index)` (const/non-const, `std::out_of_range`), `operator[](index)`, and `begin()` / `end()` / `cbegin()` / `cend()` over owned `std::unique_ptr<Module>` entries.
  - Parameter, buffer & mode orchestration: `parameters()` and `buffers()` delegate to `collect_unique_parameters` / `collect_unique_buffers` across child modules in index order; `named_parameters()` and `named_buffers()` join each child index (`"0"`, `"1"`, ...) and local entry name with `.` and deduplicate via `collect_unique_named_parameters` / `collect_unique_named_buffers`; `zero_grad()` resets gradients across unique parameters; `set_training(bool)` and `is_training()` propagate and track mode consistently.
- **`ai::Sequential` (`public Module`):**
  - Internally delegates child storage, registration, indexing, deduplicated `parameters()`, and child `set_training()` synchronization to an owned `ModuleList`.
  - `forward(const Tensor& input) -> Tensor`: requires `!empty()` (`std::logic_error`) and `!input.empty()` (`std::invalid_argument`), runs children `0 .. size() - 1` sequentially, and records `last_output_shape_` only after the entire chain succeeds and `is_grad_enabled()` is true.
  - `backward(const Tensor& grad_output) -> Tensor`: requires `!empty()`, non-empty `last_output_shape_` (`std::logic_error`), and `grad_output.shape() == last_output_shape_` (`std::invalid_argument`); propagates gradients in reverse order `size() - 1 .. 0`.
- **`ai::Residual` (`final : public Module`):**
  - `explicit Residual(std::unique_ptr<Module> block)`: rejects `nullptr` (`std::invalid_argument`) and synchronizes `block->set_training(is_training())`.
  - Accessors: `block() -> Module&` and `block() const -> const Module&` (noexcept).
  - `forward(const Tensor& input) -> Tensor`: validates `!input.empty()`, evaluates `fx = block_->forward(input)`, verifies `fx.shape() == input.shape()` (`std::invalid_argument` if mismatched), records `last_shape_` when `is_grad_enabled()`, and returns element-wise `input + fx`.
  - `backward(const Tensor& grad_output) -> Tensor`: validates prior `forward()` state (`std::logic_error`) and `grad_output.shape() == last_shape_` (`std::invalid_argument`), evaluates `dfx = block_->backward(grad_output)`, verifies `dfx.shape() == last_shape_`, and returns element-wise `grad_output + dfx`.
  - `parameters()` and `buffers()` collect and deduplicate `block_` entries; `named_parameters()` and `named_buffers()` prefix child entries with `block.` and deduplicate; `set_training(bool)` updates `Module::set_training` and propagates to `block_`.

## 3. Tensor / Matrix Shapes & Memory Layout
- All activations and gradients use `ai::Tensor` (32-bit float, Row-Major storage, ranks `1..8`).
- `Sequential` supports arbitrary rank/shape transitions between child modules (e.g., 3D `(B, T, D)` sequences or 4D `(B, C, H, W)` feature maps).
- `Residual` enforces exact shape preservation: $\text{shape}(F(X)) = \text{shape}(X) = \text{shape}(Y)$ and $\text{shape}(dX) = \text{shape}(dY)$.
- **Lifetime invariant:** References returned by `add<ModuleT>()`, `at()`, `operator[]`, and `Residual::block()`, as well as `Parameter*` pointers from `parameters()`, remain valid for the container's lifetime.

## 4. Mathematical Formulation & Numerical Invariants
- **`Sequential` composition:** $Y = (f_{N-1} \circ \dots \circ f_0)(X)$ and reverse chain rule $\frac{\partial L}{\partial X_i} = J_{f_i}^T \frac{\partial L}{\partial X_{i+1}}$.
- **`Residual` identity skip connection:**
  - Forward: $Y = X + F(X)$.
  - Backward: $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} + \frac{\partial L}{\partial Y} \frac{\partial F}{\partial X} = dY + dF(X)$.
- **Vectorized addition (`Residual`):** Element-wise tensor addition executes via `Eigen::Map<Eigen::ArrayXf>` over contiguous buffers without per-sample loops, materializing non-contiguous operands if necessary.
- **Deduplication invariant:** If child modules inside `ModuleList`, `Sequential`, or `Residual` reference the same `Parameter*` multiple times (e.g., tied weights), `parameters()` returns that pointer exactly once at its first appearance index.

## 5. Error Handling & Edge Cases
- Null child pointers in `ModuleList`, `Sequential`, or `Residual` constructors/`add` throw `std::invalid_argument` atomically without modifying container state.
- `at(index)` throws `std::out_of_range` if `index >= size()`.
- `Sequential::forward` / `backward` on an empty container throw `std::logic_error`.
- `Residual::forward` throws `std::invalid_argument` if `input.empty()` or `block_->forward(input).shape() != input.shape()`, keeping `last_shape_` empty/unchanged on failure.
- `backward()` before `forward()` (including when prior `forward()` ran only under `NoGradGuard`) throws `std::logic_error`; mismatched `grad_output.shape()` throws `std::invalid_argument`.
- Child `parameters()` returning `nullptr` throws `std::logic_error`.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_sequential.cpp`, registered as `sequential`):**
  - `static_assert` checks confirming `ModuleList` does not inherit from `Module`, `Sequential` and `Residual` inherit from `Module`, and all three delete copy/move operations.
  - `ModuleList`: construction, `add`, `add<ModuleT>`, `at`, `operator[]`, range iteration, `set_training` propagation, `zero_grad`, and `Parameter*` deduplication preserving first-appearance order.
  - `Sequential`: 2D and 3D `Tensor` pipelines, forward/backward execution order, `NoGradGuard` cache isolation, deduplicated `parameters()`, and all error paths.
  - `Residual`: identity skip-connection math over 2D and 3D `Tensor` inputs, shape-mismatch rejection when $F(X)$ alters dimensions, `NoGradGuard` behavior, `set_training` propagation, `Parameter*` deduplication, and central finite-difference gradient check confirming $\frac{\partial L}{\partial X} = dY + dF(X)$ for $X$ and inner block parameters.
- **Quality gate:** Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
