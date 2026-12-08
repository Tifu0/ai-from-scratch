# Feature: Sequential Container

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/sequential.hpp`
- **Target Source:** `core/src/sequential.cpp`
- **Target Tests:** `tests/test_sequential.cpp`

## 1. Overview & Scope
`ai::Sequential` is a composite `ai::Module` container in `ai_core` that owns an ordered sequence of child modules and executes them as a single feed-forward pipeline. It composes layers, activations, normalization modules, and nested `Sequential` blocks into a unified `Module` interface for batched forward propagation, reverse-order backpropagation, parameter aggregation, and training/evaluation mode propagation.

- **In scope (`core/`):** Exclusive polymorphic ownership of child `Module` instances, in-place typed child construction, bounds-checked and unchecked layer inspection, ordered forward chaining and reverse backward propagation over `Eigen::MatrixXf`, ordered `Parameter*` aggregation, and recursive `set_training` propagation.
- **Out of scope:** Residual/skip connections, branching/DAG topologies, optimizer state or parameter updates, serialization/checkpointing, and dynamic layer removal or reordering after insertion.

## 2. Public API & Contracts
Namespace: `ai` | Type: `class Sequential : public Module`

- **Ownership & lifecycle semantics:**
  - Stores child modules exclusively in an internal `std::vector<std::unique_ptr<Module>>`.
  - Inherits deleted copy and move operations from `ai::Module`, guaranteeing pointer stability for all child modules and all `Parameter*` handles exposed to external optimizers.
- **Constructors & module registration:**
  - `Sequential() = default`: constructs an empty container in training mode (`is_training() == true`).
  - `explicit Sequential(std::vector<std::unique_ptr<Module>> layers)`: validates that every element in `layers` is non-null before mutating container state (throwing `std::invalid_argument` if any pointer is `nullptr`), takes ownership of all layers in order, and synchronizes each child's training mode with `is_training()`.
  - `add(std::unique_ptr<Module> module) -> void`: rejects `nullptr` by throwing `std::invalid_argument` without modifying container state, synchronizes `module->set_training(is_training())` with the container's current mode, and appends `module` to the end of the sequence.
  - `add<ModuleT>(Args&&... args) -> ModuleT&` (constrained by `std::derived_from<ModuleT, Module>`): constructs `std::make_unique<ModuleT>(std::forward<Args>(args)...)` in place, delegates registration to `add(std::unique_ptr<Module>)`, and returns a mutable reference to the inserted `ModuleT` for direct inspection without `dynamic_cast`.
- **Safe & direct layer inspection:**
  - `size() const noexcept -> std::size_t`: returns the number of owned child modules.
  - `empty() const noexcept -> bool`: returns `true` when `size() == 0`, `false` otherwise.
  - `at(std::size_t index) -> Module&` and `at(std::size_t index) const -> const Module&`: bounds-checked element access; throws `std::out_of_range` if `index >= size()`.
  - `operator[](std::size_t index) -> Module&` and `operator[](std::size_t index) const -> const Module&`: unchecked direct indexed access assuming `index < size()`.
- **Overridden `Module` interface:**
  - `forward(const Eigen::MatrixXf& input) -> Eigen::MatrixXf`: requires non-empty container and non-empty 2D input (`rows() > 0 && cols() > 0`), sequentially applies each child `forward()` from index `0` to `size() - 1` without redundant container-level matrix copies, and records `(last_output_rows_, last_output_cols_)` only after the entire chain succeeds (providing the basic exception guarantee).
  - `backward(const Eigen::MatrixXf& grad_output) -> Eigen::MatrixXf`: requires non-empty container, a prior completed `forward()` call, and exact shape agreement with `(last_output_rows_, last_output_cols_)`; sequentially propagates `grad_output` in reverse order from index `size() - 1` down to `0` and returns the gradient with respect to the container input.
  - `parameters() -> std::vector<Parameter*>`: collects and concatenates `Parameter*` pointers from children in index order `0 .. size() - 1`, validating that no child returns a `nullptr` entry. Inherited `Module::zero_grad()` clears gradients across all collected parameters.
  - `set_training(bool training) -> void`: updates `Module::set_training(training)` and propagates `set_training(training)` to every child module in order (including nested `Sequential` instances).

## 3. Tensor / Matrix Shapes & Memory Layout
- All intermediate activations and gradients use `Eigen::MatrixXf` (32-bit float, column-major default).
- For a sequence of $N \ge 1$ modules $M_0, M_1, \dots, M_{N-1}$:
  - Input $X_0 = \text{input}$ has shape $(B_0, D_0)$ with $B_0 \ge 1, D_0 \ge 1$.
  - Each module $M_i$ maps $(B_i, D_i) \to (B_{i+1}, D_{i+1})$, and its output serves directly as the input to $M_{i+1}$.
  - Container output $Y = X_N$ has shape $(B_N, D_N)$, whose dimensions are cached in `(last_output_rows_, last_output_cols_)`.
  - Upstream gradient `grad_output` passed to `backward()` must have shape $(B_N, D_N)$.
  - Each module $M_i$ in reverse order maps $(B_{i+1}, D_{i+1}) \to (B_i, D_i)$, returning final input gradient $dX_0$ of shape $(B_0, D_0)$.
- **Lifetime invariant:** `Sequential` owns all child modules via `std::unique_ptr<Module>`. References returned by `add<ModuleT>()`, `at()`, and `operator[]`, as well as `Parameter*` pointers returned by `parameters()`, remain valid for the lifetime of the `Sequential` container.

## 4. Mathematical Formulation & Numerical Invariants
- **Forward composition:** Given modules $f_0, f_1, \dots, f_{N-1}$, the container computes $Y = (f_{N-1} \circ \dots \circ f_1 \circ f_0)(X)$.
- **Backward chain rule:** Given upstream gradient $\frac{\partial L}{\partial Y}$, reverse-order backpropagation evaluates $\frac{\partial L}{\partial X_i} = J_{f_i}^T \frac{\partial L}{\partial X_{i+1}}$ for $i = N-1, \dots, 0$ while accumulating each child's local parameter gradients $\frac{\partial L}{\partial \theta_i}$.
- **Numerical stability & state invariants:**
  - `Sequential` introduces no numerical approximations or extra floating-point operations beyond calling its child modules in exact forward and reverse order.
  - **Basic exception guarantee (`forward()`):** If child module $k$ throws during `forward()`, earlier children $0 \dots k-1$ may have already updated their internal forward caches, while `(last_output_rows_, last_output_cols_)` remains `(0, 0)` until a full `forward()` chain completes, blocking subsequent `backward()` calls on inconsistent partial state.
  - **Training mode invariant:** Every child module owned by `Sequential` (including modules added while `is_training() == false` and nested `Sequential` containers) always shares the container's training flag unless mutated externally.

## 5. Error Handling & Edge Cases
- **Null module in vector constructor:** `Sequential(layers)` throws `std::invalid_argument` if any element in `layers` is `nullptr`, without transferring partial ownership into `layers_`.
- **Null module in `add()`:** `add(std::unique_ptr<Module>)` throws `std::invalid_argument` if `module == nullptr`, leaving `layers_` unchanged.
- **Out-of-bounds inspection:** `at(index)` (mutable and `const`) throws `std::out_of_range` if `index >= size()`.
- **Empty container execution:** `forward()` and `backward()` throw `std::logic_error` when `empty()` is `true`. `parameters()` returns an empty vector and `zero_grad()` is a safe no-op when empty.
- **Empty input matrix in `forward()`:** Throws `std::invalid_argument` if `input.rows() == 0` or `input.cols() == 0`.
- **Child shape errors in `forward()`:** Propagates any exception thrown by a child module under the basic exception guarantee, keeping `(last_output_rows_, last_output_cols_)` cleared at `(0, 0)` so `backward()` throws `std::logic_error` until a subsequent `forward()` succeeds.
- **`backward()` before `forward()`:** Throws `std::logic_error` if no prior `forward()` call has completed successfully.
- **Gradient shape mismatch in `backward()`:** Throws `std::invalid_argument` if `grad_output.rows() != last_output_rows_` or `grad_output.cols() != last_output_cols_` (including empty matrices).
- **Null parameter pointer from child:** `parameters()` throws `std::logic_error` if any child module returns a `nullptr` entry in its parameter list.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_sequential.cpp`, registered in `tests/CMakeLists.txt` as `sequential`):**
  - Static assertions verifying `std::is_base_of_v<ai::Module, ai::Sequential>` and deleted copy/move constructors and assignment operators.
  - Default construction (`empty() == true`, `size() == 0`), vector construction (valid and `nullptr`-containing rejection), `add(unique_ptr)` (valid and `nullptr` rejection), `add<ModuleT>(args...)` typed reference return, `at()` bounds checking (`std::out_of_range`), and `operator[]` mutable/const access.
  - Explicit forward order (`0 -> N - 1`) and reverse backward order (`N - 1 -> 0`) verified using observable test modules recording execution traces.
  - Ordered `parameters()` concatenation across multiple parameterized and stateless children, null-parameter propagation error (`std::logic_error`), and full gradient reset via `zero_grad()`.
  - `set_training(false)` / `set_training(true)` propagation across direct children, nested `Sequential` containers, and newly added modules appended while the container is in evaluation mode.
  - Error paths: `forward()`/`backward()` on empty container (`std::logic_error`), empty input matrix in `forward()` (`std::invalid_argument`), `backward()` before `forward()` (`std::logic_error`), and `grad_output` shape mismatches in `backward()` (`std::invalid_argument`).
- **End-to-end finite-difference gradient check:**
  - Construct a multi-layer network `Linear -> ReLU -> Linear -> LogSoftmax` (and/or `GELU`) inside `ai::Sequential`.
  - Evaluate scalar weighted objective $L = \sum_{i,j} Y_{i,j} U_{i,j}$ with fixed upstream matrix $U$ and verify analytic gradients against central finite differences ($\varepsilon = 10^{-3}$) for input $X$ and all parameters ($W_1, b_1, W_2, b_2$).
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
