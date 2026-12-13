# Feature: Module

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/module.hpp`
- **Target Source:** `core/src/module.cpp`
- **Target Tests:** `tests/test_module.cpp`

## 1. Overview & Scope
`ai::Module` is the polymorphic base abstraction for all neural network layers, activation functions, and composite blocks in `ai_core`. It standardizes batched forward/backward computation, trainable parameter discovery, gradient reset, and training/evaluation mode state.

- **In scope (`core/`):** Abstract `forward` / `backward` interface over `Eigen::MatrixXf`, default empty `parameters()` discovery, checked base `zero_grad()` orchestration, `training` mode state (`true` by default), non-copyable polymorphic lifecycle semantics, and thread-local RAII gradient-disabling guard (`ai::NoGradGuard` and `ai::is_grad_enabled()`).
- **Out of scope:** Concrete layer math, weight initialization, optimizer state or parameter updates (handled externally by `Optimizer`), automatic recursive child management (handled by composite subclasses such as `Sequential`), and a full autograd tape/graph.

## 2. Public API & Contracts
Namespace: `ai` | Type: `class Module` (abstract base class)

- **Lifecycle & ownership semantics:**
  - Default constructor initializes training mode to `true`.
  - Virtual destructor (`virtual ~Module() = default`) enables safe polymorphic deletion through base pointers such as `std::unique_ptr<Module>`.
  - Copy constructor and copy assignment operator are explicitly deleted (`= delete`), and move operations remain suppressed, preventing object slicing and preserving address stability of `Parameter*` views held by optimizers.
- **Core computation (pure virtual):**
  - `forward(const Eigen::MatrixXf& input) -> Eigen::MatrixXf`: computes the batched output from `input`. Subclasses may cache intermediate state required for backpropagation, optionally conditioned on `is_training()`.
  - `backward(const Eigen::MatrixXf& grad_output) -> Eigen::MatrixXf`: consumes upstream gradients matching the forward output shape, accumulates gradients into owned `Parameter` members via `Parameter::accumulate_grad`, and returns the gradient with respect to `input`.
- **Parameter discovery & gradient reset:**
  - `parameters() -> std::vector<Parameter*>` (virtual): returns mutable non-owning pointers to all trainable `Parameter` instances owned by the module. The base implementation returns an empty vector so parameterless modules (e.g., activations) do not need to override it.
  - `zero_grad()`: iterates over all entries returned by `parameters()`, validates each pointer is non-null, and calls `Parameter::zero_grad()` on each parameter.
- **Training / evaluation mode:**
  - `set_training(bool training)` (virtual): updates the internal training flag; declared virtual so composite modules can override it to propagate mode changes to child modules while updating base state.
  - `is_training() const noexcept -> bool`: returns the current training mode flag (`true` upon construction).
- **Thread-local gradient mode (`ai::is_grad_enabled` and `ai::NoGradGuard`):**
  - `is_grad_enabled() noexcept -> bool`: returns `true` by default on every thread unless one or more `NoGradGuard` scopes are active on the current thread.
  - `class NoGradGuard final`: non-copyable, non-movable, `[[nodiscard]]` RAII scope guard that increments a `thread_local` nesting depth on construction (`is_grad_enabled()` becomes `false`) and decrements it in its `noexcept` destructor, guaranteeing exact restoration across nested scopes and exception unwinding.
  - **No-cache forward contract:** When `is_grad_enabled()` is `false`, stateful `Module` implementations (`Linear`, `ReLU`, `LeakyReLU`, `ELU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Identity`, `Softmax`, `LogSoftmax`, `Dropout`, and `Sequential`) compute their exact forward output without copying into, allocating, resizing, or mutating any backward activation/mask/shape cache. Calling `backward()` on a module whose cache was never populated (because `forward()` ran only under `NoGradGuard`) throws `std::logic_error`.

## 3. Tensor / Matrix Shapes & Memory Layout
- Uses `Eigen::MatrixXf` (32-bit float, column-major default) for batched inputs, outputs, and gradients.
- Standard batched contract: `forward` maps `(B, D_in)` to `(B, D_out)`, and `backward` maps `(B, D_out)` back to `(B, D_in)`, where `B` is the mini-batch size. Specialized modules (e.g., convolutional or sequence layers) document their exact 2D flattened matrix conventions in their own specs.
- **Lifetime invariant:** Owned `Parameter` instances live inside concrete subclasses by value, and `parameters()` exposes non-owning `Parameter*` pointers that remain valid for the lifetime of the `Module` instance.

## 4. Mathematical Formulation & Numerical Invariants
- **Abstract transform:** `Module` defines no concrete forward or backward equations; each subclass specifies and tests its exact analytic derivatives.
- **Zero-gradient invariant:** Upon successful return of `zero_grad()`, every `Parameter` exposed by `parameters()` satisfies `grad(i, j) == 0.0f` and `shapes_match() == true`.
- **Mode invariant:** `is_training()` is `true` after construction and reflects the most recent value passed to `set_training(bool)`.
- **Gradient check:** Not applicable directly to the abstract base class; finite-difference checks are required for every concrete differentiable `Module` subclass.

## 5. Error Handling & Edge Cases
- **Null parameter pointer:** `zero_grad()` validates each pointer returned by `parameters()` before dereferencing and throws `std::logic_error` if any entry is `nullptr`.
- **Parameterless modules:** When `parameters()` returns an empty vector, `zero_grad()` is a safe no-op.
- **Shape mismatches & ordering errors:** Empty batches (`B == 0`), incompatible matrix dimensions, or calling `backward` before `forward` (when state caching is required) are validated and reported by concrete subclasses.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_module.cpp`, registered in `tests/CMakeLists.txt`):**
  - Type-trait assertions verifying `ai::Module` is abstract, has a virtual destructor, and is neither copyable nor movable.
  - Stateless test subclass verifying default `parameters()` returns empty and `zero_grad()` succeeds as a no-op.
  - Training mode assertions verifying initial `is_training() == true` and state transitions via `set_training(false)` / `set_training(true)` through base pointers.
  - Stateful test subclass verifying polymorphic `forward` / `backward` dispatch via `std::unique_ptr<Module>` and full gradient reset across multiple parameters via `zero_grad()`.
  - Error-path test verifying `zero_grad()` throws `std::logic_error` when `parameters()` includes a `nullptr`.
  - `NoGradGuard` tests verifying default `is_grad_enabled() == true`, nested `NoGradGuard` scopes, exception-unwind restoration, thread isolation, and non-mutation of caches (plus `std::logic_error` on subsequent `backward()`) across `Linear`, all activations, `Softmax`, `LogSoftmax`, `Dropout`, and `Sequential`.
- **Quality gate:** Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
