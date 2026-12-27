# Feature: Module

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/module.hpp`
- **Target Source:** `core/src/module.cpp`
- **Target Tests:** `tests/test_module.cpp`

## 1. Overview & Scope
`ai::Module` is the polymorphic base abstraction for all neural network layers, activation functions, and composite blocks in `ai_core`. It standardizes N-D `ai::Tensor` forward/backward computation, trainable parameter discovery (including deterministic deduplication for weight tying), gradient reset, and training/evaluation mode state.

- **In scope (`core/`):** Abstract `forward` / `backward` interface over `ai::Tensor`, default empty `parameters()` discovery, `collect_unique_parameters` deterministic deduplication helper, checked base `zero_grad()` orchestration, `training` mode state (`true` by default), non-copyable polymorphic lifecycle semantics, RAII training-mode guard (`ai::TrainingModeGuard`), and thread-local RAII gradient-disabling guard (`ai::NoGradGuard` and `ai::is_grad_enabled()`).
- **Out of scope:** Concrete layer math, weight initialization, optimizer state or parameter updates (handled externally by `Optimizer`), automatic recursive child management (handled by composite containers such as `Sequential`, `ModuleList`, and `Residual`), and a full autograd tape/graph.

## 2. Public API & Contracts
Namespace: `ai` | Type: `class Module` (abstract base class) | Free helper: `collect_unique_parameters`

- **Lifecycle & ownership semantics:**
  - Default constructor initializes training mode to `true`.
  - Virtual destructor (`virtual ~Module() = default`) enables safe polymorphic deletion through base pointers such as `std::unique_ptr<Module>`.
  - Copy constructor and copy assignment operator are explicitly deleted (`= delete`), and move operations remain suppressed, preventing object slicing and preserving address stability of `Parameter*` views held by optimizers.
- **Core computation (pure virtual):**
  - `forward(const Tensor& input) -> Tensor`: computes the batched N-D output from `input`. Subclasses may cache intermediate state required for backpropagation, conditioned on `is_grad_enabled()` and `is_training()`.
  - `backward(const Tensor& grad_output) -> Tensor`: consumes upstream gradients matching the forward output shape, accumulates gradients into owned `Parameter` members via `Parameter::accumulate_grad` / `Parameter::accumulate_grad_noalias`, and returns the gradient with respect to `input`.
- **Parameter & buffer discovery, deduplication & gradient reset:**
  - `parameters() -> std::vector<Parameter*>` (virtual): returns mutable non-owning pointers to all trainable `Parameter` instances owned or referenced by the module. The base implementation returns an empty vector so parameterless modules (e.g., activations) do not need to override it.
  - `buffers() -> std::vector<Tensor*>` (virtual): returns mutable non-owning pointers to persistent non-trainable state tensors owned or referenced by the module (e.g., running statistics). Returns an empty vector by default.
  - `named_parameters() -> std::vector<NamedParameter>` (virtual) and `named_buffers() -> std::vector<NamedBuffer>` (virtual): return deduplicated `(dotted_name, ptr)` pairs in deterministic first-appearance order. Base implementations wrap `parameters()` / `buffers()` with zero-based string indices (`"0"`, `"1"`, ...).
  - `collect_unique_parameters`, `collect_unique_buffers`, `collect_unique_named_parameters`, and `collect_unique_named_buffers`: validate non-null pointers (and non-empty, non-colliding names for named entries), throwing `std::logic_error` on violations, and retain each unique pointer once under its canonical first-appearance entry. Used by `Sequential`, `ModuleList`, `Residual`, weight-tied composite modules, and `ai::io` checkpoint serialization.
  - `zero_grad()`: iterates over all entries returned by `parameters()`, validates each pointer is non-null, and calls `Parameter::zero_grad()` on each parameter.
- **Training / evaluation mode:**
  - `set_training(bool training)` (virtual): updates the internal training flag; declared virtual so composite modules can override it to propagate mode changes to child modules while updating base state.
  - `is_training() const noexcept -> bool`: returns the current training mode flag (`true` upon construction).
  - `class TrainingModeGuard final`: non-copyable, non-movable, `[[nodiscard]]` RAII scope guard that records `model.is_training()`, calls `model.set_training(target_training)`, and restores the previous mode in its `noexcept` destructor (swallowing any exception thrown during restoration so unwinding never triggers `std::terminate`).
- **Thread-local gradient mode (`ai::is_grad_enabled` and `ai::NoGradGuard`):**
  - `is_grad_enabled() noexcept -> bool`: returns `true` by default on every thread unless one or more `NoGradGuard` scopes are active on the current thread.
  - `class NoGradGuard final`: non-copyable, non-movable, `[[nodiscard]]` RAII scope guard that increments a `thread_local` nesting depth on construction (`is_grad_enabled()` becomes `false`) and decrements it in its `noexcept` destructor, guaranteeing exact restoration across nested scopes and exception unwinding.
  - **No-cache forward contract:** When `is_grad_enabled()` is `false`, stateful `Module` implementations (`Linear`, `ReLU`, `LeakyReLU`, `ELU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Identity`, `Softmax`, `LogSoftmax`, `Dropout`, `Sequential`, and `Residual`) compute their exact forward output without mutating or allocating any backward activation/mask/shape cache. Calling `backward()` on a module whose cache was never populated throws `std::logic_error`.

## 3. Tensor / Matrix Shapes & Memory Layout
- All module inputs, outputs, and gradients use `ai::Tensor` (32-bit float, Row-Major storage, ranks `1..8`).
- Standard N-D batched contract: projection/normalization modules map `(d_0, ..., d_{k-2}, D_in)` to `(d_0, ..., d_{k-2}, D_out)` (`rank >= 2`); element-wise activations and `Dropout` preserve arbitrary non-empty shapes (`rank >= 1`).
- **Lifetime invariant:** Owned `Parameter` instances live inside concrete subclasses by value, and `parameters()` exposes non-owning `Parameter*` pointers that remain valid for the lifetime of the `Module` instance.

## 4. Mathematical Formulation & Numerical Invariants
- **Abstract transform:** `Module` defines no concrete forward or backward equations; each subclass specifies and tests its exact analytic derivatives.
- **Deduplication invariant:** `collect_unique_parameters` returns each distinct non-null `Parameter*` at most once in deterministic first-appearance order, preventing double updates or duplicate-pointer rejection in `Optimizer`.
- **Zero-gradient invariant:** Upon successful return of `zero_grad()`, every `Parameter` exposed by `parameters()` satisfies all `grad` entries equal `0.0f` and `shapes_match() == true`.
- **Mode invariant:** `is_training()` is `true` after construction and reflects the most recent value passed to `set_training(bool)`.
- **Gradient check:** Not applicable directly to the abstract base class; finite-difference checks are required for every concrete differentiable `Module` subclass.

## 5. Error Handling & Edge Cases
- **Null parameter pointer:** `zero_grad()` and `collect_unique_parameters()` validate every `Parameter*` before use and throw `std::logic_error` if any entry is `nullptr`.
- **Parameterless modules:** When `parameters()` returns an empty vector, `zero_grad()` is a safe no-op.
- **Shape mismatches & ordering errors:** Empty tensors, incompatible ranks/dimensions, or calling `backward` before `forward` are validated and reported by concrete subclasses.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_module.cpp`, registered in `tests/CMakeLists.txt`):**
  - Type-trait assertions verifying `ai::Module` is abstract, has a virtual destructor, and is neither copyable nor movable.
  - Stateless and parameterized N-D test subclasses verifying `forward`/`backward` over 2D and 3D `Tensor` inputs via `std::unique_ptr<Module>`.
  - `collect_unique_parameters` tests verifying deterministic first-appearance ordering, duplicate removal (including weight-tied modules passing into `Optimizer`), and `std::logic_error` on `nullptr`.
  - `TrainingModeGuard` tests verifying non-copyable/non-movable traits, restoration of both `true` and `false` prior states, exception-unwind restoration, and `noexcept` destructor safety when `set_training()` throws.
  - `NoGradGuard` tests verifying default `is_grad_enabled() == true`, nested scopes, exception-unwind restoration, thread isolation, and cache preservation across all core modules.
- **Quality gate:** Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
