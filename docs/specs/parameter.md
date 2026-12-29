# Feature: Parameter

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/parameter.hpp`
- **Target Source:** `core/src/parameter.cpp`
- **Target Tests:** `tests/test_parameter.cpp`

## 1. Overview & Scope
`ai::Parameter` is the unified trainable state container in `ai_core`. It pairs an N-dimensional `ai::Tensor` of parameter values (`data`) with a matching `ai::Tensor` of accumulated gradients (`grad`).

- **In scope (`core/`):** Uniform N-D storage (ranks `1..8`, covering 1D biases/norms, 2D linear weights, and 4D convolution kernels) and checked gradient accumulation/reset for all `Module` implementations and external `Optimizer` implementations (`SGD`, `Adam`, `AdamW`).
- **Out of scope:** Optimization state (momentum, Adam moments), weight initialization strategies, and per-batch activation caches.

## 2. Public API & Contracts
Namespace: `ai` | Type: `struct Parameter`

- **Public fields:** `data` and `grad` (`ai::Tensor`), exposed directly so layers and optimizers operate on contiguous N-D buffers and zero-copy `Eigen::Map` views without wrapper overhead.
- **Construction decisions:**
  - Default constructor: creates an empty rank-0 parameter (`empty() == true`, `numel() == 0`).
  - Sized constructor `explicit Parameter(const TensorShape& shape)`: allocates zero-initialized contiguous Row-Major `data` and `grad` of shape `shape` (must satisfy `!shape.empty()`).
  - Initial-data constructor `explicit Parameter(const Tensor& initial_data)`: validates `!initial_data.empty()` and clones/materializes `initial_data` into an exclusive contiguous Row-Major `data` tensor (preventing unintended aliasing with external views), allocating a matching zero-initialized contiguous `grad`.
- **Queries (`const noexcept`):** `shape()`, `rank()`, `numel()`, `empty()`, and `shapes_match()` (`data.shape() == grad.shape()`).
- **Gradient operations:**
  - `zero_grad()`: resets `grad` to `0.0f` in place when `shapes_match()` holds and `grad` is contiguous and exclusively owned; if `grad` dimensions or contiguity were altered externally, reallocates `grad` as zero-initialized contiguous storage matching `data.shape()`.
  - `accumulate_grad(const Tensor& delta)`: verifies non-empty state, internal shape invariant (`shapes_match()`), and `delta.shape() == data.shape()`, then adds `delta` into `grad` element-wise (vectorized via `Eigen::Map`, materializing `delta` only if non-contiguous).
  - `accumulate_grad_noalias(const Eigen::MatrixBase<Derived>& delta)`: verifies non-empty state, internal shape invariant, contiguous `grad`, and compatible matrix dimensions (exact `(dim(0), dim(1))` for rank-2 weights, `(1, dim(0))` or `(dim(0), 1)` for rank-1 biases, or matching total element count for flattened views), then executes `grad.as_row_major_matrix(delta.rows(), delta.cols()).noalias() += delta` without temporary heap allocations. Precondition: `delta` must not alias `grad`.

## 3. Tensor / Matrix Shapes & Memory Layout
- Both `data` and `grad` use `ai::Tensor` (32-bit float, Row-Major contiguous storage).
- Representative shapes: `(D_out, D_in)` for `Linear` weights, `(D_out)` (1D) for `Linear` biases, `(D)` for normalization scale/shift, `(V, D)` for token embeddings, and `(C_out, C_in, K_h, K_w)` for 4D convolution kernels.
- **Address stability:** Modules own `Parameter` members by value and expose `Parameter*` views to optimizers; owning modules remain non-copyable and non-movable so `Parameter*` pointers stay stable across the optimizer lifetime.

## 4. Mathematical Formulation & Numerical Invariants
- **Shape invariant:** `data.shape() == grad.shape()` and both tensors remain contiguous Row-Major.
- **Zero-gradient invariant:** `zero_grad()` guarantees `grad` entries equal `0.0f` before the next backward pass.
- **Additive accumulation:** $\text{grad} \leftarrow \text{grad} + \Delta$.
- **Gradient check:** Not applicable directly to `Parameter` (no differentiable transform); tested on modules that own `Parameter`.

## 5. Error Handling & Edge Cases
- Sized and initial-data constructors throw `std::invalid_argument` if `shape.empty()` or `initial_data.empty()`.
- `accumulate_grad(delta)` and `accumulate_grad_noalias(delta)` throw:
  - `std::invalid_argument` if `empty()` is `true` or `delta` shape/dimensions differ from `data`.
  - `std::logic_error` if `!shapes_match()` or `!data.is_contiguous()` / `!grad.is_contiguous()` (corrupted internal invariant).

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_parameter.cpp`):** Default construction, 1D/2D/3D/4D sized allocation, initial-data construction (including isolation from external non-contiguous views via `clone()`), additive N-D accumulation via `accumulate_grad(Tensor)` and `accumulate_grad_noalias(...)`, `zero_grad()` in-place reset and shape-repair fallback, and all error paths.
- **Quality gate:** Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
