# Feature: N-D Row-Major Tensor System (`Tensor`, `IntTensor`, `TensorShape`, `batched_matmul`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/tensor.hpp`
- **Target Source:** `core/src/tensor.cpp`
- **Target Tests:** `tests/test_tensor.cpp`

## 1. Overview & Scope
`ai::Tensor` and `ai::IntTensor` replace raw 2D `Eigen::MatrixXf` and 1D `Eigen::VectorXi` interfaces across `ai_core` with a unified, contiguous Row-Major N-dimensional tensor abstraction supporting up to 8 dimensions, O(1) zero-copy views (`view`, `reshape`, `permute`, `slice`, and `Eigen::Map` projections), reusable buffer mutations, and batched 3D/4D matrix multiplication.

- **In scope (`core/`):**
  - Stack-allocated `ai::TensorShape` (rank `0..8`, `std::array<std::size_t, 8>` + `rank`) with overflow-checked element counts and Row-Major stride computation.
  - Type-safe `ai::BasicTensor<Scalar>` explicitly instantiated strictly for `float` (`ai::Tensor`) and `std::int32_t` (`ai::IntTensor`) with zero implicit or explicit cross-type conversions between integer and floating-point tensors.
  - Shared-storage view semantics with storage offset and per-axis strides supporting O(1) zero-copy `view`, `reshape` (when contiguous), `permute`, `slice`, `as_row_major_matrix`, `flatten_last_dim`, and `as_vector`, plus explicit `contiguous()` and deep `clone()`.
  - In-place buffer reuse operations (`resize_in_place`, `copy_from`, `fill`) that avoid heap reallocations when the tensor is the exclusive storage owner with sufficient capacity.
  - Analytical 3D and 4D `batched_matmul` and `batched_matmul_backward` primitives.
- **Out of scope:**
  - Implicit NumPy-style broadcasting across arbitrary shapes, automatic differentiation graphs/tapes, GPU/CUDA memory backends, or scalar types outside `float` and `std::int32_t`.

## 2. Public API & Contracts
Namespace: `ai` | Constants: `kMaxTensorRank = 8` | Types: `class TensorShape`, `template <typename Scalar> class BasicTensor`, `using Tensor = BasicTensor<float>`, `using IntTensor = BasicTensor<std::int32_t>`, `struct BatchedMatmulGrads`

- **`ai::TensorShape`:**
  - Zero heap allocations: stores fixed-capacity `std::array<std::size_t, 8>` dimensions and `std::size_t rank`.
  - Constructible as empty (`rank() == 0`, `numel() == 0`), from `std::initializer_list<std::size_t>`, or from `std::span<const std::size_t>`. Rejects `dims.size() > 8` or dimension products overflowing `std::size_t` or `Eigen::Index`.
  - Const queries (`noexcept` except `at`): `rank()`, `empty()` (`numel() == 0`), `numel()`, `operator[](axis)`, `at(axis)` (bounds-checked), `dims()` (`std::span<const std::size_t>`), `row_major_strides()`, and `operator==`.
- **`ai::BasicTensor<Scalar>` (`Tensor` and `IntTensor`):**
  - Restricted at compile time to `float` and `std::int32_t` (`extern template class` instantiated in `core/src/tensor.cpp`).
  - **Constructors & factory:** default empty tensor (`rank() == 0`, `numel() == 0`, `data() == nullptr`); zero-initialized `explicit BasicTensor(const TensorShape& shape)`; constant-filled `BasicTensor(const TensorShape& shape, Scalar fill_value)`; move-owned data constructor `BasicTensor(const TensorShape& shape, std::vector<Scalar> data)` validating `data.size() == shape.numel()`; and explicit write-only factory `static BasicTensor uninitialized(const TensorShape& shape)` returning 64-byte-aligned storage whose elements remain indeterminate until fully overwritten (or an empty tensor when `shape.empty()`).
  - **Copy/Move semantics:** Defaulted copy and move operations act as lightweight handles sharing the underlying `std::shared_ptr` storage and view metadata (O(1), zero data copy). Deep copies are always explicit via `clone()`.
  - **Shape & metadata queries (`const noexcept` except `dim`/`at`):** `shape()`, `rank()`, `dim(axis)` (bounds-checked), `strides()`, `numel()`, `storage_offset()`, `empty()`, `is_contiguous()`, `data()` (mutable and const), and checked multi-index `at(indices)` (supporting non-contiguous strided views).
  - **O(1) zero-copy Eigen views (require `is_contiguous() == true` and `!empty()`):**
    - `as_row_major_matrix(Eigen::Index rows, Eigen::Index cols)` (mutable and const): validates `rows > 0`, `cols > 0`, and `rows * cols == numel()`, returning `Eigen::Map<RowMajorMatrix<Scalar>>` (or const counterpart) directly over `data()`.
    - `flatten_last_dim()` (mutable and const): requires `rank() >= 2` and `!empty()`; collapses leading axes `(d_0, ..., d_{k-2}, D)` into `(N_leading, D)` in Row-Major order and delegates to `as_row_major_matrix(N_leading, D)`.
    - `as_vector()` (mutable and const): requires `rank() == 1` and `!empty()`; returns `Eigen::Map` of length `numel()` over `data()`.
  - **View & layout transformations:**
    - `view(const TensorShape& new_shape) const`: requires `is_contiguous() == true`, `!new_shape.empty()` when `!empty()`, and `new_shape.numel() == numel()`; returns a zero-copy `BasicTensor` sharing storage and `data()`.
    - `reshape(const TensorShape& new_shape) const`: validates `new_shape.numel() == numel()` and `!new_shape.empty()` when `!empty()`; returns `view(new_shape)` zero-copy when contiguous, or `contiguous().view(new_shape)` otherwise.
    - `permute(std::span<const std::size_t> axes) const` and `initializer_list` overload: validates `rank() >= 1`, `axes.size() == rank()`, and that `axes` is a valid permutation of `[0, rank() - 1]`; returns a zero-copy view with reordered dimensions and strides.
    - `slice(std::size_t axis, std::size_t start, std::size_t end) const`: validates `axis < rank()`, `start < end`, and `end <= dim(axis)`; returns a zero-copy view with `storage_offset` shifted by `start * strides[axis]` and `dim(axis) = end - start`.
    - `contiguous() const`: returns `*this` O(1) when `is_contiguous()` already holds; otherwise materializes a compact Row-Major copy preserving logical element order.
    - `clone() const`: unconditionally allocates a fresh exclusive contiguous Row-Major copy of logical elements.
  - **Buffer-reusing mutations:**
    - `resize_in_place(const TensorShape& new_shape)`: reuses existing buffer capacity without heap allocation when exclusive storage owner (`use_count == 1`) and `storage_offset == 0`; otherwise allocates fresh exclusive contiguous storage.
    - `copy_from(const BasicTensor& src)`: resizes in place to `src.shape()` and copies logical elements (`std::memcpy` when `src.is_contiguous()`, direct strided copy otherwise without temporary heap allocation).
    - `fill(Scalar value)`: writes `value` across all logical elements (contiguous memset/fill or strided traversal).
- **Batched matrix multiplication (`float` `Tensor` only):**
  - `batched_matmul(const Tensor& lhs, const Tensor& rhs) -> Tensor`: supports 3D `(B, M, K) x (B, K, N) -> (B, M, N)` and 4D `(B, H, M, K) x (B, H, K, N) -> (B, H, M, N)`. Materializes non-contiguous inputs internally if needed and computes disjoint per-slice `Eigen::Map` products using `.noalias()`. Under `_OPENMP`, parallelizes the outer `batch` loop (`schedule(static)`) whenever `batch_count > 1` with threads capped at `min(batch_count, omp_get_max_threads())`, preventing nested Eigen OpenMP oversubscription on small per-slice GEMMs while avoiding data races.
  - `batched_matmul_backward(const Tensor& grad_output, const Tensor& lhs, const Tensor& rhs) -> BatchedMatmulGrads`: returns `{d_lhs, d_rhs}` matching `lhs.shape()` and `rhs.shape()`, parallelized over the outer `batch` loop under the same `_OPENMP` policy with disjoint per-slice gradient writes.

## 3. Tensor / Matrix Shapes & Memory Layout
- Storage is a 64-byte aligned contiguous linear buffer (`kTensorAlignment = 64`) managed via `std::shared_ptr` with an element `offset_` and Row-Major `strides_`, ensuring deterministic SIMD alignment across independent runs and allocations.
- Default Row-Major strides for `(d_0, ..., d_{k-1})` satisfy `stride[k-1] = 1` and `stride[i] = stride[i+1] * d_{i+1}`.
- Contiguity invariant (`is_contiguous()`): holds if `empty()` is true, or if for every axis `i` with `dim[i] > 1`, `stride[i]` equals the standard cumulative Row-Major product from the right. Axis-0 slices on contiguous tensors remain contiguous; non-trivial permutations and inner-axis slices become non-contiguous until `.contiguous()` is called.
- `Eigen::Map` projections use `Eigen::RowMajor` with default unaligned `MapOptions`, guaranteeing ASan/UBSan safety for non-zero `storage_offset` slices on any byte boundary.
- **Zero-copy invariant:** For contiguous `t`, `t.view(s).data() == t.data()`, `t.reshape(s).data() == t.data()`, `t.as_row_major_matrix(r, c).data() == t.data()`, and `t.flatten_last_dim().data() == t.data()`.

## 4. Mathematical Formulation & Numerical Invariants
- **Lexicographic mapping:** Element at multi-index `(i_0, ..., i_{k-1})` resides at storage offset `offset_ + sum_{a=0}^{k-1} i_a * stride[a]`.
- **`flatten_last_dim()` equivalence:** Collapsing `(d_0, ..., d_{k-2}, D)` to `(N_leading, D)` where `N_leading = prod_{a=0}^{k-2} d_a` maps logical element `(i_0, ..., i_{k-2}, j)` to row `r = (...((i_0 * d_1 + i_1) * d_2 + ...) * d_{k-2} + i_{k-2})` and column `j`, preserving exact Row-Major order without data movement.
- **`batched_matmul` forward & backward:**
  - For each batch index `b` in `[0, B)` (3D) or `(b, h)` flattened to `[0, B * H)` (4D):
    - Forward: $C_b = A_b B_b \in \mathbb{R}^{M \times N}$ for $A_b \in \mathbb{R}^{M \times K}, B_b \in \mathbb{R}^{K \times N}$.
    - Backward given $dC_b \in \mathbb{R}^{M \times N}$: $dA_b = dC_b B_b^T \in \mathbb{R}^{M \times K}$ and $dB_b = A_b^T dC_b \in \mathbb{R}^{K \times N}$, evaluated via `.noalias()`.
- **Type safety:** `Tensor` and `IntTensor` are distinct C++ types with no implicit or explicit conversion operators between them.

## 5. Error Handling & Edge Cases
- `TensorShape`: throws `std::invalid_argument` if rank exceeds `kMaxTensorRank` (8) or if the dimension product overflows `std::size_t` or `Eigen::Index`; `at(axis)` throws `std::out_of_range` if `axis >= rank()`.
- `BasicTensor(shape, data)`: throws `std::invalid_argument` if `data.size() != shape.numel()`.
- `dim(axis)` / `at(indices)`: throws `std::out_of_range` if `axis >= rank()`, `indices.size() != rank()` (`std::invalid_argument`), or any `indices[a] >= dim(a)` (`std::out_of_range`).
- `as_row_major_matrix` / `flatten_last_dim` / `as_vector`: throws `std::logic_error` if `!is_contiguous()`, `std::invalid_argument` if `empty()`, rank constraint is violated (`rank < 2` for `flatten_last_dim`, `rank != 1` for `as_vector`), or `(rows, cols)` dimensions are non-positive or disagree with `numel()`.
- `view` / `reshape`: throws `std::logic_error` in `view` if `!is_contiguous()`; throws `std::invalid_argument` if target shape is empty for a non-empty tensor, non-empty for an empty tensor, or `new_shape.numel() != numel()`.
- `permute`: throws `std::invalid_argument` if `rank() == 0`, `axes.size() != rank()`, any axis `>= rank()`, or duplicate axes appear.
- `slice`: throws `std::out_of_range` if `axis >= rank()` or `end > dim(axis)`, and `std::invalid_argument` if `start >= end`.
- `batched_matmul` / `batched_matmul_backward`: throws `std::invalid_argument` if any operand is empty, ranks are not both 3 or both 4, batch dimensions mismatch, inner `K` dimensions mismatch, or `grad_output` shape mismatches `(batch..., M, N)`.

## 6. Verification Plan (Spec-TDD)
- **Unit & property tests (`tests/test_tensor.cpp`, registered in `tests/CMakeLists.txt` as `tensor`):**
  - Compile-time `static_assert` checks confirming `!std::is_same_v<Tensor, IntTensor>`, non-convertibility between `Tensor` and `IntTensor`, stack-only `TensorShape` up to rank 8, and rank `> 8` rejection.
  - **Zero-copy proof:** Assert `data()` pointer identity across `view()`, contiguous `reshape()`, `as_row_major_matrix()`, `flatten_last_dim()`, `as_vector()`, and axis-0 `slice()` (adjusted by `start * stride[0]`).
  - **Property tests:** Randomized shapes/permutations verifying `reshape -> reshape` identity, `permute` followed by its inverse permutation restores exact logical values and shape, `contiguous()` after `permute`/`slice` matches logical `at(...)` traversal, and `flatten_last_dim()` preserves exact lexicographic Row-Major order across 2D, 3D, and 4D tensors.
  - **Buffer reuse:** Verify `resize_in_place` and `copy_from` preserve `data()` address across repeated same-or-smaller calls when exclusive owner, and detach safely when a shared `view()` exists.
  - **Batched matmul & finite differences:** Exact analytical checks and central finite-difference gradient verification (plus directional finite-difference check on larger 4D shapes) for `batched_matmul` 3D `(B, M, K) x (B, K, N)` and 4D `(B, H, M, K) x (B, H, K, N)` including non-contiguous permuted operands.
  - **Error & sanitizer safety:** Exhaustive invalid-rank, overflow, shape mismatch, non-contiguous `view`/`Eigen::Map`, out-of-range `slice`/`permute`, and ASan/UBSan checks.
- **Quality gate:** Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror`), Doxygen `WARN_AS_ERROR = YES`, and 100% `ctest` pass rate.
