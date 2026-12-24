# Feature: Dataset-Agnostic Data Loading & Mini-Batching (`Batch`, `Dataset`, `TensorDataset`, `DataLoader`, `MNISTLoader`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/data.hpp`
- **Target Source:** `core/src/data.cpp`
- **Target Tests:** `tests/test_data.cpp`

## 1. Overview & Scope
`ai_core` provides a dataset-agnostic mini-batching and binary data loading pipeline under namespace `ai`: `ai::Batch`, `ai::Dataset`, `ai::TensorDataset`, `ai::DataLoader`, and `ai::MNISTLoader`. Data representation and epoch iteration use Row-Major `ai::Tensor` and type-safe `ai::IntTensor`, strictly decoupled from file formats, neural network modules, losses, and optimizers.

- **In scope (`core/`):**
  - `ai::Batch`: lightweight mini-batch container pairing N-D Row-Major `ai::Tensor` inputs `(B, ...sample_shape)` with `ai::IntTensor` targets `(B, ...)` and reusable storage buffers across batches.
  - `ai::Dataset` and `ai::TensorDataset`: abstract dataset contract (supporting in-place buffer reuse via `get_batch_into` and N-D `sample_shape`) and in-memory Row-Major `TensorDataset` copying contiguous sample slices via `std::memcpy`.
  - `ai::DataLoader`: deterministic epoch-based mini-batch iterator supporting zero-allocation reusable-buffer extraction (`next(Batch&)`) and value-returning `next()`.
  - `ai::MNISTLoader`: portable big-endian IDX binary parser (`idx3-ubyte` and `idx1-ubyte`) outputting Row-Major `Tensor` `(N_out, rows * cols)` (or `(N_out, 1, rows, cols)` via `load_nchw`) and `IntTensor` `(N_out)` without transposition or double file opens.
- **Out of scope:**
  - CSV parsing, image decompression (PNG/JPEG), multi-threaded prefetching, data augmentation transforms, or coupling loaders to `Module` / `Optimizer`.
  - Dataset-specific training scripts under `models/` or committing binary datasets under `data/`.

## 2. Public API & Contracts
Namespace: `ai` | Types: `struct Batch`, `class Dataset` (abstract), `class TensorDataset final : public Dataset`, `class DataLoader`, `class MNISTLoader`

- **`ai::Batch`:**
  - Public fields: `Tensor inputs` of shape `(B, ...sample_shape)` and `IntTensor targets` of shape `(B)` or `(B, ...target_shape)`.
- **`ai::Dataset` (abstract base):**
  - Non-copyable and non-movable (deleted copy and move constructors and assignment operators) with `virtual ~Dataset() = default` to prevent object slicing.
  - Pure virtual queries: `size() const noexcept -> Eigen::Index` (total samples `N`) and `feature_dim() const noexcept -> Eigen::Index` (flattened elements per sample `D`), plus virtual `sample_shape() const -> TensorShape` (defaulting to `{feature_dim()}` when `feature_dim() > 0`).
  - Batch extraction: pure virtual `get_batch(std::span<const Eigen::Index> indices) const -> Batch`, virtual `get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const` (defaulting to `out = get_batch(indices)` for simple custom subclasses, overridden by `TensorDataset` for zero-reallocation `std::memcpy`), and non-virtual `std::initializer_list<Eigen::Index>` convenience forwarder.
- **`ai::TensorDataset` (`final : public Dataset`):**
  - Stores Row-Major contiguous `Tensor inputs_` of shape `(N, d_1, ..., d_k)` (`rank >= 2`) and `IntTensor targets_` of shape `(N, ...)` (`rank >= 1`, `dim(0) == N`).
  - Constructor `TensorDataset(Tensor inputs, IntTensor targets)`: validates `!inputs.empty()`, `inputs.rank() >= 2`, `!targets.empty()`, and `targets.dim(0) == inputs.dim(0)`, materializing `.contiguous()` if non-contiguous inputs/targets were passed.
  - Non-copyable and explicitly movable (`noexcept` move constructor and move assignment leaving source empty).
  - Read-only accessors (`const noexcept`): `inputs() -> const Tensor&`, `targets() -> const IntTensor&`, and `sample_shape() const -> TensorShape` returning the trailing dimensions `(d_1, ..., d_k)`.
  - `get_batch_into(indices, out)`: resizes `out.inputs` and `out.targets` via `resize_in_place` (avoiding heap allocations once capacity reaches `batch_size`) and copies each sample's contiguous Row-Major slice directly via `std::memcpy` with zero column-major transposition.
- **`ai::DataLoader`:**
  - Non-copyable and non-movable (`= delete`) because it binds `const Dataset&` and owns stateful `std::mt19937` iteration state.
  - Constructor `DataLoader(const Dataset& dataset, Eigen::Index batch_size, bool shuffle, std::uint32_t seed, bool drop_last = false)`: validates `dataset.size() > 0`, `dataset.feature_dim() > 0`, and `batch_size > 0`, seeds `std::mt19937` explicitly with `seed`, populates sequential indices `[0, N - 1]`, and initializes epoch 0 (shuffling if `shuffle == true`).
  - Rvalue constructors `DataLoader(const Dataset&&, ...)` and `DataLoader(Dataset&&, ...)` are explicitly deleted to prevent dangling references.
  - Epoch & iteration controls:
    - `reset()`: resets the batch cursor and re-shuffles `indices_` with the persistent `std::mt19937` when `shuffle == true`.
    - `has_next() const noexcept -> bool`: reports whether another batch is available.
    - `next(Batch& out) -> void`: validates `has_next()`, delegates to `dataset_.get_batch_into(batch_indices, out)` to reuse `out`'s existing buffers, and advances the cursor.
    - `next() -> Batch`: allocates a `Batch`, delegates to `next(batch)`, and returns it by value.
  - Inspection accessors (`const noexcept`): `num_batches()`, `batch_size()`, `dataset_size()`, `shuffle()`, `drop_last()`.
- **`ai::MNISTLoader` (static binary IDX utility):**
  - Non-instantiable static helper class (`MNISTLoader() = delete`).
  - `load_images(images_path, normalize = true, max_samples = std::nullopt) -> Tensor` (shape `(N_out, rows * cols)`)
  - `load_labels(labels_path, max_samples = std::nullopt) -> IntTensor` (shape `(N_out)`)
  - `load(images_path, labels_path, normalize = true, max_samples = std::nullopt) -> TensorDataset`
  - `load_nchw(images_path, labels_path, normalize = true, max_samples = std::nullopt) -> TensorDataset` (inputs shaped `(N_out, 1, rows, cols)`, single open per file using `std::error_code` status checks)

## 3. Tensor / Matrix Shapes & Memory Layout
- Mini-batch inputs (`Batch::inputs`) and `TensorDataset::inputs_` both use contiguous Row-Major `ai::Tensor` (`float`), eliminating Phase 1's Row-Major-to-Column-Major transpose during `get_batch` and allowing single `std::memcpy` calls per sample row/slice.
- Target tensors (`Batch::targets`, `TensorDataset::targets_`, `MNISTLoader::load_labels`) use contiguous Row-Major `ai::IntTensor` (`std::int32_t`).
- `TensorDataset` supports arbitrary sample ranks (`rank >= 2`, e.g., `(N, D)` for MLP or `(N, C, H, W)` for CNN) and target ranks (`rank >= 1`, e.g., `(N)` for classification or `(N, T)` for sequence tokens).
- Each `Batch` yielded by `DataLoader::next` has `inputs` shape `(B_actual, d_1, ..., d_k)` and `targets` shape `(B_actual, ...)`, where `1 <= B_actual <= batch_size`.
- **IDX binary layout:**
  - `idx3-ubyte` images decode directly into contiguous Row-Major `Tensor` `(N_out, rows * cols)` (via `load_images` / `load`) or `(N_out, 1, rows, cols)` (via `load_nchw`) with optional `1.0f / 255.0f` scaling.
  - `idx1-ubyte` labels decode directly into 1D `IntTensor` `(N_out)` preserving `uint8` values `[0, 255]` as `std::int32_t`.
- **Ownership & lifetime invariants:**
  - `TensorDataset` owns its tensors by value; moving leaves the source empty.
  - `DataLoader` holds a non-owning `const Dataset&`; rvalue `Dataset` temporaries are rejected at compile time.

## 4. Mathematical Formulation & Numerical Invariants
- **Big-endian decoding:** All 32-bit unsigned IDX header integers are decoded portably via byte shifts from big-endian byte order without assuming host endianness or unaligned casts.
- **Pixel scaling (`MNISTLoader::load_images`):**
  - When `normalize == true`: $X_{i, j} = \text{pixel}_{i, j} \cdot \frac{1}{255.0\text{f}} \in [0.0\text{f}, 1.0\text{f}]$.
  - When `normalize == false`: $X_{i, j} = \text{static\_cast<float>}(\text{pixel}_{i, j}) \in [0.0\text{f}, 255.0\text{f}]$.
- **Label preservation (`MNISTLoader::load_labels`):** Unsigned byte labels `[0, 255]` are converted directly to `int` without restricting classes to `[0, 9]`, supporting MNIST, Fashion-MNIST, KMNIST, EMNIST, and custom IDX datasets.
- **Batch count formula (`DataLoader`):**
  - `drop_last == false`: $\text{num\_batches} = \lceil N / B \rceil = (N - 1) / B + 1$.
  - `drop_last == true`: $\text{num\_batches} = \lfloor N / B \rfloor = N / B$ (equals `0` when $B > N$).
- **Deterministic epoch shuffling:** Seeding `std::mt19937` with an identical `seed` produces identical batch sequences across independent `DataLoader` instances; calling `reset()` preserves the PRNG stream rather than re-seeding, guaranteeing reproducible yet distinct permutations across epochs. Every index in `[0, N - 1]` appears exactly once per full epoch.

## 5. Error Handling & Edge Cases
- **`TensorDataset` & `get_batch`:**
  - Constructor throws `std::invalid_argument` if `inputs.empty()`, `inputs.rank() < 2`, `targets.empty()`, or `targets.dim(0) != inputs.dim(0)`.
  - `get_batch` / `get_batch_into` throw `std::invalid_argument` if `indices.empty()`, and throw `std::out_of_range` if any index is `< 0` or `>= size()` (including calls on a moved-from `TensorDataset`).
- **`DataLoader`:**
  - Constructing `DataLoader` from an rvalue `Dataset` or `TensorDataset` temporary is ill-formed at compile time via deleted rvalue constructor overloads.
  - Constructor throws `std::invalid_argument` if `dataset.size() <= 0`, `dataset.feature_dim() <= 0`, or `batch_size <= 0`.
  - `next()` throws `std::out_of_range` if `!has_next()`, leaving the cursor untouched.
- **`MNISTLoader`:**
  - Caller arguments: throws `std::invalid_argument` if `max_samples.has_value() && *max_samples <= 0` prior to file access.
  - I/O and format integrity (`std::runtime_error` with descriptive path/cause context): throws if the path does not exist, fails `std::filesystem::is_regular_file` (following symlinks via `std::filesystem::status`, rejecting directories, FIFOs/named pipes, device files, and other non-regular files), cannot be opened, header is truncated, magic number differs from `0x00000803` (images) or `0x00000801` (labels), `count == 0` or `rows == 0` or `cols == 0`, total payload byte count overflows `uint64_t` / `Eigen::Index` / `std::streamsize` / `std::size_t` or exceeds `std::numeric_limits<std::size_t>::max() / decoded_element_bytes` (`sizeof(float)` for images, `sizeof(int)` for labels) to guard output matrix/vector allocation products, payload mismatches exact expected file size (truncated payload or trailing extra bytes), or in `load(...)` if total image count in the image header differs from total label count in the label header (`N_images != N_labels`), even when `max_samples` is smaller than both.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_data.cpp`, registered in `tests/CMakeLists.txt` as `data`):**
  - Self-contained RAII temporary directory under `std::filesystem::temp_directory_path()` generating synthetic big-endian IDX binary files (never touching `data/`).
  - `static_assert` checks confirming `Dataset` is abstract and non-copyable/non-movable, `TensorDataset` inherits from `Dataset` and is movable/non-copyable, `DataLoader` is non-copyable/non-movable, and `DataLoader` is not constructible from rvalue `TensorDataset&&`, `const TensorDataset&&`, `Dataset&&`, or `const Dataset&&` (both 4-argument and 5-argument invocations).
  - `TensorDataset` construction (2D `(N, D)` and 4D `(N, C, H, W)` inputs), `sample_shape()`, `get_batch` / `get_batch_into` buffer-reuse pointer stability check (proving `Batch::inputs.data()` and `Batch::targets.data()` do not reallocate across same-or-smaller batches), move semantics, and error paths.
  - `DataLoader` sequential traversal (`shuffle = false`), `drop_last` false/true, `next(Batch&)` buffer reuse across epochs, complete permutation coverage, reproducibility, and errors.
  - `MNISTLoader` parsing across multiple resolutions (`28x28`, `4x5`), labels `> 9` (e.g., `0..25`), exact `[0, 1]` and `[0, 255]` pixel preservation via `load_images`, `load`, and `load_nchw` (`(N_out, 1, rows, cols)` parity and `sample_shape()`), `max_samples`, `MNISTLoader::load(...) -> DataLoader` composition, and all I/O/format/dimension/count-mismatch/argument errors (including non-regular file rejection where OS permits and allocation-product overflow guard `total_payload_bytes > SIZE_MAX / sizeof(float)`).
- **End-to-end integration test:**
  - Multi-epoch training loop using `TensorDataset` + `DataLoader` (`shuffle = true`, fixed `seed`) feeding `ai::Sequential` (`Linear -> ReLU -> Linear`), `ai::CrossEntropyLoss`, and `ai::AdamW`, verifying loss decrease and finite outputs/parameters.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
