# Feature: Dataset-Agnostic Data Loading & Mini-Batching (`Batch`, `Dataset`, `TensorDataset`, `DataLoader`, `MNISTLoader`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/data.hpp`
- **Target Source:** `core/src/data.cpp`
- **Target Tests:** `tests/test_data.cpp`

## 1. Overview & Scope
`ai_core` provides a dataset-agnostic mini-batching and binary data loading pipeline under namespace `ai`: `ai::Batch`, `ai::Dataset`, `ai::TensorDataset`, `ai::DataLoader`, and `ai::MNISTLoader`. Data representation and epoch iteration are strictly decoupled from file formats, neural network modules (`ai::Module`, `ai::Sequential`), losses, and optimizers.

- **In scope (`core/`):**
  - `ai::Batch`: lightweight mini-batch value container pairing `(B, D)` input features with length-`B` integer class targets.
  - `ai::Dataset` and `ai::TensorDataset`: abstract dataset contract and in-memory Eigen-backed dataset supporting arbitrary batch index extraction.
  - `ai::DataLoader`: deterministic epoch-based mini-batch iterator with explicit RNG seeding, optional shuffling across epochs, and configurable trailing partial-batch handling (`drop_last`).
  - `ai::MNISTLoader`: portable big-endian IDX binary parser (`idx3-ubyte` and `idx1-ubyte`) supporting arbitrary image resolutions (`rows x cols`), arbitrary `uint8` class labels (`0..255`), optional `[0, 1]` normalization, and optional `max_samples` truncation after full file integrity verification.
- **Out of scope:**
  - CSV parsing, image decompression (PNG/JPEG), multi-threaded prefetching, data augmentation transforms, or coupling loaders to `Module` / `Optimizer`.
  - Dataset-specific training scripts under `models/` or committing binary datasets under `data/`.

## 2. Public API & Contracts
Namespace: `ai` | Types: `struct Batch`, `class Dataset` (abstract), `class TensorDataset final : public Dataset`, `class DataLoader`, `class MNISTLoader`

- **`ai::Batch`:**
  - Public fields: `Eigen::MatrixXf inputs` of shape `(B, D)` and `Eigen::VectorXi targets` of length `B`.
- **`ai::Dataset` (abstract base):**
  - Non-copyable and non-movable (deleted copy and move constructors and assignment operators) with `virtual ~Dataset() = default` to prevent object slicing.
  - Pure virtual queries: `size() const noexcept -> Eigen::Index` (total samples `N`) and `feature_dim() const noexcept -> Eigen::Index` (feature width `D`).
  - Pure virtual extraction: `get_batch(std::span<const Eigen::Index> indices) const -> Batch`, validating non-empty `indices` and `[0, size() - 1]` bounds, paired with a non-virtual `std::initializer_list<Eigen::Index>` convenience forwarder.
- **`ai::TensorDataset` (`final : public Dataset`):**
  - Uses `RowMajorMatrixXf` (`Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>`) internally so each sample row is contiguous in memory.
  - Constructor `TensorDataset(RowMajorMatrixXf inputs, Eigen::VectorXi targets)`: validates positive `rows` and `cols` and matching `targets.size() == inputs.rows()`, taking ownership by move (also implicitly accepting `Eigen::MatrixXf` and Eigen matrix expressions).
  - Non-copyable and explicitly movable (custom `noexcept` move constructor and move assignment operator) so loaders can return large datasets without deep copies.
  - Read-only accessors (`const noexcept`): `inputs() -> const RowMajorMatrixXf&` and `targets() -> const Eigen::VectorXi&`.
  - Efficiently extracts requested samples by copying contiguous sample rows from `inputs_` into column-major `Batch::inputs` and `targets_` entries into `Batch::targets`.
- **`ai::DataLoader`:**
  - Non-copyable and non-movable (`= delete`) because it binds `const Dataset&` and owns stateful `std::mt19937` iteration state.
  - Constructor `DataLoader(const Dataset& dataset, Eigen::Index batch_size, bool shuffle, std::uint32_t seed, bool drop_last = false)`: validates `dataset.size() > 0`, `dataset.feature_dim() > 0`, and `batch_size > 0`, seeds `std::mt19937` explicitly with `seed`, populates sequential indices `[0, N - 1]`, and initializes epoch 0 (shuffling if `shuffle == true`).
  - Rvalue constructors `DataLoader(const Dataset&&, Eigen::Index, bool, std::uint32_t, bool = false) = delete` and `DataLoader(Dataset&&, Eigen::Index, bool, std::uint32_t, bool = false) = delete` are explicitly deleted so temporary `Dataset` rvalues cannot bind and produce dangling references.
  - Epoch & iteration controls:
    - `reset()`: resets the batch cursor to the start of a new epoch and re-shuffles the persistent index buffer with the stateful `std::mt19937` when `shuffle == true`, yielding distinct deterministic permutations across consecutive epochs.
    - `has_next() const noexcept -> bool`: reports whether another batch is available under the configured `drop_last` policy.
    - `next() -> Batch`: validates `has_next()`, passes a non-owning `std::span<const Eigen::Index>` slice of the preallocated `indices_` buffer directly to `Dataset::get_batch(...)` without per-batch heap allocation, advances the cursor, and returns the `Batch`.
  - Inspection accessors (`const noexcept`): `num_batches()`, `batch_size()`, `dataset_size()` (`Eigen::Index`), `shuffle()`, `drop_last()` (`bool`).
- **`ai::MNISTLoader` (static binary IDX utility):**
  - Non-instantiable static helper class (`MNISTLoader() = delete`).
  - `load_images(images_path, normalize = true, max_samples = std::nullopt) -> Eigen::MatrixXf`
  - `load_labels(labels_path, max_samples = std::nullopt) -> Eigen::VectorXi`
  - `load(images_path, labels_path, normalize = true, max_samples = std::nullopt) -> TensorDataset`

## 3. Tensor / Matrix Shapes & Memory Layout
- Mini-batch feature matrices (`Batch::inputs`) and `MNISTLoader::load_images` outputs use `Eigen::MatrixXf` (32-bit float, column-major default); `TensorDataset` stores `inputs_` in row-major `RowMajorMatrixXf` `(N, D)` so each sample's `D` features are contiguous in memory; integer target vectors use `Eigen::VectorXi` (32-bit signed integer).
- `TensorDataset` stores full dataset inputs as `(N, D)` and targets as length `N`, with `N >= 1` and `D >= 1`.
- Each `Batch` returned by `Dataset::get_batch` or `DataLoader::next` has `inputs` of shape `(B_actual, D)` and `targets` of length `B_actual`, where `B_actual == batch_size` for full batches and `1 <= B_actual < batch_size` for a trailing partial batch when `drop_last == false`.
- **IDX binary layout & flattening:**
  - `idx3-ubyte` images consist of four big-endian `uint32_t` header fields (`magic = 0x00000803`, `count`, `rows`, `cols`) followed by `count * rows * cols` unsigned `uint8_t` pixels in row-major order. Each image is mapped via a row-major `uint8_t` Eigen view and cast (with fused `1.0f / 255.0f` scaling when `normalize == true`) directly into row-major `(N_out, rows * cols)` storage for `MNISTLoader::load` without transposing, or converted to column-major `Eigen::MatrixXf` for `MNISTLoader::load_images`.
  - `idx1-ubyte` labels consist of two big-endian `uint32_t` header fields (`magic = 0x00000801`, `count`) followed by `count` unsigned `uint8_t` labels mapped into a length-`N_out` `Eigen::VectorXi`.
- **Ownership & lifetime invariants:**
  - `TensorDataset` owns its matrices by value; moving a `TensorDataset` leaves the source object in an empty `(0, 0)` state.
  - `DataLoader` holds a non-owning `const Dataset&`; callers must guarantee the referenced `Dataset` outlives the `DataLoader`, and constructing from temporary rvalue `Dataset` objects is rejected at compile time.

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
  - Constructor throws `std::invalid_argument` if `inputs.rows() <= 0`, `inputs.cols() <= 0`, or `targets.size() != inputs.rows()`.
  - `get_batch(indices)` throws `std::invalid_argument` if `indices.empty()`, and throws `std::out_of_range` if any index is `< 0` or `>= size()` (including calls on a moved-from `TensorDataset`).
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
  - `TensorDataset` construction, accessors, `get_batch(std::span<const Eigen::Index>)` (covering `std::array`, `std::vector`, subspan slices, and initializer-list forwarding), move semantics, and error paths (`0` rows/cols, target mismatch, empty indices, out-of-range indices).
  - `DataLoader` sequential traversal (`shuffle = false`), `drop_last` false/true (including `batch_size > dataset_size`), complete permutation coverage without duplicates/omissions (`shuffle = true`), same-seed reproducibility, distinct-seed divergence, distinct inter-epoch permutations after `reset()`, and `batch_size <= 0` / `next()` exhaustion errors.
  - `MNISTLoader` parsing across multiple resolutions (`28x28`, `4x5`), labels `> 9` (e.g., `0..25`), exact `[0, 1]` and `[0, 255]` pixel preservation via both `load_images` and `load`, `max_samples`, `MNISTLoader::load(...) -> DataLoader` composition, and all I/O/format/dimension/count-mismatch/argument errors (including non-regular file rejection where OS permits and allocation-product overflow guard `total_payload_bytes > SIZE_MAX / sizeof(float)`).
- **End-to-end integration test:**
  - Multi-epoch training loop using `TensorDataset` + `DataLoader` (`shuffle = true`, fixed `seed`) feeding `ai::Sequential` (`Linear -> ReLU -> Linear`), `ai::CrossEntropyLoss`, and `ai::AdamW`, verifying loss decrease and finite outputs/parameters.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
