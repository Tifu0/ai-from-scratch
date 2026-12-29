# Feature: Buffers, Hierarchical Names, Binary Checkpoints, Tooling & Benchmarks

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/module.hpp`, `core/include/ai/linear.hpp`, `core/include/ai/sequential.hpp`, `core/include/ai/optimizers.hpp`, `core/include/ai/schedulers.hpp`, `core/include/ai/serialization.hpp`
- **Target Sources:** `core/src/module.cpp`, `core/src/linear.cpp`, `core/src/sequential.cpp`, `core/src/optimizers.cpp`, `core/src/schedulers.cpp`, `core/src/serialization.cpp`, `benchmarks/CMakeLists.txt`, `benchmarks/main.cpp`
- **Target Tooling:** `Doxyfile`, `.clang-tidy`, `.github/workflows/ci.yml`, `CMakeLists.txt`, `AGENTS.md`
- **Target Tests:** `tests/test_module.cpp`, `tests/test_sequential.cpp`, `tests/test_serialization.cpp`

## 1. Overview & Scope
This specification defines the contracts for persistent non-trainable module buffers, deterministic hierarchical parameter and buffer naming, portable binary checkpoint serialization with Strong Exception Guarantee, expanded static-analysis and documentation tooling coverage across `models/`, and an optional standalone benchmark executable (`ai_bench`).

- **In scope:**
  - `Module::buffers()`, `Module::named_parameters()`, and `Module::named_buffers()` with deterministic `.`-separated paths and pointer deduplication preserving first-appearance order.
  - Compact, portable, little-endian binary checkpoint format (`AICP` v1) with IEEE 802.3 CRC32 integrity verification and exact EOF size enforcement.
  - Internal snapshot/restore access for `SGD` (velocities, hyperparameters, groups), `Adam`/`AdamW` (first/second moments, step count, hyperparameters, groups), and `LRScheduler` (`StepLR`, `LinearWarmup`, `CosineAnnealingLR`, `WarmupCosineLR`: `base_lrs`, `step_count`, hyperparameters).
  - Tooling expansion of `Doxyfile` and `.clang-tidy` to cover the entire `models/` tree, a lightweight changed-files format/whitespace CI job, and concise `AGENTS.md` updates.
  - Optional `AI_BUILD_BENCHMARKS` CMake option (`OFF` by default) producing `ai_bench` linked strictly against `ai::core`.
- **Out of scope:**
  - JSON/YAML/text checkpoint formats or Python/PyTorch interoperability.
  - Dynamic topology reconstruction (models, optimizers, and schedulers must already be instantiated with matching structure before loading).
  - Changing optimizer update math or adding public `state_dict` / `load_state_dict` methods to `Module`, `Optimizer`, or `LRScheduler`.
  - Mass-reformatting existing untouched source files.

## 2. Module Buffers & Hierarchical Naming Contracts
Namespace: `ai` | Headers: `core/include/ai/module.hpp`, `core/include/ai/linear.hpp`, `core/include/ai/sequential.hpp`

- **Base `Module` additions (preserving non-copyable, non-movable semantics and existing `parameters()` signature):**
  - `buffers()`: virtual method returning `std::vector<Tensor*>` of mutable non-owning pointers to owned persistent non-trainable state tensors (e.g., `BatchNorm2D` running statistics). Returns an empty vector by default.
  - `named_parameters()`: virtual method returning `std::vector<std::pair<std::string, Parameter*>>` pairing deterministic relative dotted names with non-owning `Parameter*` pointers. Default implementation wraps `parameters()` with zero-based string indices (`"0"`, `"1"`, ...) so custom subclasses overriding only `parameters()` remain serializable.
  - `named_buffers()`: virtual method returning `std::vector<std::pair<std::string, Tensor*>>` pairing deterministic relative dotted names with non-owning `Tensor*` pointers. Default implementation wraps `buffers()` with zero-based string indices (`"0"`, `"1"`, ...).
- **Deduplication helpers in `module.hpp`:**
  - `collect_unique_buffers(std::span<Tensor* const>)` validates non-null entries (throwing `std::logic_error` on `nullptr`) and returns unique `Tensor*` pointers in deterministic first-appearance order.
  - `collect_unique_named_parameters(std::span<const std::pair<std::string, Parameter*>>)` and `collect_unique_named_buffers(std::span<const std::pair<std::string, Tensor*>>)` validate non-null pointers and non-empty names (throwing `std::logic_error`), deduplicate by pointer address retaining the first-appearance canonical dotted name, and reject duplicate names referring to distinct pointers (`std::logic_error`).
- **Concrete module naming rules:**
  - `Linear`: `named_parameters()` returns `weight`, followed by `bias` when `has_bias()` is true. `buffers()` and `named_buffers()` return empty vectors.
  - `ModuleList`: exposes `buffers()`, `named_parameters()`, and `named_buffers()`. Joins each child's zero-based index (`"0"`, `"1"`, ...) and local entry name with `.` (e.g., `0.weight`, `0.bias`, `2.weight`).
  - `Sequential`: delegates `buffers()`, `named_parameters()`, and `named_buffers()` directly to its owned `ModuleList` (`0.weight`, `0.bias`, ...). When a parent module owns a `ModuleList` or `Sequential` named `layers`, prepending `layers.` yields `layers.0.weight`, `layers.0.bias`.
  - `Residual`: prefixes child entries with `block.` (e.g., `block.weight`, `block.0.weight`, `block.0.bias`).
  - Stateless modules (activations, `Softmax`, `LogSoftmax`, `Dropout`): inherit empty `buffers()`, `named_parameters()`, and `named_buffers()`.
- **Weight-sharing representation invariant:**
  - Shared/tied `Parameter*` or `Tensor*` pointers appearing in multiple children are emitted exactly once under their canonical first-appearance dotted path, matching the length and pointer ordering of `parameters()` and `buffers()`. Subsequent aliases referencing the same address are omitted so checkpoints never duplicate tied storage and optimizers never double-update tied weights.
- **Address-stability & constness decision:**
  - `parameters()`, `buffers()`, `named_parameters()`, and `named_buffers()` remain non-const virtuals (consistent with existing `ai::evaluate(Module&, ...)` and `ai::fit(Module&, ...)`), avoiding `const_cast` and duplicate virtual pairs.

## 3. Binary Checkpoint Serialization Contracts (`ai::io`)
Namespace: `ai::io` | Header: `core/include/ai/serialization.hpp` | Source: `core/src/serialization.cpp`

- **Type alias:** `Metadata` is `std::map<std::string, std::string>` for deterministic key-sorted binary encoding.
- **Public functions:**
  - `save_checkpoint(path, model, optimizer, scheduler, metadata)`: accepts `const std::filesystem::path& path`, `Module& model`, optional `const Optimizer* optimizer = nullptr`, optional `const LRScheduler* scheduler = nullptr`, and optional `const Metadata& metadata = {}`. Writes atomically to a sibling temporary file, flushes, closes, and renames onto `path`, removing the temporary file on any error.
  - `load_checkpoint(path, model, optimizer, scheduler, out_metadata)`: accepts `const std::filesystem::path& path`, `Module& model`, optional `Optimizer* optimizer = nullptr`, optional `LRScheduler* scheduler = nullptr`, and optional `Metadata* out_metadata = nullptr`.
  - `read_checkpoint_metadata(path)`: validates header framing, exact `payload_size` against EOF, and IEEE 802.3 CRC32 (when flagged), then parses and returns only the `Metadata` section (or an empty `Metadata` map when the metadata section bit is absent) without requiring a pre-constructed `Module`, `Optimizer`, or `LRScheduler`.
- **Internal encapsulation:**
  - `Optimizer`, `SGD`, `Adam`, `AdamW`, and `LRScheduler` grant access solely to a forward-declared internal `ai::detail::CheckpointAccess` type implemented inside `core/src/serialization.cpp`. No internal moment buffers, velocities, or engine structs are exposed publicly.
- **Endianness & floating-point portability:**
  - All multi-byte integers (`uint32_t`, `uint64_t`, `int32_t`) and IEEE-754 `float` values (bit-cast to `uint32_t`) are serialized explicitly in little-endian byte order with portable host-to-LE and LE-to-host byte helpers. No raw struct dumps or compiler-dependent padding are written.
- **File layout (`AICP` format version `1`):**
  - **Fixed Header (24 bytes, little-endian):**
    1. Offset 0, 4 bytes: ASCII magic `"AICP"`.
    2. Offset 4, 4 bytes: format version (`uint32_t`, strictly `1`).
    3. Offset 8, 4 bytes: flags (`uint32_t`; bit 0 = `0` for little-endian, bit 1 = CRC32 trailer present, always `1` on write and accepted as `0` or `1` on read; bits `2..31` must be `0`).
    4. Offset 12, 4 bytes: section mask (`uint32_t`; bit 0 = parameters, bit 1 = buffers, bit 2 = optimizer, bit 3 = scheduler, bit 4 = metadata; unknown bits rejected).
    5. Offset 16, 8 bytes: `payload_size` (`uint64_t`), exact byte count between header end and trailer start.
  - **Payload sections (strictly ordered by section bit):**
    1. **Metadata (bit 4):** `uint32_t count`, followed by `count` unique sorted `(key, value)` length-prefixed strings (`uint32_t byte_len` + raw bytes).
    2. **Parameters (bit 0, always present):** `uint32_t count`, followed by `count` named tensor records with unique non-empty names. Each record stores: length-prefixed name, `uint8_t dtype` (`1` = `float32`, `2` = `int32`; parameters strictly require `1`), `uint8_t rank` (`1..kMaxTensorRank`), `uint64_t dims[rank]` (each `> 0`, overflow-checked product `numel`), and `numel * sizeof(scalar)` contiguous Row-Major little-endian bytes.
    3. **Buffers (bit 1):** same named tensor record layout as parameters (buffers from `Module::buffers()` currently require `dtype == 1`).
    4. **Optimizer (bit 2):** `uint8_t kind` (`1` = `SGD`, `2` = `Adam`, `3` = `AdamW`), `uint64_t step_count` (`0` for `SGD`), `float32 default_lr`, `float32 default_weight_decay`, `uint32_t num_groups`, group records (`float32 lr`, `float32 weight_decay`, `uint32_t param_count`). For `SGD`: `float32 momentum`, `uint8_t nesterov` (`0` or `1`), `uint32_t velocity_count` (`0` when `momentum == 0`, else total parameter count), followed by unnamed tensor records for each velocity buffer. For `Adam`/`AdamW`: `float32 beta1`, `float32 beta2`, `float32 eps`, `uint32_t moment_count` (total parameter count), followed by `moment_count` unnamed `m` tensor records and `moment_count` unnamed `v` tensor records.
    5. **Scheduler (bit 3):** `uint8_t kind` (`1` = `StepLR`, `2` = `LinearWarmup`, `3` = `CosineAnnealingLR`, `4` = `WarmupCosineLR`), `uint64_t step_count`, kind-specific validated hyperparameters (`step_size`, `gamma`, `warmup_steps`, `total_steps`, `min_lr`, `start_factor`), `uint32_t num_base_lrs`, and `num_base_lrs` finite non-negative `float32` entries.
  - **Trailer (4 bytes, little-endian, when CRC32 flag is set):**
    - Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`) computed over the 24-byte header plus all `payload_size` bytes.
- **Partial-load & hyperparameter restoration rules (proposed default):**
  - If the file contains optimizer or scheduler sections and the caller passes `nullptr`, those sections are still fully parsed, bounds-checked, hyperparameter-domain-validated, and CRC-verified, then discarded (enabling weights-only inference loading without silently ignoring corrupt hyperparameters).
  - If the caller passes non-null `optimizer` or `scheduler` and the corresponding section is absent from the file, `load_checkpoint` throws without mutating any state.
  - When both `optimizer` and `scheduler` are passed to `save_checkpoint`, the scheduler must reference that exact `Optimizer` instance (`std::invalid_argument` otherwise).
  - Structural mismatches (optimizer or scheduler concrete kind, `num_groups`, per-group `param_count`, `base_lrs` count, missing/extra parameter or buffer keys, shape/dtype mismatch) throw before mutating any state.
  - Validated optimizer and scheduler hyperparameters (`lr`, `weight_decay`, `momentum`, `nesterov`, `beta1`, `beta2`, `eps`, scheduler parameters, `base_lrs`, `step_count`) are restored from the checkpoint to guarantee bitwise continuation.
- **Strong Exception Guarantee & Commit Protocol:**
  - `load_checkpoint` executes in three strict phases:
    1. **Integrity & framing:** verify file exists and size >= header size, validate magic, version, flags, section mask, exact `payload_size` against EOF (zero trailing bytes allowed), and CRC32 over header + payload.
    2. **Staging & full validation:** decode every section into temporary owning structures in memory while verifying every count/length/byte size against remaining unread bytes before allocating, rejecting duplicate/missing/extra keys, verifying ranks/shapes/dtypes/domain bounds, and confirming zero unread bytes remain.
    3. **Non-throwing commit:** replace model parameter data and buffer tensors with the staged contiguous Row-Major tensors via `noexcept` move-assignment (preserving `Parameter*` and `Tensor*` addresses without mutating external shared-storage views), leave `Parameter::grad` untouched, commit optimizer state via `noexcept` moves and scalar assignments, commit scheduler state via `noexcept` moves and scalar assignments, and optionally move metadata into `*out_metadata`.
  - Any failure in Phases 1 or 2 throws while leaving `model`, `optimizer`, `scheduler`, and `*out_metadata` bit-for-bit intact.

## 4. Tooling & CI Contracts
- **`Doxyfile`:** set `INPUT = core/include models` (with `RECURSIVE = YES`, `FILE_PATTERNS = *.hpp`, `WARN_AS_ERROR = YES`) so `models/01_mlp` through `models/05_mini_llm` are verified automatically.
- **`.clang-tidy`:** set `HeaderFilterRegex: '(^|.*[/\\])(core[/\\]include|models)[/\\].*'` to cover the entire `models/` tree automatically.
- **`.github/workflows/ci.yml`:** add a lightweight `format-lint` job running `git diff --check` and `clang-format --dry-run --Werror` on added/modified `.hpp`/`.cpp` files (avoiding unrelated reformatting of legacy files; pre-existing audit shows 44/61 files differ from `.clang-format`). Existing CI matrix jobs remain untouched.
- **`AGENTS.md`:** update concisely (keeping under 100 lines) to reflect `ai::Tensor` batch vectorization, `benchmarks/` (`AI_BUILD_BENCHMARKS`, `ai_bench`), `Module::buffers()` / `named_parameters()` / `named_buffers()`, and `ai::io` checkpoints.

## 5. Benchmark Target Contract (`benchmarks/` & `AI_BUILD_BENCHMARKS`)
- **CMake option (`CMakeLists.txt`):** `AI_BUILD_BENCHMARKS` (`BOOL`, default `OFF`) adds `benchmarks/` when `ON`.
- **Target `ai_bench` (`benchmarks/CMakeLists.txt`, `benchmarks/main.cpp`):**
  - Links exclusively against `ai::core` so it builds cleanly regardless of `AI_BUILD_MODELS`.
  - Uses `std::chrono::steady_clock` with explicit warmup iterations followed by timed repetitions, reporting **median** latency and throughput.
  - Accumulates an anti-dead-code-elimination scalar checksum across benchmark outputs and prints it in the summary.
  - Reports build configuration metadata (`native_arch` state, OpenMP enabled/thread count if `_OPENMP` is defined).
  - **Measured workloads & explicit FLOP accounting:**
    1. `Linear` forward and backward (2D mini-batch shapes such as `(64, 784) -> (64, 256)` and `(64, 1024) -> (64, 1024)`): forward FLOPs = `2 * B * D_in * D_out + (use_bias ? B * D_out : 0)`; backward FLOPs = `4 * B * D_in * D_out + (use_bias ? B * D_out : 0)`. Reports ms and GFLOPS/s.
    2. `batched_matmul` 3D (`(B, M, K) x (B, K, N)`) and 4D (`(B, H, M, K) x (B, H, K, N)`): FLOPs = `2 * B * [H *] M * K * N`. Reports ms and GFLOPS/s.
    3. `MLP` synthetic training epoch (`Sequential` of `Linear` + `ReLU` + `Linear` + `ReLU` + `Linear` with `AdamW` and `CrossEntropyLoss` over a seeded synthetic `TensorDataset`, e.g., 4096 samples, 784 features, 10 classes, batch size 64): reports ms/epoch and epochs/s.

## 6. Error Handling & Edge Cases
- **I/O & corruption (`std::runtime_error`):** unreadable/unwritable paths, atomic rename failure, file smaller than 24-byte header, wrong magic, unsupported version, unknown header flags or section mask bits, `payload_size` mismatch or trailing bytes, CRC32 mismatch, truncated read in any section, length/count exceeding remaining payload bytes, rank `0` or `> kMaxTensorRank`, zero extent or `numel` overflow, duplicate keys on load, non-finite or out-of-domain floating-point hyperparameters.
- **Contract violations (`std::invalid_argument` / `std::logic_error`):** null or empty `Parameter*`/`Tensor*` pointers during discovery or save, duplicate names pointing to distinct addresses, empty parameter/buffer names, missing or extra parameter/buffer keys on load, shape/dtype mismatch, `scheduler` referencing a different `Optimizer` on save, requested `optimizer`/`scheduler` section absent on load, optimizer/scheduler concrete type or group topology mismatch.
- **Non-contiguous buffer handling:** `save_checkpoint` materializes contiguous Row-Major snapshots for any strided buffer tensor without mutating the module; `load_checkpoint` writes compact Row-Major tensors and updates `Parameter::data` / buffers atomically during commit.
- **Empty containers & zero-parameter models:** models with zero parameters and zero buffers save and load cleanly (header + empty parameter table + CRC32 trailer). `SGD` with `momentum == 0` stores `velocity_count == 0`. Optimizers with zero parameter groups preserve `default_lr`, `default_weight_decay`, and scheduler `base_lrs` of length `1`.

## 7. Verification Plan (Spec-TDD)
- **Naming & buffer unit tests (`tests/test_module.cpp`, `tests/test_sequential.cpp`):**
  - Default `buffers()`, `named_parameters()`, and `named_buffers()` on custom subclasses and stateless modules.
  - Deterministic `.`-separated hierarchies in `Linear`, `ModuleList`, `Sequential`, and `Residual` (including nested containers and custom buffer modules).
  - Deduplication of shared/tied `Parameter*` and `Tensor*` pointers keeping canonical first-appearance names and exact alignment with `parameters()`/`buffers()`.
  - Null pointer and duplicate-name-distinct-pointer error handling.
- **Serialization & Strong Exception Guarantee tests (`tests/test_serialization.cpp`, registered as `serialization`):**
  - **Bitwise round-trip:** train 3 steps with `SGD` (vanilla, momentum, Nesterov), `Adam`, and `AdamW` (including multi-group `ParamGroups`, custom buffers, metadata, and every `LRScheduler` subtype: `StepLR`, `LinearWarmup`, `CosineAnnealingLR`, `WarmupCosineLR`) -> `save_checkpoint` -> load into freshly initialized instances -> verify forward outputs, buffers, parameters, optimizer `step_count`/hyperparams, scheduler `step_count`/`base_lrs`, and post-load 3 additional training steps are **bit-for-bit identical** (`std::memcmp` / `std::bit_cast<std::uint32_t>`) to the uninterrupted reference run.
  - **Property-based & exhaustive corruption testing:** deterministic seeded byte-offset truncation across every section boundary (header, metadata, parameter table, buffer table, optimizer, scheduler, CRC32 trailer), single-bit flips across header/payload/trailer, trailing garbage bytes, bad magic, unsupported version, unknown flags/section bits, overflowed counts/ranks/dims, duplicate keys, missing/extra parameter & buffer keys, shape/dtype mismatches, optimizer/scheduler kind and group mismatches, and requested missing sections — every single case throws and leaves target model parameters, buffers, `Parameter::grad`, optimizer state, scheduler state, and `*out_metadata` bit-for-bit unchanged.
  - **Partial load & edge cases:** weights-only load (`optimizer = nullptr, scheduler = nullptr`) from full checkpoint, mismatched `scheduler`/`optimizer` rejection on save, zero-parameter model round-trip, empty-group optimizer round-trip, strided buffer save/load, shared-storage tensor load, and atomic save failure leaving an existing valid checkpoint untouched.
- **Benchmark verification:** build with `-DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_BUILD_BENCHMARKS=ON` and execute `ai_bench`, recording baseline GFLOPS/s and ms/epoch.
- **Quality Gate:**
  1. `Debug` with strict `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` + `ctest --output-on-failure`.
  2. `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON` + `ctest --output-on-failure`.
  3. `Release` with `-DAI_BUILD_MODELS=OFF` + `ctest --output-on-failure`.
  4. `doxygen Doxyfile` (0 warnings).
  5. `clang-format --dry-run --Werror` on all new/modified C++ files.
