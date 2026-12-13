# Feature: Regularization (`Dropout`) & Evaluation Metrics (`count_correct`, `accuracy`, `EvaluationResult`, `evaluate`)

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/regularization.hpp`, `core/include/ai/metrics.hpp`
- **Target Sources:** `core/src/regularization.cpp`, `core/src/metrics.cpp`
- **Target Tests:** `tests/test_regularization.cpp`, `tests/test_metrics.cpp`

## 1. Overview & Scope
`ai_core` adds basic stochastic regularization (`ai::Dropout`) and classification evaluation utilities (`ai::count_correct`, `ai::accuracy`, `ai::EvaluationResult`, `ai::evaluate`) under namespace `ai`.

- **In scope (`core/`):**
  - `ai::Dropout`: inverted dropout layer inheriting from `ai::Module`, supporting deterministic RNG seeding, training/evaluation mode switching (including hierarchical propagation via `ai::Sequential`), and vectorized batched `forward`/`backward` passes.
  - `ai::count_correct` and `ai::accuracy`: stateless batch classification metrics computing exact top-1 prediction matches over raw logits, probabilities, or log-probabilities.
  - `ai::EvaluationResult` and `ai::evaluate`: dataset-wide evaluation loop over any `ai::Module` and `ai::DataLoader` paired with `ai::CrossEntropyLoss` or `ai::NLLLoss`, guaranteeing evaluation mode via RAII and exact sample-weighted mean loss across partial batches.
- **Out of scope:**
  - Spatial/2D dropout, DropPath, weight regularization layers, F1/ROC/confusion-matrix metrics, or model-specific training scripts under `models/`.

## 2. Public API & Contracts
Namespace: `ai`

### 2.1 `core/include/ai/regularization.hpp`
- **`class Dropout final : public Module`:**
  - Inherits non-copyable, non-movable semantics from `ai::Module`, returns an empty `parameters()` vector, leaves `zero_grad()` as a no-op, and starts in training mode (`is_training() == true`).
  - Constructor `Dropout(float p, std::uint32_t seed)`: requires an explicit RNG seed for a deterministic 32-bit integer PRNG (PCG32) for reproducible masks across platforms without `std::bernoulli_distribution` overhead; validates `std::isfinite(p)` and `0.0f <= p && p < 1.0f` (throwing `std::invalid_argument` otherwise, preventing division by zero in `1.0f / (1.0f - p)`).
  - Accessor `float p() const noexcept`: returns the configured drop probability `p`.
  - Accessor `const Eigen::MatrixXf& cached_mask() const noexcept`: returns read-only access to the internal scaled mask buffer.
  - `Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override`:
    - Validates `input.rows() > 0 && input.cols() > 0` before mutating internal state.
    - When `!is_grad_enabled()`: computes exact identity (if `!is_training() || p == 0.0f`) or freshly generated inverted dropout (if `is_training() && p > 0.0f`) into the returned matrix without reading, resizing, or mutating `cached_mask_`, `last_rows_`, `last_cols_`, or `last_forward_was_training_` (and without advancing the RNG when `!is_training() || p == 0.0f`).
    - When `is_grad_enabled()` and (`!is_training()` or `p == 0.0f`): does not advance the RNG state, preserves any previously allocated `cached_mask_` buffer capacity, records the `(B, D)` shape and `last_forward_was_training_ = false`, and returns `input` unchanged (exact identity).
    - When `is_grad_enabled()` and `is_training() && p > 0.0f`: resizes `cached_mask_` to `(B, D)` in place (reusing storage without heap reallocation when `(B, D)` matches the existing buffer shape), draws one 32-bit unsigned integer per element from the seeded PRNG and compares against the `uint64_t` keep threshold for `1.0 - p` to populate `0.0f` or `1.0f / (1.0f - p)`, records `(B, D)` and `last_forward_was_training_ = true`, and returns the elementwise product with `input`.
  - `Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override`:
    - Throws `std::logic_error` if no prior `forward()` succeeded.
    - Throws `std::invalid_argument` if `grad_output` shape differs from the last successful `forward()` shape `(B, D)`.
    - Uses `last_forward_was_training_` captured during the last `forward()` call so backpropagation remains consistent even if `set_training()` is toggled between `forward()` and `backward()`: scales `grad_output` elementwise by the cached mask when the last `forward()` applied a mask (`last_forward_was_training_ && p > 0.0f`), or returns `grad_output` otherwise.

### 2.2 `core/include/ai/metrics.hpp`
- **`Eigen::Index count_correct(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets, std::optional<int> ignore_index = std::nullopt)`:**
  - Validates non-empty `logits`, absence of `NaN` entries in `logits`, matching `targets.size() == logits.rows()`, and non-ignored class indices in `[0, logits.cols() - 1]`.
  - Predicts the per-row class via `argmax` (breaking ties deterministically toward the lowest column index) over non-ignored rows (`!(ignore_index.has_value() && targets(i) == *ignore_index)`) and returns the total number of exact matches with `targets`. Works identically for raw logits, `Softmax` probabilities, and `LogSoftmax` log-probabilities.
- **`float accuracy(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets, std::optional<int> ignore_index = std::nullopt)`:**
  - Delegates validation and counting to `count_correct(logits, targets, ignore_index)` and returns `static_cast<float>(correct) / static_cast<float>(valid_count)` in `[0.0f, 1.0f]` (returning `0.0f` without `NaN` when `valid_count == 0`).
- **`struct EvaluationResult`:**
  - Public fields: `float loss` (exact sample-weighted mean loss over active non-ignored evaluated samples), `float accuracy` (`correct_samples / total_samples` in `[0.0f, 1.0f]`, or `0.0f` when `total_samples == 0`), `Eigen::Index total_samples` (active non-ignored evaluated samples), and `Eigen::Index correct_samples`.
- **`evaluate` overloads (sharing the unified internal classification epoch loop in `core/src/classification_epoch.hpp` with `ai::fit` in `docs/specs/training.md`):**
  - `EvaluationResult evaluate(Module& model, DataLoader& loader, CrossEntropyLoss& loss_fn)`
  - `EvaluationResult evaluate(Module& model, DataLoader& loader, NLLLoss& loss_fn)`
  - Validates `loader.num_batches() > 0` before iteration.
  - Captures `prev_training = model.is_training()`, sets `model.set_training(false)`, restores `model.set_training(prev_training)` via an RAII scope guard, and enters `ai::NoGradGuard` for the entire evaluation loop so forward passes never populate or mutate module activation caches.
  - Calls `loader.reset()`, iterates `while (loader.has_next())`, computes `logits = model.forward(batch.inputs)` and `batch_loss = loss_fn.forward(logits, batch.targets)`, accumulates loss in `double` weighted by active (non-ignored) batch sample count, accumulates `correct_samples` and active `total_samples`, and returns the aggregated `EvaluationResult` (returning `loss = 0.0f`, `accuracy = 0.0f`, `total_samples = 0`, `correct_samples = 0` when all samples are ignored).

## 3. Tensor / Matrix Shapes & Memory Layout
- All activations, masks, logits, and gradients use column-major `Eigen::MatrixXf` of shape `(B, D)` or `(B, C)` with `B >= 1` and `D >= 1` (or `C >= 1`).
- Class targets use `Eigen::VectorXi` of length `B` with integer class indices in `[0, C - 1]`.
- `Dropout` dynamically adapts to changing `(B, D)` dimensions across `forward()` calls without preallocated fixed shapes, caching only the scaled mask `(B, D)` and metadata from the most recent successful `forward()`.
- `evaluate` handles varying batch sizes `B_actual` across an epoch (including a trailing partial batch when `N % B != 0` and `drop_last == false`).

## 4. Mathematical Formulation & Numerical Invariants
- **Inverted Dropout Forward (`is_training() && p > 0`):**
  - Keep probability $q = 1 - p$, scale factor $s = \frac{1}{1 - p}$.
  - For each element $(i, j)$, draw $m_{i,j} \sim \text{Bernoulli}(q)$ independently and set scaled mask $M_{i,j} = s \cdot m_{i,j} \in \{0, \frac{1}{1 - p}\}$.
  - Output: $Y = X \odot M$, preserving unbiased expectation $\mathbb{E}[Y_{i,j}] = q \cdot s \cdot X_{i,j} + (1 - q) \cdot 0 = X_{i,j}$.
- **Inverted Dropout Forward (`!is_training()` or `p == 0`):**
  - Output: $Y = X$ (exact identity, zero RNG draws).
- **Inverted Dropout Backward:**
  - If the last `forward()` applied $M$: $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} \odot M$.
  - Otherwise: $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y}$.
- **Argmax Tie-Breaking:**
  - Per-row `maxCoeff(&col_idx)` selects the smallest column index `c` attaining the maximum row value.
- **Exact Sample-Weighted Loss Accumulation (`evaluate`):**
  - Accumulator `total_loss` uses `double` precision to prevent float32 summation drift across batches.
  - For `Reduction::Mean`: adds `static_cast<double>(batch_loss) * static_cast<double>(B_actual)`.
  - For `Reduction::Sum`: adds `static_cast<double>(batch_loss)`.
  - Final epoch mean loss: `static_cast<float>(total_loss / static_cast<double>(total_samples))`.
  - Final accuracy: `static_cast<float>(correct_samples) / static_cast<float>(total_samples)`.

## 5. Error Handling & Edge Cases
- **`Dropout`:**
  - Constructor throws `std::invalid_argument` if `!std::isfinite(p)`, `p < 0.0f`, or `p >= 1.0f`.
  - `forward(input)` throws `std::invalid_argument` if `input.rows() == 0 || input.cols() == 0`, preserving prior cached mask, shape, mode flag, and RNG state.
  - `backward(grad_output)` throws `std::logic_error` if called before any successful `forward()`, and throws `std::invalid_argument` if `grad_output` shape differs from the last successful `forward()` shape.
- **`count_correct` / `accuracy`:**
  - Throws `std::invalid_argument` if `logits.rows() == 0 || logits.cols() == 0`, `logits.array().isNaN().any()`, `targets.size() != logits.rows()`, or any `targets(i) < 0` or `targets(i) >= logits.cols()`.
- **`evaluate`:**
  - Throws `std::invalid_argument` if `loader.num_batches() == 0` (for example, `drop_last == true` with `batch_size > dataset_size`).
  - Any exception thrown by `model.forward()`, `loss_fn.forward()`, or `count_correct()` propagates while the RAII guard restores `model.set_training(prev_training)`.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_regularization.cpp`, registered as `regularization`):**
  - `static_assert` type traits (`Dropout` derives from `ai::Module`, non-copyable/non-movable), empty `parameters()`, `zero_grad()` no-op, and polymorphic `std::unique_ptr<ai::Module>` usage.
  - Invalid `p` validation (`p < 0`, `p == 1`, `p > 1`, `NaN`, `+Inf`, `-Inf`).
  - Exact identity for `p == 0.0f` and evaluation mode (`set_training(false)`), including verification that evaluation `forward()` does not advance `rng_`.
  - Training mode (`0 < p < 1`): bitwise reproducibility with identical `seed`, divergence with distinct `seed`, exact `0` / `x / (1 - p)` scaling in `forward` and `backward`, statistical retention-rate (`1 - p`) and unbiasedness checks across multiple `p` values, zero-reallocation buffer reuse (`cached_mask().data()` unchanged across repeated same-shape `forward()` calls and eval/train transitions), `backward()` consistency when `set_training()` changes between `forward()` and `backward()`, dynamic shape changes, and error paths preserving prior state.
  - Central finite-difference gradient checks (`eps = 1e-3f`) on `Dropout` standalone (re-seeding fresh instances per perturbation to hold the Bernoulli mask fixed) and inside `ai::Sequential` (`Linear -> ReLU -> Dropout -> Linear` + `CrossEntropyLoss`).
- **Unit & integration tests (`tests/test_metrics.cpp`, registered as `metrics`):**
  - `count_correct` and `accuracy`: 0%, partial, and 100% accuracy; deterministic lowest-index tie-breaking; equivalence between raw logits and `LogSoftmax`; `B = 1` and `C = 1` edge cases; and all invalid input checks (`empty`, `NaN`, length mismatch, negative and `>= C` targets).
  - `evaluate`: exact sample-weighted loss and global accuracy for both `CrossEntropyLoss` and `NLLLoss` under `Reduction::Mean` and `Reduction::Sum` with trailing partial batches (`N = 10, B = 4`), `ignore_index` compatibility, `num_batches() == 0` error handling, `Dropout` deactivation (`set_training(false)`) during `evaluate`, active `NoGradGuard` verification (checking `backward()` throws `std::logic_error` after `evaluate()` on a fresh module), training-mode restoration (`true -> true`, `false -> false`), and RAII restoration when an exception is thrown mid-evaluation.
  - End-to-end mini training loop (`Sequential` with `Linear -> ReLU -> Dropout -> Linear`, `TensorDataset`, `DataLoader`, `CrossEntropyLoss`, `AdamW`) evaluated on train and validation loaders via `evaluate()`.
- **Quality gate:**
  - Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
