# Feature: BatchNorm2D Spatial Normalization Layer

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/normalization.hpp`
- **Target Source:** `core/src/normalization.cpp`
- **Target Tests:** `tests/test_normalization.cpp`

## 1. Overview & Scope
`ai::BatchNorm2D` implements 2D spatial batch normalization over contiguous Row-Major `NCHW` tensors `(B, C, H, W)` in `ai_core`, inheriting from `ai::Module`. Channel-wise mean, variance, gradient reductions, and running-statistics updates accumulate in `double` to preserve numerical stability across large spatial batches.

- **In scope (`core/`):**
  - Learnable per-channel affine parameters `gamma` (scale, initialized to `1.0f`) and `beta` (shift, initialized to `0.0f`) exposed through `parameters()` and `named_parameters()`.
  - Persistent non-trainable statistics `running_mean` (initialized to `0.0f`) and `running_var` (initialized to `1.0f`) exposed through `buffers()` and `named_buffers()`, making them automatically serializable via `ai::io::save_checkpoint` / `load_checkpoint` (`AICP` v1).
  - Exact training-mode normalization using biased batch variance, unbiased variance (`M / (M - 1)`) for exponential moving-average updates of `running_var`, and full coupled analytical backward gradients.
  - Exact evaluation-mode normalization using frozen `running_mean` and `running_var` without mutating buffers, plus decoupled analytical backward gradients (supporting gradient checking and frozen-BN fine-tuning).
  - `NoGradGuard` compliance (skipping backward activation caching while respecting `is_training()` for running-statistics updates).
- **Out of scope:**
  - `LayerNorm` and `RMSNorm` (specified separately in [transformer.md](transformer.md)), `GroupNorm`, `InstanceNorm`, `BatchNorm1D`, `affine = false`, `track_running_stats = false`, or `num_batches_tracked` counters.

## 2. Public API & Contracts
Namespace: `ai` | Type: `class BatchNorm2D final : public Module`

- **Constructor:**
  - `BatchNorm2D(Eigen::Index num_features, float eps = 1e-5f, float momentum = 0.1f)`: validates `num_features > 0`, finite `eps > 0.0f`, and finite `momentum` in `[0.0f, 1.0f]`. Initializes `gamma_` to `1.0f`, `beta_` to `0.0f`, `running_mean_` to `0.0f`, and `running_var_` to `1.0f` (each of 1D shape `(num_features)`).
- **Lifecycle:**
  - Inherits non-copyable, non-movable semantics from `ai::Module`, preserving stable `Parameter*` and buffer `Tensor*` addresses across external optimizers and checkpoints.
- **Overridden `Module` interface:**
  - `forward(const Tensor& input) -> Tensor`: validates non-empty rank-4 input with `dim(1) == num_features`. When `is_training()` is `true`, additionally requires `M = B * H * W > 1`, computes two-pass `double`-precision per-channel mean and variance, updates `running_mean_` and `running_var_` using `momentum`, and outputs affine-normalized activations. When `is_training()` is `false`, validates finite `running_mean_` and finite `running_var_` with `running_var_[c] + eps_ > 0.0`, and normalizes without mutating either buffer. Populates backward cache (`cached_x_hat_`, `cached_inv_std_`, `cached_shape_`, `last_forward_was_training_`) only when `is_grad_enabled()` is `true`.
  - `backward(const Tensor& grad_output) -> Tensor`: validates prior grad-enabled `forward()`, exact `grad_output` shape, and atomic invariants on `gamma_` and `beta_` before mutating any gradient. Accumulates `gamma_.grad` and `beta_.grad` additively across repeated calls using `double`-precision reductions. Applies the coupled batch-statistics derivative when `last_forward_was_training_` is `true`, or the decoupled constant-statistics derivative when `false`.
  - `parameters() -> std::vector<Parameter*>`: returns `{&gamma_, &beta_}`.
  - `buffers() -> std::vector<Tensor*>`: returns `{&running_mean_, &running_var_}`.
  - `named_parameters() -> std::vector<NamedParameter>`: returns `{{"gamma", &gamma_}, {"beta", &beta_}}`.
  - `named_buffers() -> std::vector<NamedBuffer>`: returns `{{"running_mean", &running_mean_}, {"running_var", &running_var_}}`.
- **Const inspection getters (`const noexcept`):**
  - `num_features() -> Eigen::Index`
  - `eps() -> float`
  - `momentum() -> float`
  - `gamma() -> const Parameter&`
  - `beta() -> const Parameter&`
  - `running_mean() -> const Tensor&`
  - `running_var() -> const Tensor&`

## 3. Tensor / Matrix Shapes & Memory Layout
- **Input (`X`) and Output (`Y`):** contiguous Row-Major 4D `ai::Tensor` of shape `(B, C, H, W)` with `C == num_features`. Non-contiguous inputs are materialized via `.contiguous()` without modifying the caller tensor.
- **Channel count per reduction (`M`):** $M = B \cdot H \cdot W$ elements per channel `c` (`M >= 2` required in training mode; `M >= 1` permitted in evaluation mode).
- **Parameters:** `gamma_` and `beta_` are 1D `ai::Parameter` instances of shape `(C)`.
- **Buffers:** `running_mean_` and `running_var_` are 1D `ai::Tensor` instances of shape `(C)`.
- **Cached backward state:**
  - `cached_x_hat_`: `ai::Tensor` of shape `(B, C, H, W)` reusing storage via `resize_in_place`.
  - `cached_inv_std_`: `std::vector<double>` of length `C` preserving full `double` precision from forward to backward; populated only when `is_grad_enabled()` is `true`.
  - Per-call `inv_std` working storage uses a fixed 64-element stack buffer when `C <= 64` and a lazily resized private reusable `std::vector<double> inv_std_scratch_` when `C > 64`, avoiding per-call heap allocations without overwriting `cached_inv_std_` under `NoGradGuard`.
  - `cached_shape_`: `TensorShape` of the last grad-enabled `forward()`.
  - `last_forward_was_training_`: `bool` capturing the mode active during the last grad-enabled `forward()` so toggling `set_training()` between `forward()` and `backward()` still applies the mathematically consistent gradient.
- **Ownership & lifetime:** `BatchNorm2D` owns all parameters, buffers, and caches by value; pointers returned by `parameters()` and `buffers()` remain valid for the object's lifetime.

## 4. Mathematical Formulation & Numerical Invariants
All channel-wise reductions run in IEEE-754 `double` precision.

- **Training forward (`is_training() == true`, $M = B \cdot H \cdot W > 1$):**
  - Per-channel mean: $\mu_c = \frac{1}{M} \sum_{b,h,w} X_{b,c,h,w}$.
  - Two-pass sum of squared deviations: $S_c = \sum_{b,h,w} (X_{b,c,h,w} - \mu_c)^2$.
  - Biased batch variance (used for normalization): $\sigma_{c,\text{biased}}^2 = S_c / M$.
  - Unbiased batch variance (used for running statistics): $\sigma_{c,\text{unbiased}}^2 = S_c / (M - 1)$.
  - Inverse standard deviation: $r_c = 1.0 / \sqrt{\sigma_{c,\text{biased}}^2 + \epsilon}$.
  - Normalized activation: $\hat{X}_{b,c,h,w} = (X_{b,c,h,w} - \mu_c) \cdot r_c$.
  - Output: $Y_{b,c,h,w} = \gamma_c \hat{X}_{b,c,h,w} + \beta_c$.
  - Running-statistics updates (computed in `double`, stored back as `float`):
    - $\text{running\_mean}_c \leftarrow (1 - m) \cdot \text{running\_mean}_c + m \cdot \mu_c$.
    - $\text{running\_var}_c \leftarrow (1 - m) \cdot \text{running\_var}_c + m \cdot \sigma_{c,\text{unbiased}}^2$.
- **Evaluation forward (`is_training() == false`, $M \ge 1$):**
  - Neither `running_mean_` nor `running_var_` is modified.
  - $r_c = 1.0 / \sqrt{\text{running\_var}_c + \epsilon}$.
  - $\hat{X}_{b,c,h,w} = (X_{b,c,h,w} - \text{running\_mean}_c) \cdot r_c$.
  - $Y_{b,c,h,w} = \gamma_c \hat{X}_{b,c,h,w} + \beta_c$.
  - When `is_grad_enabled()` is `false` (inference), folds the affine transform in `double` as `scale = gamma * inv_std` and `shift = beta - mean * scale` for a single vectorized pass `Y = scale * X + shift` over each `(b, c)` plane.
- **Backward pass (both modes):**
  - Parameter gradients (accumulated in `double`, then added to existing `grad`):
    - $d\beta_c \mathrel{+}= \sum_{b,h,w} dY_{b,c,h,w}$.
    - $d\gamma_c \mathrel{+}= \sum_{b,h,w} dY_{b,c,h,w} \cdot \hat{X}_{b,c,h,w}$.
  - Input gradient in training mode (`last_forward_was_training_ == true`):
    - $s_{1,c} = \sum_{b,h,w} dY_{b,c,h,w}$ and $s_{2,c} = \sum_{b,h,w} dY_{b,c,h,w} \cdot \hat{X}_{b,c,h,w}$ (in `double`).
    - $dX_{b,c,h,w} = \frac{\gamma_c r_c}{M} \left( M \cdot dY_{b,c,h,w} - s_{1,c} - \hat{X}_{b,c,h,w} \cdot s_{2,c} \right)$.
  - Input gradient in evaluation mode (`last_forward_was_training_ == false`):
    - $dX_{b,c,h,w} = \gamma_c r_c \cdot dY_{b,c,h,w}$.
- **Numerical stability invariants:**
  - Two-pass centered variance avoids catastrophic cancellation when activations carry large constant offsets (e.g., `1e5f + delta`).
  - `eps` must be strictly positive so division by zero cannot occur even for constant channels ($\sigma_c^2 = 0$).
  - When `momentum == 0.0f`, running statistics remain unchanged; when `momentum == 1.0f`, running statistics equal the latest batch mean and unbiased variance.
  - Because `BatchNorm2D` caches `cached_x_hat_` as `float32`, finite-difference checks compare analytical gradients with `double`-evaluated scalar losses at tolerance appropriate for `float32` input/cache rounding (`abs_tol = 1e-3f`, `rel_tol = 2e-3f` with `eps = 1e-3f`).
- **Eigen 3.4.0 & strict warnings:** channel loops vectorize `double`-precision mean/variance reductions and normalization/affine passes over contiguous Row-Major `(H, W)` planes using `Eigen::Map<const Eigen::ArrayXf>` / `Eigen::Map<Eigen::ArrayXf>` with OpenMP parallelism over independent channels `c` under `AI_ENABLE_OPENMP` (zero shared mutable state across channels).

## 5. Error Handling & Edge Cases
- **Constructor:** throws `std::invalid_argument` if `num_features <= 0`, `eps` is non-finite or `<= 0.0f`, or `momentum` is non-finite, `< 0.0f`, or `> 1.0f`.
- **`forward`:**
  - Throws `std::invalid_argument` if `input` is empty, `input.rank() != 4`, or `input.dim(1) != num_features`.
  - In training mode, throws `std::invalid_argument` if `B * H * W == 1` (unbiased variance is undefined for a single sample per channel), leaving running statistics and caches untouched.
  - In evaluation mode, allows `B * H * W == 1`; throws `std::logic_error` if `running_mean_` or `running_var_` has corrupted shape, non-finite values, or `running_var_[c] + eps <= 0.0`.
- **`backward`:**
  - Throws `std::logic_error` if called before any grad-enabled `forward()` (including after `NoGradGuard`), or if `gamma_` / `beta_` invariants fail (atomic check before mutating either gradient).
  - Throws `std::invalid_argument` if `grad_output.shape() != cached_shape_`.
- **Mode toggle between `forward` and `backward`:** `backward()` always honors `last_forward_was_training_` recorded during the preceding grad-enabled `forward()`, never the mutated current mode.
- **Checkpoints (`ai::io`):** `load_checkpoint` restores `gamma`, `beta`, `running_mean`, and `running_var` byte-for-byte via the existing `named_parameters()` / `named_buffers()` contract.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_normalization.cpp`, registered in `tests/CMakeLists.txt`):**
  - Default initialization (`gamma = 1`, `beta = 0`, `running_mean = 0`, `running_var = 1`), `parameters()`, `buffers()`, `named_parameters()`, `named_buffers()`, and getters.
  - Training forward analytical verification (zero mean, unit biased variance per channel), unbiased variance in `running_var`, `momentum = 0.0f` and `momentum = 1.0f` edge cases, and large-offset stability (`1e4f + small_delta`) confirming `double` accumulation beats naive single-pass float variance.
  - Evaluation forward uses frozen `running_*` without mutation and succeeds for `B = 1, H = 1, W = 1`.
  - `NoGradGuard` behavior: skips cache allocation (`backward()` throws `std::logic_error`) while still updating running stats in training mode and leaving them frozen in eval mode.
  - Mode toggle between `forward()` and `backward()` still uses the forward-time mode.
  - Repeated `backward()` accumulation, `zero_grad()`, non-contiguous permuted inputs, and atomic failure on corrupted `gamma_`/`beta_` shapes.
  - `BatchNorm2D` AICP checkpoint round-trip (`ai::io::save_checkpoint` / `load_checkpoint`) verifying bitwise equality of `gamma`, `beta`, `running_mean`, and `running_var`, and matching eval outputs after reload.
  - Error paths: invalid constructor arguments, wrong rank/channel count, `B * H * W == 1` in training mode, `backward()` before `forward()`, mismatched `grad_output`, corrupted negative `running_var` in eval mode.
- **Finite-difference gradient checks (`tests/grad_check.hpp`):**
  - Training mode: central finite differences on `X`, `gamma`, and `beta` (non-trivial `gamma`, `beta`, `B = 2, C = 3, H = 2, W = 3`).
  - Evaluation mode: central finite differences on `X`, `gamma`, and `beta` (with non-zero `running_mean` and non-unit `running_var` populated by prior training steps, verifying buffers remain unchanged).
- **Quality gate:**
  - Debug strict `-Werror`, Release `-DAI_ENABLE_NATIVE_ARCH=ON`, core-only `-DAI_BUILD_MODELS=OFF`, `doxygen Doxyfile` (0 warnings), `clang-format` on changed lines, and 100% `ctest --output-on-failure`.
