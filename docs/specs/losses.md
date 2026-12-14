# Feature: Loss Functions (`NLLLoss`, `CrossEntropyLoss`, `MSELoss`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/losses.hpp`
- **Target Source:** `core/src/losses.cpp`
- **Target Tests:** `tests/test_losses.cpp`

## 1. Overview & Scope
`ai_core` provides standalone, batched loss evaluators (`ai::NLLLoss`, `ai::CrossEntropyLoss`, and `ai::MSELoss`) together with a shared `ai::Reduction` selector in `losses.hpp` / `losses.cpp`. Loss functions map N-D `ai::Tensor` predictions and `ai::IntTensor` / `ai::Tensor` targets to a scalar float32 loss value and produce the initial upstream gradient `ai::Tensor` for backpropagation.

- **In scope (`core/`):**
  - `ai::Reduction` enumeration (`Mean`, `Sum`) and validation at construction time.
  - Negative Log-Likelihood loss (`ai::NLLLoss`) over log-probabilities and integer class indices, with optional `ignore_index` target masking.
  - Numerically stable Cross-Entropy loss (`ai::CrossEntropyLoss`) implemented by composing `ai::LogSoftmax` and `ai::NLLLoss` (for `label_smoothing == 0.0f`) or smoothed log-probability cross-entropy (for `label_smoothing > 0.0f`) without duplicating log-sum-exp stabilization, supporting both `ignore_index` and `label_smoothing` in `[0.0f, 1.0f)`.
  - Mean Squared Error loss (`ai::MSELoss`) over continuous prediction and target matrices.
  - Dynamic batch/feature shape adaptation across consecutive `forward()` calls and exception-safe state preservation on invalid inputs.
- **Out of scope:**
  - Inheriting from `ai::Module` (losses follow a `(prediction, target) -> float` contract rather than `MatrixXf -> MatrixXf`).
  - Per-class weights or `Reduction::None` (per-sample vector losses).
  - Optimizer coupling or parameter updates.

## 2. Public API & Contracts
Namespace: `ai` | Types: `enum class Reduction`, `class NLLLoss`, `class CrossEntropyLoss`, `class MSELoss`

- **Reduction policy (`ai::Reduction`):**
  - `Reduction::Mean`: Averages the loss over the active normalization count (`N_valid` non-ignored samples for `NLLLoss` and `CrossEntropyLoss`, returning `0.0f` when `N_valid == 0`; `B * D` scalar elements for `MSELoss`).
  - `Reduction::Sum`: Sums the per-element or per-sample losses without dividing by batch/element count (returning `0.0f` when `N_valid == 0`).
- **Shared lifecycle & ownership semantics:**
  - `MSELoss` accepts `explicit MSELoss(Reduction reduction = Reduction::Mean)`. `NLLLoss` accepts `explicit NLLLoss(Reduction reduction = Reduction::Mean, std::optional<int> ignore_index = std::nullopt)`. `CrossEntropyLoss` accepts `explicit CrossEntropyLoss(Reduction reduction = Reduction::Mean, std::optional<int> ignore_index = std::nullopt, float label_smoothing = 0.0f)`. All three validate `reduction` (`Mean` or `Sum`) and expose `Reduction reduction() const noexcept`.
  - None of the loss classes inherit from `ai::Module`.
  - All three loss classes are non-copyable and non-movable (copy/move constructors and assignment operators are deleted) for uniform semantics and compatibility with the non-copyable, non-movable `ai::LogSoftmax` member in `CrossEntropyLoss`.
- **`ai::NLLLoss`:**
  - Exposes `std::optional<std::int32_t> ignore_index() const noexcept`.
  - `forward(const Tensor& log_probs, const IntTensor& targets) -> float`: validates `!log_probs.empty()`, `log_probs.rank() >= 2`, `targets.shape()` equal to the leading `rank - 1` dimensions of `log_probs`, and non-ignored target bounds in `[0, C - 1]`; projects `log_probs` via `flatten_last_dim()` O(1), caches targets and original input shape, and returns the reduced negative log-likelihood scalar (`0.0f` if all samples are ignored).
  - `backward() const -> Tensor`: validates prior `forward()` state and returns the sparse gradient tensor `d_log_probs` matching the full original `log_probs` shape, strictly `0.0f` on ignored slices.
- **`ai::CrossEntropyLoss`:**
  - Exposes `std::optional<std::int32_t> ignore_index() const noexcept` and `float label_smoothing() const noexcept`.
  - Internally composes an `ai::LogSoftmax` instance and an `ai::NLLLoss` instance initialized with the requested `Reduction` and `ignore_index`.
  - `forward(const Tensor& logits, const IntTensor& targets) -> float`: validates inputs once atomically before mutating internal state, computes `LogSoftmax::forward_unchecked(logits)`, and evaluates either `NLLLoss` (when `label_smoothing == 0.0f`) or label-smoothed cross-entropy over non-ignored slices (`0.0f` if all slices are ignored).
  - `backward() -> Tensor`: validates prior `forward()` state and propagates either `NLLLoss::backward()` (when `label_smoothing == 0.0f`) or the smoothed `d_log_probs` tensor through `LogSoftmax::backward(...)` to produce `d_logits` matching the full original `logits` shape, strictly `0.0f` on ignored slices.
- **`ai::MSELoss`:**
  - `forward(const Tensor& predictions, const Tensor& targets) -> float`: validates `!predictions.empty()` and `targets.shape() == predictions.shape()`, caches `(predictions - targets)` in a reusable `Tensor` buffer, and returns the reduced squared error scalar.
  - `backward() const -> Tensor`: validates prior `forward()` state and returns the analytic gradient tensor `d_predictions` matching `predictions.shape()`.

## 3. Tensor / Matrix Shapes & Memory Layout
- All continuous predictions and gradients use Row-Major `ai::Tensor` (`float`); classification targets use `ai::IntTensor` (`std::int32_t`).
- **`NLLLoss` and `CrossEntropyLoss`:**
  - Input (`log_probs` or `logits`): `(d_0, ..., d_{k-2}, C)` with `k >= 2`, all dimensions `>= 1`, projected O(1) via `flatten_last_dim()` to `(N_leading, C)`.
  - Targets (`targets`): `(d_0, ..., d_{k-2})` matching the leading `k - 1` dimensions of `log_probs`/`logits` (e.g., `(B)` for 2D logits or `(B, T)` for 3D sequence logits), with each entry either equal to `ignore_index` or in `[0, C - 1]`.
  - Forward return: scalar `float`.
  - Backward return (`d_log_probs` or `d_logits`): `(d_0, ..., d_{k-2}, C)` restoring exact input shape.
- **`MSELoss`:**
  - Predictions and targets: arbitrary matching non-empty shape `(d_0, ..., d_{k-1})` with `k >= 1`.
  - Forward return: scalar `float`.
  - Backward return (`d_predictions`): `(d_0, ..., d_{k-1})`.
- **Dynamic shape adaptation & state lifetimes:**
  - Consecutive `forward()` calls may vary ranks and dimensions arbitrarily.
  - Cached state (`cached_targets_`, `cached_input_shape_` in `NLLLoss`/`CrossEntropyLoss`, and `cached_diff_` in `MSELoss`) is updated only after all input validations succeed.

## 4. Mathematical Formulation & Numerical Invariants
- **`NLLLoss`:**
  - Let $M = \{i \in [0, B - 1] : \neg(\text{ignore\_index} \text{ is set and } y_i = \text{ignore\_index})\}$ and $N_{\text{valid}} = |M|$.
  - If $N_{\text{valid}} = 0$, $L = 0.0\text{f}$ and $(d\text{log\_probs})_{i, j} = 0.0\text{f}$ for all $i, j$ without `NaN`.
  - Otherwise, let $\text{scale} = \frac{1}{N_{\text{valid}}}$ for `Reduction::Mean` and $\text{scale} = 1$ for `Reduction::Sum`.
  - Forward pass (accumulated in 64-bit `double` precision across all $i \in M$ before applying `double` reduction scaling and casting to `float` to prevent float32 summation drift on large batches):
    $$L = -\text{scale} \sum_{i \in M} \text{log\_probs}_{i, y_i}$$
  - Backward pass with respect to `log_probs`:
    $$(d\text{log\_probs})_{i, j} = \begin{cases} -\text{scale} & \text{if } i \in M \text{ and } j = y_i \\ 0 & \text{otherwise} \end{cases}$$
- **`CrossEntropyLoss`:**
  - Let $Y = \text{LogSoftmax}(X)$, $P = \exp(Y) = \text{Softmax}(X)$, and $\varepsilon = \text{label\_smoothing} \in [0, 1)$.
  - For each active sample $i \in M$, the smoothed target distribution is $q_{i, j} = (1 - \varepsilon)\mathbb{I}[j = y_i] + \frac{\varepsilon}{C}$.
  - If $N_{\text{valid}} = 0$, $L = 0.0\text{f}$ and $(dX)_{i, j} = 0.0\text{f}$ for all $i, j$.
  - Otherwise, forward pass accumulates in 64-bit `double`:
    $$L = -\text{scale} \sum_{i \in M} \left((1 - \varepsilon) Y_{i, y_i} + \frac{\varepsilon}{C} \sum_{j=0}^{C-1} Y_{i, j}\right)$$
  - Backward pass chains `LogSoftmax::backward(dY)` where $(dY)_{i, j} = -\text{scale} \cdot q_{i, j}$ for $i \in M$ and $0$ for $i \notin M$, which analytically equals:
    $$(dX)_{i, j} = \begin{cases} \text{scale} \cdot \left(P_{i, j} - q_{i, j}\right) & \text{if } i \in M \\ 0 & \text{if } i \notin M \end{cases}$$
  - Numerical stability: All exponential and logarithm operations live inside `ai::LogSoftmax` using per-row max-shift stabilization, ensuring invariance to constant per-row logit shifts (including $\pm 10^4$) and preventing overflow, `NaN`, or `Inf`.
  - For $C = 1$, `LogSoftmax` yields $0$, so `CrossEntropyLoss::forward` returns `0.0f` and `CrossEntropyLoss::backward` returns an all-zero `(B, 1)` matrix for all $\varepsilon \in [0, 1)$.
- **`MSELoss`:**
  - Let $\Delta = \hat{Y} - Y \in \mathbb{R}^{B \times D}$, and let $\text{scale} = \frac{1}{B \cdot D}$ for `Reduction::Mean` and $\text{scale} = 1$ for `Reduction::Sum`.
  - Forward pass (casting $\Delta$ to 64-bit `double` to accumulate squared errors without float32 summation drift on large tensors before applying `double` scaling and casting to `float`):
    $$L = \text{scale} \sum_{i=0}^{B-1} \sum_{j=0}^{D-1} \Delta_{i, j}^2$$
  - Backward pass with respect to predictions $\hat{Y}$:
    $$d\hat{Y} = 2 \cdot \text{scale} \cdot (\hat{Y} - Y)$$
  - All `MSELoss` computations use vectorized Eigen matrix/array expressions without per-sample loops; `NLLLoss::backward` initializes a zero `(B, C)` matrix via Eigen and scatters only the $B$ active target entries.
- **`NaN` / `±Inf` policy:**
  - `forward()` and `backward()` assume finite runtime inputs and do not perform full-matrix `std::isfinite` / `isNaN` validation scans on hot paths (unlike `ai::count_correct()`, which explicitly rejects `NaN` logits with `std::invalid_argument`).
  - `NaN` values in `MSELoss` predictions/targets, `CrossEntropyLoss` logits (via `LogSoftmax`'s deterministic per-row `NaN` propagation), or selected target entries `log_probs(i, targets(i))` of `NLLLoss` propagate as `NaN` in the returned loss and backward gradients.
  - `±Inf` inputs propagate per IEEE-754 arithmetic (`NLLLoss` yields `+Inf` for `-Inf` target log-probability; `MSELoss` yields `+Inf`; `CrossEntropyLoss` yields `NaN` on `+Inf` or all-`-Inf` logit rows via `LogSoftmax` `Inf - Inf`).

## 5. Error Handling & Edge Cases
- **Invalid `Reduction` or `label_smoothing`:** Passing an out-of-range `Reduction` enumerator to any loss constructor, or passing `!std::isfinite(label_smoothing)`, `label_smoothing < 0.0f`, or `label_smoothing >= 1.0f` to `CrossEntropyLoss`, throws `std::invalid_argument`.
- **Empty or under-ranked inputs in `forward()`:** Throws `std::invalid_argument` if `log_probs`/`logits` is empty or has `rank() < 2`, or if `MSELoss` `predictions` is empty.
- **Classification target mismatch / out-of-bounds (`NLLLoss`, `CrossEntropyLoss`):** Throws `std::invalid_argument` if `targets.shape()` differs from the leading `rank - 1` dimensions of `log_probs`/`logits`, or if any non-ignored target index is `< 0` or `>= C`. Values equal to `ignore_index` (including `-100` or values `>= C`) are permitted and ignored.
- **Regression shape mismatch (`MSELoss`):** Throws `std::invalid_argument` if `targets.shape() != predictions.shape()`.
- **State preservation on failed `forward()`:** Input validation runs before mutating any internal cache (including `LogSoftmax` inside `CrossEntropyLoss`), so a failed `forward()` leaves any prior valid state intact—or leaves the loss uninitialized if no prior `forward()` succeeded.
- **`backward()` before `forward()`:** Throws `std::logic_error` across all three loss classes if called before any successful `forward()` call.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_losses.cpp`, registered in `tests/CMakeLists.txt` as `losses`):**
  - `static_assert` checks confirming non-copyable, non-movable semantics and non-inheritance from `ai::Module` for `NLLLoss`, `CrossEntropyLoss`, and `MSELoss`.
  - Exact analytical forward/backward checks for `Reduction::Mean` and `Reduction::Sum` across `B = 1`, `B > 1`, and `C = 1` / `D = 1`.
  - Extreme-logit numerical stability and row-shift invariance checks (`+1e4f`, `-1e4f`) for `CrossEntropyLoss` without `NaN` or `Inf`, large-batch `double`-accumulation precision checks for `NLLLoss` and `MSELoss` where float32 accumulation drifts, and explicit `NaN` / `±Inf` propagation checks.
  - Exact numerical equivalence between `CrossEntropyLoss` and manually chained `LogSoftmax` + `NLLLoss`.
  - Dynamic 2D/3D `(B, C)` / `(B, T, C)` and N-D shape changes across consecutive calls.
  - Exhaustive error-handling checks: invalid `Reduction`, invalid `label_smoothing` (`< 0`, `>= 1`, `NaN`, `Inf`), empty matrices, `targets.size() != B`, negative or `>= C` non-ignored class indices, `MSELoss` shape mismatch, `backward()` before `forward()` (`std::logic_error`), and state preservation after a failed `forward()`.
  - Masking and label-smoothing checks: `NLLLoss` and `CrossEntropyLoss` with partial `ignore_index` batches (matching loss and gradients of an explicit unmasked sub-batch), 100%-ignored batches (`loss == 0.0f` and zero gradient without `NaN`), `CrossEntropyLoss` combining `ignore_index` and `label_smoothing`, and central finite-difference gradient verification on smoothed and partially masked inputs.
- **Finite-difference gradient checks:**
  - Central finite differences ($\varepsilon = 10^{-3}$) verifying analytic input gradients for `NLLLoss`, `CrossEntropyLoss`, and `MSELoss` under both `Reduction::Mean` and `Reduction::Sum` (within relative tolerance `1e-3` and absolute tolerance `1e-4`).
- **End-to-end integration checks:**
  - `ai::Sequential` (`Linear -> ReLU -> Linear` and `Linear -> GELU -> Linear`) paired with `CrossEntropyLoss`, checking central finite-difference gradients for input `X` and all trainable parameters (`W1`, `b1`, `W2`, `b2`).
  - Synthetic gradient-descent optimization loops with `MSELoss` and `CrossEntropyLoss` verifying monotonic loss decrease over consecutive training steps.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
