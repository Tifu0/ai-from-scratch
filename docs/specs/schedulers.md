# Feature: Learning Rate Schedulers (`LRScheduler`, `StepLR`, `LinearWarmup`, `CosineAnnealingLR`, `WarmupCosineLR`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/schedulers.hpp`
- **Target Source:** `core/src/schedulers.cpp`
- **Target Tests:** `tests/test_schedulers.cpp`

## 1. Overview & Scope
`ai_core` provides decoupled learning-rate schedulers under namespace `ai` operating over any `ai::Optimizer` instance (including multi-group optimizers via `ParamGroup`). Schedulers capture each parameter group's initial `base_lr` at construction and scale learning rates deterministically on each `step()` call, supporting both per-iteration and per-epoch stepping.

- **In scope (`core/`):**
  - Abstract base class `ai::LRScheduler` capturing `Optimizer&` and per-group `base_lrs`, tracking `step_count()`, and exposing `step()`, `base_lrs()`, and `get_last_lr()`.
  - Concrete `final` schedulers: `ai::StepLR`, `ai::LinearWarmup`, `ai::CosineAnnealingLR`, and `ai::WarmupCosineLR`.
  - Support for multi-group `ParamGroup` scaling proportional to each group's initial `base_lr`.
- **Out of scope:**
  - Metric-driven schedulers (`ReduceLROnPlateau`) or cyclic/restart schedulers (`CosineAnnealingWarmRestarts`). Scheduler state serialization is provided separately in `ai/serialization.hpp`.

## 2. Public API & Contracts
Namespace: `ai` | Types: `class LRScheduler` (abstract base), `class StepLR final`, `class LinearWarmup final`, `class CosineAnnealingLR final`, `class WarmupCosineLR final`

- **`ai::LRScheduler` lifecycle & ownership semantics:**
  - Non-copyable and non-movable with a defaulted `virtual ~LRScheduler() = default`.
  - Holds a non-owning reference `Optimizer&` (the optimizer must outlive the scheduler) and snapshots `base_lrs_` from `optimizer.param_groups()` at construction (or `{optimizer.lr()}` if `param_groups()` is empty).
  - `void step()`: increments `step_count_` by `1` and updates every parameter group's learning rate on `optimizer_` via `set_group_lr` (or `set_lr` when `param_groups()` is empty).
  - `std::size_t step_count() const noexcept`: returns the number of completed `step()` calls (`0` immediately after construction).
  - `const std::vector<float>& base_lrs() const noexcept`: returns the snapshotted initial learning rates per group.
  - `std::vector<float> get_last_lr() const`: returns the currently active learning rates from `optimizer_`.
  - Derived constructors invoke protected `apply_current_step()` at the end of construction so `step = 0` initial rates (notably `start_factor * base_lr` in `LinearWarmup` and `WarmupCosineLR`) are active before the first `optimizer.step()`.
- **`ai::StepLR` (`final : public LRScheduler`):**
  - Constructor `StepLR(Optimizer& optimizer, std::size_t step_size, float gamma = 0.1f)`.
  - Validates `step_size > 0` and `std::isfinite(gamma) && gamma >= 0.0f`.
  - Accessors (`const noexcept`): `step_size()`, `gamma()`.
- **`ai::LinearWarmup` (`final : public LRScheduler`):**
  - Constructor `LinearWarmup(Optimizer& optimizer, std::size_t warmup_steps, float start_factor = 0.0f)`.
  - Validates `std::isfinite(start_factor) && start_factor >= 0.0f && start_factor <= 1.0f`.
  - Accessors (`const noexcept`): `warmup_steps()`, `start_factor()`.
- **`ai::CosineAnnealingLR` (`final : public LRScheduler`):**
  - Constructor `CosineAnnealingLR(Optimizer& optimizer, std::size_t total_steps, float min_lr = 0.0f)`.
  - Validates `total_steps > 0` and `std::isfinite(min_lr) && min_lr >= 0.0f`.
  - Accessors (`const noexcept`): `total_steps()`, `min_lr()`.
- **`ai::WarmupCosineLR` (`final : public LRScheduler`):**
  - Constructor `WarmupCosineLR(Optimizer& optimizer, std::size_t warmup_steps, std::size_t total_steps, float min_lr = 0.0f, float start_factor = 0.0f)`.
  - Validates `total_steps > 0`, `warmup_steps <= total_steps`, `std::isfinite(min_lr) && min_lr >= 0.0f`, and `std::isfinite(start_factor) && start_factor >= 0.0f && start_factor <= 1.0f`.
  - Accessors (`const noexcept`): `warmup_steps()`, `total_steps()`, `min_lr()`, `start_factor()`.

## 3. Tensor / Matrix Shapes & Memory Layout
- Stateless with respect to tensors; stores only `Optimizer&`, `std::vector<float> base_lrs_`, `std::size_t step_count_`, and scalar schedule hyperparameters.
- Memory footprint is `O(num_param_groups)` floats with zero heap allocations inside `step()`.

## 4. Mathematical Formulation & Numerical Invariants
Let $t = \text{step\_count} \ge 0$ and $\eta_0 = \text{base\_lr}_g \ge 0$ for parameter group $g$. All schedule factors are evaluated in 64-bit `double` before multiplying $\eta_0$ and casting to `float`. For schedules with a floor $\text{min\_lr}$, define the group-clamped floor $\eta_{\min,g} = \min(\text{min\_lr}, \eta_0)$ so frozen groups ($\eta_0 = 0$) or low-LR groups are never raised above $\eta_0$.

- **`StepLR`:**
  $$\eta_g(t) = \eta_0 \cdot \gamma^{\lfloor t / \text{step\_size} \rfloor}$$
  - At $t = 0$: $\eta_g(0) = \eta_0$. At $t = k \cdot \text{step\_size}$: $\eta_g = \eta_0 \gamma^k$.
- **`LinearWarmup`:**
  - If $\text{warmup\_steps} = 0$ or $t \ge \text{warmup\_steps}$: $\eta_g(t) = \eta_0$.
  - Otherwise ($0 \le t < \text{warmup\_steps}$):
    $$\eta_g(t) = \eta_0 \cdot \left(\text{start\_factor} + (1 - \text{start\_factor}) \cdot \frac{t}{\text{warmup\_steps}}\right)$$
  - At $t = 0$: $\eta_g(0) = \eta_0 \cdot \text{start\_factor}$. At $t = \text{warmup\_steps}$: $\eta_g = \eta_0$.
- **`CosineAnnealingLR`:**
  - Let $p = \min(t, \text{total\_steps}) / \text{total\_steps} \in [0, 1]$:
    $$\eta_g(t) = \eta_{\min,g} + (\eta_0 - \eta_{\min,g}) \cdot \frac{1 + \cos(\pi \, p)}{2}$$
  - At $t = 0$: $\eta_g(0) = \eta_0$. For $t \ge \text{total\_steps}$: $\eta_g(t) = \eta_{\min,g}$ (clamped without oscillating back up).
- **`WarmupCosineLR`:**
  - If $t < \text{warmup\_steps}$ (with $\text{warmup\_steps} > 0$): follows `LinearWarmup` from $\eta_0 \cdot \text{start\_factor}$ at $t = 0$ toward $\eta_0$.
  - Else if $\text{warmup\_steps} = \text{total\_steps}$: $\eta_g(t) = \eta_0$ for all $t \ge \text{warmup\_steps}$.
  - Else if $t \ge \text{total\_steps}$: $\eta_g(t) = \eta_{\min,g}$.
  - Else ($\text{warmup\_steps} \le t < \text{total\_steps}$): let $p = \frac{t - \text{warmup\_steps}}{\text{total\_steps} - \text{warmup\_steps}} \in [0, 1)$:
    $$\eta_g(t) = \eta_{\min,g} + (\eta_0 - \eta_{\min,g}) \cdot \frac{1 + \cos(\pi \, p)}{2}$$
  - At $t = \text{warmup\_steps}$ (when $\text{warmup\_steps} < \text{total\_steps}$): $\eta_g = \eta_0$. For $t \ge \text{total\_steps}$: $\eta_g = \eta_{\min,g}$.

## 5. Error Handling & Edge Cases
- **Construction validation (`std::invalid_argument`):**
  - `StepLR`: throws if `step_size == 0`, `!std::isfinite(gamma)`, or `gamma < 0.0f`.
  - `LinearWarmup`: throws if `!std::isfinite(start_factor)`, `start_factor < 0.0f`, or `start_factor > 1.0f`.
  - `CosineAnnealingLR`: throws if `total_steps == 0`, `!std::isfinite(min_lr)`, or `min_lr < 0.0f`.
  - `WarmupCosineLR`: throws if `total_steps == 0`, `warmup_steps > total_steps`, `!std::isfinite(min_lr)`, `min_lr < 0.0f`, `!std::isfinite(start_factor)`, `start_factor < 0.0f`, or `start_factor > 1.0f`.
- **Empty parameter groups:** If `optimizer.param_groups()` is empty, `base_lrs()` contains `{optimizer.lr()}` and `step()` updates `optimizer.set_lr(...)` safely as a valid rate update.
- **Frozen group (`base_lr == 0.0f`):** Group learning rate remains `0.0f` across all steps even when `min_lr > 0.0f`.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_schedulers.cpp`, registered in `tests/CMakeLists.txt` as `schedulers`):**
  - `static_assert` type traits verifying `LRScheduler` is abstract, has a virtual destructor, and all scheduler types are non-copyable and non-movable.
  - Exact analytical checks against `double`-precision reference formulas for `StepLR`, `LinearWarmup`, `CosineAnnealingLR`, and `WarmupCosineLR` at boundaries (`step = 0`, mid-warmup, end of warmup, midpoint of cosine, `step == total_steps`, and `step > total_steps`).
  - Multi-group `ParamGroup` tests verifying independent scaling proportional to distinct `base_lr` values (including a frozen group with `base_lr = 0.0f` and `min_lr > 0.0f`).
  - Error-handling checks for all invalid constructor parameters (`step_size == 0`, negative/NaN/Inf `gamma`/`min_lr`, `start_factor` outside `[0, 1]`, `total_steps == 0`, `warmup_steps > total_steps`).
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`), `doxygen Doxyfile` clean, and 100% `ctest --test-dir build --output-on-failure` pass rate.
