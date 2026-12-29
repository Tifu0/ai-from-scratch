# Feature: Decoupled Optimizers (`Optimizer`, `SGD`, `Adam`, `AdamW`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/optimizers.hpp`
- **Target Source:** `core/src/optimizers.cpp`
- **Target Tests:** `tests/test_optimizers.cpp`

## 1. Overview & Scope
`ai_core` provides decoupled parameter optimizers under namespace `ai`: the abstract polymorphic base class `ai::Optimizer` and concrete implementations `ai::SGD`, `ai::Adam`, and `ai::AdamW`. Optimizers operate exclusively over non-owning `ai::Parameter*` views exposed by `ai::Module` instances (such as `Sequential::parameters()`), keeping optimization state completely separate from layer definitions.

- **In scope (`core/`):**
  - Abstract `ai::Optimizer` lifecycle, `ai::ParamGroup` / `ai::ParamGroups` per-group hyperparameter support (`lr`, `weight_decay`), parameter registration validation, learning-rate access/mutation (global and per-group), gradient resetting (`zero_grad()`), and shared atomic step pre-validation.
  - `ai::SGD` supporting vanilla SGD, classical momentum, Nesterov accelerated gradient, and per-group coupled L2 weight decay.
  - `ai::Adam` (coupled L2 weight decay) and `ai::AdamW` (decoupled weight decay), sharing moment-tracking, bias-correction, per-group hyperparameter resolution, and validation logic via an internal parameterized component in `optimizers.cpp` without duplicating implementation.
  - Standalone gradient-clipping utilities `ai::clip_grad_norm` (returning pre-clip total norm in `double`) and `ai::clip_grad_value`.
  - Full Eigen vectorization across parameter values, gradients, and internal state buffers.
- **Out of scope:**
  - Learning-rate schedulers (provided separately in `ai/schedulers.hpp`), checkpoint serialization (provided separately in `ai/serialization.hpp`), AMSGrad, or embedding optimizers inside `ai::Module`.

## 2. Public API & Contracts
Namespace: `ai` | Types: `struct ParamGroup`, `struct ParamGroups`, `class Optimizer` (abstract base), `class SGD final : public Optimizer`, `class Adam final : public Optimizer`, `class AdamW final : public Optimizer` | Free functions: `clip_grad_norm`, `clip_grad_value`

- **`ai::ParamGroup` and `ai::ParamGroups`:**
  - `ParamGroup` pairs `std::vector<Parameter*> parameters` with optional per-group overrides `std::optional<float> lr` and `std::optional<float> weight_decay`. Unspecified (`std::nullopt`) fields inherit the optimizer's global defaults at construction.
  - `ParamGroups` wraps `std::vector<ParamGroup> items` with an `explicit` variadic constructor accepting one or more `ParamGroup` values and a `ParamGroups::from_vector(std::vector<ParamGroup>)` factory, preventing empty `{}` brace-list overload ambiguity against legacy `std::vector<Parameter*>` optimizer constructors.
- **`ai::Optimizer` lifecycle & ownership semantics:**
  - Non-copyable and non-movable (deleted copy and move constructors and assignment operators) with a defaulted `virtual ~Optimizer() = default`.
  - Protected constructors accept either flat `std::vector<Parameter*>` (creating a single `ParamGroup` using global `lr` and `weight_decay`) or `ParamGroups` (resolving each group's `lr` and `weight_decay` against global defaults) and validate all parameters and hyperparameters before storing them.
  - Empty `parameters` lists and empty `ParamGroups` are permitted so parameterless modules operate as safe no-ops in `step()` and `zero_grad()`.
  - Across all groups combined, parameters must contain no `nullptr` entries, no empty parameters, no mismatched `data`/`grad` shapes, and no duplicate `Parameter*` pointers within or across groups.
- **`ai::Optimizer` public & protected interface:**
  - `virtual void step() = 0`: advances parameters by one optimization step using each group's active `lr` and `weight_decay` without ever modifying `param->grad`.
  - `void zero_grad()`: invokes `Parameter::zero_grad()` on every registered parameter.
  - `float lr() const noexcept`: returns the first group's active learning rate (or the global default `lr` when `param_groups()` is empty).
  - `void set_lr(float lr)`: validates finiteness and non-negativity of `lr`, then updates the global default and every group's `lr`, preserving prior rates if validation fails.
  - `std::size_t num_param_groups() const noexcept`: returns the number of registered parameter groups.
  - `const std::vector<ParamGroup>& param_groups() const noexcept`: returns read-only access to the resolved parameter groups (with populated `lr` and `weight_decay` optionals).
  - `void set_group_lr(std::size_t group_index, float lr)`: validates `group_index < num_param_groups()` (`std::out_of_range`) and finiteness/non-negativity of `lr` (`std::invalid_argument`) before updating that group's learning rate.
  - `const std::vector<Parameter*>& parameters() const noexcept`: exposes the flattened registered non-owning parameter pointer list in group/registration order.
  - Protected `void validate_parameters_for_step() const`: shared pre-check verifying that every registered parameter remains non-empty and satisfies `shapes_match()`, throwing `std::logic_error` atomically before any state mutation if violated.
- **`ai::SGD` (`final : public Optimizer`):**
  - Constructors `SGD(std::vector<Parameter*> parameters, float lr, float momentum = 0.0f, float weight_decay = 0.0f, bool nesterov = false)` and `SGD(ParamGroups param_groups, float lr, float momentum = 0.0f, float weight_decay = 0.0f, bool nesterov = false)`.
  - Accessors (`const noexcept`): `momentum()`, `weight_decay()` (default/group-0 weight decay), `nesterov()`.
  - Allocates zero-initialized velocity buffers matching each parameter's dimensions only when `momentum > 0.0f`.
- **`ai::Adam` and `ai::AdamW` (`final : public Optimizer`):**
  - Explicit constructors `explicit Adam(std::vector<Parameter*> parameters, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.0f)` and `explicit Adam(ParamGroups param_groups, float lr = 1e-3f, ...)` (and identically for `AdamW`), preventing accidental implicit conversion from `std::vector<Parameter*>`.
  - Accessors (`const noexcept`): `beta1()`, `beta2()`, `eps()`, `weight_decay()` (default/group-0 weight decay), and `std::size_t step_count()` (initialized to `0`).
  - Both classes delegate shared state storage, validation, moment updates, bias correction, and per-group update loops to an internal engine parameterized by coupled versus decoupled weight-decay mode.
- **Gradient clipping free functions:**
  - `double clip_grad_norm(const std::vector<Parameter*>& parameters, double max_norm, double norm_type = 2.0)`: computes the total pre-clip $L_p$ norm over all parameter gradients in `double` precision (`norm_type > 0` finite or `+Inf` for $L_\infty$), scales all gradients in place by `max_norm / total_norm` whenever `total_norm` is finite and `total_norm > max_norm` (preserving zero gradients safely when `total_norm == 0.0` and leaving non-finite gradients unscaled to avoid `Inf * 0.0 = NaN`), and returns `total_norm` in `double`.
  - `void clip_grad_value(const std::vector<Parameter*>& parameters, float clip_value)`: element-wise clamps finite/infinite gradient entries in place to `[-clip_value, +clip_value]` while preserving `NaN` entries.

## 3. Tensor / Matrix Shapes & Memory Layout
- All parameter values (`Parameter::data`), gradients (`Parameter::grad`), and internal optimizer state buffers (`velocities`, `m`, `v`) use Row-Major contiguous `ai::Tensor` (32-bit float, ranks `1..8`).
- For each registered parameter $p_i$ of shape $S_i$ (with $N_i = \text{numel}(S_i) \ge 1$):
  - **`SGD` (`momentum > 0.0f`):** velocity buffer $v_i$ is a contiguous `ai::Tensor` of shape $S_i$, zero-initialized at construction. When `momentum == 0.0f`, no velocity buffers are allocated.
  - **`Adam` and `AdamW`:** first-moment buffer $m_i$ and second-moment buffer $v_i$ are contiguous `ai::Tensor` buffers of shape $S_i$, zero-initialized at construction.
- All element-wise updates and gradient-clipping reductions execute over `Eigen::Map<Eigen::ArrayXf>` / `Eigen::Map<const Eigen::ArrayXf>` spanning `numel()` contiguous elements, supporting 1D biases, 2D matrices, 3D/4D kernels, and up to 8D parameters uniformly without per-element loops.
- **Address & lifetime invariant:** `Optimizer` stores non-owning `Parameter*` pointers; owning `Module` / `Sequential` / `ModuleList` / `Residual` instances must outlive the optimizer and remain stationary in memory.

## 4. Mathematical Formulation & Numerical Invariants
Let $\eta \ge 0$ denote the learning rate (`lr()`), $\lambda \ge 0$ denote `weight_decay()`, and $p$ denote any registered `Parameter`. All matrix expressions execute element-wise in vectorized Eigen form without per-element scalar loops.

- **`SGD` step update:**
  - Effective gradient (leaving `p.grad` untouched):
    $$g_{\text{eff}} = \begin{cases} p.\text{grad} + \lambda \, p.\text{data} & \text{if } \lambda > 0 \\ p.\text{grad} & \text{if } \lambda = 0 \end{cases}$$
  - When $\mu = \text{momentum} = 0$:
    $$p.\text{data} \leftarrow p.\text{data} - \eta \, g_{\text{eff}}$$
  - When $\mu > 0$:
    $$v_t = \mu \, v_{t-1} + g_{\text{eff}}$$
    $$p.\text{data} \leftarrow \begin{cases} p.\text{data} - \eta \, v_t & \text{if } \text{nesterov} = \text{false} \\ p.\text{data} - \eta \, (g_{\text{eff}} + \mu \, v_t) & \text{if } \text{nesterov} = \text{true} \end{cases}$$
- **`Adam` and `AdamW` step update:**
  - When `parameters()` is empty, `step()` is a safe no-op and `step_count()` remains unchanged.
  - Otherwise, after all parameter and buffer invariants pass, `step_count_` increments to $t = \text{step\_count} + 1$.
  - **Gradient input to moments:**
    - `Adam` (coupled L2): $g_t = p.\text{grad} + \lambda \, p.\text{data}$ if $\lambda > 0$, else $g_t = p.\text{grad}$.
    - `AdamW` (decoupled weight decay): $g_t = p.\text{grad}$ unconditionally (weight decay never enters $m_t$ or $v_t$), and $p.\text{data} \leftarrow (1 - \eta \lambda) \, p.\text{data}$ is applied prior to adding the adaptive step when $\lambda > 0$.
  - **Exponential moving averages:**
    $$m_t = \beta_1 \, m_{t-1} + (1 - \beta_1) \, g_t, \qquad v_t = \beta_2 \, v_{t-1} + (1 - \beta_2) \, g_t^2$$
  - **Bias correction and parameter step:**
    $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
    $$p.\text{data} \leftarrow p.\text{data} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$
- **Numerical stability invariants:**
  - Bias-correction denominators $1 - \beta^t$ are evaluated in 64-bit `double` using `expm1` and `log1p` (returning `1.0` directly when $\beta = 0$) to avoid catastrophic cancellation for $\beta$ near $1$ and prevent precision loss for large $t$; `Adam` and `AdamW` combine `step_size = lr * sqrt(bc2) / bc1` and `eps_scaled = eps * sqrt(bc2)` in `double` before casting to `float`, enabling a single fused pass over `p.data` without per-element divisions by `bc1` or `bc2`.
  - Coupled weight-decay effective gradients $g_{\text{eff}} = p.\text{grad} + \lambda \, p.\text{data}$ are evaluated via lazy Eigen expressions without allocating temporary matrices.
  - When `lr == 0.0f`, `step()` still updates internal velocity/moment buffers and `step_count_` while leaving `p.data` numerically unchanged.
  - `step()` never modifies `p.grad`; `zero_grad()` resets only `p.grad` while preserving optimizer momentum/moment buffers and `step_count_`.
- **Gradient clipping invariants:**
  - `clip_grad_norm` computes the norm in `double` precision over flattened gradients:
    - For $p = \infty$ (`std::isinf(norm_type) && norm_type > 0`): $\|g\|_\infty = \max_{k} |g_k|$.
    - For $p = 2$: $\|g\|_2 = \sqrt{\sum_k g_k^2}$ accumulated in `double` (immune to `float32` squared overflow).
    - For general finite $p > 0$: uses max-magnitude scaling $m = \max_k |g_k|$ so $\|g\|_p = m \cdot \left(\sum_k (|g_k| / m)^p\right)^{1/p}$ avoids intermediate `double` overflow when $m > 0$ is finite.
  - When `total_norm` is non-finite (`NaN` or `+Inf`), `clip_grad_norm` leaves all gradients untouched (preventing `Inf * 0.0 = NaN` corruption) and returns `total_norm`.
  - When `total_norm == 0.0`, `clip_grad_norm` leaves gradients untouched and returns `0.0`.
  - When `total_norm` is finite and `total_norm > max_norm`, scales every parameter gradient in place by `static_cast<float>(max_norm / total_norm)`.

## 5. Error Handling & Edge Cases
- **Construction validation (`std::invalid_argument`):**
  - `Optimizer`: throws if `lr` is non-finite (`NaN`/`Inf`) or `< 0.0f`; throws if any parameter pointer is `nullptr`, `empty()`, has `!shapes_match()`, or appears more than once in `parameters`.
  - `SGD`: throws if `momentum` is non-finite or `< 0.0f`, if `weight_decay` is non-finite or `< 0.0f`, or if `nesterov == true` with `momentum <= 0.0f`.
  - `Adam` / `AdamW`: throws if `beta1` is non-finite or outside `[0.0f, 1.0f)`, `beta2` is non-finite or outside `[0.0f, 1.0f)`, `eps` is non-finite or `<= 0.0f`, or `weight_decay` is non-finite or `< 0.0f`.
- **Dynamic learning rate update (`set_lr`, `set_group_lr`):** `set_lr` throws `std::invalid_argument` if `lr` is non-finite or `< 0.0f`, leaving all prior rates intact; `set_group_lr` throws `std::out_of_range` if `group_index >= num_param_groups()` and `std::invalid_argument` if `lr` is non-finite or `< 0.0f`.
- **Per-group construction validation:** Any `ParamGroup` with non-finite or negative `lr` or `weight_decay`, or duplicate `Parameter*` pointers across groups, throws `std::invalid_argument`.
- **Gradient clipping validation (`std::invalid_argument`):**
  - Both `clip_grad_norm` and `clip_grad_value` validate that `parameters` contains no `nullptr`, no `empty()` parameter, and no `!shapes_match()` parameter before modifying any gradient.
  - `clip_grad_norm` throws if `!std::isfinite(max_norm)` or `max_norm <= 0.0`, or if `std::isnan(norm_type)` or `norm_type <= 0.0` (while permitting `+Inf` for $L_\infty$). Empty `parameters` returns `0.0`.
  - `clip_grad_value` throws if `!std::isfinite(clip_value)` or `clip_value < 0.0f`. Empty `parameters` is a no-op.
- **Runtime corruption & atomic failure (`step()`):**
  - Before modifying any parameter, velocity, moment buffer, or `step_count_`, `step()` verifies via `validate_parameters_for_step()` (and buffer-shape verification for stateful optimizers) that every parameter remains non-empty, satisfies `shapes_match()`, and matches its registered dimensions.
  - If any parameter was corrupted externally (e.g., `grad` or `data` resized, reshaped, or made non-contiguous), `step()` throws `std::logic_error` atomically with zero side effects on any parameter or optimizer state.
- **Empty parameter list (`{}`):** Allowed across all optimizers; `step()` and `zero_grad()` execute safely as no-ops.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_optimizers.cpp`, registered in `tests/CMakeLists.txt` as `optimizers`):**
  - `static_assert` checks confirming `Optimizer` is abstract with a virtual destructor, `SGD`/`Adam`/`AdamW` inherit from `Optimizer`, all four classes are non-copyable and non-movable, and `Adam`/`AdamW` are not implicitly convertible from `std::vector<Parameter*>`.
  - Polymorphic usage via `std::unique_ptr<ai::Optimizer>` covering `step()`, `zero_grad()`, `lr()`, and `set_lr()`.
  - Multi-step exact analytical and `double`-reference checks ($t = 1..10$) for vanilla `SGD`, `SGD` with classical momentum (with and without weight decay), `SGD` with Nesterov momentum, `SGD` with weight decay, `Adam`, and `AdamW` (including default `beta1=0.9, beta2=0.999, eps=1e-8` with `weight_decay == 0` and `weight_decay > 0`, plus explicit divergence between coupled `Adam` and decoupled `AdamW`).
  - Gradient accumulation across multiple backward passes without `step()` clearing `grad`, followed by `zero_grad()` preserving moments and `step_count()`.
  - Dynamic `set_lr()` transitions (including `0.0f`) preserving optimizer state, and safe empty parameter list `{}` behavior.
  - Exhaustive error checks (`std::invalid_argument` on all invalid constructor arguments and `set_lr`, and atomic `std::logic_error` in `step()` when a parameter is externally corrupted).
  - `ParamGroup` tests: multi-group `SGD`, `Adam`, and `AdamW` with distinct per-group `lr` and `weight_decay` (explicitly verifying a group with `weight_decay = 0.0f` experiences zero decay in `AdamW` while a second group with `weight_decay > 0.0f` decays), `set_group_lr`, and duplicate-across-groups rejection.
  - Gradient clipping tests: `clip_grad_norm` scaling known L2/L1/Linf norms down to `max_norm`, leaving norms `< max_norm` untouched, safe zero-norm handling, `max_norm <= 0` and invalid `norm_type` validation, non-finite gradient handling without `NaN` corruption, and `clip_grad_value` symmetric clamping with `NaN` preservation.
- **Integration tests:**
  - Convex quadratic minimization convergence with `SGD`, `SGD` + momentum + Nesterov, `Adam`, and `AdamW`.
  - End-to-end training loop with `ai::Sequential` (`Linear -> ReLU/GELU -> Linear`) + `ai::CrossEntropyLoss` via `net.parameters()`, verifying sustained loss reduction and finite parameters/losses.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
