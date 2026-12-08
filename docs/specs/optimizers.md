# Feature: Decoupled Optimizers (`Optimizer`, `SGD`, `Adam`, `AdamW`)

- **Status:** `Implemented`
- **Target Header:** `core/include/ai/optimizers.hpp`
- **Target Source:** `core/src/optimizers.cpp`
- **Target Tests:** `tests/test_optimizers.cpp`

## 1. Overview & Scope
`ai_core` provides decoupled parameter optimizers under namespace `ai`: the abstract polymorphic base class `ai::Optimizer` and concrete implementations `ai::SGD`, `ai::Adam`, and `ai::AdamW`. Optimizers operate exclusively over non-owning `ai::Parameter*` views exposed by `ai::Module` instances (such as `Sequential::parameters()`), keeping optimization state completely separate from layer definitions.

- **In scope (`core/`):**
  - Abstract `ai::Optimizer` lifecycle, parameter registration validation, learning-rate access/mutation, gradient resetting (`zero_grad()`), and shared atomic step pre-validation.
  - `ai::SGD` supporting vanilla SGD, classical momentum, Nesterov accelerated gradient, and coupled L2 weight decay.
  - `ai::Adam` (coupled L2 weight decay) and `ai::AdamW` (decoupled weight decay), sharing moment-tracking, bias-correction, and validation logic via an internal parameterized component in `optimizers.cpp` without duplicating implementation.
  - Full Eigen vectorization across parameter values, gradients, and internal state buffers.
- **Out of scope:**
  - Learning-rate schedulers, gradient clipping, per-parameter-group hyperparameters, AMSGrad, or embedding optimizers inside `ai::Module`.
  - Serialization or checkpoint persistence of optimizer state.

## 2. Public API & Contracts
Namespace: `ai` | Types: `class Optimizer` (abstract base), `class SGD final : public Optimizer`, `class Adam final : public Optimizer`, `class AdamW final : public Optimizer`

- **`ai::Optimizer` lifecycle & ownership semantics:**
  - Non-copyable and non-movable (deleted copy and move constructors and assignment operators) with a defaulted `virtual ~Optimizer() = default`.
  - Protected constructor `explicit Optimizer(std::vector<Parameter*> parameters, float lr)` validates `lr` and `parameters` before storing them.
  - Empty `parameters` lists are permitted so parameterless modules operate as safe no-ops in `step()` and `zero_grad()`.
  - Non-empty `parameters` lists must contain no `nullptr` entries, no empty parameters, no mismatched `data`/`grad` shapes, and no duplicate `Parameter*` pointers.
- **`ai::Optimizer` public & protected interface:**
  - `virtual void step() = 0`: advances parameters by one optimization step without ever modifying `param->grad` (enabling explicit gradient accumulation across multiple backward passes).
  - `void zero_grad()`: invokes `Parameter::zero_grad()` on every registered parameter.
  - `float lr() const noexcept`: returns the active learning rate.
  - `void set_lr(float lr)`: validates finiteness and non-negativity of `lr` before updating the stored rate, preserving the prior `lr` if validation fails.
  - `const std::vector<Parameter*>& parameters() const noexcept`: exposes the registered non-owning parameter pointer list in registration order.
  - Protected `void validate_parameters_for_step() const`: shared pre-check verifying that every registered parameter remains non-empty and satisfies `shapes_match()`, throwing `std::logic_error` atomically before any state mutation if violated.
- **`ai::SGD` (`final : public Optimizer`):**
  - Constructor `SGD(std::vector<Parameter*> parameters, float lr, float momentum = 0.0f, float weight_decay = 0.0f, bool nesterov = false)`.
  - Accessors (`const noexcept`): `momentum()`, `weight_decay()`, `nesterov()`.
  - Allocates zero-initialized velocity buffers matching each parameter's dimensions only when `momentum > 0.0f`.
- **`ai::Adam` and `ai::AdamW` (`final : public Optimizer`):**
  - Explicit constructors `explicit Adam(std::vector<Parameter*> parameters, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.0f)` and `explicit AdamW(...)` with identical defaults, preventing accidental implicit conversion from `std::vector<Parameter*>`.
  - Accessors (`const noexcept`): `beta1()`, `beta2()`, `eps()`, `weight_decay()`, and `std::size_t step_count()` (initialized to `0`).
  - Both classes delegate shared state storage, validation, moment updates, and bias correction to an internal engine parameterized by coupled versus decoupled weight-decay mode.

## 3. Tensor / Matrix Shapes & Memory Layout
- All parameter matrices (`Parameter::data`), gradient matrices (`Parameter::grad`), and internal optimizer state matrices (`velocities`, `m`, `v`) use `Eigen::MatrixXf` (32-bit float, column-major default).
- For each registered parameter $p_i$ of shape $(R_i, C_i)$ with $R_i \ge 1, C_i \ge 1$:
  - **`SGD` (`momentum > 0.0f`):** velocity buffer $v_i$ has shape $(R_i, C_i)$, zero-initialized at construction. When `momentum == 0.0f`, no velocity buffers are allocated.
  - **`Adam` and `AdamW`:** first-moment buffer $m_i$ and second-moment buffer $v_i$ each have shape $(R_i, C_i)$, zero-initialized at construction.
- **Address & lifetime invariant:** `Optimizer` stores non-owning `Parameter*` pointers; owning `Module` / `Sequential` instances must outlive the optimizer and remain stationary in memory.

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

## 5. Error Handling & Edge Cases
- **Construction validation (`std::invalid_argument`):**
  - `Optimizer`: throws if `lr` is non-finite (`NaN`/`Inf`) or `< 0.0f`; throws if any parameter pointer is `nullptr`, `empty()`, has `!shapes_match()`, or appears more than once in `parameters`.
  - `SGD`: throws if `momentum` is non-finite or `< 0.0f`, if `weight_decay` is non-finite or `< 0.0f`, or if `nesterov == true` with `momentum <= 0.0f`.
  - `Adam` / `AdamW`: throws if `beta1` is non-finite or outside `[0.0f, 1.0f)`, `beta2` is non-finite or outside `[0.0f, 1.0f)`, `eps` is non-finite or `<= 0.0f`, or `weight_decay` is non-finite or `< 0.0f`.
- **Dynamic learning rate update (`set_lr`):** Throws `std::invalid_argument` if `lr` is non-finite or `< 0.0f`, leaving the previous `lr()` intact.
- **Runtime corruption & atomic failure (`step()`):**
  - Before modifying any parameter, velocity, moment buffer, or `step_count_`, `step()` verifies via `validate_parameters_for_step()` (and buffer-shape verification for stateful optimizers) that every parameter remains non-empty, satisfies `shapes_match()`, and matches its registered dimensions.
  - If any parameter was corrupted externally (e.g., `grad` or `data` resized), `step()` throws `std::logic_error` atomically with zero side effects on any parameter or optimizer state.
- **Empty parameter list (`{}`):** Allowed across all optimizers; `step()` and `zero_grad()` execute safely as no-ops.

## 6. Verification Plan (Spec-TDD)
- **Unit tests (`tests/test_optimizers.cpp`, registered in `tests/CMakeLists.txt` as `optimizers`):**
  - `static_assert` checks confirming `Optimizer` is abstract with a virtual destructor, `SGD`/`Adam`/`AdamW` inherit from `Optimizer`, all four classes are non-copyable and non-movable, and `Adam`/`AdamW` are not implicitly convertible from `std::vector<Parameter*>`.
  - Polymorphic usage via `std::unique_ptr<ai::Optimizer>` covering `step()`, `zero_grad()`, `lr()`, and `set_lr()`.
  - Multi-step exact analytical and `double`-reference checks ($t = 1..10$) for vanilla `SGD`, `SGD` with classical momentum (with and without weight decay), `SGD` with Nesterov momentum, `SGD` with weight decay, `Adam`, and `AdamW` (including default `beta1=0.9, beta2=0.999, eps=1e-8` with `weight_decay == 0` and `weight_decay > 0`, plus explicit divergence between coupled `Adam` and decoupled `AdamW`).
  - Gradient accumulation across multiple backward passes without `step()` clearing `grad`, followed by `zero_grad()` preserving moments and `step_count()`.
  - Dynamic `set_lr()` transitions (including `0.0f`) preserving optimizer state, and safe empty parameter list `{}` behavior.
  - Exhaustive error checks (`std::invalid_argument` on all invalid constructor arguments and `set_lr`, and atomic `std::logic_error` in `step()` when a parameter is externally corrupted).
- **Integration tests:**
  - Convex quadratic minimization convergence with `SGD`, `SGD` + momentum + Nesterov, `Adam`, and `AdamW`.
  - End-to-end training loop with `ai::Sequential` (`Linear -> ReLU/GELU -> Linear`) + `ai::CrossEntropyLoss` via `net.parameters()`, verifying sustained loss reduction and finite parameters/losses.
- **Quality gate:**
  - Zero compiler warnings (`-Wall -Wextra -Wpedantic` / `/W4 /permissive-`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
