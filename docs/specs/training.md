# Feature: Core Model/Optimizer Factories and Generic Training Engine

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/factories.hpp`, `core/include/ai/trainer.hpp`
- **Target Sources:** `core/src/factories.cpp`, `core/src/trainer.cpp`, `core/src/classification_epoch.hpp`, `core/src/metrics.cpp`
- **Target Tests:** `tests/test_trainer.cpp` (always enabled, including under `-DAI_BUILD_MODELS=OFF`)

## 1. Overview & Scope
`ai_core` promotes reusable activation/optimizer factory utilities and the dataset-agnostic supervised classification training loop from Stage 1 (`models/01_mlp/`) into namespace `ai` (`AUD-008`), allowing all future model stages (`02_cnn`, `03_rnn_attention`, `04_transformer`, `05_mini_llm`) to share configuration types, factories, and training orchestration without linking stage-specific libraries.

- **In scope (`core/`):**
  - Declarative enums and configuration structs (`ai::ActivationType`, `ai::OptimizerType`, `ai::OptimizerConfig`) alongside factory and formatting helpers (`ai::recommended_init`, `ai::to_string`, `ai::make_activation`, `ai::build_optimizer`).
  - Generic supervised classification training contracts (`ai::SchedulerStepMode`, `ai::TrainConfig`, `ai::StepMetrics`, `ai::EpochMetrics`, `ai::TrainSummary`, `ai::EpochCallback`, `ai::StepCallback`) and free function `ai::fit(...)` operating strictly against `ai::Module&`, `ai::Optimizer&`, and optional `ai::LRScheduler*` without coupling to `ai::Sequential`.
  - Support for gradient accumulation (`grad_accum_steps`, including exact scaling on trailing partial accumulation windows and partial micro-batches), optional gradient norm clipping (`max_grad_norm`), per-step or per-epoch LR scheduling, and per-optimizer-step callbacks.
  - Unifying the sample-weighted classification epoch accumulation loop inside `core/src/classification_epoch.hpp` so `ai::fit` and `ai::evaluate` (`core/src/metrics.cpp`) share one verified implementation (with `ai::evaluate` running under `ai::NoGradGuard`).
- **Out of scope (deferred to later stages):**
  - 3D/4D `Tensor` shape abstractions, model/optimizer checkpoint serialization, and regression (`MSELoss`) trainer overloads.

## 2. Public API & Contracts
Namespace: `ai`

### 2.1 `core/include/ai/factories.hpp`
- **`enum class ActivationType`:** `ReLU`, `LeakyReLU`, `ELU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`.
- **`enum class OptimizerType`:** `SGD`, `Adam`, `AdamW`.
- **`struct OptimizerConfig`:**
  - `type` (`OptimizerType`, default `OptimizerType::AdamW`).
  - `lr` (`float`, default `1e-3f`).
  - `momentum` (`float`, default `0.0f`).
  - `weight_decay` (`float`, default `0.0f`).
  - `nesterov` (`bool`, default `false`).
  - `beta1` (`float`, default `0.9f`).
  - `beta2` (`float`, default `0.999f`).
  - `eps` (`float`, default `1e-8f`).
- **`[[nodiscard]] InitStrategy recommended_init(ActivationType activation) noexcept`:**
  - Returns `InitStrategy::He` for `ReLU`, `LeakyReLU`, `ELU`, `SiLU`, and `GELU`.
  - Returns `InitStrategy::Xavier` for `Sigmoid` and `Tanh` (and as safe fallback for unrecognized enumerators).
- **`[[nodiscard]] std::string_view to_string(ActivationType activation) noexcept`:**
  - Returns canonical lowercase identifiers (`"relu"`, `"leaky_relu"`, `"elu"`, `"sigmoid"`, `"tanh"`, `"silu"`, `"gelu"`) or `"unknown"` for unrecognized enumerators.
- **`[[nodiscard]] std::string_view to_string(OptimizerType optimizer) noexcept`:**
  - Returns canonical lowercase identifiers (`"sgd"`, `"adam"`, `"adamw"`) or `"unknown"` for unrecognized enumerators.
- **`[[nodiscard]] std::unique_ptr<Module> make_activation(ActivationType activation)`:**
  - Constructs and returns the concrete `ai::Module` activation matching `activation` with default hyperparameters (`GeluApproximation::Exact` for `GELU`, default slope `0.01f` for `LeakyReLU`, default `alpha = 1.0f` for `ELU`).
  - Throws `std::invalid_argument` if `activation` is not a valid `ActivationType` enumerator.
- **`[[nodiscard]] std::unique_ptr<Optimizer> build_optimizer(const OptimizerConfig& config, std::vector<Parameter*> parameters)`:**
  - Instantiates `ai::SGD`, `ai::Adam`, or `ai::AdamW` bound to `parameters` using the corresponding hyperparameters from `config` (leaving irrelevant optimizer-family fields ignored when defaults or unused fields are present).
  - Throws `std::invalid_argument` if `config.type` is invalid or any underlying optimizer validation fails.

### 2.2 `core/include/ai/trainer.hpp`
- **`enum class SchedulerStepMode`:**
  - `PerStep`: invokes `scheduler->step()` immediately after each completed optimizer step (including trailing partial accumulation windows).
  - `PerEpoch`: invokes `scheduler->step()` once at the end of each training epoch (after training and optional validation).
- **`struct TrainConfig`:**
  - `batch_size` (`Eigen::Index`, default `64`, must be `> 0`).
  - `epochs` (`int`, default `10`, must be `> 0`).
  - `seed` (`std::uint32_t`, default `42U`, explicit RNG seed passed to training `DataLoader`).
  - `shuffle` (`bool`, default `true`).
  - `drop_last` (`bool`, default `false`).
  - `grad_accum_steps` (`std::size_t`, default `1`, must be `>= 1`).
  - `max_grad_norm` (`std::optional<double>`, default `std::nullopt`; when engaged, must be finite and `> 0.0`).
  - `scheduler_step_mode` (`SchedulerStepMode`, default `SchedulerStepMode::PerEpoch`).
- **`struct StepMetrics`:**
  - `epoch` (`int`, default `0`, 1-based epoch index).
  - `step` (`std::size_t`, default `0`, 1-based global optimizer step counter across `fit()`).
  - `epoch_step` (`std::size_t`, default `0`, 1-based optimizer step counter within the current epoch).
  - `loss` (`float`, default `0.0f`, exact sample-weighted per-sample mean loss over the accumulation window).
  - `lr` (`float`, default `0.0f`, active optimizer `lr()` applied during this optimizer step).
  - `grad_norm` (`std::optional<double>`, populated with the pre-clip total L2 gradient norm when `max_grad_norm` is engaged).
- **`struct EpochMetrics`:**
  - `epoch` (`int`, default `0`, 1-based epoch index).
  - `train_loss` (`float`, default `0.0f`, exact sample-weighted per-sample mean loss over the epoch).
  - `train_accuracy` (`float`, default `0.0f`, fraction of correctly classified active training samples in `[0.0f, 1.0f]`).
  - `val_metrics` (`std::optional<EvaluationResult>`, populated when `val_dataset != nullptr`).
  - `elapsed_seconds` (`double`, default `0.0`, wall-clock epoch duration measured via `std::chrono::steady_clock`).
- **`struct TrainSummary`:**
  - `history` (`std::vector<EpochMetrics>`, one entry per completed epoch in order `1 .. epochs`).
  - `test_metrics` (`std::optional<EvaluationResult>`, populated after the final epoch when `test_dataset != nullptr`).
- **`using EpochCallback = std::function<void(const EpochMetrics&)>`:**
  - Optional observer invoked once after each completed epoch with a const reference to the recorded `EpochMetrics`.
- **`using StepCallback = std::function<void(const StepMetrics&)>`:**
  - Optional observer invoked once after each completed optimizer step (after optional `clip_grad_norm` and `optimizer.step()`, before `scheduler->step()` in `PerStep` mode) with a const reference to the recorded `StepMetrics`.
- **`[[nodiscard]] TrainSummary fit(...)` overloads:**
  - Convenience default overload accepting `Module& model`, `Optimizer& optimizer`, `const Dataset& train_dataset`, `const TrainConfig& config`, `const Dataset* val_dataset = nullptr`, `const Dataset* test_dataset = nullptr`, `const EpochCallback& on_epoch = {}`, `LRScheduler* scheduler = nullptr`, and `const StepCallback& on_step = {}`, instantiating `CrossEntropyLoss(Reduction::Mean)` and delegating to the explicit `CrossEntropyLoss&` overload.
  - Explicit loss overloads accepting `Module& model`, `Optimizer& optimizer`, `CrossEntropyLoss& loss_fn` (or `NLLLoss& loss_fn`), `const Dataset& train_dataset`, `const TrainConfig& config`, `const Dataset* val_dataset = nullptr`, `const Dataset* test_dataset = nullptr`, `const EpochCallback& on_epoch = {}`, `LRScheduler* scheduler = nullptr`, and `const StepCallback& on_step = {}`.
  - Operates strictly through `ai::Module&`, `ai::Optimizer&`, `ai::LRScheduler*`, `ai::DataLoader`, and `ai::evaluate`, with zero dependency on `ai::Sequential`.
  - For each epoch `1 .. config.epochs`: sets `model.set_training(true)`, delegates batch iteration, gradient accumulation, clipping, stepping, `PerStep` scheduling, `on_step`, and weighted metric accumulation to the shared internal `run_classification_epoch` helper, evaluates `val_dataset` via `ai::evaluate` (under `NoGradGuard` and evaluation mode) if provided, invokes `scheduler->step()` when `scheduler != nullptr && config.scheduler_step_mode == SchedulerStepMode::PerEpoch`, records `elapsed_seconds`, appends `EpochMetrics`, and invokes `on_epoch` if callable.
  - Evaluates `test_dataset` after the final epoch via `ai::evaluate` if provided and populates `TrainSummary::test_metrics`.

### 2.3 Shared Internal Weighted Epoch Loop (`core/src/classification_epoch.hpp`)
- Parameterized internal helper `run_classification_epoch` shared by `core/src/metrics.cpp` (`evaluate`) and `core/src/trainer.cpp` (`fit`).
- When passed `Optimizer* optimizer != nullptr`:
  - Accumulates gradients across windows of up to `grad_accum_steps` micro-batches (with trailing partial windows of size `W <= grad_accum_steps` at epoch end).
  - Calls `optimizer->zero_grad()` only at the beginning of each accumulation window (and at window end after `step()` if any micro-batches remain in subsequent windows).
  - For `Reduction::Mean` without `ignore_index`, pre-scales the backward loss gradient for micro-batch `m` by `batch_samples / window_total_samples` (equals `1 / K` when all `K` micro-batches in the window share size `B`, and `B_m / sum(B_j)` on trailing partial windows or trailing partial batches) so accumulated parameter gradients match a single effective batch of size `window_total_samples` identically. When `ignore_index` is engaged under `Reduction::Mean`, scales `loss_fn.backward()` by `valid_samples` and normalizes accumulated parameter gradients by `1 / window_valid_samples` before clipping. Under `Reduction::Sum`, passes unscaled `loss_fn.backward()`.
  - At the end of each accumulation window: optionally applies `clip_grad_norm(optimizer->parameters(), *max_grad_norm)` (recording `grad_norm`), calls `optimizer->step()`, invokes `on_step` with `StepMetrics` (reporting `lr` used for the step), and if `scheduler != nullptr && scheduler_step_mode == PerStep`, calls `scheduler->step()`.
- When passed `optimizer == nullptr`, runs forward and loss computation only (under `evaluate`'s RAII `TrainingModeGuard` and `NoGradGuard`).
- Accumulates sample-weighted loss in 64-bit `double` precision using active non-ignored sample counts (returning `0.0f` when total active samples is `0`), counts top-1 predictions via `count_correct(..., ignore_index)`, and returns an `EvaluationResult`.

## 3. Tensor / Matrix Shapes & Memory Layout
- Input mini-batches from `DataLoader` have shape `(B_actual, D)` in `Eigen::MatrixXf` with integer targets of length `B_actual`, where `1 <= B_actual <= config.batch_size`.
- `model.forward(batch.inputs)` must return `(B_actual, C)` logits (for `CrossEntropyLoss`) or log-probabilities (for `NLLLoss`) with `C >= 1`.
- Non-owning references and pointers (`Module&`, `Optimizer&`, `const Dataset&`, `val_dataset`, `test_dataset`) must remain valid for the full duration of `fit(...)`; `build_optimizer` stores non-owning `Parameter*` pointers whose owning `Module` must outlive the returned `Optimizer`.

## 4. Mathematical Formulation & Numerical Invariants
- **Initialization mapping:** `recommended_init` pairs rectified/unbounded activations (`ReLU`, `LeakyReLU`, `ELU`, `SiLU`, `GELU`) with Kaiming `He` scaling and saturating activations (`Sigmoid`, `Tanh`) with Glorot `Xavier` scaling.
- **Weighted epoch loss & accuracy:** Both `train_loss` (in `EpochMetrics`) and `val_metrics` / `test_metrics` (in `EvaluationResult`) compute exact sample-weighted per-sample mean loss across variable-sized batches (`drop_last == false` trailing partial batches and `Reduction::Mean` / `Reduction::Sum`) using `double` summation before casting to `float`.
- **Reproducibility:** Identical `TrainConfig::seed`, `shuffle`, `drop_last`, model seed, and optimizer hyperparameters produce bitwise identical training trajectories and evaluations across runs.
- **Gradient accumulation equivalence:** Accumulating `K` micro-batches of size `B` (or a trailing partial window of `W <= K` micro-batches totaling `N_window` samples) produces parameter gradients and updated weights numerically equivalent to a single mini-batch of size `N_window` (assuming deterministic non-stochastic modules or fixed masks).
- **Training/Evaluation mode invariant:** `fit` activates `model.set_training(true)` on every training epoch, while validation and test evaluations delegate to `ai::evaluate` so `Dropout` is disabled and `NoGradGuard` prevents activation-cache mutation during evaluation, restoring `model.is_training() == true` and `is_grad_enabled() == true` via RAII afterward.

## 5. Error Handling & Edge Cases
- `make_activation` throws `std::invalid_argument` on unrecognized `ActivationType` enumerators.
- `build_optimizer` throws `std::invalid_argument` on unrecognized `OptimizerType` enumerators or invalid hyperparameters/parameter lists propagated from `ai::SGD`, `ai::Adam`, or `ai::AdamW`.
- `fit` throws `std::invalid_argument` prior to epoch 1 if `train_dataset.size() <= 0`, `train_dataset.feature_dim() <= 0`, `config.batch_size <= 0`, `config.epochs <= 0`, `config.grad_accum_steps == 0`, `config.max_grad_norm` is engaged and (`!std::isfinite(*config.max_grad_norm) || *config.max_grad_norm <= 0.0`), `config.scheduler_step_mode` is unrecognized, `train_loader.num_batches() <= 0` (such as `drop_last == true` with `batch_size > train_dataset.size()`), or if `val_dataset` / `test_dataset` is non-null and either empty or has `feature_dim() != train_dataset.feature_dim()`.
- Exceptions thrown by `model.forward()`, `model.backward()`, `loss_fn`, `optimizer.step()`, `on_step`, `scheduler->step()`, or `on_epoch` propagate cleanly to the caller; any exception inside `ai::evaluate` restores both `model.is_training()` and `is_grad_enabled()` via RAII.

## 6. Verification Plan (Spec-TDD)
- **Always-active Core Tests (`tests/test_trainer.cpp`, registered as `trainer` even when `-DAI_BUILD_MODELS=OFF`):**
  - `factories`: verify `recommended_init`, `to_string` (including invalid enum fallback `"unknown"`), `make_activation` across all seven `ActivationType` enumerators plus invalid-enum `std::invalid_argument`, and `build_optimizer` across `SGD`, `Adam`, `AdamW`, invalid `OptimizerType`, invalid hyperparameters, and null `Parameter*`.
  - `fit` against non-`Sequential` `ai::Module&` implementations: test both a standalone `ai::Linear` module and a custom `ai::Module` subclass (non-`Sequential`, with `Dropout` / nested layers) to prove `ai::fit` is genuinely decoupled from `Sequential`.
  - `fit` with both default `CrossEntropyLoss`, explicit `CrossEntropyLoss(Reduction::Sum)`, and explicit `NLLLoss(Reduction::Mean)` (matching exact sample-weighted loss across partial batches).
  - Lifecycle, `EpochCallback` ordering and mode preservation (`is_training() == true` inside callback and after `fit`), `val_dataset` / `test_dataset` optionality, `drop_last = true` behavior, `shuffle = false` seed invariance, `shuffle = true` bitwise seed reproducibility and seed divergence, and convergence on synthetic non-linear classification data.
  - Exhaustive validation error checks (`std::invalid_argument` on invalid `TrainConfig` including `grad_accum_steps == 0`, invalid `max_grad_norm`, invalid `SchedulerStepMode`, zero-batch `drop_last`, empty or mismatched `train`/`val`/`test` datasets, and propagation of `std::logic_error` from an empty `Sequential` passed directly to `fit`).
  - `grad_accum_steps` numerical equivalence checks comparing 1 batch of size `B * K` against `K` micro-batches of size `B`, plus trailing partial-window equivalence (`N` not divisible by `B * K` and `drop_last == false` with trailing partial micro-batch) under both `Reduction::Mean` and `Reduction::Sum`.
  - `max_grad_norm` clipping integration, `StepCallback` step counts and metrics, and `LRScheduler` integration under both `SchedulerStepMode::PerStep` and `SchedulerStepMode::PerEpoch`.
- **Stage 1 Regression Suite (`tests/test_mlp.cpp`, `tests/test_mlp_e2e.cpp`):**
  - Verify existing `ai::mlp` wrappers delegate cleanly to `ai_core` without breaking any Stage 1 unit or E2E test.
- **Quality Gate:**
  - Zero warnings across `Release`, `Debug` (without `eigen_assert`), `-DAI_BUILD_MODELS=OFF` (with `trainer` active and passing), strict warning flags (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast`), and `doxygen Doxyfile` (`WARN_AS_ERROR = YES`).
