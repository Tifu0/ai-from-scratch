# Feature: Core Model/Optimizer Factories and Generic Training Engine

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/factories.hpp`, `core/include/ai/trainer.hpp`
- **Target Sources:** `core/src/factories.cpp`, `core/src/trainer.cpp`, `core/src/classification_epoch.hpp`, `core/src/metrics.cpp`
- **Target Tests:** `tests/test_trainer.cpp` (always enabled, including under `-DAI_BUILD_MODELS=OFF`)

## 1. Overview & Scope
`ai_core` promotes reusable activation/optimizer factory utilities and the dataset-agnostic supervised classification training loop from Stage 1 (`models/01_mlp/`) into namespace `ai` (`AUD-008`), allowing all future model stages (`02_cnn`, `03_rnn_attention`, `04_transformer`, `05_mini_llm`) to share configuration types, factories, and training orchestration without linking stage-specific libraries.

- **In scope (`core/`):**
  - Declarative enums and configuration structs (`ai::ActivationType`, `ai::OptimizerType`, `ai::OptimizerConfig`) alongside factory and formatting helpers (`ai::recommended_init`, `ai::to_string`, `ai::make_activation`, `ai::build_optimizer`).
  - Generic supervised classification training contracts (`ai::TrainConfig`, `ai::EpochMetrics`, `ai::TrainSummary`, `ai::EpochCallback`) and free function `ai::fit(...)` operating strictly against `ai::Module&` and `ai::Optimizer&` without coupling to `ai::Sequential`.
  - Unifying the sample-weighted classification epoch accumulation loop inside `core/src/classification_epoch.hpp` so `ai::fit` and `ai::evaluate` (`core/src/metrics.cpp`) share one verified implementation.
- **Out of scope (deferred to Phase 2B):**
  - 3D/4D `Tensor` shape abstractions, per-parameter optimizer `ParamGroup`s, gradient clipping, learning-rate schedulers (`LRScheduler`), model/optimizer checkpoint serialization, and regression (`MSELoss`) trainer overloads.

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
- **`struct TrainConfig`:**
  - `batch_size` (`Eigen::Index`, default `64`, must be `> 0`).
  - `epochs` (`int`, default `10`, must be `> 0`).
  - `seed` (`std::uint32_t`, default `42U`, explicit RNG seed passed to training `DataLoader`).
  - `shuffle` (`bool`, default `true`).
  - `drop_last` (`bool`, default `false`).
- **`struct EpochMetrics`:**
  - `epoch` (`int`, default `0`, 1-based epoch index).
  - `train_loss` (`float`, default `0.0f`, exact sample-weighted per-sample mean loss over the epoch).
  - `train_accuracy` (`float`, default `0.0f`, fraction of correctly classified training samples in `[0.0f, 1.0f]`).
  - `val_metrics` (`std::optional<EvaluationResult>`, populated when `val_dataset != nullptr`).
  - `elapsed_seconds` (`double`, default `0.0`, wall-clock epoch duration measured via `std::chrono::steady_clock`).
- **`struct TrainSummary`:**
  - `history` (`std::vector<EpochMetrics>`, one entry per completed epoch in order `1 .. epochs`).
  - `test_metrics` (`std::optional<EvaluationResult>`, populated after the final epoch when `test_dataset != nullptr`).
- **`using EpochCallback = std::function<void(const EpochMetrics&)>`:**
  - Optional observer invoked once after each completed epoch with a const reference to the recorded `EpochMetrics`.
- **`[[nodiscard]] TrainSummary fit(...)` overloads:**
  - Convenience default overload accepting `Module& model`, `Optimizer& optimizer`, `const Dataset& train_dataset`, `const TrainConfig& config`, `const Dataset* val_dataset = nullptr`, `const Dataset* test_dataset = nullptr`, and `const EpochCallback& on_epoch = {}`, instantiating `CrossEntropyLoss(Reduction::Mean)` and delegating to the explicit `CrossEntropyLoss&` overload.
  - Explicit loss overloads accepting `Module& model`, `Optimizer& optimizer`, `CrossEntropyLoss& loss_fn` (or `NLLLoss& loss_fn`), `const Dataset& train_dataset`, `const TrainConfig& config`, `const Dataset* val_dataset = nullptr`, `const Dataset* test_dataset = nullptr`, and `const EpochCallback& on_epoch = {}`.
  - Operates strictly through `ai::Module&` (`forward`, `backward`, `set_training`, `is_training`), `ai::Optimizer&` (`zero_grad`, `step`), `ai::DataLoader`, and `ai::evaluate`, with zero dependency on `ai::Sequential`.
  - For each epoch `1 .. config.epochs`: sets `model.set_training(true)`, delegates batch iteration and weighted metric accumulation to the shared internal `run_classification_epoch` helper (preserving the initial epoch-0 permutation from `DataLoader` on `epoch == 1` and calling `reset()` for `epoch > 1`), evaluates `val_dataset` via `ai::evaluate` if provided (restoring `model.is_training() == true` via RAII), records `elapsed_seconds`, appends `EpochMetrics`, and invokes `on_epoch` if callable.
  - Evaluates `test_dataset` after the final epoch via `ai::evaluate` if provided and populates `TrainSummary::test_metrics`.

### 2.3 Shared Internal Weighted Epoch Loop (`core/src/classification_epoch.hpp`)
- Parameterized internal helper `run_classification_epoch` shared by `core/src/metrics.cpp` (`evaluate`) and `core/src/trainer.cpp` (`fit`).
- When passed `Optimizer* optimizer != nullptr`, runs `optimizer->zero_grad()` before `model.forward(...)`, and `model.backward(loss_fn.backward())` + `optimizer->step()` after `loss_fn.forward(...)`.
- When passed `optimizer == nullptr`, runs forward and loss computation only (under `evaluate`'s RAII `TrainingModeGuard`).
- Accumulates sample-weighted loss in 64-bit `double` precision (multiplying `batch_loss` by `batch_samples` under `Reduction::Mean` or summing `batch_loss` directly under `Reduction::Sum`), counts top-1 predictions via `count_correct`, and returns an `EvaluationResult` containing exact per-sample mean loss and global accuracy.

## 3. Tensor / Matrix Shapes & Memory Layout
- Input mini-batches from `DataLoader` have shape `(B_actual, D)` in `Eigen::MatrixXf` with integer targets of length `B_actual`, where `1 <= B_actual <= config.batch_size`.
- `model.forward(batch.inputs)` must return `(B_actual, C)` logits (for `CrossEntropyLoss`) or log-probabilities (for `NLLLoss`) with `C >= 1`.
- Non-owning references and pointers (`Module&`, `Optimizer&`, `const Dataset&`, `val_dataset`, `test_dataset`) must remain valid for the full duration of `fit(...)`; `build_optimizer` stores non-owning `Parameter*` pointers whose owning `Module` must outlive the returned `Optimizer`.

## 4. Mathematical Formulation & Numerical Invariants
- **Initialization mapping:** `recommended_init` pairs rectified/unbounded activations (`ReLU`, `LeakyReLU`, `ELU`, `SiLU`, `GELU`) with Kaiming `He` scaling and saturating activations (`Sigmoid`, `Tanh`) with Glorot `Xavier` scaling.
- **Weighted epoch loss & accuracy:** Both `train_loss` (in `EpochMetrics`) and `val_metrics` / `test_metrics` (in `EvaluationResult`) compute exact sample-weighted per-sample mean loss across variable-sized batches (`drop_last == false` trailing partial batches and `Reduction::Mean` / `Reduction::Sum`) using `double` summation before casting to `float`.
- **Reproducibility:** Identical `TrainConfig::seed`, `shuffle`, `drop_last`, model seed, and optimizer hyperparameters produce bitwise identical training trajectories and evaluations across runs.
- **Training/Evaluation mode invariant:** `fit` activates `model.set_training(true)` on every training epoch, while validation and test evaluations delegate to `ai::evaluate` so `Dropout` is disabled during evaluation and `model.is_training() == true` is restored via RAII afterward.

## 5. Error Handling & Edge Cases
- `make_activation` throws `std::invalid_argument` on unrecognized `ActivationType` enumerators.
- `build_optimizer` throws `std::invalid_argument` on unrecognized `OptimizerType` enumerators or invalid hyperparameters/parameter lists propagated from `ai::SGD`, `ai::Adam`, or `ai::AdamW`.
- `fit` throws `std::invalid_argument` prior to epoch 1 if `train_dataset.size() <= 0`, `train_dataset.feature_dim() <= 0`, `config.batch_size <= 0`, `config.epochs <= 0`, `train_loader.num_batches() <= 0` (such as `drop_last == true` with `batch_size > train_dataset.size()`), or if `val_dataset` / `test_dataset` is non-null and either empty or has `feature_dim() != train_dataset.feature_dim()`.
- Exceptions thrown by `model.forward()`, `model.backward()`, `loss_fn`, `optimizer.step()`, or `on_epoch` propagate cleanly to the caller; any exception inside `ai::evaluate` restores `model.is_training()` via RAII.

## 6. Verification Plan (Spec-TDD)
- **Always-active Core Tests (`tests/test_trainer.cpp`, registered as `trainer` even when `-DAI_BUILD_MODELS=OFF`):**
  - `factories`: verify `recommended_init`, `to_string` (including invalid enum fallback `"unknown"`), `make_activation` across all seven `ActivationType` enumerators plus invalid-enum `std::invalid_argument`, and `build_optimizer` across `SGD`, `Adam`, `AdamW`, invalid `OptimizerType`, invalid hyperparameters, and null `Parameter*`.
  - `fit` against non-`Sequential` `ai::Module&` implementations: test both a standalone `ai::Linear` module and a custom `ai::Module` subclass (non-`Sequential`, with `Dropout` / nested layers) to prove `ai::fit` is genuinely decoupled from `Sequential`.
  - `fit` with both default `CrossEntropyLoss`, explicit `CrossEntropyLoss(Reduction::Sum)`, and explicit `NLLLoss(Reduction::Mean)` (matching exact sample-weighted loss across partial batches).
  - Lifecycle, `EpochCallback` ordering and mode preservation (`is_training() == true` inside callback and after `fit`), `val_dataset` / `test_dataset` optionality, `drop_last = true` behavior, `shuffle = false` seed invariance, `shuffle = true` bitwise seed reproducibility and seed divergence, and convergence on synthetic non-linear classification data.
  - Exhaustive validation error checks (`std::invalid_argument` on invalid `TrainConfig`, zero-batch `drop_last`, empty or mismatched `train`/`val`/`test` datasets, and propagation of `std::logic_error` from an empty `Sequential` passed directly to `fit`).
- **Stage 1 Regression Suite (`tests/test_mlp.cpp`, `tests/test_mlp_e2e.cpp`):**
  - Verify existing `ai::mlp` wrappers delegate cleanly to `ai_core` without breaking any Stage 1 unit or E2E test.
- **Quality Gate:**
  - Zero warnings across `Release`, `Debug` (without `eigen_assert`), `-DAI_BUILD_MODELS=OFF` (with `trainer` active and passing), strict warning flags (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast`), and `doxygen Doxyfile` (`WARN_AS_ERROR = YES`).
