# Feature: Stage 1 Configurable MLP (`models/01_mlp/`)

- **Status:** `Implemented`
- **Target Headers:** `models/01_mlp/mlp_model.hpp`, `models/01_mlp/mlp_trainer.hpp`, `models/01_mlp/mlp_cli.hpp`
- **Target Sources:** `models/01_mlp/mlp_model.cpp`, `models/01_mlp/mlp_trainer.cpp`, `models/01_mlp/mlp_cli.cpp`, `models/01_mlp/main.cpp`
- **Target Build Files:** `models/01_mlp/CMakeLists.txt`, `models/CMakeLists.txt`, `tests/CMakeLists.txt`
- **Target Tests:** `tests/test_mlp.cpp`, `tests/test_mlp_e2e.cpp` (registered when `TARGET ai_mlp` / `TARGET ai_mlp_lib` is built; disabled cleanly under `-DAI_BUILD_MODELS=OFF`)

## 1. Overview & Scope
Stage 1 provides a modular static library (`ai_mlp_lib`) and CLI executable (`ai_mlp`) under namespace `ai::mlp` to construct, train, and evaluate configurable Multi-Layer Perceptrons over big-endian IDX binary datasets (MNIST, Fashion-MNIST, KMNIST, EMNIST, and synthetic `ai::Dataset` instances).

- **In scope (`models/01_mlp/`):**
  - Stage 1 MLP configuration (`MLPConfig`) and topology builder (`build_mlp`) composing `ai_core` layers (`ai::Linear`, `ai::make_activation`, `ai::Dropout`), while re-exporting generic activation/optimizer configuration types and factories (`ActivationType`, `OptimizerType`, `OptimizerConfig`, `recommended_init`, `to_string`, `build_optimizer`) from `ai_core` (`core/include/ai/factories.hpp`).
  - Thin Stage 1 wrapper `train_mlp` validating non-empty `ai::Sequential` inputs and delegating supervised training to `ai::fit` (`core/include/ai/trainer.hpp`), re-exporting `TrainConfig`, `EpochMetrics`, `TrainSummary`, and `EpochCallback` into `ai::mlp`.
  - Strict command-line argument parser and usage formatter for IDX dataset loading, architecture hyperparameters, optimizer selection, and training execution, reusing shared strict CLI and seed helpers from `models/common/` (`ai_models_common`).
  - Lightweight `main.cpp` entrypoint connecting CLI parsing, `ai::MNISTLoader`, dynamic class-count inference, model/optimizer construction, training progress reporting, and final test evaluation.
- **Out of scope:**
  - Generic trainer and factory implementations (promoted to `ai_core` in `docs/specs/training.md`), checkpoint serialization, learning-rate schedulers, data augmentation, or CSV dataset loaders.

## 2. Public API & Contracts
Namespace: `ai::mlp`

### 2.1 `models/01_mlp/mlp_model.hpp`
- **Re-exported from `ai_core` (`core/include/ai/factories.hpp`, see `docs/specs/training.md`):**
  - `ActivationType`, `OptimizerType`, `OptimizerConfig`, `recommended_init`, `to_string(ActivationType)`, `to_string(OptimizerType)`, and `build_optimizer` are imported into namespace `ai::mlp` via `using` aliases/declarations so Stage 1 callers retain compatibility without duplicating factory code.
- **`struct MLPConfig`:**
  - `input_dim` (`Eigen::Index`, default `784`, must be `> 0`).
  - `num_classes` (`Eigen::Index`, default `10`, must be `>= 1`).
  - `hidden_dims` (`std::vector<Eigen::Index>`, default `{256, 128}`; may be empty for a linear baseline; every entry must be `> 0`).
  - `activation` (`ActivationType`, default `ActivationType::ReLU`).
  - `dropout` (`float`, default `0.0f`, must be finite and in `[0.0f, 1.0f)`).
  - `seed` (`std::uint32_t`, default `42U`).
- **`std::unique_ptr<ai::Sequential> build_mlp(const MLPConfig& config)`:**
  - Validates `config` dimensions, `dropout` bounds, and `activation` enumerator before allocation.
  - Builds hidden blocks sequentially: for each hidden width `h`, appends `ai::Linear(prev_dim, h, ai::recommended_init(config.activation), layer_seed)` with a deterministic per-layer seed derived from `config.seed`, followed by `ai::make_activation(config.activation)`, and appends `ai::Dropout(config.dropout, dropout_seed)` if and only if `config.dropout > 0.0f`.
  - Appends the output projection `ai::Linear(prev_dim, config.num_classes, ai::InitStrategy::Xavier, out_seed)` without trailing `Softmax` or `LogSoftmax`, producing raw logits compatible with `ai::CrossEntropyLoss`.

### 2.2 `models/01_mlp/mlp_trainer.hpp`
- **Re-exported from `ai_core` (`core/include/ai/trainer.hpp`, see `docs/specs/training.md`):**
  - `TrainConfig`, `EpochMetrics`, `TrainSummary`, and `EpochCallback` are imported into namespace `ai::mlp` via `using` aliases.
- **`TrainSummary train_mlp(...)`:**
  - Signature accepts `ai::Sequential& model`, `ai::Optimizer& optimizer`, `const ai::Dataset& train_dataset`, `const TrainConfig& config`, `const ai::Dataset* val_dataset = nullptr`, `const ai::Dataset* test_dataset = nullptr`, and `const EpochCallback& on_epoch = {}`.
  - Validates `!model.empty()` (throwing `std::invalid_argument` if empty) and delegates all remaining validation, training execution, validation evaluation, and test evaluation directly to `ai::fit(...)`.

### 2.3 `models/01_mlp/mlp_cli.hpp` and `models/01_mlp/main.cpp`
- **`struct CLIConfig`:**
  - `data_dir` (`std::filesystem::path`, default `"data"`).
  - `train_images_path`, `train_labels_path`, `test_images_path`, `test_labels_path` (`std::optional<std::filesystem::path>`).
  - `mlp` (`MLPConfig`), `optimizer` (`OptimizerConfig`), `train` (`TrainConfig`).
  - `max_train_samples`, `max_test_samples`, `num_classes` (`std::optional<Eigen::Index>`).
  - `show_help` (`bool`, default `false`).
- **`struct DatasetPaths` & `DatasetPaths resolve_dataset_paths(const CLIConfig& config)`:**
  - Resolves omitted optional file paths inside `config.data_dir` to `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, and `t10k-labels-idx1-ubyte`.
- **`CLIConfig parse_args(int argc, char* argv[])`:**
  - Parses `--data-dir`, `--train-images`, `--train-labels`, `--test-images`, `--test-labels`, `--hidden` (comma-separated positive integers or `none`), `--activation` (`relu|leaky_relu|elu|sigmoid|tanh|silu|gelu`), `--dropout`, `--optimizer` (`sgd|adam|adamw`), `--lr`, `--momentum`, `--nesterov`, `--weight-decay`, `--beta1`, `--beta2`, `--eps`, `--batch-size`, `--epochs`, `--seed`, `--max-train`, `--max-test`, `--num-classes`, `--no-shuffle`, `--drop-last`, and `-h`/`--help`.
  - Rejects `argc <= 0`, `argv == nullptr`, and empty filesystem paths on `--data-dir`, `--train-images`, `--train-labels`, `--test-images`, and `--test-labels` via `ai::models::parse_non_empty_path`.
  - Uses strict decimal/scientific float parsing (`std::from_chars` with `std::chars_format::general`): rejects empty strings, leading whitespace (e.g., `"  0.01"`), hexadecimal float literals (e.g., `"0x1p-2"`), trailing garbage, non-finite values, and values that underflow to zero or overflow to infinity, while accepting valid finite IEEE-754 float32 subnormals (such as `1e-40`) that represent non-zero positive values.
  - Validates optimizer-flag compatibility regardless of argument order: rejects `--momentum` or `--nesterov` when `--optimizer` is `adam` or `adamw`, and rejects `--beta1`, `--beta2`, or `--eps` when `--optimizer` is `sgd`.
  - Applies optimizer-aware learning rate defaults: when `--optimizer sgd` is selected and `--lr` is not explicitly provided, sets `optimizer.lr = 0.05f`; otherwise retains `1e-3f`.
  - Applies `--seed` deterministically to both `mlp.seed` and `train.seed`, and propagates `--num-classes` to both `CLIConfig::num_classes` and `mlp.num_classes`.
- **`std::string usage_text(std::string_view program_name)`:**
  - Formats concise CLI usage instructions and supported options.
- **`main.cpp`:**
  - Parses CLI arguments, prints usage on `show_help`, loads IDX train and test datasets via `ai::MNISTLoader::load`, checks feature-dimension agreement, infers `num_classes = train_dataset.targets().maxCoeff() + 1` strictly from `train_dataset` when `CLIConfig::num_classes` is omitted (never peeking at `test_dataset` labels), validates before building the model or starting Epoch 1 that every label in both `train_dataset` and `test_dataset` falls in `[0, num_classes - 1]`, builds the MLP and optimizer, runs `train_mlp` printing epoch metrics, prints the final test summary, and reports any exceptions to `std::cerr` with exit code `1`.

## 3. Tensor / Matrix Shapes & Memory Layout
- Input mini-batches have shape `(B, input_dim)` in Row-Major `ai::Tensor`, where `input_dim == train_dataset.feature_dim()` (for 28x28 IDX images, `784`).
- Hidden layers transform `(B, D_prev)` to `(B, h)` sequentially; the final `Linear` layer outputs raw logits of shape `(B, num_classes)`.
- Targets are 1D `ai::IntTensor` of shape `(B)` with `std::int32_t` class indices in `[0, num_classes - 1]`.
- `build_optimizer` holds non-owning `ai::Parameter*` pointers owned by the `ai::Sequential` instance; the `ai::Sequential` instance must outlive both the `ai::Optimizer` and any `train_mlp` call.

## 4. Mathematical Formulation & Numerical Invariants
- **Initialization:** Hidden layers use `He` (`sqrt(2 / D_in)`) for rectified/unbounded non-linearities (`ReLU`, `LeakyReLU`, `ELU`, `SiLU`, `GELU`) and `Xavier` (`sqrt(2 / (D_in + D_out))`) for saturating activations (`Sigmoid`, `Tanh`) and the output logits projection.
- **Seed Derivation:** Each `Linear` and `Dropout` module receives a distinct deterministic 32-bit seed derived via `ai::models::derive_seed(config.seed, module_index)` (`models/common/seed_utils.hpp`, SplitMix32 over a Weyl sequence).
- **Loss & Accuracy Accumulation:** Training epoch loss accumulates `static_cast<double>(batch_loss) * static_cast<double>(batch_samples)` in `double` precision over variable-sized trailing batches and divides by `total_samples` to yield an exact sample-weighted epoch mean.
- **Evaluation Mode Guarantee:** Validation and test evaluations inside `train_mlp` delegate to `ai::evaluate`, disabling `Dropout` during evaluation and restoring `is_training()` via RAII.

## 5. Error Handling & Edge Cases
- `build_mlp` throws `std::invalid_argument` when `input_dim <= 0`, `num_classes < 1`, any `hidden_dims` entry is `<= 0`, `dropout` is non-finite or outside `[0.0f, 1.0f)`, or `activation` is invalid.
- `build_optimizer` throws `std::invalid_argument` for invalid `OptimizerType` values or invalid hyperparameters/parameter lists propagated from `ai::SGD`, `ai::Adam`, or `ai::AdamW`.
- `train_mlp` throws `std::invalid_argument` when `model.empty()`, `train_dataset.size() <= 0`, `config.batch_size <= 0`, `config.epochs <= 0`, `train_loader.num_batches() == 0` (such as `drop_last == true` with `batch_size > train_dataset.size()`), or `val_dataset`/`test_dataset` are empty or have a different `feature_dim()` than `train_dataset`.
- `parse_args` throws `std::invalid_argument` on unknown flags, unexpected positional arguments, missing option values, malformed or leading-whitespace/hex integer/float tokens, out-of-range or non-finite numeric arguments, empty `--hidden` segments, invalid activation/optimizer names, `nullptr` `argv` entries, or optimizer-incompatible hyperparameter flags (`--momentum`/`--nesterov` with `adam`/`adamw`; `--beta1`/`--beta2`/`--eps` with `sgd`).
- `main.cpp` validates before Epoch 1 that `train_dataset` and `test_dataset` have matching `feature_dim()` and that all training and test labels lie in `[0, num_classes - 1]`, throwing `std::invalid_argument` immediately if `test_dataset` contains an unseen class under inferred `num_classes` or if explicit `--num-classes` is insufficient; `main.cpp` catches `std::exception`, prints diagnostic context to `std::cerr`, and returns exit status `1`.

## 6. Verification Plan (Spec-TDD)
- **Unit & Integration Tests (`tests/test_mlp.cpp`, registered as `mlp`):**
  - `parse_args`: defaults (`AdamW`, `lr = 1e-3f`), SGD smart default (`lr = 0.05f`), explicit `--lr` override in any flag order, valid subnormal floats (`1e-40`), rejection of leading whitespace (`"  0.01"`) and hex floats (`"0x1p-2"`), rejection of optimizer-incompatible flags in any order, `argc == 0` and `nullptr` `argv` handling, `--hidden 128,64` and `--hidden none`, all seven activations, all three optimizers, `to_string` valid and invalid-enum (`"unknown"`) outputs, `--seed`, `--no-shuffle`, `--drop-last`, `--help`, path resolution, and `std::invalid_argument` on malformed/unknown inputs.
  - `build_mlp` and `build_optimizer`: linear baseline (`hidden_dims = {}`), single/multi-hidden topologies across all seven activations (`ReLU`, `LeakyReLU`, `ELU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`), exact presence/absence of `ai::Dropout` layers (`dropout == 0.0f` vs `> 0.0f`), `recommended_init` mapping, deterministic reproducibility by `seed`, and invalid config/hyperparameter rejection.
  - `train_mlp`: dataset compatibility checks, `val_dataset` and `test_dataset` integration, `shuffle = false` (`--no-shuffle`) and `drop_last = true` behavior, exact per-epoch `EpochCallback` invocations, preservation of training mode after evaluation, and real convergence (> 90% test accuracy and decreasing `train_loss`) on a non-linear synthetic 2D multi-class `TensorDataset` using both `AdamW` and `SGD` with momentum, Nesterov, and `Dropout`.
- **End-to-End Executable Tests (`tests/test_mlp_e2e.cpp`, registered as `mlp_e2e` when `TARGET ai_mlp` exists):**
  - Invokes the compiled `ai_mlp` binary against synthetic big-endian IDX binary files in an isolated temporary directory, verifying `--help` (exit `0`), full synthetic training + test evaluation (exit `0`), `num_classes` inference strictly from `train_dataset`, and pre-Epoch-1 failure (exit `1` without training output) when `test_dataset` contains an unseen class or explicit `--num-classes` is insufficient.
- **Quality Gate:**
  - Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
