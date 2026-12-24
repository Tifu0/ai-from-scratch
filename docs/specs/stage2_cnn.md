# Feature: Stage 2 Configurable CNN (`models/02_cnn/`)

- **Status:** `Implemented`
- **Target Headers:** `models/02_cnn/cnn_model.hpp`, `models/02_cnn/cnn_trainer.hpp`, `models/02_cnn/cnn_cli.hpp`
- **Target Sources:** `models/02_cnn/cnn_model.cpp`, `models/02_cnn/cnn_trainer.cpp`, `models/02_cnn/cnn_cli.cpp`, `models/02_cnn/main.cpp`
- **Target Build Files:** `models/02_cnn/CMakeLists.txt`, `models/CMakeLists.txt`, `tests/CMakeLists.txt`
- **Target Tests:** `tests/test_cnn.cpp`, `tests/test_cnn_e2e.cpp` (registered only when `TARGET ai_cnn_lib` / `TARGET ai_cnn` exists; skipped cleanly under `-DAI_BUILD_MODELS=OFF`)

## 1. Overview & Scope
Stage 2 delivers a standalone static library (`ai_cnn_lib`) and CLI executable (`ai_cnn`) under namespace `ai::cnn` that compose existing `ai_core` convolutional, normalization, pooling, residual, scheduling, augmentation, and checkpointing primitives while sharing light CLI/seed helpers with `models/01_mlp/` via `models/common/` (`ai_models_common`). Neither `ai_mlp_lib` nor `ai_cnn_lib` depends on the other, and `ai_core` never depends on `models/`.

- **In scope (`models/02_cnn/`):**
  - Model configuration (`CNNArch`, `CNNConfig`) and single deep builder (`build_cnn`) producing `ai::Sequential` networks for `lenet`, `convnet`, and `mini_resnet` parameterized by `(in_channels, image_h, image_w, num_classes, activation, seed)`.
  - Stage 2 training wrapper (`SchedulerType`, `CNNTrainOptions`, `CNNTrainResult`, `train_cnn`, `build_scheduler`) delegating supervised training to `ai::fit`, attaching optional `ai::CosineAnnealingLR` or `ai::StepLR` schedulers, and saving the best-loss `AICP` v1 checkpoint (`ai::io::save_checkpoint`) with validated deterministic metadata.
  - Strict command-line parser, dataset path resolver, and usage formatter (`DatasetType`, `CLIConfig`, `resolve_dataset_dir`, `parse_args`, `usage_text`) matching `ai_mlp` parsing discipline.
  - Dataset-decoupled `main.cpp` entrypoint supporting big-endian IDX (`mnist`, `fashion_mnist`, loaded directly in NCHW `(N, 1, rows, cols)` via `ai::MNISTLoader::load_nchw` in a single file open per input file without copying targets) and binary CIFAR-10 (`cifar10`, via `ai::CIFAR10Loader`), optional training-only `ai::ImageDataset` augmentation, checkpoint saving and strict resumption, per-epoch logging, and final test evaluation.
- **Out of scope:**
  - Coupling `ai_core` to `models/`, coupling `models/01_mlp/` and `models/02_cnn/` directly to each other, or building `models/common/` when `-DAI_BUILD_MODELS=OFF`.
  - Speculative abstractions (no generic architecture registry or factory templates, no extra CLI flags beyond the required Stage 2 surface). In particular, `ai::Normalize` (`core/include/ai/transforms.hpp`) is implemented and tested as a reusable primitive in `ai_core` and is intentionally not exposed as a CLI flag in `ai_cnn` during Phase 2 (`main.cpp` delegates `[0, 1]` rescaling directly to the dataset loaders via `normalize = true`).
  - Multi-threaded prefetching, mixed precision, ONNX/export formats, or automatic dataset downloading.

## 2. Public API & Contracts
Namespace: `ai::cnn`

### 2.1 `models/02_cnn/cnn_model.hpp`
- **Re-exported from `ai_core` (`core/include/ai/factories.hpp`):**
  - `ActivationType`, `OptimizerType`, `OptimizerConfig`, `recommended_init`, `to_string(ActivationType)`, `to_string(OptimizerType)`, and `build_optimizer` via `using` declarations.
- **`enum class CNNArch`:**
  - Values: `LeNet`, `ConvNet`, `MiniResNet`.
- **`std::string_view to_string(CNNArch arch) noexcept`:**
  - Returns `"lenet"`, `"convnet"`, `"mini_resnet"`, or `"unknown"` for unrecognized enumerators.
- **`struct CNNConfig`:**
  - `arch` (`CNNArch`, default `CNNArch::ConvNet`).
  - `in_channels` (`Eigen::Index`, default `1`, must be `> 0`).
  - `image_h` (`Eigen::Index`, default `28`, must be `> 0`).
  - `image_w` (`Eigen::Index`, default `28`, must be `> 0`).
  - `num_classes` (`Eigen::Index`, default `10`, must be `>= 1`).
  - `activation` (`ActivationType`, default `ActivationType::ReLU`).
  - `seed` (`std::uint32_t`, default `42U`).
- **`std::unique_ptr<ai::Sequential> build_cnn(const CNNConfig& config)`:**
  - Validates `in_channels > 0`, `image_h > 0`, `image_w > 0`, `num_classes >= 1`, valid `arch`, valid `activation`, and architecture-specific minimum spatial extents before allocating layers.
  - Derives deterministic distinct 32-bit child seeds from `(config.seed, index)` via `ai::models::derive_seed` (Weyl-sequence plus SplitMix32 bijective mixer in `models/common/seed_utils.hpp`).
  - Produces raw logits of shape `(B, num_classes)` without trailing `Softmax` or `LogSoftmax`, directly compatible with `ai::CrossEntropyLoss`.
  - **`lenet` topology:** `Conv2D(in_channels -> 6, 5x5, stride=1, pad=2, bias=true)` -> `Act` -> `AvgPool2D(2x2, stride=2)` -> `Conv2D(6 -> 16, 5x5, stride=1, pad=0, bias=true)` -> `Act` -> `AvgPool2D(2x2, stride=2)` -> `Flatten` -> `Linear(16 * h2 * w2 -> 120, bias=true)` -> `Act` -> `Linear(120 -> 84, bias=true)` -> `Act` -> `Linear(84 -> num_classes, Xavier, bias=true)`. Spatial extents `h2` and `w2` are derived strictly from `(image_h, image_w)` (requiring `image_h >= 12` and `image_w >= 12`).
  - **`convnet` topology:** three `Conv-BN-Act` stages with `bias=false` before `BatchNorm2D`: `Conv2D(in_channels -> 16, 3x3, pad=1)` -> `BN(16)` -> `Act` -> `MaxPool2D(2x2, stride=2)` -> `Conv2D(16 -> 32, 3x3, pad=1)` -> `BN(32)` -> `Act` -> `MaxPool2D(2x2, stride=2)` -> `Conv2D(32 -> 64, 3x3, pad=1)` -> `BN(64)` -> `Act` -> `AdaptiveAvgPool2D({1, 1})` -> `Flatten` -> `Linear(64 -> num_classes, Xavier, bias=true)` (requiring `image_h >= 4` and `image_w >= 4`).
  - **`mini_resnet` topology:** stem `Conv2D(in_channels -> 16, 3x3, stride=1, pad=1, bias=false)` -> `BN(16)` -> `Act`, followed by three `ResidualBlock` stages each followed by `Act` (since `ResidualBlock` omits post-addition activation): `ResidualBlock(16 -> 16, stride=1)` -> `Act` -> `ResidualBlock(16 -> 32, stride=2)` -> `Act` -> `ResidualBlock(32 -> 64, stride=2)` -> `Act`, ending with `AdaptiveAvgPool2D({1, 1})` -> `Flatten` -> `Linear(64 -> num_classes, Xavier, bias=true)`.

### 2.2 `models/02_cnn/cnn_trainer.hpp`
- **Re-exported from `ai_core` (`core/include/ai/trainer.hpp`):**
  - `TrainConfig`, `EpochMetrics`, `TrainSummary`, `EpochCallback`.
- **`enum class SchedulerType`:**
  - Values: `None`, `Cosine`, `Step`.
- **`std::string_view to_string(SchedulerType scheduler) noexcept`:**
  - Returns `"none"`, `"cosine"`, `"step"`, or `"unknown"`.
- **`struct CNNTrainOptions`:**
  - `train` (`TrainConfig`, default values from `ai::TrainConfig`; `scheduler_step_mode` forced to `PerEpoch` when attaching a scheduler).
  - `scheduler` (`SchedulerType`, default `SchedulerType::None`).
  - `save_checkpoint_path` (`std::optional<std::filesystem::path>`, optional destination for best-loss `AICP` v1 checkpoint; must be non-empty when engaged).
  - `start_epoch` (`int`, default `0`, must be `>= 0`; added to local 1-based epoch index when recording cumulative checkpoint metadata on resume).
  - `checkpoint_metadata` (`ai::io::Metadata`, base metadata dictionary copied into saved checkpoints and augmented with `"epoch"`, `"best_loss"`, and `"best_metric"`).
  - `initial_best_loss` (`float`, default `+inf`; must be `+inf` or finite, never `NaN` or `-inf`). Seeded from checkpoint metadata `"best_loss"` on `--resume` so a worse resumed epoch never overwrites a previously saved better checkpoint.
- **`struct CNNTrainResult`:**
  - `summary` (`TrainSummary`).
  - `best_epoch` (`int`, 0 if no finite loss improved over `initial_best_loss`; otherwise cumulative epoch index of the best checkpointed epoch).
  - `best_loss` (`float`, initialized to `initial_best_loss`; updated whenever a finite monitored loss strictly improves).
  - `saved_checkpoint` (`bool`, true if at least one checkpoint file was written).
- **`std::unique_ptr<ai::LRScheduler> build_scheduler(SchedulerType type, ai::Optimizer& optimizer, int total_epochs)`:**
  - Returns `nullptr` for `SchedulerType::None`.
  - Returns `ai::CosineAnnealingLR(optimizer, total_epochs, 0.0f)` for `SchedulerType::Cosine`.
  - Returns `ai::StepLR(optimizer, max(1, total_epochs / 3), 0.1f)` for `SchedulerType::Step`.
  - Throws `std::invalid_argument` if `total_epochs <= 0` or `type` is unrecognized.
- **`CNNTrainResult train_cnn(ai::Sequential& model, ai::Optimizer& optimizer, const ai::Dataset& train_dataset, const CNNTrainOptions& options, ai::LRScheduler* scheduler = nullptr, const ai::Dataset* val_dataset = nullptr, const ai::Dataset* test_dataset = nullptr, const EpochCallback& on_epoch = {})`:**
  - Validates `!model.empty()`, `options.start_epoch >= 0`, `options.initial_best_loss` is not `NaN` or `-inf`, non-empty `save_checkpoint_path` when engaged, and delegates batching, gradient steps, scheduler stepping (`PerEpoch`), validation evaluation, and final test evaluation to `ai::fit(...)`.
  - Tracks the best epoch starting from `options.initial_best_loss` using `val_metrics->loss` when `val_dataset != nullptr`, or `train_loss` otherwise. Whenever a finite monitored loss strictly improves over the current best, writes an atomic `AICP` v1 checkpoint via `ai::io::save_checkpoint` capturing `model`, `&optimizer`, `scheduler`, and metadata (`"epoch"`, `"best_loss"`, `"best_metric"`).
  - Non-finite monitored losses (`NaN` / `Inf`) never overwrite an existing best checkpoint.
  - Invokes caller `on_epoch` after checkpoint tracking for each epoch.

### 2.3 `models/02_cnn/cnn_cli.hpp` and `models/02_cnn/main.cpp`
- **`enum class DatasetType`:**
  - Values: `MNIST`, `FashionMNIST`, `CIFAR10`.
- **`std::string_view to_string(DatasetType dataset) noexcept`:**
  - Returns `"mnist"`, `"fashion_mnist"`, `"cifar10"`, or `"unknown"`.
- **`struct CLIConfig`:**
  - `dataset` (`DatasetType`, default `DatasetType::MNIST`).
  - `data_dir` (`std::optional<std::filesystem::path>`, resolved to `data/<dataset>` when omitted).
  - `cnn` (`CNNConfig`, default `CNNArch::ConvNet`).
  - `optimizer` (`OptimizerConfig`, default `OptimizerType::AdamW`, `lr = 1e-3f`; becomes `0.05f` when `--optimizer sgd` is set without explicit `--lr`).
  - `lr_explicit` (`bool`, default `false`; set to `true` when `--lr` is explicitly supplied on the command line).
  - `train` (`TrainConfig`, default `batch_size = 64`, `epochs = 10`, `seed = 42`).
  - `scheduler` (`SchedulerType`, default `SchedulerType::None`).
  - `augment` (`bool`, default `false`).
  - `save_checkpoint_path` (`std::optional<std::filesystem::path>`).
  - `resume_path` (`std::optional<std::filesystem::path>`).
  - `max_train_samples` (`std::optional<Eigen::Index>`).
  - `max_test_samples` (`std::optional<Eigen::Index>`).
  - `show_help` (`bool`, default `false`).
- **`std::filesystem::path resolve_dataset_dir(const CLIConfig& config)`:**
  - Returns `*config.data_dir` if explicitly specified, or `std::filesystem::path("data") / to_string(config.dataset)`.
- **`CLIConfig parse_args(int argc, char* argv[])`:**
  - Parses `--dataset`, `--data-dir`, `--arch`, `--activation`, `--optimizer`, `--lr`, `--scheduler`, `--weight-decay`, `--batch-size`, `--epochs`, `--augment`, `--save-checkpoint`, `--resume`, `--seed`, `--max-train`, `--max-test`, and `-h`/`--help`.
  - Uses shared strict CLI helpers (`models/common/cli_utils.hpp`: `require_value`, `parse_float`, `parse_non_negative_float`, `parse_integer`, `parse_positive_index`, `parse_activation`, `parse_optimizer`) enforcing `std::from_chars` decimal/scientific parsing (rejecting empty tokens, leading whitespace, hex floats, trailing characters, non-finite values, overflow, and underflow-to-zero, while permitting finite float32 subnormals).
  - Rejects empty path values on `--data-dir`, `--save-checkpoint`, and `--resume`.
  - Applies optimizer-aware learning rate default (`0.05f` for `sgd`, `1e-3f` otherwise) regardless of flag order when `--lr` is omitted.
  - Propagates `--seed` to both `cnn.seed` and `train.seed`.
- **`std::string usage_text(std::string_view program_name)`:**
  - Formats concise CLI usage instructions and option defaults.
- **`main.cpp`:**
  - Parses CLI arguments and exits `0` after printing usage when `show_help` is true.
  - Loads train and test datasets according to `config.dataset` without coupling `CNNConfig`/`build_cnn` to loaders:
    - For `mnist` and `fashion_mnist`: loads normalized pixels and labels directly as NCHW `(N, 1, rows, cols)` via `ai::MNISTLoader::load_nchw` (single open per file with `std::error_code` validation, zero target cloning), checks matching `sample_shape()` between train and test datasets, and infers `num_classes` strictly from `train_dataset` labels (validating both train and test labels in `[0, num_classes - 1]` before Epoch 1).
    - For `cifar10`: loads via `ai::CIFAR10Loader::load_train` and `load_test`, setting `(in_channels, image_h, image_w, num_classes)` to `(3, 32, 32, 10)`.
  - Builds the model (`build_cnn`), optimizer (`build_optimizer`), and optional scheduler (`build_scheduler`).
  - When `resume_path` is provided, calls `ai::io::load_checkpoint` into the pre-constructed model, optimizer, and scheduler before Epoch 1, validates required metadata compatibility (`arch`, `activation`, `dataset`, `in_channels`, `image_h`, `image_w`, `num_classes`, `optimizer`, `scheduler`), restores `start_epoch` from checkpoint metadata `"epoch"` and `initial_best_loss` from `"best_loss"` (so a worse resumed epoch never overwrites a prior better checkpoint), emits a warning to `std::cerr` if `--lr` was explicitly passed on the CLI (`config.lr_explicit`) noting that it is overridden by the checkpoint state, and emits a warning to `std::cerr` if a resumed `ai::CosineAnnealingLR` is already exhausted (`step_count() >= total_steps()` and active LR is `0.0f`) clarifying that trainable weights will not be updated while `BatchNorm2D` `running_*` statistical buffers continue updating during `train()` (when present).
  - When `augment` is enabled, wraps only `train_dataset` in an `ai::ImageDataset` seeded deterministically from `config.train.seed` (never mutating base data or augmenting test evaluation):
    - `RandomCrop({image_h, image_w}, {pad, pad}, 0.0f)` where `pad` is `4` for `min(H, W) >= 32`, `2` for `min(H, W) >= 16`, and `1` otherwise.
    - `RandomHorizontalFlip(0.5f)` only for `fashion_mnist` and `cifar10`; omitted for `mnist` so digit orientation semantics are preserved.
    - Per-channel `ai::Normalize` standardization is intentionally not chained or exposed as a CLI flag in `ai_cnn` during Phase 2; it remains available as a tested reusable primitive in `ai_core` for custom C++ pipelines.
  - Runs `train_cnn`, reports per-epoch loss, accuracy, learning rate, and elapsed wall-clock seconds, reports checkpoint saves, and prints final test evaluation loss and accuracy.
  - Catches `std::exception`, prints diagnostic message to `std::cerr`, and returns exit status `1`.

## 3. Tensor / Matrix Shapes & Memory Layout
- All spatial inputs and intermediate activations use contiguous Row-Major `NCHW` tensors of shape `(B, C, H, W)`.
- **IDX NCHW loading:** `ai::MNISTLoader::load_nchw` decodes directly into contiguous Row-Major `(N, 1, rows, cols)` without extra reshapes or target copies.
- **CIFAR-10:** `(N, 3, 32, 32)` returned natively by `ai::CIFAR10Loader`.
- **`lenet`:** `(B, C_in, H, W)` -> `conv1` `(B, 6, H, W)` -> `pool1` `(B, 6, floor(H/2), floor(W/2))` -> `conv2` `(B, 16, h1 - 4, w1 - 4)` -> `pool2` `(B, 16, h2, w2)` -> `Flatten` `(B, 16 * h2 * w2)` -> `(B, 120)` -> `(B, 84)` -> `(B, num_classes)`.
  - For `28x28`: `h2 = 5, w2 = 5` (flatten dim `400`).
  - For `32x32`: `h2 = 6, w2 = 6` (flatten dim `576`).
- **`convnet`:** `(B, C_in, H, W)` -> `(B, 16, floor(H/2), floor(W/2))` -> `(B, 32, floor(H/4), floor(W/4))` -> `(B, 64, floor(H/4), floor(W/4))` -> `GAP` `(B, 64, 1, 1)` -> `Flatten` `(B, 64)` -> `(B, num_classes)`.
- **`mini_resnet`:** `(B, C_in, H, W)` -> stem `(B, 16, H, W)` -> stage 1 `(B, 16, H, W)` -> stage 2 `(B, 32, ceil(H/2), ceil(W/2))` -> stage 3 `(B, 64, ceil(ceil(H/2)/2), ceil(ceil(W/2)/2))` -> `GAP` `(B, 64, 1, 1)` -> `Flatten` `(B, 64)` -> `(B, num_classes)`.
- **Targets:** 1D `ai::IntTensor` of shape `(B)` with `std::int32_t` class indices in `[0, num_classes - 1]`.
- **Ownership:** `ai::Sequential` owns all child layers, parameters, and `BatchNorm2D` buffers. `ai::Optimizer` holds non-owning `Parameter*` pointers; `ai::LRScheduler` holds a non-owning `Optimizer&`; `ai::ImageDataset` holds a non-owning `const Dataset&`. Destruction order guarantees model outlives optimizer, optimizer outlives scheduler, and base dataset outlives `ImageDataset`.

## 4. Mathematical Formulation & Numerical Invariants
- **Initialization:** All hidden `Conv2D`, `ResidualBlock`, and hidden `Linear` layers use `ai::recommended_init(config.activation)` (`He` for rectified/unbounded activations, `Xavier` for `Sigmoid`/`Tanh`); the final classification `Linear` head uses `ai::InitStrategy::Xavier`.
- **Bias policy:** `Conv2D` layers immediately preceding `BatchNorm2D` disable bias (`use_bias = false`); standalone `Conv2D` layers in `lenet` and all `Linear` layers enable bias.
- **Loss & precision:** Training and evaluation delegate strictly to `ai::fit` / `ai::evaluate` using `ai::CrossEntropyLoss(Reduction::Mean)` (`LogSoftmax` + `NLLLoss` with `double`-precision sample-weighted accumulation). `BatchNorm2D` maintains `double`-precision running statistics updates and exact eval-mode freezing via `evaluate()`.
- **Determinism:** Explicit seeds control weight initialization, `DataLoader` shuffling, and `ImageDataset` augmentation. Derived module seeds use `ai::models::derive_seed(config.seed, module_index)`. Augmentation seed uses `ai::models::splitmix32(config.train.seed ^ 0xA5A5A5A5U)` so it never duplicates the `DataLoader` shuffle stream.
- **Resume & scheduler semantics:** `save_checkpoint` writes atomically via sibling temp file and rename with CRC32 integrity (so `--resume` and `--save-checkpoint` may target the same path safely). Resuming restores model weights, gradients are cleared on epoch steps, `BatchNorm2D` running statistics, optimizer moments/step count, and scheduler state (`base_lrs`, `step_count`, hyperparameters). Resuming a completed `CosineAnnealingLR` checkpoint preserves its saturated floor LR without silently mutating schedule length.
- **Eigen 3.4.0 & strict warnings:** All code compiles cleanly with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` (GCC/Clang) and `/W4 /permissive-` (MSVC) with zero Eigen 3.5-only APIs.

## 5. Error Handling & Edge Cases
- `build_cnn` throws `std::invalid_argument` on non-positive channel/spatial dimensions, `num_classes < 1`, invalid `CNNArch` or `ActivationType`, or spatial dimensions too small for `lenet` (`< 12`) or `convnet` (`< 4`).
- `build_scheduler` throws `std::invalid_argument` on `total_epochs <= 0` or invalid `SchedulerType`.
- `train_cnn` throws `std::invalid_argument` on empty model, negative `start_epoch`, `NaN` or `-inf` `initial_best_loss`, empty `save_checkpoint_path`, or any invalid dataset/config error propagated from `ai::fit`.
- `parse_args` throws `std::invalid_argument` on unknown flags, positional arguments, missing option values, empty paths, invalid enum strings, malformed/leading-whitespace/hex/non-finite/overflowing numbers, out-of-range values (`lr < 0`, `weight_decay < 0`, `batch_size <= 0`, `epochs <= 0`, `max_train <= 0`, `max_test <= 0`, negative `--seed`), or null `argv` entries.
- `main.cpp` throws before Epoch 1 on missing files, malformed IDX/CIFAR-10 payloads, mismatched train/test spatial dimensions, out-of-range class labels, missing resume checkpoint, corrupted checkpoint (`AICP` validation), or metadata mismatch between CLI flags and resumed checkpoint (`arch`, `activation`, `dataset`, shapes, `num_classes`, `optimizer`, `scheduler`).

## 6. Verification Plan (Spec-TDD)
- **Unit & Integration Tests (`tests/test_cnn.cpp`, registered as `cnn` when `TARGET ai_cnn_lib` exists):**
  - `cnn_cli`: default config, `--dataset` default directory resolution (`data/mnist`, `data/fashion_mnist`, `data/cifar10`), explicit `--data-dir` override, all architectures, activations, optimizers, schedulers, SGD smart default `lr = 0.05f` and explicit `--lr` override in any order, `--augment`, `--save-checkpoint`, `--resume`, `--seed` propagation, `--max-train`, `--max-test`, `--help`, `argc == 0` / null `argv`, subnormal floats, rejection of empty paths, leading whitespace, hex floats, invalid enums, negative/zero bounds, unknown flags, and positional arguments.
  - `cnn_model`: `to_string` valid and invalid enums; forward and backward passes with finite non-zero gradients and expected `(B, C)` output shapes for all three architectures (`lenet`, `convnet`, `mini_resnet`) on both `(B, 1, 28, 28)` and `(B, 3, 32, 32)` tensors (`B = 2`), plus deterministic reproducibility by seed and invalid-config/too-small-spatial error checks.
  - `cnn_trainer`: `build_scheduler` (`None`, `Cosine`, `Step`, error cases), `train_cnn` with `CosineAnnealingLR` and `StepLR`, best-checkpoint saving (verifying lower-loss epoch wins and non-finite loss guard), checkpoint load + `evaluate()` bit-exact reproducibility, metadata persistence, `set_training()` restoration, and convergence on a structured synthetic 4D dataset.
- **End-to-End Tests (`tests/test_cnn_e2e.cpp`, registered as `cnn_e2e` when `TARGET ai_cnn` exists):**
  - Uses an RAII temp directory with synthetic big-endian IDX3/IDX1 files (`28x28`, 3 classes) and synthetic CIFAR-10 binary batch files (`data_batch_1..5.bin` + `test_batch.bin`, `3x32x32`).
  - Verifies `--help` (exit `0`, all 17 flags present), IDX 2-epoch training -> `--save-checkpoint` -> `--resume` (exit `0`, decreasing loss, epoch counter advancing, reproducible evaluation, no `--lr` override warning when `--lr` is omitted), CIFAR-10 2-epoch training -> `--save-checkpoint` -> `--resume` with `--augment` and `--scheduler step` (exit `0`), exhausted `CosineAnnealingLR` + explicit `--lr` warnings on `stderr` (clarifying `BatchNorm2D` `running_*` buffer updates on `mini_resnet` and `--lr` override by checkpoint), and pre-Epoch-1 failure (exit `1`) on mismatched resume architecture/dataset metadata or unseen test class under inferred `num_classes`.
- **Real Convergence Verification:**
  - Measure `Release` + `-DAI_ENABLE_NATIVE_ARCH=ON` loss, accuracy, and epoch time on local `data/mnist` and `data/fashion_mnist` (plus CIFAR-10 if present, otherwise report structured synthetic benchmark explicitly) and record exact results in `README.md`.
- **Quality Gate:**
  - Debug strict `-Werror`, Release `-DAI_ENABLE_NATIVE_ARCH=ON`, core-only `-DAI_BUILD_MODELS=OFF`, `doxygen Doxyfile` (0 warnings), `clang-format` check on changed lines, and 100% `ctest --output-on-failure`.
