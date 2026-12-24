# ai-from-scratch

Progressive implementation of neural network architectures from scratch in **C++20**, **Eigen 3.4+**, and **CMake**, evolving a shared core library (`ai_core`) from a configurable multi-layer perceptron (MLP) to a Mini-LLM without high-level ML framework dependencies.

## Roadmap

1. **MLP** (`models/01_mlp/`) — **Completed** (`ai_mlp_lib`, `ai_mlp`)
2. **CNN** (`models/02_cnn/`) — **Completed** (`ai_cnn_lib`, `ai_cnn`)
3. **RNN + Attention** (`models/03_rnn_attention/`) — Planned
4. **Transformer** (`models/04_transformer/`) — Planned
5. **Mini-LLM** (`models/05_mini_llm/`) — Planned

## What Is Implemented (Phase 1)

Phase 1 delivers a standalone, mathematically verified tensor/layer core library (`ai_core`) and a dataset-agnostic Stage 1 MLP trainer and CLI (`ai_mlp`).

### Core Library (`ai_core`)
- **Module & Parameter Abstraction (`parameter.hpp`, `module.hpp`, `sequential.hpp`):** Non-copyable, non-movable `Module` lifecycle guaranteeing stable `Parameter*` addresses, checked `zero_grad()`, and recursive `set_training()` mode propagation across `Sequential` containers.
- **Layers & Activations (`linear.hpp`, `init.hpp`, `activations.hpp`, `softmax.hpp`):** Batched `Linear` affine projections with deterministic `He` / `Xavier` weight initialization (`std::mt19937`) and zero-temporary `noalias() +=` gradient accumulation, plus vectorized `ReLU`, `LeakyReLU`, `ELU` (`expm1`), branch-stabilized `Sigmoid`, `Tanh`, `Identity`, `SiLU`, `GELU` (`Exact` and overflow-safe `Tanh`), `Softmax`, and `LogSoftmax`.
- **Regularization & Losses (`regularization.hpp`, `losses.hpp`):** Inverted `Dropout` with deterministic PCG32 masks and in-place buffer reuse, `NLLLoss`, numerically stable `CrossEntropyLoss` (`LogSoftmax` + `NLLLoss`), and `MSELoss` with `Reduction::Mean` / `Reduction::Sum` and 64-bit `double` loss accumulation.
- **Decoupled Optimizers (`optimizers.hpp`):** `SGD` (vanilla, classical momentum, Nesterov, coupled L2 decay), `Adam`, and `AdamW` (decoupled weight decay with `expm1`/`log1p` bias correction and fused updates).
- **Data, Metrics, Factories & Training Engine (`data.hpp`, `metrics.hpp`, `factories.hpp`, `trainer.hpp`):** Row-major `TensorDataset`, deterministic `DataLoader` (with rvalue dangling-reference protection), portable big-endian IDX loader (`MNISTLoader`), `count_correct` / `accuracy` / `evaluate`, declarative `ActivationType` / `OptimizerConfig` / `build_optimizer`, and generic `ai::fit` supervised classification loop.

### Stage 1 MLP (`models/01_mlp/`)
- **Topology & Wrapper (`mlp_model.hpp`, `mlp_trainer.hpp`):** `MLPConfig` and `build_mlp` composing arbitrary hidden layer widths (including linear baselines with `--hidden none`), activation selection, optional per-layer `Dropout`, and `train_mlp` delegating to `ai::fit`.
- **CLI Executable (`ai_mlp`):** Strict decimal/integer CLI parser (`mlp_cli.hpp`), automatic inference of `input_dim` from image dimensions and `num_classes` from training labels, pre-Epoch-1 label-range validation, and formatted per-epoch training and final test evaluation summaries.

## What Is Implemented (Phase 1.5)

Phase 1.5 upgrades `ai_core` with training foundations, an N-D Row-Major tensor backend, portable binary checkpointing, expanded CI/tooling, and an optional micro-benchmark suite (`ai_bench`).

- **Training Foundations (`module.hpp`, `optimizers.hpp`, `schedulers.hpp`, `losses.hpp`, `metrics.hpp`, `trainer.hpp`):** Thread-local RAII `NoGradGuard` with cache-skipping forward passes across Stage 1 modules and `evaluate()`, multi-group `ParamGroup` (`lr`/`weight_decay`), `clip_grad_norm` / `clip_grad_value`, LR schedulers (`StepLR`, `LinearWarmup`, `CosineAnnealingLR`, `WarmupCosineLR`), `ignore_index` / `label_smoothing`, gradient accumulation (`grad_accum_steps`), `max_grad_norm`, and `StepCallback` in `ai::fit`.
- **N-D Row-Major Tensor System (`tensor.hpp`, `sequential.hpp`):** Stack-allocated `TensorShape` (rank `0..8`), 64-byte-aligned `Tensor` / `IntTensor` (including `uninitialized()` write-only allocation), O(1) zero-copy views (`view`, `reshape`, `permute`, `slice`, `Eigen::Map`), `ModuleList` / `Residual` containers, and OpenMP batch-parallelized 3D/4D `batched_matmul` / `batched_matmul_backward`.
- **Discovery, Checkpoints, Tooling & Benchmarks (`module.hpp`, `serialization.hpp`, `benchmarks/`):** `Module::buffers()`, deduplicated dotted `named_parameters()` / `named_buffers()`, portable little-endian `AICP` v1 binary checkpointing with CRC32 and Strong Exception Guarantee (`ai::io::save_checkpoint` / `load_checkpoint`), `Doxyfile`/`.clang-tidy` coverage across `models/`, CI `format-lint`, and optional `ai_bench`.

## What Is Implemented (Phase 2)

Phase 2 delivers vectorized spatial/CNN primitives in `ai_core` and a standalone Stage 2 CNN library and CLI (`ai_cnn_lib`, `ai_cnn`) alongside shared CLI/seed utilities (`ai_models_common`).

### Core CNN & Image Pipeline (`ai_core`)
- **Spatial Layers (`spatial.hpp`, `conv2d.hpp`, `pooling.hpp`, `blocks.hpp`):** `Size2D`, `Conv2D` (arbitrary kernel/stride/padding/dilation, reusable `im2col`/`col2im` and per-thread backward gradient workspaces, `1x1` direct-GEMM fast-path, OpenMP sample parallelism), `MaxPool2D`, `AvgPool2D`, `AdaptiveAvgPool2D`, zero-copy `Flatten`, and `ResidualBlock` (in-place skip accumulation with automatic `1x1` projection).
- **Spatial Normalization (`normalization.hpp`):** `BatchNorm2D` with `double`-precision two-pass reductions, Eigen-vectorized channel normalization, OpenMP channel parallelism, `running_mean`/`running_var` buffers, and eval-mode affine folding under `NoGradGuard`.
- **Image Loaders & Transforms (`data.hpp`, `cifar10.hpp`, `transforms.hpp`):** Single-open `MNISTLoader::load_nchw`, hardened `CIFAR10Loader` (`3073`-byte records into `(N, 3, 32, 32)` with `Tensor::uninitialized`), `ImageDataset` (deterministic RNG, rvalue protection), `RandomCrop`, `RandomHorizontalFlip`, and `Normalize`. `ai::Normalize` is implemented and tested as a reusable `ai_core` primitive and is intentionally not exposed as a CLI flag in `ai_cnn` during Phase 2.

### Stage 2 CNN (`models/02_cnn/`) & Shared Helpers (`models/common/`)
- **Architectures & Trainer (`cnn_model.hpp`, `cnn_trainer.hpp`):** `build_cnn` (`lenet`, `convnet`, `mini_resnet`), `build_scheduler` (`CosineAnnealingLR`, `StepLR`), and `train_cnn` delegating to `ai::fit` with best-loss atomic `AICP` v1 checkpointing.
- **CLI & Shared Utilities (`cnn_cli.hpp`, `models/common/`):** Strict parsing, dataset resolution, `AICP` metadata-checked `--resume` (with warnings on overridden `--lr` and exhausted `CosineAnnealingLR`), and `ai_models_common` sharing CLI parsers and SplitMix32 seed derivation across `ai_mlp` and `ai_cnn`.

## Repository Structure

```text
ai-from-scratch/
├── .clang-format           # C++20 formatting style configuration
├── .clang-tidy             # Static-analysis checks for core and models
├── .github/workflows/      # CI matrix (Linux/MSVC, Eigen 3.4.0 parity, ASan+UBSan, Doxygen)
├── AGENTS.md               # Engineering protocol and Spec-TDD rules
├── CMakeLists.txt          # Root configuration (C++20, Eigen3, CTest, SIMD/OpenMP options)
├── Doxyfile                # Strict public-header Doxygen check (WARN_AS_ERROR = YES)
├── README.md
├── docs/specs/             # Spec-First architectural contracts (19 implemented specs)
├── benchmarks/             # Optional ai_bench micro-benchmark executable (AI_BUILD_BENCHMARKS)
│   ├── CMakeLists.txt
│   └── main.cpp
├── core/                   # Shared static library (ai::core)
│   ├── CMakeLists.txt
│   ├── include/ai/         # Public headers
│   └── src/                # Implementation
├── models/                 # Stage executables and libraries
│   ├── CMakeLists.txt
│   ├── common/             # Shared CLI and SplitMix32 seed helpers (ai_models_common)
│   ├── 01_mlp/             # Stage 1 configurable MLP library and CLI (ai_mlp_lib, ai_mlp)
│   ├── 02_cnn/             # Stage 2 configurable CNN library and CLI (ai_cnn_lib, ai_cnn)
│   ├── 03_rnn_attention/
│   ├── 04_transformer/
│   └── 05_mini_llm/
├── tests/                  # CTest unit, finite-difference gradient, and E2E suites
│   ├── CMakeLists.txt
│   ├── test_utils.hpp      # Shared minimal test assertion macros (AI_CHECK / AI_CHECK_MSG)
│   └── test_*.cpp          # 26 test suites (22 core + 2 Stage 1 MLP + 2 Stage 2 CNN)
└── data/                   # Local datasets (gitignored except data/.gitkeep)
```

## Design Principles

* **Batch Vectorization:** Layers operate on full mini-batches using Eigen matrix/array expressions rather than per-sample loops.
* **`Module` / `Parameter` / `Optimizer` Decoupling:** Layers expose parameters and gradients; external optimizers hold non-owning parameter views.
* **Numerical Stability & Reproducibility:** Activation-appropriate `He`/`Xavier` initialization, stabilized `LogSoftmax` + `NLLLoss`, `double`-precision accumulators, and explicit RNG seeds.
* **Mathematical Verification:** Every differentiable primitive includes analytical checks and central finite-difference numerical gradient verification.
* **Spec-TDD:** Specifications in `docs/specs/` are finalized before tests and implementation code.

## Requirements

* **C++20** compiler (`g++ 14+`, `clang++`, or `MSVC`).
* **CMake** 3.20+.
* **Eigen 3.4+**: detected automatically if installed locally (e.g., `C:/Libraries/eigen` or system packages); otherwise fetched automatically by CMake via `FetchContent` (`3.4.0`).

## Build

### Portable Release Build
```bash
# Windows (MinGW)
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Linux / macOS (Ninja or Make)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

### Recommended High-Performance Release Build (Native CPU SIMD)
Enabling `AI_ENABLE_NATIVE_ARCH=ON` turns on native CPU vector instructions (`-march=native` on GCC/Clang, `/arch:AVX2` on MSVC), delivering substantial training speedups on CPU:
```bash
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON
cmake --build build --parallel
```

### CMake Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `AI_BUILD_TESTS` | `ON` | Build unit, finite-difference gradient, and E2E CTest targets. |
| `AI_BUILD_MODELS` | `ON` | Build model stage executables under `models/`. |
| `AI_BUILD_BENCHMARKS` | `OFF` | Build optional `ai_bench` micro-benchmark executable under `benchmarks/`. |
| `AI_ENABLE_NATIVE_ARCH` | `OFF` | Enable native ISA flags (`-march=native` / `/arch:AVX2`) in non-Debug builds. |
| `AI_ENABLE_OPENMP` | `OFF` | Link `OpenMP::OpenMP_CXX` to `ai_core` for Eigen multi-threaded GEMM and parallel loops. |

## Stage 1 MLP User Guide (`ai_mlp`)

### 1. Supported Dataset Formats
`ai_mlp` natively loads **uncompressed big-endian binary IDX files** (`*-idx3-ubyte` for 2D images of any `rows x cols` resolution, and `*-idx1-ubyte` for `uint8` class labels `0..255`). This works out of the box with:
- **MNIST** (`28x28`, 10 classes)
- **Fashion-MNIST** (`28x28`, 10 classes)
- **KMNIST / EMNIST** (uncompressed IDX splits)
- **Any custom image/feature dataset** exported in IDX format (arbitrary `rows x cols` dimensions and up to 256 integer classes `0..C-1`)

> **Note:** If you download `.gz` archives (such as `train-images-idx3-ubyte.gz`), decompress them first (e.g., `gzip -d *.gz`) so the raw `*-ubyte` files are present on disk.

By default, `--data-dir <dir>` expects the four standard filenames inside `<dir>`:
```text
<dir>/
├── train-images-idx3-ubyte
├── train-labels-idx1-ubyte
├── t10k-images-idx3-ubyte
└── t10k-labels-idx1-ubyte
```
If your dataset uses different filenames (for example EMNIST splits like `emnist-letters-train-images-idx3-ubyte`), pass `--train-images`, `--train-labels`, `--test-images`, and `--test-labels` explicitly.

- `input_dim` is inferred automatically from the training image dimensions (`rows * cols`) and checked against the test file.
- `num_classes` is inferred automatically from `max(train_labels) + 1` when `--num-classes` is omitted, and all train/test labels are validated upfront before Epoch 1 begins.

### 2. Running Examples

```bash
# 1. Train default MLP (784 -> 256 -> 128 -> 10, ReLU, AdamW, lr=1e-3, 10 epochs) on MNIST
./build/models/01_mlp/ai_mlp --data-dir data/mnist

# 2. Train on Fashion-MNIST with GELU, Dropout 0.2, and 5 epochs
./build/models/01_mlp/ai_mlp --data-dir data/fashion_mnist --activation gelu --dropout 0.2 --epochs 5

# 3. Train using explicit custom IDX file paths and SGD + Nesterov momentum
./build/models/01_mlp/ai_mlp \
  --train-images path/to/my-train-images-idx3-ubyte \
  --train-labels path/to/my-train-labels-idx1-ubyte \
  --test-images path/to/my-test-images-idx3-ubyte \
  --test-labels path/to/my-test-labels-idx1-ubyte \
  --optimizer sgd --lr 0.05 --momentum 0.9 --nesterov --epochs 10

# 4. Train a custom hidden topology with L2 weight decay (AdamW)
./build/models/01_mlp/ai_mlp --data-dir data/mnist --hidden 512,256,128 --activation silu --weight-decay 0.01

# 5. Linear softmax regression baseline (no hidden layers)
./build/models/01_mlp/ai_mlp --data-dir data/mnist --hidden none --epochs 5

# 6. Fast smoke run on a subset of samples
./build/models/01_mlp/ai_mlp --data-dir data/mnist --max-train 2000 --max-test 500 --epochs 3

# 7. Show complete CLI help
./build/models/01_mlp/ai_mlp --help
```

*(On Windows PowerShell/CMD, invoke `.\build\models\01_mlp\ai_mlp.exe`.)*

### 3. CLI Options Reference

| Category | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| **Dataset** | `--data-dir <path>` | `data` | Directory containing default IDX files. |
| | `--train-images <path>` | — | Override training `idx3-ubyte` file path. |
| | `--train-labels <path>` | — | Override training `idx1-ubyte` file path. |
| | `--test-images <path>` | — | Override test `idx3-ubyte` file path. |
| | `--test-labels <path>` | — | Override test `idx1-ubyte` file path. |
| | `--max-train <N>` | all | Cap number of loaded training samples (`> 0`). |
| | `--max-test <N>` | all | Cap number of loaded test samples (`> 0`). |
| | `--num-classes <C>` | inferred | Explicit class count `>= 1` (inferred from training labels if omitted). |
| **Model** | `--hidden <dims\|none>` | `256,128` | Comma-separated positive hidden widths or `none` for a linear baseline. |
| | `--activation <name>` | `relu` | `relu`, `leaky_relu`, `elu`, `sigmoid`, `tanh`, `silu`, or `gelu`. |
| | `--dropout <p>` | `0.0` | Inverted dropout probability in `[0, 1)`. |
| **Optimizer** | `--optimizer <name>` | `adamw` | `sgd`, `adam`, or `adamw`. |
| | `--lr <rate>` | `1e-3` (`0.05` for `sgd`) | Learning rate `>= 0.0`. |
| | `--momentum <m>` | `0.0` | SGD momentum factor `>= 0.0` (`sgd` only). |
| | `--nesterov` | `false` | Enable Nesterov momentum (`sgd` with `momentum > 0` only). |
| | `--weight-decay <wd>` | `0.0` | Weight decay coefficient `>= 0.0`. |
| | `--beta1 <b1>` | `0.9` | Adam/AdamW first-moment decay in `[0, 1)` (`adam`/`adamw` only). |
| | `--beta2 <b2>` | `0.999` | Adam/AdamW second-moment decay in `[0, 1)` (`adam`/`adamw` only). |
| | `--eps <e>` | `1e-8` | Adam/AdamW denominator epsilon `> 0` (`adam`/`adamw` only). |
| **Training** | `--batch-size <B>` | `64` | Mini-batch size `> 0`. |
| | `--epochs <E>` | `10` | Number of training epochs `> 0`. |
| | `--seed <S>` | `42` | Deterministic RNG seed for weight init, dropout, and shuffling. |
| | `--no-shuffle` | `false` | Disable per-epoch training sample shuffling. |
| | `--drop-last` | `false` | Drop trailing partial mini-batch during training. |
| | `-h`, `--help` | — | Print help message and exit. |

### 4. Using `ai_core` Directly with Non-IDX Data (C++ API)
If you want to train on custom tabular, synthetic, or in-memory datasets in C++ without converting to IDX, construct an `ai::TensorDataset(RowMajorMatrixXf inputs, Eigen::VectorXi targets)` and run `ai::fit(model, optimizer, train_dataset, train_config, &val_dataset, &test_dataset)` against `ai::Sequential` (or any custom `ai::Module`).

### 5. Reference Stage 1 Benchmark Results
Measured locally (`Release` with `-DAI_ENABLE_NATIVE_ARCH=ON`, `hidden=256,128`, `dropout=0.2`, `optimizer=adamw`, `lr=1e-3`, `batch_size=64`, `epochs=5`, `seed=42`):

| Dataset | Activation | Train Loss (Epoch 5) | Train Acc (Epoch 5) | Test Loss | Test Accuracy | Epoch Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MNIST** (`60k / 10k`) | `relu` | `0.0661` | `97.97%` | `0.0678` | **`97.89%`** (`9789/10000`) | `1.09–1.81 s` |
| **Fashion-MNIST** (`60k / 10k`) | `gelu` | `0.3091` | `88.38%` | `0.3389` | **`87.50%`** (`8750/10000`) | `1.16–1.75 s` |

## Stage 2 CNN User Guide (`ai_cnn`)

### 1. Architectures & Datasets
`ai_cnn` builds three NCHW architectures (`lenet`, `convnet`, `mini_resnet`) directly over `ai_core` spatial layers (`Conv2D`, `AvgPool2D`, `MaxPool2D`, `AdaptiveAvgPool2D`, `BatchNorm2D`, `ResidualBlock`, `Flatten`, `Linear`) without coupling model construction to dataset loaders:
- **`mnist` / `fashion_mnist`:** Loads raw big-endian IDX binary files from `--data-dir` (default: `data/mnist` or `data/fashion_mnist`), reshapes `(N, rows * cols)` zero-copy to `(N, 1, rows, cols)`, and infers `num_classes` from training labels with upfront validation.
- **`cifar10`:** Loads binary batch files (`data_batch_1..5.bin`, `test_batch.bin`) from `--data-dir` (default: `data/cifar10`) via `ai::CIFAR10Loader` as `(N, 3, 32, 32)` with 10 classes.
- **`--augment`:** Wraps only the training split in `ai::ImageDataset` (`RandomCrop`; adds `RandomHorizontalFlip(0.5)` on `fashion_mnist` and `cifar10`, omitted on `mnist` to preserve digit orientation). Per-channel `ai::Normalize` standardization is implemented and tested as a reusable primitive in `ai_core` (`transforms.hpp`) and is intentionally not exposed as a CLI flag in `ai_cnn` during Phase 2.

### 2. Running Examples

```bash
# 1. Train LeNet on MNIST with step LR decay and save best AICP checkpoint
./build/models/02_cnn/ai_cnn --dataset mnist --arch lenet --scheduler step --epochs 3 --save-checkpoint mnist_lenet.aicp

# 2. Resume training for 2 additional epochs from saved checkpoint (matching config flags)
./build/models/02_cnn/ai_cnn --dataset mnist --arch lenet --scheduler step --epochs 2 --resume mnist_lenet.aicp --save-checkpoint mnist_lenet.aicp

# 3. Train ConvNet on Fashion-MNIST with training-only augmentation
./build/models/02_cnn/ai_cnn --dataset fashion_mnist --arch convnet --augment --lr 0.003 --scheduler cosine --epochs 3

# 4. Train Mini-ResNet on CIFAR-10 with AdamW weight decay and augmentation
./build/models/02_cnn/ai_cnn --dataset cifar10 --data-dir data/cifar10 --arch mini_resnet --augment --weight-decay 0.01 --scheduler cosine --epochs 10

# 5. Show complete CLI help
./build/models/02_cnn/ai_cnn --help
```

*(On Windows PowerShell/CMD, invoke `.\build\models\02_cnn\ai_cnn.exe`.)*

### 3. CLI Options Reference

| Category | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| **Dataset** | `--dataset <name>` | `mnist` | `mnist`, `fashion_mnist`, or `cifar10`. |
| | `--data-dir <path>` | `data/<dataset>` | Dataset directory override. |
| | `--max-train <N>` | all | Cap number of loaded training samples (`> 0`). |
| | `--max-test <N>` | all | Cap number of loaded test samples (`> 0`). |
| | `--augment` | `false` | Enable training-only `ImageDataset` augmentation. |
| **Model** | `--arch <name>` | `convnet` | `lenet`, `convnet`, or `mini_resnet`. |
| | `--activation <name>` | `relu` | `relu`, `leaky_relu`, `elu`, `sigmoid`, `tanh`, `silu`, or `gelu`. |
| **Optimizer & LR** | `--optimizer <name>` | `adamw` | `sgd`, `adam`, or `adamw`. |
| | `--lr <rate>` | `1e-3` (`0.05` for `sgd`) | Learning rate `>= 0.0`. |
| | `--scheduler <name>` | `none` | `none`, `cosine` (`CosineAnnealingLR`), or `step` (`StepLR`). |
| | `--weight-decay <wd>` | `0.0` | Weight decay coefficient `>= 0.0`. |
| **Training & IO** | `--batch-size <B>` | `64` | Mini-batch size `> 0`. |
| | `--epochs <E>` | `10` | Epochs to run (`E` additional epochs when `--resume` is set). |
| | `--save-checkpoint <path>` | — | Save best-loss `AICP` v1 checkpoint (model, optimizer, scheduler, metadata). |
| | `--resume <path>` | — | Resume from an `AICP` v1 checkpoint with strict metadata validation. |
| | `--seed <S>` | `42` | Deterministic RNG seed for init, shuffling, and augmentation. |
| | `-h`, `--help` | — | Print help message and exit. |

### 4. Reference Stage 2 Benchmark Results
Measured locally in `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON` (GNU 14.2.0 MinGW, `optimizer=adamw`, `scheduler=cosine`, `batch_size=64`, `epochs=3`, `seed=42`, no augmentation; CIFAR-10 binary dataset was not present locally and was verified end-to-end on synthetic `3x32x32` binary batches):

| Dataset | Arch | `lr` | Train Loss (Ep 3) | Train Acc (Ep 3) | Test Loss | Test Accuracy | Epoch Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MNIST** (`60k / 10k`) | `lenet` | `1e-3` | `0.0413` | `98.73%` | `0.0367` | **`98.85%`** (`9885/10000`) | `13.48–14.41 s` |
| **Fashion-MNIST** (`60k / 10k`) | `lenet` | `1e-3` | `0.3250` | `88.22%` | `0.3530` | **`87.16%`** (`8716/10000`) | `9.94–12.34 s` |
| **Fashion-MNIST** (`10k / 2k`) | `convnet` | `3e-3` | `0.4909` | `82.95%` | `0.4993` | **`82.25%`** (`1645/2000`) | `4.77–6.63 s` |
| **MNIST** (`10k / 2k`) | `mini_resnet` | `3e-3` | `0.0745` | `98.25%` | `0.1009` | **`96.75%`** (`1935/2000`) | `24.04–26.07 s` |

## Core Micro-Benchmark Baseline (`ai_bench`)

Traceable baseline measured locally on **AMD Ryzen 5 7535HS** (6 cores / 12 logical threads), **MinGW-W64 GNU 14.2.0**, `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON`, **3 independent runs per configuration** (`ai_bench` reports internal median latency per run via `std::chrono::steady_clock`).

```bash
# Release + Native Arch (single-threaded)
cmake -B build/bench_native -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=OFF -DAI_BUILD_TESTS=OFF -DAI_BUILD_MODELS=OFF -DAI_BUILD_BENCHMARKS=ON
cmake --build build/bench_native --target ai_bench --parallel
./build/bench_native/benchmarks/ai_bench

# Release + Native Arch + OpenMP (max_threads=12)
cmake -B build/bench_native_omp -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=ON -DAI_BUILD_TESTS=OFF -DAI_BUILD_MODELS=OFF -DAI_BUILD_BENCHMARKS=ON
cmake --build build/bench_native_omp --target ai_bench --parallel
./build/bench_native_omp/benchmarks/ai_bench
```

| Benchmark | Native Arch (`openmp: OFF`) Median (Range) | Throughput | Native Arch + OpenMP (`max_threads=12`) Median (Range) | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `Linear fwd (64,784)->(64,256)` | `0.2986 ms` (`0.2361–0.3002`) | `86.09 GFLOPS/s` (`85.63–108.86`) | `0.2741 ms` (`0.2047–0.2762`) | `93.80 GFLOPS/s` (`93.09–125.58`) |
| `Linear bwd (64,784)->(64,256)` | `0.5947 ms` (`0.5674–0.6124`) | `86.42 GFLOPS/s` (`83.92–90.59`) | `0.4725 ms` (`0.4419–0.4755`) | `108.78 GFLOPS/s` (`108.10–116.31`) |
| `Linear fwd (64,1024)->(64,1024)` | `1.6023 ms` (`1.5491–1.6052`) | `83.81 GFLOPS/s` (`83.66–86.68`) | `0.8816 ms` (`0.8431–0.8909`) | `152.32 GFLOPS/s` (`150.74–159.27`) |
| `Linear bwd (64,1024)->(64,1024)` | `3.2134 ms` (`3.1335–3.4663`) | `83.56 GFLOPS/s` (`77.46–85.69`) | `1.3549 ms` (`1.2749–1.4255`) | `198.17 GFLOPS/s` (`188.35–210.61`) |
| `batched_matmul 3D (16,64,128)x(64)` | `0.1598 ms` (`0.1596–0.2058`) | `104.96 GFLOPS/s` (`81.52–105.12`) | `0.0968 ms` (`0.0900–0.1434`) | `173.41 GFLOPS/s` (`117.04–186.41`) |
| `batched_matmul 4D (8,8,64,64)` | `0.4900 ms` (`0.4886–0.4964`) | `68.48 GFLOPS/s` (`67.59–68.67`) | `0.2918 ms` (`0.2897–0.3290`) | `114.99 GFLOPS/s` (`102.00–115.82`) |
| `MLP epoch (N=4096, B=64, AdamW)` | `67.7032 ms` (`65.6553–68.5116`) | `14.77 epochs/s` (`14.60–15.23`) | `81.7786 ms` (`71.2787–99.9861`) | `12.23 epochs/s` (`10.00–14.03`) |
| `Conv2D 3x3 im2col fwd (32,32->64,16)` | `3.9913 ms` (`3.9082–4.0213`) | `75.79 GFLOPS/s` (`75.23–77.41`) | `1.4347 ms` (`1.4285–2.1947`) | `210.86 GFLOPS/s` (`137.84–211.77`) |
| `Conv2D 3x3 im2col bwd (32,32->64,16)` | `7.7282 ms` (`7.5468–7.7738`) | `78.22 GFLOPS/s` (`77.76–80.10`) | `2.6389 ms` (`2.3146–2.9193`) | `229.07 GFLOPS/s` (`207.07–261.18`) |
| `Conv2D 1x1 fast fwd (32,64->128,16)` | `1.9483 ms` (`1.8834–2.4259`) | `69.43 GFLOPS/s` (`55.76–71.82`) | `0.7054 ms` (`0.6311–0.7269`) | `191.76 GFLOPS/s` (`186.07–214.32`) |
| `Conv2D 1x1 fast bwd (32,64->128,16)` | `3.1170 ms` (`2.8737–3.2621`) | `86.45 GFLOPS/s` (`82.61–93.77`) | `0.9756 ms` (`0.8459–1.0126`) | `276.21 GFLOPS/s` (`266.14–318.58`) |
| `Conv2D 1x1 im2col fwd (32,64->128,16)` | `1.9954 ms` (`1.9757–2.0156`) | `67.79 GFLOPS/s` (`67.11–68.47`) | `0.7226 ms` (`0.6231–0.8185`) | `187.21 GFLOPS/s` (`165.27–217.07`) |
| `Conv2D 1x1 im2col bwd (32,64->128,16)` | `3.4555 ms` (`3.3266–3.4665`) | `77.99 GFLOPS/s` (`77.74–81.01`) | `1.2163 ms` (`0.9227–1.3828`) | `221.56 GFLOPS/s` (`194.88–292.06`) |
| `Conv2D 1x1 fast fwd (16,64->16,56)` | `2.2712 ms` (`2.1787–2.6658`) | `45.60 GFLOPS/s` (`38.85–47.53`) | `1.0763 ms` (`1.0716–1.0948`) | `96.22 GFLOPS/s` (`94.60–96.64`) |
| `Conv2D 1x1 fast bwd (16,64->16,56)` | `5.4706 ms` (`4.9420–5.5266`) | `37.72 GFLOPS/s` (`37.33–41.75`) | `1.9623 ms` (`1.9362–2.2055`) | `105.15 GFLOPS/s` (`93.55–106.56`) |
| `Conv2D 1x1 im2col fwd (16,64->16,56)` | `2.2787 ms` (`2.2394–2.3458`) | `45.45 GFLOPS/s` (`44.15–46.25`) | `1.4195 ms` (`1.3466–1.7889`) | `72.96 GFLOPS/s` (`57.89–76.91`) |
| `Conv2D 1x1 im2col bwd (16,64->16,56)` | `6.3741 ms` (`6.2135–6.9398`) | `32.37 GFLOPS/s` (`29.73–33.21`) | `4.4054 ms` (`4.3864–4.6692`) | `46.83 GFLOPS/s` (`44.19–47.04`) |

- **`Conv2D 1x1` fast-path vs `im2col` speedup (per-run range):**
  - `(32,64->128,16)`: OpenMP OFF `fwd=0.83x–1.05x`, `bwd=1.06x–1.16x`; OpenMP ON `fwd=0.99x–1.16x`, `bwd=1.09x–1.37x`.
  - `(16,64->16,56)`: OpenMP OFF `fwd=0.85x–1.03x`, `bwd=1.15x–1.27x`; OpenMP ON `fwd=1.25x–1.67x`, `bwd=2.12x–2.28x`.
- **Anti-DCE checksum:** `391.444414` (OpenMP OFF, all 3 runs) and `391.444415` (OpenMP ON, all 3 runs).
- **Observation:** OpenMP significantly accelerates large GEMMs, `batched_matmul`, and `Conv2D`, while small-layer `MLP epoch` is faster single-threaded due to thread-pool synchronization overhead.

## Testing & Quality Tooling

```bash
# Run all 26 unit, gradient-check, MLP E2E, and CNN E2E tests
ctest --test-dir build --output-on-failure

# Verify core-only build without model executables (22 core test suites)
cmake -B build-core -DCMAKE_BUILD_TYPE=Release -DAI_BUILD_MODELS=OFF
cmake --build build-core --parallel
ctest --test-dir build-core --output-on-failure

# Verify public header Doxygen documentation (WARN_AS_ERROR = YES)
doxygen Doxyfile
```

* `Doxyfile`: Strict documentation verification (`WARN_AS_ERROR = YES`) over `core/include/` and `models/`.
* `.clang-format` / `.clang-tidy`: Formatting and static-analysis rules aligned with C++20.
* `.github/workflows/ci.yml`: Automated Linux (`Debug` strict `-Werror`, `Release` native arch, OpenMP, `AI_BUILD_MODELS=OFF`, Eigen `3.4.0` `FetchContent` parity, ASan+UBSan, `Doxygen`) and Windows MSVC checks.
