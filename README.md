# ai-from-scratch

Progressive implementation of neural network architectures from scratch in **C++20**, **Eigen 3.4+**, and **CMake**, evolving a shared core library (`ai_core`) from a configurable multi-layer perceptron (MLP) to a Mini-LLM without high-level ML framework dependencies.

## Roadmap

1. **MLP** (`models/01_mlp/`) — **Completed** (`ai_mlp_lib`, `ai_mlp`)
2. **CNN** (`models/02_cnn/`) — **Completed** (`ai_cnn_lib`, `ai_cnn`)
3. **RNN + Attention** (`models/03_rnn_attention/`) — **Completed** (`ai_rnn_lib`, `ai_rnn`)
4. **Transformer** (`models/04_transformer/`) — **Completed** (`ai_transformer_lib`, `ai_transformer`)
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

## What Is Implemented (Phase 3)

Phase 3 adds sequence modeling primitives to `ai_core` (Phase 3A) and delivers the standalone Stage 3 RNN + Attention library and CLI (`ai_rnn_lib`, `ai_rnn`) in `models/03_rnn_attention/` (Phase 3B) without modifying `ai_core`.

### Core Sequence, Recurrence & Attention (`ai_core`)
- **Embedding, Tokenizers & Padding (`embedding.hpp`, `tokenizer.hpp`, `sequence_data.hpp`):** Trainable `Embedding` with sparse scatter-add backward and `padding_idx` pinning, deterministic `CharTokenizer` / `WordTokenizer` with reserved token IDs (`<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3`), `SequenceDataset`, and `pad_collate`.
- **Recurrent Layers & Attention (`rnn.hpp`, `attention.hpp`):** `RNNCell`/`RNN`, `GRUCell`/`GRU`, `LSTMCell`/`LSTM`, `Bidirectional<LayerT>`, `BahdanauAttention`, and `LuongAttention` (`Dot` / `General`) with strict `<pad>` mask isolation.

### Stage 3 RNN + Attention (`models/03_rnn_attention/`)
- **Data & Models (`rnn_data.hpp`, `rnn_model.hpp`):** Disjoint reproducible algorithmic task generators (`reverse`, `sort`, `add`) deduplicated on raw input across train/val/test, strict `.tsv`/`.txt` loader (`file`), `SequenceClassifier` (unidirectional `<pad>`-invariant valid-length gather), and `Seq2Seq` (exact single-step rematerialized BPTT, bidirectional `tanh(Linear)` `h` / linear `c` bridge, deterministic teacher forcing, and `NoGradGuard`-protected `decode_greedy`).
- **Trainer & CLI (`rnn_trainer.hpp`, `rnn_cli.hpp`, `ai_rnn`):** `AdamW`, `CrossEntropyLoss` (`ignore_index = kPadTokenId` in `seq2seq`), `clip_grad_norm`, teacher-forced `val_loss` paired with autoregressive `decode_greedy` `exact_match`, strict flag/conflict validation, and lossless `vocab_bytes_hex` `AICP` v1 checkpoint metadata verification.

## What Is Implemented (Phase 4)

Phase 4 adds modern Transformer primitives to `ai_core` (Phase 4A) and delivers the standalone Stage 4 Transformer library and CLI (`ai_transformer_lib`, `ai_transformer`) in `models/04_transformer/` (Phase 4B), extracting shared sequence task data utilities into `ai_models_common` with zero changes to `ai_core`.

### Core Transformer Primitives (`ai_core`)
- **Normalizations & Positional Encodings (`normalization.hpp`, `positional.hpp`):** `LayerNorm`, `RMSNorm`, `SinusoidalPositionalEncoding`, and stateless pairwise `RotaryPositionalEmbedding` (`RoPE`) with `double`-precision precomputation and reductions.
- **Attention, FFN & Pre-Norm Blocks (`mha.hpp`, `transformer.hpp`):** `ScaledDotProductAttention` (strict causal and `<pad>` mask isolation, native Grouped-Query Attention, race-free dropout), `MultiHeadAttention` (fused QKV self-attention, separate cross-attention, optional RoPE, `position_offset` seam for Stage 5 `KVCache`), `FeedForward` (`GELU`), `SwiGLU`, `TransformerEncoderBlock`, and `TransformerDecoderBlock`.

### Stage 4 Transformer (`models/04_transformer/`) & Shared Data (`models/common/`)
- **Shared Sequence Tasks (`sequence_task_data.hpp/.cpp`):** Reproducible disjoint generators (`reverse`, `sort`, `add`), `.tsv`/`.txt` loader (`file`), `encode_vocab_bytes_hex`, and `split_decoder_targets` shared between `ai_rnn` and `ai_transformer`.
- **Configurable Architectures (`transformer_model.hpp`):** `EncoderDecoderTransformer` (Pre-Norm encoder + causal/cross-attention decoder) and `DecoderOnlyTransformer` (pure causal LM bridge to Stage 5) supporting `--norm layernorm|rmsnorm`, `--pos sinusoidal|rope`, `--ffn gelu|swiglu`, `--layers`, `--heads`, `--kv-heads` (GQA), `--d-model`, `--d-ff`, and `--dropout`.
- **Training & CLI (`transformer_trainer.hpp`, `transformer_cli.hpp`, `ai_transformer`):** `AdamW` with two `ParamGroup`s strictly excluding biases and 1D norm weights from `weight_decay`, per-step `WarmupCosineLR`, `clip_grad_norm`, throughput reporting (`tok/s` and `s/epoch`), full `AICP` v1 checkpointing (model, optimizer, scheduler, metadata + `vocab_bytes_hex`), and deterministic greedy decoding.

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
├── docs/specs/             # Spec-First architectural contracts (25 implemented specs)
├── benchmarks/             # Optional ai_bench micro-benchmark executable (AI_BUILD_BENCHMARKS)
│   ├── CMakeLists.txt
│   └── main.cpp
├── core/                   # Shared static library (ai::core)
│   ├── CMakeLists.txt
│   ├── include/ai/         # Public headers
│   └── src/                # Implementation
├── models/                 # Stage executables and libraries
│   ├── CMakeLists.txt
│   ├── common/             # Shared CLI, SplitMix32 seed, and sequence task helpers (ai_models_common)
│   ├── 01_mlp/             # Stage 1 configurable MLP library and CLI (ai_mlp_lib, ai_mlp)
│   ├── 02_cnn/             # Stage 2 configurable CNN library and CLI (ai_cnn_lib, ai_cnn)
│   ├── 03_rnn_attention/   # Stage 3 RNN + Attention library and CLI (ai_rnn_lib, ai_rnn)
│   ├── 04_transformer/     # Stage 4 Transformer library and CLI (ai_transformer_lib, ai_transformer)
│   └── 05_mini_llm/
├── tests/                  # CTest unit, finite-difference gradient, and E2E suites
│   ├── CMakeLists.txt
│   ├── test_utils.hpp      # Shared minimal test assertion macros (AI_CHECK / AI_CHECK_MSG)
│   └── test_*.cpp          # 40 test suites (32 core + 2 MLP + 2 CNN + 2 RNN + 2 Transformer)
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

## Stage 3 RNN + Attention User Guide (`ai_rnn`)

### 1. Modes & Tasks
- **`seq2seq`:** Encoder-decoder (`RNN`/`GRU`/`LSTM`, optional `--bidirectional`) with `BahdanauAttention`, `LuongAttention` (`LuongScore::General`), or `none`, configurable deterministic `--teacher-forcing`, `clip_grad_norm`, and autoregressive `decode_greedy` evaluation (excluding `<bos>` and `<eos>`).
- **`classify`:** Sequence classifier (`Embedding -> encoder -> valid-length gather -> Linear`) trained on balanced binary algorithmic labels (palindrome for `reverse`, non-decreasing for `sort`, sum parity for `add`) or integer labels from `--task file --data-file <path>`.
- **Disjoint splits & file support:** Synthetic generators (`reverse`, `sort`, `add`) deduplicate by raw input across `train`/`val`/`test` (512 / 128 / 128 defaults, lengths `2..6`). `--task file --data-file <path>` reads tab-separated `.tsv`/`.txt` pairs with deterministic 80/10/10 splits.

### 2. Running Examples

```bash
# 1. Seq2Seq reverse (GRU + Bahdanau attention) saving best AICP checkpoint
./build/models/03_rnn_attention/ai_rnn --task reverse --mode seq2seq --cell gru --attention bahdanau --epochs 25 --lr 0.008 --teacher-forcing 0.8 --save-checkpoint rnn_reverse.aicp

# 2. Resume training from saved checkpoint (metadata + vocabulary hex validated before Epoch 1)
./build/models/03_rnn_attention/ai_rnn --task reverse --mode seq2seq --cell gru --attention bahdanau --epochs 5 --resume rnn_reverse.aicp --save-checkpoint rnn_reverse.aicp

# 3. Seq2Seq sort with bidirectional GRU + Bahdanau attention
./build/models/03_rnn_attention/ai_rnn --task sort --mode seq2seq --cell gru --attention bahdanau --bidirectional --epochs 25 --lr 0.008 --teacher-forcing 0.8

# 4. Sequence classification (is-sorted) with GRU
./build/models/03_rnn_attention/ai_rnn --task sort --mode classify --cell gru --epochs 20 --lr 0.005

# 5. Custom tab-separated dataset
./build/models/03_rnn_attention/ai_rnn --task file --data-file pairs.tsv --mode seq2seq --cell lstm --attention luong --epochs 20

# 6. Show complete CLI help
./build/models/03_rnn_attention/ai_rnn --help
```

*(On Windows PowerShell/CMD, invoke `.\build\models\03_rnn_attention\ai_rnn.exe`.)*

### 3. CLI Options Reference

| Category | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| **Task & Data** | `--task <name>` | `reverse` | `reverse`, `sort`, `add`, or `file`. |
| | `--data-file <path>` | — | Required `.tsv`/`.txt` input path when `--task file` (rejected otherwise). |
| **Model** | `--mode <name>` | `seq2seq` | `seq2seq` or `classify`. |
| | `--cell <name>` | `gru` | `rnn`, `gru`, or `lstm`. |
| | `--attention <name>` | `bahdanau` (`none` for `classify`) | `bahdanau`, `luong`, or `none` (explicit attention rejected in `classify`). |
| | `--bidirectional` | `false` | Enable bidirectional encoder (and state bridge in `seq2seq`). |
| | `--hidden <H>` | `64` | Per-direction hidden state width (`> 0`). |
| | `--embed-dim <D>` | `32` | Token embedding dimension (`> 0`). |
| **Training & IO** | `--teacher-forcing <p>` | `0.5` | Deterministic teacher forcing ratio in `[0, 1]` (`seq2seq` only). |
| | `--clip-norm <M>` | `5.0` | Global L2 gradient clipping threshold (`> 0`). |
| | `--epochs <E>` | `20` | Epochs to run (`E` additional epochs when `--resume` is set). |
| | `--batch-size <B>` | `32` | Mini-batch size (`> 0`). |
| | `--lr <rate>` | `5e-3` | `AdamW` learning rate (`>= 0`). |
| | `--save-checkpoint <path>` | — | Save best-loss `AICP` v1 checkpoint (including `vocab_bytes_hex`). |
| | `--resume <path>` | — | Resume from checkpoint with strict metadata & vocabulary verification. |
| | `--seed <S>` | `42` | Explicit deterministic RNG seed (`uint32`). |
| | `-h`, `--help` | — | Print help message and exit. |

### 4. Reference Stage 3 Benchmark Results
Measured locally in `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON` (GNU 14.2.0 MinGW, default `512 / 128 / 128` disjoint splits, lengths `2..6`, `hidden=64`, `embed-dim=32`, `batch-size=32`, `clip-norm=5.0`, `seed=42`; `seq2seq` reports teacher-forced loss and autoregressive `decode_greedy` exact-match accuracy):

| Task | Mode | Cell / Attention | Dir | Epochs / `lr` / TF | Val Loss | Val Metric | Test Loss | Test Metric | Epoch Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reverse` | `seq2seq` | `gru` / `bahdanau` | uni | `25` / `0.008` / `0.8` | `0.0010` | **`100.00%`** exact | `0.0010` | **`100.00%`** exact | `0.036 s` |
| `reverse` | `seq2seq` | `lstm` / `luong` | uni | `25` / `0.008` / `0.8` | `0.0080` | **`99.22%`** exact | `0.0207` | **`98.44%`** exact | `0.035 s` |
| `sort` | `seq2seq` | `gru` / `bahdanau` | bidir | `25` / `0.008` / `0.8` | `0.0431` | **`92.19%`** exact | `0.0600` | **`91.41%`** exact | `0.067 s` |
| `add` | `seq2seq` | `lstm` / `luong` | uni | `30` / `0.008` / `0.8` | `2.4156` | `2.34%` exact | `2.4102` | `3.12%` exact | `0.033 s` |
| `sort` | `classify` | `gru` / `none` | uni | `20` / `0.005` / — | `0.0609` | **`96.88%`** acc | `0.1614` | **`96.88%`** acc | `0.009–0.010 s` |
| `reverse` (palindrome) | `classify` | `gru` / `none` | bidir | `20` / `0.005` / — | `0.6407` | **`78.91%`** acc | `1.0436` | **`71.88%`** acc | `0.016 s` |

- **Observation:** Multi-digit addition (`add`, `1..3` digit operands = `10^6` possible pairs) clearly overfits with only `512` default training examples (`train_loss=0.1739` vs `val_loss=2.4156`), while `reverse`, `sort`, and `classify` generalize strongly on disjoint splits.

## Stage 4 Transformer User Guide (`ai_transformer`)

### 1. Architectures & Options
- **`encoder_decoder`:** Pre-Norm Transformer encoder stack + Pre-Norm causal/cross-attention decoder stack for `reverse`, `sort`, `add`, and `.tsv`/`.txt` (`file`) tasks.
- **`decoder_only`:** Pure causal Pre-Norm decoder modeling packed sequences (`src + <eos> + <bos> + tgt + <eos>`) as the direct bridge to Stage 5 Mini-LLM.
- **Training setup:** `AdamW` with two `ParamGroup`s (excluding biases and 1D normalization weights `gamma`/`beta` from `weight_decay`), per-step `WarmupCosineLR`, and global L2 `clip_grad_norm`.

### 2. Running Examples

```bash
# 1. Encoder-Decoder Transformer (classic Vaswani: LayerNorm + Sinusoidal + GELU) on sort
./build/models/04_transformer/ai_transformer --task sort --arch encoder_decoder --norm layernorm --pos sinusoidal --ffn gelu --layers 2 --heads 4 --d-model 32 --d-ff 64 --epochs 25 --lr 0.008

# 2. Encoder-Decoder Transformer (modern: RMSNorm + RoPE + GQA + SwiGLU) saving AICP checkpoint
./build/models/04_transformer/ai_transformer --task reverse --arch encoder_decoder --norm rmsnorm --pos rope --ffn swiglu --layers 2 --heads 4 --kv-heads 2 --d-model 32 --d-ff 64 --epochs 25 --lr 0.008 --save-checkpoint tr_ed.aicp

# 3. Resume training (validates all architecture metadata, vocab_bytes_hex, optimizer, and WarmupCosineLR)
./build/models/04_transformer/ai_transformer --task reverse --arch encoder_decoder --norm rmsnorm --pos rope --ffn swiglu --layers 2 --heads 4 --kv-heads 2 --d-model 32 --d-ff 64 --epochs 5 --resume tr_ed.aicp

# 4. Decoder-Only causal sequence modeling on reverse
./build/models/04_transformer/ai_transformer --task reverse --arch decoder_only --norm layernorm --pos sinusoidal --ffn gelu --layers 2 --heads 4 --d-model 32 --d-ff 64 --epochs 25 --lr 0.008

# 5. Custom tab-separated dataset
./build/models/04_transformer/ai_transformer --task file --data-file pairs.tsv --epochs 20
```

*(On Windows PowerShell/CMD, invoke `.\build\models\04_transformer\ai_transformer.exe`.)*

### 3. CLI Options Reference

| Category | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| **Task & Data** | `--task <name>` | `reverse` | `reverse`, `sort`, `add`, or `file`. |
| | `--data-file <path>` | — | Required `.tsv`/`.txt` input path when `--task file` (rejected otherwise). |
| **Model** | `--arch <name>` | `encoder_decoder` | `encoder_decoder` or `decoder_only`. |
| | `--norm <name>` | `layernorm` | `layernorm` or `rmsnorm`. |
| | `--pos <name>` | `sinusoidal` | `sinusoidal` or `rope` (requires even `d_model / heads`). |
| | `--ffn <name>` | `gelu` | `gelu` or `swiglu`. |
| | `--layers <L>` | `2` | Block count per stack (`> 0`). |
| | `--heads <H>` | `4` | Query attention heads (`d_model % heads == 0`). |
| | `--kv-heads <H_kv>` | `0` (`= heads`) | Key/value heads for GQA (`heads % kv_heads == 0`). |
| | `--d-model <D>` | `64` | Model width (`> 0`). |
| | `--d-ff <D_ff>` | `128` | Feed-forward hidden width (`> 0`). |
| | `--dropout <p>` | `0.0` | Dropout probability in `[0, 1)`. |
| **Training & IO** | `--epochs <E>` | `25` | Epochs to run (`E` additional epochs when `--resume` is set). |
| | `--batch-size <B>` | `32` | Mini-batch size (`> 0`). |
| | `--lr <rate>` | `3e-3` | Peak `AdamW` learning rate (`>= 0`). |
| | `--weight-decay <wd>` | `0.01` | Decoupled weight decay for 2D weight group (`>= 0`). |
| | `--warmup-steps <W>` | `10%` total | Linear warmup steps (`>= 0`, `<= total_steps`). |
| | `--clip-norm <M>` | `1.0` | Global L2 gradient clipping threshold (`> 0`). |
| | `--save-checkpoint <path>` | — | Save best-loss `AICP` v1 checkpoint (model, optimizer, scheduler, metadata). |
| | `--resume <path>` | — | Resume from checkpoint with strict metadata & vocabulary verification. |
| | `--seed <S>` | `42` | Explicit deterministic RNG seed (`uint32`). |
| | `-h`, `--help` | — | Print help message and exit. |

### 4. Stage 3 vs Stage 4 Controlled Benchmark (`ai_rnn` vs `ai_transformer`)
Measured locally in `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON` (GNU 14.2.0 MinGW, identical `512 / 128 / 128` disjoint splits, lengths `2..6`, `batch_size=32`, `lr=0.008`, `seed=42`; `epochs=25` for `reverse`/`sort` and `epochs=30` for `add`; matched ~43k–51k parameter budget for `seq2seq` vs `encoder_decoder`). `epoch tok/s` divides exact active training tokens per epoch (`2,651` for `reverse`/`sort`, `1,887` for `add`, `5,302` for causal `decoder_only` `reverse`) by median full epoch wall-clock time including validation; Transformer train-only `tok/s` excludes validation. All loss and exact-match values report the final epoch (and final test split).

| Task | Model / Config | Params | Med `s/epoch` | Epoch `tok/s` (Train-only) | Final Val Loss | Final Val Exact | Test Loss | Test Exact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reverse` | `ai_rnn` (`GRU+Bahdanau`, `h=64, e=32, TF=0.8`) | `48,590` | `0.036 s` | `73,639` (—) | `0.0010` | **`100.00%`** | `0.0010` | **`100.00%`** |
| `reverse` | `ai_transformer` `ED` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `43,072` | `0.044 s` | `60,250` (`88,100`) | `0.0149` | `98.44%` | `0.0205` | `97.66%` |
| `reverse` | `ai_transformer` `ED` (`RMS+Sin+SwiGLU`, `2L, d=32, ff=64, h=4`) | `50,880` | `0.046 s` | `57,630` (`85,459`) | `0.0177` | `98.44%` | `0.0320` | `94.53%` |
| `reverse` | `ai_transformer` `ED` (`RMS+RoPE+SwiGLU`, `2L, d=32, ff=64, h=4`) | `50,880` | `0.050 s` | `53,020` (`78,876`) | `0.0662` | `87.50%` | `0.0496` | `90.62%` |
| `reverse` | `ai_transformer` `DEC` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `17,600` | `0.044 s` | `120,500` (`185,024`) | `0.9149`\* | `95.31%` | `0.9345`\* | `92.19%` |
| `sort` | `ai_rnn` (`GRU+Bahdanau`, `h=64, e=32, TF=0.8`) | `48,590` | `0.038 s` | `69,763` (—) | `0.0533` | `93.75%` | `0.0534` | `91.41%` |
| `sort` | `ai_transformer` `ED` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `43,072` | `0.044 s` | `60,250` (`88,933`) | `0.0054` | **`99.22%`** | `0.0064` | **`99.22%`** |
| `sort` | `ai_transformer` `ED` (`RMS+RoPE+SwiGLU`, `2L, d=32, ff=64, h=4`) | `50,880` | `0.048 s` | `55,229` (`81,892`) | `0.0163` | `97.66%` | `0.0102` | **`99.22%`** |
| `add` | `ai_rnn` (`GRU+Bahdanau`, `h=64, e=32, TF=0.8`) | `48,783` | `0.033 s` | `57,182` (—) | `2.4970` | `2.34%` | `2.4367` | **`3.91%`** |
| `add` | `ai_transformer` `ED` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `43,168` | `0.038 s` | `49,658` (`67,737`) | `2.9538` | `8.59%` | `3.0424` | `2.34%` |

- **\*Decoder-only loss note:** `decoder_only` computes pure causal next-token loss over both the random input digits and deterministic reversed completion (`src + <eos> + <bos> + tgt + <eos>`), so random source digits impose an irreducible floor (~`0.9` average cross-entropy) even while greedy exact-match reaches `95.31%` val / `92.19%` test with only `17,600` parameters.
- **Takeaway:** With matched ~43k–51k parameters, `ai_transformer` decisively outperforms `ai_rnn` on `sort` (**`99.22%`** vs `91.41%` test exact match) and matches closely on `reverse`, while `ai_rnn` runs ~13–18% faster per epoch on these very short sequences (`T <= 6`) because greedy validation in Stage 4 recomputes causal prefixes without a `KVCache` (planned for Stage 5). Both models overfit `add` at `512` default samples (`10^6` possible operand pairs).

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
| `Linear fwd (64,784)->(64,256)` | `0.2873 ms` (`0.2852–0.2979`) | `89.49 GFLOPS/s` (`86.28–90.15`) | `0.2028 ms` (`0.2026–0.2732`) | `126.76 GFLOPS/s` (`94.08–126.88`) |
| `Linear bwd (64,784)->(64,256)` | `0.5641 ms` (`0.5612–0.6064`) | `91.11 GFLOPS/s` (`84.76–91.58`) | `0.4629 ms` (`0.4076–0.4633`) | `111.03 GFLOPS/s` (`110.94–126.10`) |
| `Linear fwd (64,1024)->(64,1024)` | `1.4680 ms` (`1.4587–1.4930`) | `91.48 GFLOPS/s` (`89.94–92.06`) | `0.8410 ms` (`0.7890–0.8567`) | `159.67 GFLOPS/s` (`156.74–170.19`) |
| `Linear bwd (64,1024)->(64,1024)` | `2.8680 ms` (`2.8129–2.8923`) | `93.62 GFLOPS/s` (`92.83–95.46`) | `1.3517 ms` (`1.2923–1.3654`) | `198.64 GFLOPS/s` (`196.65–207.76`) |
| `batched_matmul 3D (16,64,128)x(64)` | `0.1659 ms` (`0.1658–0.2089`) | `101.13 GFLOPS/s` (`80.29–101.19`) | `0.0914 ms` (`0.0893–0.1624`) | `183.56 GFLOPS/s` (`103.28–187.77`) |
| `batched_matmul 4D (8,8,64,64)` | `0.4767 ms` (`0.4751–0.4969`) | `70.39 GFLOPS/s` (`67.53–70.62`) | `0.2895 ms` (`0.2748–0.2942`) | `115.90 GFLOPS/s` (`114.07–122.10`) |
| `MLP epoch (N=4096, B=64, AdamW)` | `66.9035 ms` (`65.6076–72.9615`) | `14.95 epochs/s` (`13.71–15.24`) | `70.0692 ms` (`69.8918–72.2913`) | `14.27 epochs/s` (`13.83–14.31`) |
| `Conv2D 3x3 im2col fwd (32,32->64,16)` | `4.0256 ms` (`3.9838–4.0471`) | `75.15 GFLOPS/s` (`74.75–75.94`) | `1.3992 ms` (`1.3965–1.5021`) | `216.21 GFLOPS/s` (`201.40–216.62`) |
| `Conv2D 3x3 im2col bwd (32,32->64,16)` | `7.6771 ms` (`7.5659–7.7275`) | `78.74 GFLOPS/s` (`78.23–79.90`) | `2.3858 ms` (`2.2347–2.4430`) | `253.38 GFLOPS/s` (`247.44–270.51`) |
| `Conv2D 1x1 fast fwd (32,64->128,16)` | `1.8519 ms` (`1.7947–1.8557`) | `73.04 GFLOPS/s` (`72.89–75.37`) | `0.6477 ms` (`0.5829–0.6767`) | `208.84 GFLOPS/s` (`199.89–232.08`) |
| `Conv2D 1x1 fast bwd (32,64->128,16)` | `2.9440 ms` (`2.9371–2.9716`) | `91.54 GFLOPS/s` (`90.69–91.75`) | `0.8853 ms` (`0.7388–0.9323`) | `304.40 GFLOPS/s` (`289.07–364.76`) |
| `Conv2D 1x1 im2col fwd (32,64->128,16)` | `2.0064 ms` (`1.9343–2.0558`) | `67.42 GFLOPS/s` (`65.80–69.93`) | `0.6189 ms` (`0.6028–0.6216`) | `218.58 GFLOPS/s` (`217.63–224.42`) |
| `Conv2D 1x1 im2col bwd (32,64->128,16)` | `3.1833 ms` (`3.1341–3.2321`) | `84.65 GFLOPS/s` (`83.38–85.99`) | `0.9244 ms` (`0.9236–0.9336`) | `291.52 GFLOPS/s` (`288.65–291.76`) |
| `Conv2D 1x1 fast fwd (16,64->16,56)` | `2.1685 ms` (`2.1475–2.1871`) | `47.76 GFLOPS/s` (`47.35–48.22`) | `1.0905 ms` (`1.0510–1.1210`) | `94.97 GFLOPS/s` (`92.39–98.54`) |
| `Conv2D 1x1 fast bwd (16,64->16,56)` | `4.8674 ms` (`4.8577–4.8680`) | `42.39 GFLOPS/s` (`42.38–42.47`) | `2.1531 ms` (`2.1268–2.1657`) | `95.83 GFLOPS/s` (`95.27–97.01`) |
| `Conv2D 1x1 im2col fwd (16,64->16,56)` | `2.1679 ms` (`2.1554–2.2153`) | `47.77 GFLOPS/s` (`46.75–48.05`) | `1.4168 ms` (`1.3971–1.4520`) | `73.10 GFLOPS/s` (`71.32–74.13`) |
| `Conv2D 1x1 im2col bwd (16,64->16,56)` | `6.3558 ms` (`6.1650–7.7743`) | `32.46 GFLOPS/s` (`26.54–33.47`) | `4.2305 ms` (`4.1240–4.7920`) | `48.77 GFLOPS/s` (`43.06–50.03`) |

- **`Conv2D 1x1` fast-path vs `im2col` speedup (per-run range):**
  - `(32,64->128,16)`: OpenMP OFF `fwd=1.04x–1.12x`, `bwd=1.05x–1.10x`; OpenMP ON `fwd=0.91x–1.07x`, `bwd=1.00x–1.25x`.
  - `(16,64->16,56)`: OpenMP OFF `fwd=1.00x–1.01x`, `bwd=1.27x–1.60x`; OpenMP ON `fwd=1.26x–1.38x`, `bwd=1.94x–2.21x`.
- **Anti-DCE checksum:** `391.444414` (OpenMP OFF, all 3 runs) and `391.444415` (OpenMP ON, all 3 runs).
- **Observation:** OpenMP significantly accelerates large GEMMs, `batched_matmul`, and `Conv2D`, while small-layer `MLP epoch` is faster single-threaded due to thread-pool synchronization overhead.

## Testing & Quality Tooling

```bash
# Run all 40 unit, gradient-check, and E2E tests (MLP, CNN, RNN, Transformer)
ctest --test-dir build --output-on-failure

# Verify core-only build without model executables (32 core test suites)
cmake -B build-core -DCMAKE_BUILD_TYPE=Release -DAI_BUILD_MODELS=OFF
cmake --build build-core --parallel
ctest --test-dir build-core --output-on-failure

# Verify public header Doxygen documentation (WARN_AS_ERROR = YES)
doxygen Doxyfile
```

* `Doxyfile`: Strict documentation verification (`WARN_AS_ERROR = YES`) over `core/include/` and `models/`.
* `.clang-format` / `.clang-tidy`: Formatting and static-analysis rules aligned with C++20.
* `.github/workflows/ci.yml`: Automated Linux (`Debug` strict `-Werror`, `Release` native arch, OpenMP, `AI_BUILD_MODELS=OFF`, Eigen `3.4.0` `FetchContent` parity, ASan+UBSan, `Doxygen`) and Windows MSVC checks.
