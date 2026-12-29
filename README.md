# ai-from-scratch

Progressive implementation of neural network architectures from scratch in **C++20**, **Eigen 3.4+**, and **CMake**, evolving a shared core library (`ai_core`) from a configurable multi-layer perceptron (MLP) to a Mini-LLM without high-level ML framework dependencies.

## Roadmap

1. **MLP** (`models/01_mlp/`) — **Completed** (`ai_mlp_lib`, `ai_mlp`)
2. **CNN** (`models/02_cnn/`) — **Completed** (`ai_cnn_lib`, `ai_cnn`)
3. **RNN + Attention** (`models/03_rnn_attention/`) — **Completed** (`ai_rnn_lib`, `ai_rnn`)
4. **Transformer** (`models/04_transformer/`) — **Completed** (`ai_transformer_lib`, `ai_transformer`)
5. **Mini-LLM** (`models/05_mini_llm/`) — **Completed** (`ai_llm_lib`, `ai_llm`)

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

## What Is Implemented (Phase 5)

Phase 5 completes the roadmap by adding reusable LLM primitives to `ai_core` (Phase 5A), a minimal `ai::io::read_checkpoint_metadata` inspection hook in `serialization.hpp`/`.cpp`, and the standalone Stage 5 Mini-LLM library and CLI (`ai_llm_lib`, `ai_llm`) in `models/05_mini_llm/` (Phase 5B).

### Core LLM Primitives (`ai_core`)
- **Tokenization & Data (`bpe.hpp`, `token_dataset.hpp`):** Deterministic byte-level `BPETokenizer` (`AIBP` v1 binary I/O with IEEE CRC32, `O(N log N)` rank-ordered encoding, zero `<unk>` tokens) and compact `TokenDataset` (`AITD` v1 little-endian reader/writer, sliding-window `(B, T)` causal pairs with exact `+1` shift and zero `float` expansion).
- **Incremental Decoding & Sampling (`kv_cache.hpp`, `mha.hpp`, `transformer.hpp`, `metrics.hpp`, `sampling.hpp`):** Preallocated per-layer `KVCache` with zero-copy prefix views and reallocation-free `reset()`/`append()`, `NoGradGuard`-enforced `forward_cached()`, overflow-safe `perplexity(double)`, and seeded `Sampler` (Greedy, Temperature, Top-K, Top-P nucleus, CTRL repetition penalty).
- **Checkpoint Metadata Hook (`serialization.hpp`):** `ai::io::read_checkpoint_metadata(path)` validates `AICP` v1 framing, exact `payload_size`, and CRC32 and returns only the `Metadata` section so inference CLIs can reconstruct model architecture without duplicating binary parsing.

### Stage 5 Mini-LLM (`models/05_mini_llm/`)
- **Weight-Tied Architecture (`llm_model.hpp`):** Decoder-only `MiniLLM` (`TokenEmbedding -> [Dropout] -> N x TransformerDecoderBlock (Pre-Norm RMSNorm/LayerNorm, RoPE, MHA/GQA, SwiGLU/GELU) -> FinalNorm -> Tied LMHead`) sharing a single `(V, D)` `Parameter*` (`padding_idx = std::nullopt`, single `"embedding.weight"` entry) with additive lookup+head gradients and dual `forward_tokens()` / `forward_cached()` interfaces.
- **Training & Streaming Generation (`llm_trainer.hpp`, `llm_generate.hpp`, `llm_cli.hpp`, `ai_llm`):** Decoupled `AdamW` with automatic 2D+ weight-decay `ParamGroup`s, per-step `WarmupCosineLR`, `clip_grad_norm`, `grad_accum_steps`, contiguous `--val-split`, step-seeded deterministic batch sampling, `best.ckpt` / `latest.ckpt` atomic checkpoints with exact `--resume`, strict `--steps` schedule consistency validation, RAII eval-mode `evaluate_llm()` / `generate_stream()`, and streaming `KVCache` decoding across `tokenize`, `train`, and `generate`.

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
├── docs/specs/             # Spec-First architectural contracts (27 implemented specs)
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
│   └── 05_mini_llm/        # Stage 5 Mini-LLM library and CLI (ai_llm_lib, ai_llm)
├── tests/                  # CTest unit, finite-difference gradient, and E2E suites
│   ├── CMakeLists.txt
│   ├── test_utils.hpp      # Shared minimal test assertion macros (AI_CHECK / AI_CHECK_MSG)
│   └── test_*.cpp          # 46 test suites (36 core + 2 MLP + 2 CNN + 2 RNN + 2 Transformer + 2 Mini-LLM)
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
Measured locally on **AMD Ryzen 5 7535HS** (6 cores / 12 logical threads, Windows Balanced power plan), **MinGW-W64 GNU 14.2.0**, local **Eigen 5.0.0**, `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=OFF` (identical `512 / 128 / 128` disjoint splits, lengths `2..6`, `batch_size=32`, `lr=0.008`, `seed=42`; `epochs=25` for `reverse`/`sort` and `epochs=30` for `add`; matched ~43k–51k parameter budget for `seq2seq` vs `encoder_decoder`).

```bash
python scripts/bench_stage3_vs_stage4.py --bin-dir <release_build_dir> --seeds 42
```

Exact underlying CLI templates invoked by `scripts/bench_stage3_vs_stage4.py` (substituting `<task>` in `{reverse, sort, add}` and `<epochs>` = `25` for `reverse`/`sort`, `30` for `add`):
- `ai_rnn`: `ai_rnn --task <task> --mode seq2seq --cell gru --attention bahdanau --hidden 64 --embed-dim 32 --teacher-forcing 0.8 --batch-size 32 --lr 0.008 --epochs <epochs> --seed 42 --clip-norm 5.0`
- `ai_transformer` (`ED`/`DEC`): `ai_transformer --task <task> --arch <encoder_decoder|decoder_only> --norm <layernorm|rmsnorm> --pos <sinusoidal|rope> --ffn <gelu|swiglu> --layers 2 --heads 4 --d-model 32 --d-ff 64 --batch-size 32 --lr 0.008 --epochs <epochs> --seed 42 --weight-decay 0.01 --clip-norm 1.0`

| Task | Model / Config | Params | Final Val Loss | Final Val Exact | Test Loss | Test Exact | Med `s/ep` | Train `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reverse` | `ai_rnn` (`GRU+Bahdanau`, `h=64, e=32, TF=0.8`) | `48,590` | `0.0010` | **`100.00%`** | `0.0010` | **`100.00%`** | `0.036 s` | `86,789` |
| `reverse` | `ai_transformer` `ED` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `43,072` | `0.0048` | **`100.00%`** | `0.0177` | `96.88%` | `0.052 s` | `75,705` |
| `reverse` | `ai_transformer` `ED` (`RMS+Sin+SwiGLU`, `2L, d=32, ff=64, h=4`) | `50,880` | `0.0112` | `99.22%` | `0.0123` | `96.88%` | `0.053 s` | `71,663` |
| `reverse` | `ai_transformer` `ED` (`RMS+RoPE+SwiGLU`, `2L, d=32, ff=64, h=4`) | `50,880` | `0.0647` | `90.62%` | `0.0662` | `89.84%` | `0.054 s` | `70,056` |
| `reverse` | `ai_transformer` `DEC` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`)\* | `17,600` | `0.9227`\* | `93.75%` | `0.9275`\* | `93.75%` | `0.047 s` | `166,589`\* |
| `sort` | `ai_rnn` (`GRU+Bahdanau`, `h=64, e=32, TF=0.8`) | `48,590` | `0.0533` | `93.75%` | `0.0534` | `91.41%` | `0.037 s` | `83,971` |
| `sort` | `ai_transformer` `ED` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `43,072` | `0.0107` | `98.44%` | `0.0092` | **`99.22%`** | `0.051 s` | `75,491` |
| `sort` | `ai_transformer` `ED` (`RMS+RoPE+SwiGLU`, `2L, d=32, ff=64, h=4`) | `50,880` | `0.0132` | **`99.22%`** | `0.0218` | `96.09%` | `0.058 s` | `66,187` |
| `add` | `ai_rnn` (`GRU+Bahdanau`, `h=64, e=32, TF=0.8`) | `48,783` | `2.4970` | `2.34%` | `2.4367` | `3.91%` | `0.032 s` | `69,610` |
| `add` | `ai_transformer` `ED` (`LN+Sin+GELU`, `2L, d=32, ff=64, h=4`) | `43,168` | `3.2040` | `6.25%` | `2.9980` | **`5.47%`** | `0.043 s` | `58,879` |

- **Optimization recipe asymmetry:** This table compares stage-default recipes (`ai_rnn`: constant LR with no scheduler flag, `wd=0.0`, `clip=5.0` vs `ai_transformer`: `WarmupCosineLR` with 10% linear warmup, `wd=0.01` on 2D weights only, `clip=1.0`). Pass `--matched-recipe` to `scripts/bench_stage3_vs_stage4.py` to equalize controllable flags (`wd=0.0`, `clip=1.0`, `--warmup-steps 0`).
- **\*`tok/s` and loss definition (`ED` vs `DEC`):** Both `ai_rnn` `seq2seq` and `ai_transformer` `encoder_decoder` (`ED`) count active non-pad target tokens (`dec_labels`) for train-only `tok/s`, whereas `ai_transformer` `decoder_only` (`DEC`) computes causal next-token loss and `tok/s` over all non-pad shifted labels of the packed sequence `src + <eos> + <bos> + tgt + <eos>` (excluding index 0). Random source digits impose an irreducible loss floor (~`0.92`) and roughly double the counted `tok/s` (`166,589` vs `75,705`) even while greedy exact-match reaches `93.75%` val / `93.75%` test with only `17,600` parameters.
- **Timing note:** `s/ep` reports the median full-epoch wall-clock duration (including validation) across all epochs; `tok/s` reports the median train-only active tokens/s printed by each binary.
- **Takeaway:** With matched ~43k–51k parameters, `ai_transformer` decisively outperforms `ai_rnn` on `sort` (**`99.22%`** vs `91.41%` test exact match) and stays competitive on `reverse`, while `ai_rnn` runs faster per epoch on these very short sequences (`T <= 6`) because greedy validation in Stage 4 recomputes causal prefixes without a `KVCache` (planned for Stage 5). Both models overfit `add` at `512` default samples (`10^6` possible operand pairs).

## Stage 5 Mini-LLM User Guide (`ai_llm`)

### 1. Subcommands & Workflow

```bash
# 1. Train byte-level BPE tokenizer and emit compact AITD v1 binary tokens
./build/models/05_mini_llm/ai_llm tokenize \
  --input corpus.txt --vocab-size 512 \
  --out-tokenizer bpe.bin --out-tokens data.bin

# 2. Train a weight-tied RoPE + GQA + SwiGLU Mini-LLM (save best.ckpt and latest.ckpt)
./build/models/05_mini_llm/ai_llm train \
  --tokens data.bin --tokenizer bpe.bin \
  --layers 4 --heads 4 --kv-heads 2 --d-model 128 --seq-len 128 \
  --batch-size 16 --grad-accum 2 --steps 500 \
  --lr 3e-4 --warmup-steps 50 --clip-norm 1.0 \
  --save-dir ckpts/

# 3. Resume training with exact model, AdamW, WarmupCosineLR, and step-seeded continuity
./build/models/05_mini_llm/ai_llm train \
  --tokens data.bin --tokenizer bpe.bin \
  --layers 4 --heads 4 --kv-heads 2 --d-model 128 --seq-len 128 \
  --batch-size 16 --grad-accum 2 --steps 500 \
  --lr 3e-4 --warmup-steps 50 --clip-norm 1.0 \
  --save-dir ckpts/ --resume ckpts/latest.ckpt

# 4. Stream autoregressive generation using KVCache (architecture read from checkpoint metadata)
./build/models/05_mini_llm/ai_llm generate \
  --checkpoint ckpts/best.ckpt --tokenizer bpe.bin \
  --prompt "Once upon" --max-new-tokens 64 \
  --temperature 0.8 --top-k 40 --top-p 0.9 --rep-penalty 1.1 --seed 42
```

*(On Windows PowerShell/CMD, invoke `.\build\models\05_mini_llm\ai_llm.exe`.)*

### 2. Reference Stage 5 CPU Metrics (`ai_llm`)
Measured locally on **AMD Ryzen 5 7535HS** (Windows, MinGW-W64 GNU 14.2.0, `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=OFF`) on a `93,434`-byte synthetic English corpus tokenized into `8,565` tokens (`vocab_size=512`, `10.91 bytes/token`, contiguous `7,709 / 856` train/val split), with `MiniLLM` (`4L, H=4, H_kv=2 GQA, d_model=128, d_ff=344, seq_len=128, RMSNorm + RoPE + SwiGLU + weight tying`, **`791,680` params**):

| Phase | Configuration | Loss / Perplexity | Throughput (CPU) |
| :--- | :--- | :---: | :---: |
| **Train** (`40` steps) | `batch_size=8, grad_accum=2` (`2,048 tok/step`), `lr=1e-3`, `warmup=5`, `clip=1.0` | `loss`: `6.7093 -> 1.7348`, `val_loss`: `2.5033 -> 1.7863`, `ppl`: `819.99 -> 5.97` | `6,027–11,529 tok/s` (median `9,719 tok/s`) |
| **Generate** (`KVCache`) | `prompt="Once upon"` (`2` tokens), `max_new_tokens=100`, `T=0.8, top_k=40, top_p=0.9, rep=1.1` (3 runs) | — | Decode: `13,083.9 tok/s` median (`5,585.2–13,419.9 tok/s`); Prefill: `2,479.2 tok/s` median |

## Core Micro-Benchmark Baseline (`ai_bench`)

Traceable baseline measured locally on **AMD Ryzen 5 7535HS** (6 cores / 12 logical threads, Windows Balanced power plan, AC power), **MinGW-W64 GNU 14.2.0**, local **Eigen 5.0.0**, `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON`, **3 independent invocations per configuration** (each `ai_bench` invocation internally takes the median of 3 timed runs via `std::chrono::steady_clock`; the table reports the median and min–max range of those 3 invocation medians). Phase 4 backward timings exclude `zero_grad`.

```bash
# Release + Native Arch (OMP=OFF)
cmake -B build/bench_native -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=OFF -DAI_BUILD_TESTS=OFF -DAI_BUILD_MODELS=OFF -DAI_BUILD_BENCHMARKS=ON
cmake --build build/bench_native --target ai_bench --parallel
./build/bench_native/benchmarks/ai_bench

# Release + Native Arch + OpenMP (OMP_NUM_THREADS=1 and OMP_NUM_THREADS=12)
cmake -B build/bench_native_omp -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=ON -DAI_BUILD_TESTS=OFF -DAI_BUILD_MODELS=OFF -DAI_BUILD_BENCHMARKS=ON
cmake --build build/bench_native_omp --target ai_bench --parallel
OMP_NUM_THREADS=1  ./build/bench_native_omp/benchmarks/ai_bench
OMP_NUM_THREADS=12 ./build/bench_native_omp/benchmarks/ai_bench
```

| Benchmark | `OMP=OFF` Median (Range, Throughput) | `OMP=1` Median (Range, Throughput) | `OMP=12` Median (Range, Throughput) |
| :--- | :---: | :---: | :---: |
| `Linear fwd (64,784)->(64,256)` | `0.3972 ms` (`0.3928-0.4265`, 64.72 GFLOPS/s) | `0.4033 ms` (`0.3969-0.4486`, 63.74 GFLOPS/s) | `0.3377 ms` (`0.3118-0.3533`, 76.13 GFLOPS/s) |
| `Linear bwd (64,784)->(64,256)` | `0.8361 ms` (`0.7624-1.4194`, 61.47 GFLOPS/s) | `0.7773 ms` (`0.7757-0.8250`, 66.12 GFLOPS/s) | `0.4807 ms` (`0.4807-0.4842`, 106.92 GFLOPS/s) |
| `Linear fwd (64,1024)->(64,1024)` | `2.8424 ms` (`2.4464-3.0151`, 47.24 GFLOPS/s) | `2.5664 ms` (`2.5153-2.5897`, 52.32 GFLOPS/s) | `1.3496 ms` (`1.2796-1.3507`, 99.50 GFLOPS/s) |
| `Linear bwd (64,1024)->(64,1024)` | `5.3754 ms` (`4.5130-5.6020`, 49.95 GFLOPS/s) | `4.6736 ms` (`4.6381-5.1423`, 57.45 GFLOPS/s) | `1.8944 ms` (`1.8583-1.9142`, 141.73 GFLOPS/s) |
| `batched_matmul 3D (16,64,128)x(64)` | `0.2682 ms` (`0.2279-0.2831`, 62.55 GFLOPS/s) | `0.2788 ms` (`0.2747-0.2797`, 60.18 GFLOPS/s) | `0.2033 ms` (`0.1993-0.2051`, 82.50 GFLOPS/s) |
| `batched_matmul 4D (8,8,64,64)` | `0.8515 ms` (`0.7706-0.9448`, 39.41 GFLOPS/s) | `0.8135 ms` (`0.7765-0.8473`, 41.24 GFLOPS/s) | `0.4753 ms` (`0.4484-0.4753`, 70.60 GFLOPS/s) |
| `MLP epoch (N=4096, B=64, AdamW)` | `107.1444 ms` (`100.2433-114.7771`, 9.33 epochs/s) | `109.2373 ms` (`101.6120-111.9934`, 9.15 epochs/s) | `95.0796 ms` (`94.8996-95.7283`, 10.52 epochs/s) |
| `Conv2D 3x3 im2col fwd (32,32->64,16)` | `6.7781 ms` (`6.4145-7.2337`, 44.63 GFLOPS/s) | `6.8201 ms` (`6.5709-6.8464`, 44.36 GFLOPS/s) | `1.5918 ms` (`1.5816-1.8779`, 190.05 GFLOPS/s) |
| `Conv2D 3x3 im2col bwd (32,32->64,16)` | `13.1677 ms` (`12.6472-13.6795`, 45.91 GFLOPS/s) | `13.0028 ms` (`12.6252-13.4559`, 46.49 GFLOPS/s) | `2.5857 ms` (`2.5615-2.7419`, 233.78 GFLOPS/s) |
| `Conv2D 1x1 fast fwd (32,64->128,16)` | `3.1328 ms` (`2.9003-3.4062`, 43.18 GFLOPS/s) | `3.0531 ms` (`2.9215-3.2065`, 44.30 GFLOPS/s) | `0.9176 ms` (`0.9112-0.9621`, 147.42 GFLOPS/s) |
| `Conv2D 1x1 fast bwd (32,64->128,16)` | `5.2016 ms` (`4.8064-5.6204`, 51.81 GFLOPS/s) | `5.2260 ms` (`4.7302-5.2329`, 51.57 GFLOPS/s) | `1.2081 ms` (`1.1814-1.2828`, 223.06 GFLOPS/s) |
| `Conv2D 1x1 im2col fwd (32,64->128,16)` | `3.2537 ms` (`3.2449-4.1988`, 41.57 GFLOPS/s) | `3.4110 ms` (`3.1216-3.4755`, 39.66 GFLOPS/s) | `0.9711 ms` (`0.9477-0.9729`, 139.28 GFLOPS/s) |
| `Conv2D 1x1 im2col bwd (32,64->128,16)` | `5.7914 ms` (`5.2267-6.1469`, 46.53 GFLOPS/s) | `5.6448 ms` (`5.2603-5.8150`, 47.74 GFLOPS/s) | `1.4322 ms` (`1.4291-1.4526`, 188.16 GFLOPS/s) |
| `Conv2D 1x1 fast fwd (16,64->16,56)` | `3.9681 ms` (`3.0858-3.9722`, 26.10 GFLOPS/s) | `3.2088 ms` (`3.1014-3.5624`, 32.27 GFLOPS/s) | `1.2525 ms` (`1.2176-1.2591`, 82.69 GFLOPS/s) |
| `Conv2D 1x1 fast bwd (16,64->16,56)` | `8.1935 ms` (`7.2084-8.4345`, 25.18 GFLOPS/s) | `7.4564 ms` (`7.2225-8.1298`, 27.67 GFLOPS/s) | `2.5455 ms` (`2.4716-2.6206`, 81.05 GFLOPS/s) |
| `Conv2D 1x1 im2col fwd (16,64->16,56)` | `3.9078 ms` (`3.2942-3.9192`, 26.50 GFLOPS/s) | `3.4826 ms` (`3.4440-3.8755`, 29.74 GFLOPS/s) | `1.5557 ms` (`1.5476-1.6268`, 66.57 GFLOPS/s) |
| `Conv2D 1x1 im2col bwd (16,64->16,56)` | `9.8882 ms` (`8.8375-10.5106`, 20.87 GFLOPS/s) | `9.2918 ms` (`8.6796-9.9431`, 22.20 GFLOPS/s) | `5.1393 ms` (`5.1028-5.1405`, 40.15 GFLOPS/s) |
| `Emb fwd (64x32, V=10k, D=128)` | `0.2555 ms` (`0.2470-0.2686`, 8.01 Mtok/s) | `0.2704 ms` (`0.2563-0.2760`, 7.57 Mtok/s) | `0.2704 ms` (`0.2660-0.2744`, 7.57 Mtok/s) |
| `Emb bwd (64x32, V=10k, D=128)` | `0.1158 ms` (`0.1094-0.1176`, 17.69 Mtok/s) | `0.1172 ms` (`0.1137-0.1356`, 17.48 Mtok/s) | `0.1181 ms` (`0.1171-0.1355`, 17.34 Mtok/s) |
| `GRU fwd_seq (32,32,64->128)` | `7.0705 ms` (`6.6190-7.5519`, 21.36 GFLOPS/s) | `7.0504 ms` (`6.6404-7.1150`, 21.42 GFLOPS/s) | `8.6936 ms` (`8.6155-8.7186`, 17.37 GFLOPS/s) |
| `GRU bwd (32,32,64->128)` | `7.9245 ms` (`7.1690-8.7214`, 38.11 GFLOPS/s) | `7.7828 ms` (`7.1881-7.9975`, 38.80 GFLOPS/s) | `7.6089 ms` (`7.4131-7.7113`, 39.69 GFLOPS/s) |
| `LSTM fwd_seq (32,32,64->128)` | `8.3779 ms` (`7.8604-8.9760`, 24.03 GFLOPS/s) | `8.1360 ms` (`7.7585-8.3903`, 24.75 GFLOPS/s) | `9.3251 ms` (`9.2689-9.4707`, 21.59 GFLOPS/s) |
| `LSTM bwd (32,32,64->128)` | `9.1763 ms` (`8.4209-13.9757`, 43.88 GFLOPS/s) | `9.7942 ms` (`8.4514-10.3896`, 41.11 GFLOPS/s) | `7.4172 ms` (`7.3939-7.5907`, 54.29 GFLOPS/s) |
| `Bahdanau fwd mask (64,32,128)` | `1.4555 ms` (`1.3159-1.8028`, 48.27 GFLOPS/s) | `1.4329 ms` (`1.2704-1.6330`, 49.03 GFLOPS/s) | `0.8893 ms` (`0.8706-0.9191`, 79.00 GFLOPS/s) |
| `Bahdanau bwd mask (64,32,128)` | `2.5960 ms` (`2.3344-2.7753`, 54.13 GFLOPS/s) | `2.5538 ms` (`2.2832-2.5656`, 55.02 GFLOPS/s) | `1.7363 ms` (`1.7245-1.7788`, 80.92 GFLOPS/s) |
| `LuongDot fwd mask (64,32,128)` | `0.1194 ms` (`0.1185-0.1195`, 8.78 GFLOPS/s) | `0.1188 ms` (`0.1180-0.1190`, 8.83 GFLOPS/s) | `0.1160 ms` (`0.1148-0.1181`, 9.04 GFLOPS/s) |
| `LuongDot bwd mask (64,32,128)` | `0.6098 ms` (`0.5553-0.6380`, 3.44 GFLOPS/s) | `0.5933 ms` (`0.5689-0.6056`, 3.53 GFLOPS/s) | `0.5504 ms` (`0.5347-0.5539`, 3.81 GFLOPS/s) |
| `LuongGen fwd mask (64,32,128)` | `0.1541 ms` (`0.1520-0.1576`, 20.41 GFLOPS/s) | `0.1533 ms` (`0.1532-0.1542`, 20.52 GFLOPS/s) | `0.2692 ms` (`0.2611-0.2717`, 11.69 GFLOPS/s) |
| `LuongGen bwd mask (64,32,128)` | `0.6767 ms` (`0.6166-0.7062`, 9.30 GFLOPS/s) | `0.6763 ms` (`0.6609-0.7032`, 9.30 GFLOPS/s) | `0.8532 ms` (`0.8158-0.8553`, 7.37 GFLOPS/s) |
| `MHA causal RoPE (8,64,256,H=8) fwd` | `7.5807 ms` (`7.2421-7.7734`, 37.62 GFLOPS/s) | `7.6970 ms` (`7.0831-7.8764`, 37.06 GFLOPS/s) | `3.8772 ms` (`3.8117-3.8826`, 73.56 GFLOPS/s) |
| `MHA causal RoPE (8,64,256,H=8) bwd` | `12.0846 ms` (`11.6240-13.6791`, 47.20 GFLOPS/s) | `12.6753 ms` (`11.3932-12.6964`, 45.00 GFLOPS/s) | `5.2800 ms` (`5.2247-5.3502`, 108.03 GFLOPS/s) |
| `GQA causal RoPE (8,64,256,H=8/2) fwd` | `5.6068 ms` (`5.3769-5.8059`, 32.92 GFLOPS/s) | `5.8201 ms` (`5.0531-6.1734`, 31.71 GFLOPS/s) | `3.0916 ms` (`3.0851-3.0966`, 59.69 GFLOPS/s) |
| `GQA causal RoPE (8,64,256,H=8/2) bwd` | `8.9348 ms` (`8.0468-9.1549`, 41.31 GFLOPS/s) | `8.6153 ms` (`7.8058-8.9477`, 42.84 GFLOPS/s) | `4.3922 ms` (`4.2982-4.4302`, 84.04 GFLOPS/s) |
| `MHA causal RoPE (2,256,256,H=8) fwd` | `13.6133 ms` (`12.4373-13.6514`, 24.65 GFLOPS/s) | `13.9307 ms` (`12.5598-14.0386`, 24.09 GFLOPS/s) | `6.3723 ms` (`6.2703-6.4527`, 52.66 GFLOPS/s) |
| `MHA causal RoPE (2,256,256,H=8) bwd` | `20.6164 ms` (`19.0309-21.4461`, 32.55 GFLOPS/s) | `19.6876 ms` (`19.3398-20.9349`, 34.09 GFLOPS/s) | `8.6257 ms` (`8.4531-8.6393`, 77.80 GFLOPS/s) |
| `MHA prefill NoGrad (2,256,256,H=8)` | `12.3614 ms` (`12.0667-12.7597`, 27.14 GFLOPS/s) | `12.4151 ms` (`11.2686-13.0434`, 27.03 GFLOPS/s) | `5.3939 ms` (`5.3471-5.5138`, 62.21 GFLOPS/s) |
| `GQA causal RoPE (2,256,256,H=8/2) fwd` | `11.3933 ms` (`10.8739-11.6682`, 20.62 GFLOPS/s) | `10.5903 ms` (`9.9332-11.7581`, 22.18 GFLOPS/s) | `5.5003 ms` (`5.4620-5.5091`, 42.70 GFLOPS/s) |
| `GQA causal RoPE (2,256,256,H=8/2) bwd` | `16.3542 ms` (`16.2767-16.7488`, 28.72 GFLOPS/s) | `16.4725 ms` (`14.6816-16.6270`, 28.52 GFLOPS/s) | `9.2585 ms` (`9.2051-9.3158`, 50.74 GFLOPS/s) |
| `GQA prefill NoGrad (2,256,256,H=8/2)` | `9.9682 ms` (`9.4442-10.0075`, 23.56 GFLOPS/s) | `9.6332 ms` (`8.9183-10.3742`, 24.38 GFLOPS/s) | `4.7900 ms` (`4.7295-4.8258`, 49.04 GFLOPS/s) |
| `SDPA causal fwd (2,8,256,32)` | `7.9345 ms` (`7.2902-8.3407`, 8.46 GFLOPS/s) | `7.4756 ms` (`7.0601-8.1045`, 8.98 GFLOPS/s) | `2.2821 ms` (`2.2788-2.2950`, 29.41 GFLOPS/s) |
| `SDPA causal bwd (2,8,256,32)` | `10.8737 ms` (`10.4383-11.6534`, 12.34 GFLOPS/s) | `9.7630 ms` (`9.2954-10.6030`, 13.75 GFLOPS/s) | `3.3807 ms` (`3.3498-3.3971`, 39.70 GFLOPS/s) |
| `SDPA prefill NoGrad (2,8,256,32)` | `6.7811 ms` (`6.6940-6.8160`, 9.90 GFLOPS/s) | `6.8723 ms` (`6.5922-6.9344`, 9.77 GFLOPS/s) | `1.6938 ms` (`1.6514-1.6967`, 39.62 GFLOPS/s) |
| `SDPA dec contig NoGrad (2,8,1->256)` | `0.0527 ms` (`0.0520-0.0529`, 9.95 GFLOPS/s) | `0.0597 ms` (`0.0593-0.0615`, 8.79 GFLOPS/s) | `0.2827 ms` (`0.2806-0.2910`, 1.85 GFLOPS/s) |
| `SDPA dec strided NoGrad (2,8,1->256)` | `0.0537 ms` (`0.0529-0.0541`, 9.76 GFLOPS/s) | `0.0602 ms` (`0.0602-0.0616`, 8.71 GFLOPS/s) | `0.2921 ms` (`0.2510-0.2979`, 1.79 GFLOPS/s) |
| `SDPA dec GQA contig (2,8/2,1->256)` | `0.0502 ms` (`0.0493-0.0531`, 10.44 GFLOPS/s) | `0.0566 ms` (`0.0549-0.0568`, 9.25 GFLOPS/s) | `0.2965 ms` (`0.2873-0.2971`, 1.77 GFLOPS/s) |
| `SDPA dec GQA strided (2,8/2,1->256)` | `0.0505 ms` (`0.0497-0.0511`, 10.38 GFLOPS/s) | `0.0561 ms` (`0.0558-0.0571`, 9.35 GFLOPS/s) | `0.2941 ms` (`0.2896-0.2992`, 1.78 GFLOPS/s) |
| `LayerNorm (8,64,256) fwd` | `0.1676 ms` (`0.1478-0.1911`, 3.05 Mtok/s) | `0.1564 ms` (`0.1522-0.1656`, 3.27 Mtok/s) | `0.2970 ms` (`0.2966-0.3201`, 1.72 Mtok/s) |
| `LayerNorm (8,64,256) bwd` | `0.1772 ms` (`0.1614-0.2112`, 2.89 Mtok/s) | `0.1740 ms` (`0.1599-0.1769`, 2.94 Mtok/s) | `0.3049 ms` (`0.3021-0.3050`, 1.68 Mtok/s) |
| `RMSNorm (8,64,256) fwd` | `0.1155 ms` (`0.1061-0.1391`, 4.43 Mtok/s) | `0.1147 ms` (`0.1121-0.1189`, 4.47 Mtok/s) | `0.3008 ms` (`0.2925-0.3144`, 1.70 Mtok/s) |
| `RMSNorm (8,64,256) bwd` | `0.1493 ms` (`0.1457-0.1676`, 3.43 Mtok/s) | `0.1405 ms` (`0.1331-0.1486`, 3.64 Mtok/s) | `0.2959 ms` (`0.2912-0.2984`, 1.73 Mtok/s) |
| `RoPE (8,8,64,32) fwd` | `0.1268 ms` (`0.1238-0.1608`, 4.04 Mtok/s) | `0.1106 ms` (`0.1098-0.1108`, 4.63 Mtok/s) | `0.1408 ms` (`0.1385-0.1411`, 3.64 Mtok/s) |
| `RoPE (8,8,64,32) bwd` | `0.1223 ms` (`0.1215-0.1340`, 4.19 Mtok/s) | `0.1136 ms` (`0.1125-0.1161`, 4.51 Mtok/s) | `0.1371 ms` (`0.1366-0.1379`, 3.74 Mtok/s) |
| `SwiGLU (8,64,256->688) fwd` | `9.7862 ms` (`9.0924-9.8696`, 55.29 GFLOPS/s) | `9.8331 ms` (`9.3049-10.0642`, 55.02 GFLOPS/s) | `3.3916 ms` (`3.3602-3.4418`, 159.53 GFLOPS/s) |
| `SwiGLU (8,64,256->688) bwd` | `18.2363 ms` (`17.1913-18.5128`, 59.34 GFLOPS/s) | `18.1170 ms` (`16.5856-18.2820`, 59.73 GFLOPS/s) | `5.2408 ms` (`5.1874-5.2416`, 206.48 GFLOPS/s) |
| `DecBlk RMS+RoPE+GQA+SwiGLU fwd` | `16.5450 ms` (`16.0305-18.8914`, 30.95 ktok/s) | `16.0658 ms` (`15.3279-16.3636`, 31.87 ktok/s) | `7.7373 ms` (`7.4287-7.7829`, 66.17 ktok/s) |
| `DecBlk RMS+RoPE+GQA+SwiGLU bwd` | `27.0620 ms` (`25.8642-28.1420`, 18.92 ktok/s) | `26.7005 ms` (`25.2522-28.1872`, 19.18 ktok/s) | `10.9338 ms` (`10.8754-11.0922`, 46.83 ktok/s) |
| `DecBlk RMS+RoPE+GQA+SwiGLU NoGrad` | `15.5661 ms` (`14.3226-16.6934`, 32.89 ktok/s) | `15.5960 ms` (`14.3857-16.0716`, 32.83 ktok/s) | `7.0962 ms` (`7.0884-7.1903`, 72.15 ktok/s) |

- **`Conv2D 1x1` fast-path vs `im2col` speedup (per-run median and range):**
  - `(32,64->128,16)`: `OMP=OFF` `fwd=1.12x (1.04x-1.23x)`, `bwd=1.09x (1.09x-1.11x)`; `OMP=1` `fwd=1.07x (1.06x-1.14x)`, `bwd=1.11x (1.08x-1.11x)`; `OMP=12` `fwd=1.03x (1.01x-1.07x)`, `bwd=1.18x (1.13x-1.21x)`.
  - `(16,64->16,56)`: `OMP=OFF` `fwd=0.99x (0.98x-1.07x)`, `bwd=1.23x (1.21x-1.25x)`; `OMP=1` `fwd=1.09x (1.09x-1.11x)`, `bwd=1.22x (1.20x-1.25x)`; `OMP=12` `fwd=1.24x (1.23x-1.34x)`, `bwd=2.02x (1.96x-2.06x)`.
- **Anti-DCE checksum:** `456.087819` (`OMP=OFF` and `OMP=1`, `max |delta|=0.00e+00`) and `456.087820` (`OMP=12`, `max |delta|=0.00e+00`).
- **Observation:** OpenMP (`OMP=12`) delivers strong speedups on large GEMMs, `Conv2D`, `BahdanauAttention`, `MHA`/`GQA`, `SDPA` causal/prefill, `SwiGLU`, and `DecBlk`, while tiny or sequential kernels (`SDPA dec` 1-token decode, `LayerNorm`, `RMSNorm`, `RoPE`, `LuongGen`, `GRU`/`LSTM fwd_seq`) are faster with `OMP=OFF`/`OMP=1` due to thread-pool synchronization overhead. Single-threaded Phase 1/2 latencies are higher than the earlier Phase 2 snapshot because this session ran under the Windows Balanced power plan (all 57 rows were re-measured together for consistent cross-phase comparison).

## Testing & Quality Tooling

```bash
# Run all 46 unit, gradient-check, and E2E tests (MLP, CNN, RNN, Transformer, Mini-LLM)
ctest --test-dir build --output-on-failure

# Verify core-only build without model executables (36 core test suites)
cmake -B build-core -DCMAKE_BUILD_TYPE=Release -DAI_BUILD_MODELS=OFF
cmake --build build-core --parallel
ctest --test-dir build-core --output-on-failure

# Verify public header Doxygen documentation (WARN_AS_ERROR = YES)
doxygen Doxyfile
```

* `Doxyfile`: Strict documentation verification (`WARN_AS_ERROR = YES`) over `core/include/` and `models/`.
* `.clang-format` / `.clang-tidy`: Formatting and static-analysis rules aligned with C++20.
* `.github/workflows/ci.yml`: Automated Linux (`Debug` strict `-Werror`, `Release` native arch, OpenMP, `AI_BUILD_MODELS=OFF`, Eigen `3.4.0` `FetchContent` parity, ASan+UBSan, `Doxygen`) and Windows MSVC checks.
