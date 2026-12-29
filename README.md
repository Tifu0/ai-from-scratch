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
├── CLAUDE.md               # Thin pointer importing AGENTS.md
├── CMakeLists.txt          # Root configuration (C++20, Eigen3, CTest, SIMD/OpenMP options)
├── Doxyfile                # Strict public-header Doxygen check (WARN_AS_ERROR = YES)
├── README.md
├── docs/
│   ├── PRODUCT.md          # Project principles, trade-offs, and non-goals
│   └── specs/              # Spec-First architectural contracts (27 implemented specs)
├── scripts/                # Reproducible benchmark harnesses
│   ├── bench_stage3_vs_stage4.py
│   └── bench_stage5_llm.py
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
│   ├── grad_check.hpp      # Shared central finite-difference gradient verifier
│   ├── test_io_helpers.hpp # Shared RAII temp-dir and binary test helpers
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
If you want to train on custom tabular, synthetic, or in-memory datasets in C++ without converting to IDX, construct an `ai::TensorDataset(Tensor inputs, IntTensor targets)` and run `ai::fit(model, optimizer, train_dataset, train_config, &val_dataset, &test_dataset)` against `ai::Sequential` (or any custom `ai::Module`).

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
- **Takeaway:** With matched ~43k–51k parameters, `ai_transformer` decisively outperforms `ai_rnn` on `sort` (**`99.22%`** vs `91.41%` test exact match) and stays competitive on `reverse`, while `ai_rnn` runs faster per epoch on these very short sequences (`T <= 6`) because greedy validation in Stage 4 recomputes causal prefixes without a `KVCache` (added in Stage 5). Both models overfit `add` at `512` default samples (`10^6` possible operand pairs).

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

### 2. CLI Options Reference

| Subcommand | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| **Global** | `-h`, `--help` | — | Show help text and exit. |
| **`tokenize`** | `--input <path>` | required | Raw UTF-8/byte corpus file. |
| | `--vocab-size <int>` | `512` | Target BPE vocabulary size. |
| | `--min-freq <int>` | `2` | Minimum pair frequency `>= 1`. |
| | `--dtype <name>` | `uint32` | `uint16` or `uint32`. |
| | `--out-tokenizer <path>` | required | Output `AIBP` v1 tokenizer path. |
| | `--out-tokens <path>` | required | Output `AITD` v1 token dataset path. |
| **`train`** | `--tokens <path>` | required | Pre-tokenized `AITD` v1 file. |
| | `--tokenizer <path>` | required | `AIBP` v1 tokenizer file. |
| | `--val-tokens <path>` | — | Optional separate `AITD` v1 validation file. |
| | `--val-split <p>` | `0.1` | Contiguous suffix val fraction in `[0, 1)` (cannot combine with `--val-tokens`). |
| | `--layers <int>` | `4` | Decoder blocks `> 0`. |
| | `--heads <int>` | `4` | Query heads `> 0`. |
| | `--kv-heads <int>` | `0` (`= heads`) | KV heads for GQA (`0` = standard MHA). |
| | `--d-model <int>` | `128` | Model width `> 0`. |
| | `--d-ff <int>` | `0` (auto) | FFN width (`0` = auto). |
| | `--seq-len <int>` | `128` | Context length `T > 0`. |
| | `--norm <name>` | `rmsnorm` | `rmsnorm` or `layernorm`. |
| | `--ffn <name>` | `swiglu` | `swiglu` or `gelu`. |
| | `--dropout <p>` | `0.0` | Dropout probability in `[0, 1)`. |
| | `--batch-size <int>` | `16` | Micro-batch size `B > 0`. |
| | `--grad-accum <int>` | `1` | Gradient accumulation steps `> 0`. |
| | `--steps <int>` | `500` | Total target optimizer steps `> 0`. |
| | `--stop-at-step <int>` | — | Optional early-stop step in `[1, steps]`. |
| | `--lr <rate>` | `3e-4` | Peak `AdamW` learning rate `>= 0`. |
| | `--min-lr <rate>` | `0.1 * lr` | Cosine floor learning rate `>= 0`. |
| | `--weight-decay <wd>` | `0.01` | 2D+ weight decay `>= 0`. |
| | `--warmup-steps <int>` | `min(steps, max(1, steps/10))` | Linear warmup steps `>= 0`. |
| | `--clip-norm <norm>` | `1.0` | Global L2 clip norm `> 0`. |
| | `--log-every <int>` | `10` | Log interval `> 0`. |
| | `--eval-every <int>` | `50` | Validation eval interval `> 0`. |
| | `--eval-batches <int>` | `8` | Validation eval batches `> 0`. |
| | `--save-every <int>` | `50` | `latest.ckpt` save interval `> 0`. |
| | `--save-dir <dir>` | `ckpts` | Checkpoint output directory. |
| | `--resume <path>` | — | Resume exact state from `latest.ckpt`. |
| | `--seed <uint32>` | `42` | Deterministic base RNG seed. |
| **`generate`** | `--checkpoint <path>` | required | `AICP` v1 checkpoint file. |
| | `--tokenizer <path>` | required | Matching `AIBP` v1 tokenizer file. |
| | `--prompt <text>` | required | Prompt text (`""` uses `<bos>`). |
| | `--max-new-tokens <int>` | `64` | Maximum new tokens `>= 0`. |
| | `--temperature <float>` | `0.8` | Sampling temperature `>= 0` (`0` = greedy). |
| | `--top-k <int>` | `40` | Top-K filter (`0` = off). |
| | `--top-p <float>` | `0.9` | Nucleus filter in `(0, 1]`. |
| | `--rep-penalty <float>` | `1.1` | CTRL repetition penalty `> 0`. |
| | `--seed <uint32>` | `42` | Explicit sampling RNG seed. |

### 3. Reference Stage 5 CPU Metrics (`ai_llm`)
Measured locally on **AMD Ryzen 5 7535HS** (Windows, MinGW-W64 GNU 14.2.0, local **Eigen 5.0.0**, `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=OFF`) on a `93,434`-byte synthetic English corpus tokenized into `8,565` tokens (`vocab_size=512`, `10.91 bytes/token`, contiguous `7,709 / 856` train/val split), with `MiniLLM` (`4L, H=4, H_kv=2 GQA, d_model=128, d_ff=344, seq_len=128, RMSNorm + RoPE + SwiGLU + weight tying`, **`791,680` params**):

```bash
# Reproduce Stage 5 tokenize -> train -> generate CPU metrics with matching defaults
python scripts/bench_stage5_llm.py --bin-dir <release_build_dir> --corpus <corpus_path>

# Fast smoke run using the built-in deterministic synthetic corpus
python scripts/bench_stage5_llm.py --bin-dir <release_build_dir> --smoke
```

| Phase | Configuration | Loss / Perplexity | Throughput (CPU) |
| :--- | :--- | :---: | :---: |
| **Train** (`40` steps) | `batch_size=8, grad_accum=2` (`2,048 tok/step`), `lr=1e-3`, `warmup=5`, `clip=1.0` | `loss`: `6.7093 -> 1.7348`, `val_loss`: `2.5033 -> 1.7863`, `ppl`: `819.99 -> 5.97` | `6,027–11,529 tok/s` (median `9,719 tok/s`) |
| **Generate** (`KVCache`) | `prompt="Once upon"` (`2` tokens), `max_new_tokens=100`, `T=0.8, top_k=40, top_p=0.9, rep=1.1` (3 runs) | — | Decode: `13,083.9 tok/s` median (`5,585.2–13,419.9 tok/s`); Prefill: `2,479.2 tok/s` median |

## Core Micro-Benchmark Baseline (`ai_bench`)

Traceable baseline measured locally on **AMD Ryzen 5 7535HS** (6 cores / 12 logical threads, Windows Balanced power plan), **MinGW-W64 GNU 14.2.0**, local **Eigen 5.0.0**, `Release` with `-DAI_ENABLE_NATIVE_ARCH=ON`, via a single `ai_bench --runs 3` invocation per configuration (3 full benchmark sweeps using `std::chrono::steady_clock`; the table reports the median and min–max range across the 3 sweeps). Phase 4 backward timings exclude `zero_grad`.

```bash
# Release + Native Arch (OMP=OFF)
cmake -B build/bench_native -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=OFF -DAI_BUILD_TESTS=OFF -DAI_BUILD_MODELS=OFF -DAI_BUILD_BENCHMARKS=ON
cmake --build build/bench_native --target ai_bench --parallel
./build/bench_native/benchmarks/ai_bench --runs 3

# Release + Native Arch + OpenMP (OMP_NUM_THREADS=1 and OMP_NUM_THREADS=12)
cmake -B build/bench_native_omp -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=ON -DAI_BUILD_TESTS=OFF -DAI_BUILD_MODELS=OFF -DAI_BUILD_BENCHMARKS=ON
cmake --build build/bench_native_omp --target ai_bench --parallel
OMP_NUM_THREADS=1  ./build/bench_native_omp/benchmarks/ai_bench --runs 3
OMP_NUM_THREADS=12 ./build/bench_native_omp/benchmarks/ai_bench --runs 3
```

| Benchmark | `OMP=OFF` Median (Range, Throughput) | `OMP=1` Median (Range, Throughput) | `OMP=12` Median (Range, Throughput) |
| :--- | :---: | :---: | :---: |
| `Linear fwd (64,784)->(64,256)` | `0.4066 ms` (`0.2393-0.4095`, 63.22 GFLOPS/s) | `0.4072 ms` (`0.2919-0.4098`, 63.14 GFLOPS/s) | `0.3339 ms` (`0.1991-0.3569`, 76.98 GFLOPS/s) |
| `Linear bwd (64,784)->(64,256)` | `0.7764 ms` (`0.5648-0.7786`, 66.20 GFLOPS/s) | `0.7757 ms` (`0.5826-0.7762`, 66.26 GFLOPS/s) | `0.4628 ms` (`0.4197-0.4849`, 111.04 GFLOPS/s) |
| `Linear fwd (64,1024)->(64,1024)` | `2.5225 ms` (`1.5398-2.5442`, 53.24 GFLOPS/s) | `2.5413 ms` (`1.5215-2.5476`, 52.84 GFLOPS/s) | `1.2667 ms` (`0.8358-1.2951`, 106.01 GFLOPS/s) |
| `Linear bwd (64,1024)->(64,1024)` | `4.5587 ms` (`2.7998-4.6034`, 58.90 GFLOPS/s) | `4.5858 ms` (`3.0775-4.6448`, 58.55 GFLOPS/s) | `1.8744 ms` (`1.2666-1.8998`, 143.24 GFLOPS/s) |
| `batched_matmul 3D (16,64,128)x(64)` | `0.2747 ms` (`0.1605-0.2807`, 61.07 GFLOPS/s) | `0.2725 ms` (`0.2135-0.2989`, 61.57 GFLOPS/s) | `0.1893 ms` (`0.0904-0.1914`, 88.65 GFLOPS/s) |
| `batched_matmul 4D (8,8,64,64)` | `0.7861 ms` (`0.4755-0.7886`, 42.69 GFLOPS/s) | `0.8014 ms` (`0.4891-1.0808`, 41.87 GFLOPS/s) | `0.4542 ms` (`0.2978-0.4550`, 73.87 GFLOPS/s) |
| `MLP epoch (N=4096, B=64, AdamW)` | `101.7349 ms` (`63.9162-102.7076`, 9.83 epochs/s) | `100.7231 ms` (`63.2862-100.9192`, 9.93 epochs/s) | `92.0730 ms` (`65.5508-95.2088`, 10.86 epochs/s) |
| `Conv2D 3x3 im2col fwd (32,32->64,16)` | `6.4308 ms` (`3.8668-6.4642`, 47.04 GFLOPS/s) | `6.5359 ms` (`3.9042-6.5473`, 46.29 GFLOPS/s) | `1.5947 ms` (`1.3822-1.6160`, 189.69 GFLOPS/s) |
| `Conv2D 3x3 im2col bwd (32,32->64,16)` | `12.4564 ms` (`7.5051-12.4743`, 48.53 GFLOPS/s) | `12.3366 ms` (`7.3267-12.3458`, 49.00 GFLOPS/s) | `2.6392 ms` (`2.1875-3.2580`, 229.04 GFLOPS/s) |
| `Conv2D 1x1 fast fwd (32,64->128,16)` | `2.9013 ms` (`1.8138-2.9163`, 46.62 GFLOPS/s) | `2.9028 ms` (`1.7597-2.9482`, 46.60 GFLOPS/s) | `0.9063 ms` (`0.5811-0.9999`, 149.24 GFLOPS/s) |
| `Conv2D 1x1 fast bwd (32,64->128,16)` | `4.7087 ms` (`2.7860-4.7190`, 57.23 GFLOPS/s) | `4.6726 ms` (`2.8483-4.8712`, 57.67 GFLOPS/s) | `1.2043 ms` (`0.7448-1.4751`, 223.78 GFLOPS/s) |
| `Conv2D 1x1 im2col fwd (32,64->128,16)` | `3.1174 ms` (`1.9466-3.1205`, 43.39 GFLOPS/s) | `3.1450 ms` (`1.9356-3.1491`, 43.01 GFLOPS/s) | `0.9827 ms` (`0.6043-0.9939`, 137.65 GFLOPS/s) |
| `Conv2D 1x1 im2col bwd (32,64->128,16)` | `5.1812 ms` (`3.1878-5.2590`, 52.01 GFLOPS/s) | `5.1959 ms` (`3.1055-6.3270`, 51.86 GFLOPS/s) | `1.5023 ms` (`0.9556-1.6755`, 179.39 GFLOPS/s) |
| `Conv2D 1x1 fast fwd (16,64->16,56)` | `3.0335 ms` (`2.1586-3.0599`, 34.14 GFLOPS/s) | `3.0336 ms` (`2.2073-3.9419`, 34.14 GFLOPS/s) | `1.2340 ms` (`1.0109-1.3303`, 83.92 GFLOPS/s) |
| `Conv2D 1x1 fast bwd (16,64->16,56)` | `7.1236 ms` (`4.8083-7.2030`, 28.96 GFLOPS/s) | `7.1825 ms` (`4.7915-8.7798`, 28.73 GFLOPS/s) | `2.5452 ms` (`1.9210-2.6517`, 81.06 GFLOPS/s) |
| `Conv2D 1x1 im2col fwd (16,64->16,56)` | `3.2458 ms` (`2.1469-3.2650`, 31.91 GFLOPS/s) | `3.2757 ms` (`2.1435-3.2866`, 31.62 GFLOPS/s) | `1.6484 ms` (`1.3525-1.8201`, 62.83 GFLOPS/s) |
| `Conv2D 1x1 im2col bwd (16,64->16,56)` | `8.9657 ms` (`6.0696-9.0113`, 23.01 GFLOPS/s) | `8.7427 ms` (`5.9634-8.7532`, 23.60 GFLOPS/s) | `5.4249 ms` (`4.4982-5.6871`, 38.03 GFLOPS/s) |
| `Emb fwd (64x32, V=10k, D=128)` | `0.2577 ms` (`0.1980-0.2776`, 7.95 Mtok/s) | `0.2560 ms` (`0.1895-0.2628`, 8.00 Mtok/s) | `0.2833 ms` (`0.2018-0.3286`, 7.23 Mtok/s) |
| `Emb bwd (64x32, V=10k, D=128)` | `0.1390 ms` (`0.0885-0.1903`, 14.73 Mtok/s) | `0.1192 ms` (`0.1139-0.1314`, 17.17 Mtok/s) | `0.1064 ms` (`0.0680-0.1164`, 19.25 Mtok/s) |
| `GRU fwd_seq (32,32,64->128)` | `6.9181 ms` (`4.3042-6.9366`, 21.83 GFLOPS/s) | `6.6173 ms` (`4.2317-6.6786`, 22.82 GFLOPS/s) | `8.7476 ms` (`5.4874-8.7762`, 17.26 GFLOPS/s) |
| `GRU bwd (32,32,64->128)` | `7.5671 ms` (`4.8854-8.0718`, 39.91 GFLOPS/s) | `7.1585 ms` (`4.5914-7.1703`, 42.19 GFLOPS/s) | `7.7458 ms` (`4.8422-7.9181`, 38.99 GFLOPS/s) |
| `LSTM fwd_seq (32,32,64->128)` | `8.0521 ms` (`5.1499-8.8555`, 25.00 GFLOPS/s) | `8.3793 ms` (`5.5501-8.9701`, 24.03 GFLOPS/s) | `9.2375 ms` (`5.8947-9.8308`, 21.79 GFLOPS/s) |
| `LSTM bwd (32,32,64->128)` | `10.3383 ms` (`6.0915-11.6350`, 38.95 GFLOPS/s) | `8.2816 ms` (`5.4984-8.4021`, 48.62 GFLOPS/s) | `7.5835 ms` (`4.6204-7.8851`, 53.10 GFLOPS/s) |
| `Bahdanau fwd mask (64,32,128)` | `1.2931 ms` (`0.7871-1.5547`, 54.33 GFLOPS/s) | `1.2546 ms` (`0.7600-1.2603`, 56.00 GFLOPS/s) | `0.9416 ms` (`0.5912-0.9623`, 74.61 GFLOPS/s) |
| `Bahdanau bwd mask (64,32,128)` | `2.3666 ms` (`1.4642-2.7053`, 59.37 GFLOPS/s) | `2.3157 ms` (`1.4131-2.3159`, 60.68 GFLOPS/s) | `1.7700 ms` (`1.0923-1.8178`, 79.38 GFLOPS/s) |
| `LuongDot fwd mask (64,32,128)` | `0.1175 ms` (`0.0701-0.1185`, 8.92 GFLOPS/s) | `0.1168 ms` (`0.0676-0.1188`, 8.98 GFLOPS/s) | `0.1182 ms` (`0.0706-0.1191`, 8.87 GFLOPS/s) |
| `LuongDot bwd mask (64,32,128)` | `0.5951 ms` (`0.3921-0.6359`, 3.52 GFLOPS/s) | `0.5455 ms` (`0.3561-0.5471`, 3.84 GFLOPS/s) | `0.5650 ms` (`0.3570-0.6047`, 3.71 GFLOPS/s) |
| `LuongGen fwd mask (64,32,128)` | `0.1506 ms` (`0.0900-0.1588`, 20.89 GFLOPS/s) | `0.1512 ms` (`0.0865-0.1530`, 20.81 GFLOPS/s) | `0.2500 ms` (`0.1502-0.2672`, 12.58 GFLOPS/s) |
| `LuongGen bwd mask (64,32,128)` | `0.6767 ms` (`0.4153-0.7057`, 9.30 GFLOPS/s) | `0.6179 ms` (`0.3982-0.6186`, 10.18 GFLOPS/s) | `0.8573 ms` (`0.5274-0.8608`, 7.34 GFLOPS/s) |
| `MHA causal RoPE (8,64,256,H=8) fwd` | `7.4804 ms` (`4.9775-7.4977`, 38.13 GFLOPS/s) | `7.2168 ms` (`4.7363-7.2321`, 39.52 GFLOPS/s) | `3.8712 ms` (`3.0354-3.9775`, 73.68 GFLOPS/s) |
| `MHA causal RoPE (8,64,256,H=8) bwd` | `11.4840 ms` (`7.2930-11.6269`, 49.67 GFLOPS/s) | `11.5183 ms` (`7.2512-11.5886`, 49.52 GFLOPS/s) | `5.2995 ms` (`3.8704-5.4394`, 107.64 GFLOPS/s) |
| `GQA causal RoPE (8,64,256,H=8/2) fwd` | `5.0660 ms` (`3.2296-5.1906`, 36.43 GFLOPS/s) | `4.9039 ms` (`3.0731-4.9861`, 37.63 GFLOPS/s) | `3.1898 ms` (`1.9297-3.2814`, 57.86 GFLOPS/s) |
| `GQA causal RoPE (8,64,256,H=8/2) bwd` | `7.8310 ms` (`4.9001-7.8391`, 47.13 GFLOPS/s) | `7.8007 ms` (`4.7485-7.8294`, 47.32 GFLOPS/s) | `4.3301 ms` (`2.4970-4.4316`, 85.24 GFLOPS/s) |
| `MHA causal RoPE (2,256,256,H=8) fwd` | `12.4633 ms` (`10.3221-12.4794`, 26.92 GFLOPS/s) | `12.1017 ms` (`7.9914-12.3255`, 27.73 GFLOPS/s) | `6.2716 ms` (`3.8830-6.3633`, 53.50 GFLOPS/s) |
| `MHA causal RoPE (2,256,256,H=8) bwd` | `18.7700 ms` (`18.7338-21.1799`, 35.75 GFLOPS/s) | `18.3258 ms` (`18.3010-18.7317`, 36.62 GFLOPS/s) | `8.3755 ms` (`4.9607-8.6167`, 80.13 GFLOPS/s) |
| `MHA prefill NoGrad (2,256,256,H=8)` | `11.5640 ms` (`11.5337-11.6741`, 29.02 GFLOPS/s) | `11.3845 ms` (`11.2608-12.1107`, 29.47 GFLOPS/s) | `5.3924 ms` (`3.3187-5.6073`, 62.23 GFLOPS/s) |
| `GQA causal RoPE (2,256,256,H=8/2) fwd` | `10.1034 ms` (`10.0236-10.4203`, 23.25 GFLOPS/s) | `9.9943 ms` (`9.7858-10.9075`, 23.50 GFLOPS/s) | `5.6174 ms` (`3.1639-5.6312`, 41.81 GFLOPS/s) |
| `GQA causal RoPE (2,256,256,H=8/2) bwd` | `15.2328 ms` (`15.1153-15.3820`, 30.84 GFLOPS/s) | `14.5633 ms` (`14.5004-16.1369`, 32.26 GFLOPS/s) | `9.4207 ms` (`4.7797-9.6333`, 49.87 GFLOPS/s) |
| `GQA prefill NoGrad (2,256,256,H=8/2)` | `9.4363 ms` (`9.1384-9.7280`, 24.89 GFLOPS/s) | `9.3789 ms` (`9.0602-10.1404`, 25.04 GFLOPS/s) | `4.9290 ms` (`2.7187-5.0153`, 47.65 GFLOPS/s) |
| `SDPA causal fwd (2,8,256,32)` | `7.2769 ms` (`7.2203-8.0205`, 9.22 GFLOPS/s) | `7.0043 ms` (`6.9498-7.8279`, 9.58 GFLOPS/s) | `2.4238 ms` (`1.2557-2.8321`, 27.69 GFLOPS/s) |
| `SDPA causal bwd (2,8,256,32)` | `9.8570 ms` (`9.7900-11.2731`, 13.62 GFLOPS/s) | `9.2683 ms` (`9.2675-10.3606`, 14.48 GFLOPS/s) | `3.6656 ms` (`2.2088-3.7721`, 36.62 GFLOPS/s) |
| `SDPA prefill NoGrad (2,8,256,32)` | `6.5439 ms` (`6.4744-6.9686`, 10.26 GFLOPS/s) | `6.3858 ms` (`6.3453-6.8123`, 10.51 GFLOPS/s) | `1.4365 ms` (`0.8234-1.7185`, 46.72 GFLOPS/s) |
| `SDPA dec contig NoGrad (2,8,1->256)` | `0.0519 ms` (`0.0514-0.0521`, 10.10 GFLOPS/s) | `0.0600 ms` (`0.0586-0.0603`, 8.75 GFLOPS/s) | `0.2655 ms` (`0.1173-0.3141`, 1.98 GFLOPS/s) |
| `SDPA dec strided NoGrad (2,8,1->256)` | `0.0524 ms` (`0.0520-0.0525`, 10.02 GFLOPS/s) | `0.0590 ms` (`0.0576-0.0603`, 8.89 GFLOPS/s) | `0.2558 ms` (`0.1140-0.3100`, 2.05 GFLOPS/s) |
| `SDPA dec GQA contig (2,8/2,1->256)` | `0.0495 ms` (`0.0491-0.0508`, 10.60 GFLOPS/s) | `0.0552 ms` (`0.0547-0.0596`, 9.50 GFLOPS/s) | `0.2849 ms` (`0.1140-0.3225`, 1.84 GFLOPS/s) |
| `SDPA dec GQA strided (2,8/2,1->256)` | `0.0491 ms` (`0.0491-0.0494`, 10.68 GFLOPS/s) | `0.0550 ms` (`0.0547-0.0558`, 9.53 GFLOPS/s) | `0.1933 ms` (`0.1171-0.3241`, 2.71 GFLOPS/s) |
| `LayerNorm (8,64,256) fwd` | `0.1648 ms` (`0.1638-0.1689`, 3.11 Mtok/s) | `0.1507 ms` (`0.1496-0.1530`, 3.40 Mtok/s) | `0.2570 ms` (`0.1345-0.3161`, 1.99 Mtok/s) |
| `LayerNorm (8,64,256) bwd` | `0.1705 ms` (`0.1679-0.1755`, 3.00 Mtok/s) | `0.1631 ms` (`0.1588-0.1704`, 3.14 Mtok/s) | `0.2712 ms` (`0.1405-0.3165`, 1.89 Mtok/s) |
| `RMSNorm (8,64,256) fwd` | `0.1132 ms` (`0.1128-0.1156`, 4.52 Mtok/s) | `0.1103 ms` (`0.1102-0.1138`, 4.64 Mtok/s) | `0.2892 ms` (`0.1259-0.2971`, 1.77 Mtok/s) |
| `RMSNorm (8,64,256) bwd` | `0.1355 ms` (`0.1237-0.1367`, 3.78 Mtok/s) | `0.1408 ms` (`0.1318-0.1444`, 3.64 Mtok/s) | `0.2814 ms` (`0.1325-0.3048`, 1.82 Mtok/s) |
| `RoPE (8,8,64,32) fwd` | `0.1234 ms` (`0.1231-0.1259`, 4.15 Mtok/s) | `0.1082 ms` (`0.1076-0.1111`, 4.73 Mtok/s) | `0.1346 ms` (`0.0615-0.1474`, 3.80 Mtok/s) |
| `RoPE (8,8,64,32) bwd` | `0.1193 ms` (`0.1191-0.1196`, 4.29 Mtok/s) | `0.1122 ms` (`0.1117-0.1291`, 4.56 Mtok/s) | `0.1384 ms` (`0.0631-0.1406`, 3.70 Mtok/s) |
| `SwiGLU (8,64,256->688) fwd` | `8.9622 ms` (`8.9600-10.2174`, 60.37 GFLOPS/s) | `9.7732 ms` (`9.3941-10.2429`, 55.36 GFLOPS/s) | `3.3256 ms` (`2.1433-3.4834`, 162.70 GFLOPS/s) |
| `SwiGLU (8,64,256->688) bwd` | `16.8834 ms` (`16.6288-17.5956`, 64.09 GFLOPS/s) | `16.4579 ms` (`16.4239-17.9459`, 65.75 GFLOPS/s) | `5.2105 ms` (`3.2249-6.1254`, 207.68 GFLOPS/s) |
| `DecBlk RMS+RoPE+GQA+SwiGLU fwd` | `15.5657 ms` (`15.4032-16.3353`, 32.89 ktok/s) | `15.0450 ms` (`14.7940-16.2158`, 34.03 ktok/s) | `7.7585 ms` (`5.0777-8.0955`, 65.99 ktok/s) |
| `DecBlk RMS+RoPE+GQA+SwiGLU bwd` | `26.1065 ms` (`26.0226-26.1870`, 19.61 ktok/s) | `25.3897 ms` (`25.1810-27.9113`, 20.17 ktok/s) | `11.0245 ms` (`10.6291-11.5681`, 46.44 ktok/s) |
| `DecBlk RMS+RoPE+GQA+SwiGLU NoGrad` | `14.6229 ms` (`14.3616-14.6472`, 35.01 ktok/s) | `14.3095 ms` (`14.0507-14.7145`, 35.78 ktok/s) | `7.1589 ms` (`7.0435-7.3699`, 71.52 ktok/s) |
| `Decode 4xBlk full-prefix (P=64,G=128)` | `699.7802 ms` (`664.5218-703.0878`, 182.91 tok/s) | `703.5311 ms` (`695.2161-740.3363`, 181.94 tok/s) | `1309.1074 ms` (`1288.3612-1314.5126`, 97.78 tok/s) |
| `Decode 4xBlk KVCache (P=64,G=128)` | `16.2256 ms` (`15.8902-16.4247`, 7888.77 tok/s) | `41.3889 ms` (`40.8111-41.6912`, 3092.62 tok/s) | `372.8488 ms` (`361.5672-375.3391`, 343.30 tok/s) |

- **`Conv2D 1x1` fast-path vs `im2col` speedup (reported by `ai_bench --runs 3`):**
  - `(32,64->128,16)`: `OMP=OFF` `fwd=1.07x, bwd=1.10x`; `OMP=1` `fwd=1.08x, bwd=1.11x`; `OMP=12` `fwd=1.08x, bwd=1.25x`.
  - `(16,64->16,56)`: `OMP=OFF` `fwd=1.07x, bwd=1.26x`; `OMP=1` `fwd=1.08x, bwd=1.22x`; `OMP=12` `fwd=1.34x, bwd=2.13x`.
- **`KVCache` decode speedup (`4xBlk` excl. emb/head/sampler, `P=64` prefill + `127` decode = `128` tok):** `43.13x` (`OMP=OFF`), `17.00x` (`OMP=1`), `3.51x` (`OMP=12`).
- **Anti-DCE checksum:** `324.144195` (`OMP=OFF` and `OMP=1`, `max |delta|=0.00e+00`) and `324.144165` (`OMP=12`, `max |delta|=0.00e+00`).
- **Observation:** OpenMP (`OMP=12`) delivers strong speedups on large GEMMs, `Conv2D`, `BahdanauAttention`, `MHA`/`GQA`, `SDPA` causal/prefill, `SwiGLU`, and `DecBlk`, while tiny or sequential kernels (`SDPA dec` 1-token decode, `LayerNorm`, `RMSNorm`, `RoPE`, `LuongGen`, `GRU`/`LSTM fwd_seq`, and `Decode 4xBlk KVCache`) are much faster with `OMP=OFF` due to thread-pool synchronization overhead. In single-token `Decode 4xBlk (P=64,G=128)`, `KVCache` reaches **`43.13x`** speedup (`7,888.77 tok/s` vs `182.91 tok/s`) with `OMP=OFF`, compared with `17.00x` at `OMP=1` and `3.51x` at `OMP=12`. All 59 rows were measured together under the Windows Balanced power plan for consistent cross-phase comparison.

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
* `.github/workflows/ci.yml`: Automated Linux (`Debug` strict `-Werror`, `Release` native arch, OpenMP, `AI_BUILD_MODELS=OFF`, Eigen `3.4.0` `FetchContent` parity, ASan+UBSan, `Doxygen`, `format-lint`, `clang-tidy`) and Windows MSVC (`Debug` & `Release` AVX2, `/WX`) checks.
