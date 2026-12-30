# ai-from-scratch

[![CI](https://github.com/Tifu0/ai-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Tifu0/ai-from-scratch/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/Tifu0/ai-from-scratch/releases/tag/v1.0.0)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](https://en.cppreference.com/w/cpp/20)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Deep learning architectures built from scratch in **C++20**, **Eigen 3.4+**, and **CMake** — with zero high-level ML framework dependencies.

A single shared library (`ai_core`) powers five standalone CLI executables spanning classic feed-forward networks, convolutional vision models, recurrent sequence models with attention, modern Transformers, and a byte-level causal Mini-LLM with `KVCache` streaming inference.

## Highlights

- **Built from first principles:** N-D row-major `Tensor`, autograd-free explicit `forward`/`backward`, layers, losses, optimizers, LR schedulers, BPE tokenizer, KV-cache, sampling, and CRC32-verified binary checkpoints (`AICP`, `AIBP`, `AITD`) are all implemented directly in `core/`.
- **Mathematically verified:** Every differentiable layer, activation, loss, and model block is checked against central finite-difference gradients (`tests/grad_check.hpp`) across **46 CTest suites** (`36` core + `10` model/E2E).
- **Decoupled & vectorized:** Layers operate on full mini-batches using Eigen matrix/array expressions; optimizers hold non-owning `Parameter*` views outside `Module`; non-trainable state (e.g., `BatchNorm2D` running stats) is exposed via `buffers()`.
- **Portable & strictly checked:** Verified on Linux (GCC/Clang `Debug` `-Werror`, `Release` native SIMD, OpenMP, ASan+UBSan, `clang-tidy --warnings-as-errors='*'`, Eigen `3.4.0` parity) and Windows MSVC (`Debug`/`Release` AVX2, `/WX`), with strict Doxygen documentation checks (`WARN_AS_ERROR = YES`).
- **Key CPU results** (details in [docs/benchmarks.md](docs/benchmarks.md)):
  - **MLP (`ai_mlp`):** `97.89%` test accuracy on MNIST and `87.50%` on Fashion-MNIST (5 epochs).
  - **CNN (`ai_cnn`):** `98.85%` on MNIST and `56.24%` on CIFAR-10 (`lenet`, 3 epochs).
  - **Transformer vs RNN:** `99.22%` vs `91.41%` test exact match on algorithmic `sort` at ~`43k–49k` parameters.
  - **Mini-LLM (`ai_llm`):** `791,680`-param RoPE + GQA + SwiGLU model trained on TinyShakespeare (`val_loss` `5.41 → 3.81`, `ppl` `45.05`, `~6.2k tok/s` decode) and **`43.13x`** `KVCache` decode speedup vs full-prefix recomputation in `ai_bench`.

## What's Inside

| Component | Target | Overview |
| :--- | :--- | :--- |
| **Core Library** | `ai_core` | N-D `Tensor`, `batched_matmul`, `Linear`, `Conv2D` (`im2col` + `1x1` fast-path), pooling, `BatchNorm2D`, `LayerNorm`, `RMSNorm`, `Embedding`, `RNN`/`GRU`/`LSTM`, `Bidirectional`, Bahdanau/Luong attention, sinusoidal/RoPE positional encodings, `ScaledDotProductAttention`, `MultiHeadAttention` (GQA), `FeedForward`/`SwiGLU`, Transformer blocks, `BPETokenizer`, `TokenDataset`, `KVCache`, `Sampler`, optimizers (`SGD`/`Adam`/`AdamW`), schedulers, `NoGradGuard`, and atomic `AICP` v1 checkpoints. |
| **MLP** | `ai_mlp` | Configurable feed-forward classifier (`--hidden`, activation, dropout, `SGD`/`Adam`/`AdamW`) for raw big-endian IDX datasets (MNIST, Fashion-MNIST, KMNIST/EMNIST). |
| **CNN** | `ai_cnn` | `lenet`, `convnet`, and `mini_resnet` with training-only augmentation (`RandomCrop`, `RandomHorizontalFlip`), LR schedulers, and checkpoint resume on MNIST, Fashion-MNIST, and CIFAR-10. |
| **RNN + Attention** | `ai_rnn` | `SequenceClassifier` and encoder-decoder `Seq2Seq` (`RNN`/`GRU`/`LSTM`, optional `--bidirectional`, Bahdanau/Luong attention, teacher forcing, greedy decode) on algorithmic tasks or `.tsv`/`.txt` files. |
| **Transformer** | `ai_transformer` | Pre-Norm `encoder_decoder` and `decoder_only` Transformers with configurable `LayerNorm`/`RMSNorm`, `Sinusoidal`/`RoPE`, `GELU`/`SwiGLU`, and GQA (`--kv-heads`). |
| **Mini-LLM** | `ai_llm` | Weight-tied causal decoder-only LM (`tokenize`, `train`, `generate`) with byte-level BPE, gradient accumulation, deterministic step-seeded `--resume`, and streaming `KVCache` generation. |

## Quick Start

### Requirements

- **C++20** compiler (`g++ 14+`, `clang++`, or `MSVC`)
- **CMake** 3.20+
- **Eigen 3.4+** (detected automatically if installed locally; otherwise fetched via `FetchContent` at `3.4.0`)

### Build

```bash
# Release build with native CPU SIMD (recommended: -march=native or /arch:AVX2)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON
cmake --build build --parallel
```

| CMake Option | Default | Description |
| :--- | :---: | :--- |
| `AI_BUILD_TESTS` | `ON` | Build unit, finite-difference gradient, and E2E CTest suites. |
| `AI_BUILD_MODELS` | `ON` | Build the five model stage executables under `models/`. |
| `AI_BUILD_BENCHMARKS` | `OFF` | Build the optional `ai_bench` micro-benchmark executable. |
| `AI_ENABLE_NATIVE_ARCH` | `OFF` | Enable `-march=native` / `/arch:AVX2` in non-Debug builds. |
| `AI_ENABLE_OPENMP` | `OFF` | Link `OpenMP::OpenMP_CXX` to `ai_core` for parallel GEMM and spatial/attention loops. |

### Run Examples

Every executable supports `--help` for its full option list. (On Windows PowerShell, invoke `.\build\models\<stage>\<exe>.exe`.)

```bash
# 1. Stage 1 — MLP on uncompressed MNIST IDX files (data/mnist/*-ubyte)
./build/models/01_mlp/ai_mlp --data-dir data/mnist --activation relu --dropout 0.2 --epochs 5

# 2. Stage 2 — CNN (LeNet / ConvNet / Mini-ResNet) on MNIST, Fashion-MNIST, or CIFAR-10
./build/models/02_cnn/ai_cnn --dataset mnist --arch lenet --scheduler cosine --epochs 3 --save-checkpoint lenet.ckpt

# 3. Stage 3 — Seq2Seq GRU + Bahdanau attention on algorithmic reverse
./build/models/03_rnn_attention/ai_rnn --task reverse --mode seq2seq --cell gru --attention bahdanau --epochs 25 --lr 0.008 --teacher-forcing 0.8

# 4. Stage 4 — Pre-Norm Transformer (RMSNorm + RoPE + GQA + SwiGLU) on sort
./build/models/04_transformer/ai_transformer --task sort --arch encoder_decoder --norm rmsnorm --pos rope --ffn swiglu --layers 2 --heads 4 --kv-heads 2 --d-model 32 --d-ff 64 --epochs 25 --lr 0.008

# 5. Stage 5 — Mini-LLM end-to-end: tokenize -> train -> streaming generate
./build/models/05_mini_llm/ai_llm tokenize --input corpus.txt --vocab-size 512 --out-tokenizer bpe.bin --out-tokens data.bin
./build/models/05_mini_llm/ai_llm train --tokens data.bin --tokenizer bpe.bin --layers 4 --heads 4 --kv-heads 2 --d-model 128 --seq-len 128 --batch-size 8 --grad-accum 2 --steps 300 --lr 3e-3 --save-dir ckpts/
./build/models/05_mini_llm/ai_llm generate --checkpoint ckpts/best.ckpt --tokenizer bpe.bin --prompt "ROMEO:" --max-new-tokens 120 --temperature 0.8 --top-k 40 --top-p 0.9 --seed 42
```

Datasets are stored locally under `data/` (gitignored). IDX files (`*-ubyte`) for MNIST and Fashion-MNIST must be decompressed before use; CIFAR-10 expects the binary batch files (`data_batch_1..5.bin`, `test_batch.bin`).

## Repository Structure

```text
ai-from-scratch/
├── core/               # Shared static library (ai::core): headers in include/ai/, sources in src/
├── models/             # Standalone stage libraries/CLIs (01_mlp .. 05_mini_llm) + shared models/common/
├── tests/              # 46 CTest suites (unit, grad_check.hpp, and CLI E2E)
├── benchmarks/         # Optional ai_bench micro-benchmark executable
├── scripts/            # Reproducible Python benchmark harnesses (Stage 3 vs 4, Stage 5)
├── docs/               # PRODUCT.md, benchmarks.md, and 27 Spec-First contracts in docs/specs/
├── .github/workflows/  # CI matrix (Linux/MSVC, Eigen 3.4.0, OpenMP, ASan+UBSan, clang-tidy, Doxygen)
├── CMakeLists.txt
├── Doxyfile
└── LICENSE
```

## Testing & Quality

```bash
# Run all 46 CTest suites (36 core + 10 model/E2E)
ctest --test-dir build --output-on-failure

# Build and test ai_core without model executables (36 suites)
cmake -B build-core -DCMAKE_BUILD_TYPE=Release -DAI_BUILD_MODELS=OFF
cmake --build build-core --parallel
ctest --test-dir build-core --output-on-failure

# Strict public-header documentation check (WARN_AS_ERROR = YES)
doxygen Doxyfile
```

## Documentation

- **[docs/benchmarks.md](docs/benchmarks.md)** — Full per-stage training/evaluation tables, TinyShakespeare run, controlled Stage 3 vs Stage 4 comparison, and the 59-row `ai_bench` micro-benchmark baseline (`OMP=OFF`, `OMP=1`, `OMP=12`).
- **[docs/specs/README.md](docs/specs/README.md)** — 27 Spec-First architectural and mathematical contracts.
- **[docs/PRODUCT.md](docs/PRODUCT.md)** — Project principles, trade-offs, and explicit non-goals.
- **[LICENSE](LICENSE)** — MIT License.
