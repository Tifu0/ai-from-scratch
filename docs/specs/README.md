# Technical Specifications (`docs/specs/`)

This directory holds **Spec-First** contracts for each feature in `ai-from-scratch`.

Per [AGENTS.md](../../AGENTS.md), write one specification file per feature in **English** (for example, `docs/specs/<feature_name>.md`) before writing tests or implementation code.

## Specification Index (27 Specs)

| Phase | Spec | Scope | Status |
| :--- | :--- | :--- | :---: |
| Phase 1 | [parameter.md](parameter.md) | `ai::Parameter` value/grad container | `Implemented` |
| Phase 1 | [module.md](module.md) | `ai::Module` lifecycle and interface | `Implemented` |
| Phase 1 | [linear.md](linear.md) | `ai::Linear` and `He`/`Xavier` initialization (`init.hpp`) | `Implemented` |
| Phase 1 | [activations.md](activations.md) | Core vectorized activation modules | `Implemented` |
| Phase 1 | [softmax.md](softmax.md) | `ai::Softmax` and `ai::LogSoftmax` | `Implemented` |
| Phase 1 | [sequential.md](sequential.md) | `ai::ModuleList`, `ai::Sequential`, and `ai::Residual` | `Implemented` |
| Phase 1 | [losses.md](losses.md) | `ai::NLLLoss`, `ai::CrossEntropyLoss`, and `ai::MSELoss` | `Implemented` |
| Phase 1 | [optimizers.md](optimizers.md) | `ai::Optimizer`, `ai::SGD`, `ai::Adam`, and `ai::AdamW` | `Implemented` |
| Phase 1 | [data.md](data.md) | `Batch`, `Dataset`, `TensorDataset`, `DataLoader`, and `MNISTLoader` | `Implemented` |
| Phase 1 | [metrics_and_regularization.md](metrics_and_regularization.md) | `ai::Dropout` and evaluation metrics (`evaluate`) | `Implemented` |
| Phase 1 | [training.md](training.md) | Core factories and generic `ai::fit` trainer | `Implemented` |
| Phase 1 | [01_mlp.md](01_mlp.md) | Stage 1 configurable MLP (`ai_mlp_lib`, `ai_mlp`) | `Implemented` |
| Phase 1 | [build_and_ci.md](build_and_ci.md) | CMake options, CI matrix, Doxygen, and lint tooling | `Implemented` |
| Phase 1.5 | [schedulers.md](schedulers.md) | `StepLR`, `LinearWarmup`, `CosineAnnealingLR`, and `WarmupCosineLR` | `Implemented` |
| Phase 1.5 | [tensor.md](tensor.md) | N-D Row-Major `Tensor`, `IntTensor`, `TensorShape`, and `batched_matmul` | `Implemented` |
| Phase 1.5 | [serialization.md](serialization.md) | Buffers, hierarchical naming, `AICP` v1 checkpoints, tooling, and `ai_bench` | `Implemented` |
| Phase 2 | [cnn.md](cnn.md) | `Size2D`, `Conv2D`, pooling, `Flatten`, `ResidualBlock`, `CIFAR10Loader`, and transforms | `Implemented` |
| Phase 2 | [normalization.md](normalization.md) | `ai::BatchNorm2D` spatial normalization layer | `Implemented` |
| Phase 2 | [stage2_cnn.md](stage2_cnn.md) | Stage 2 configurable CNN (`ai_cnn_lib`, `ai_cnn`) | `Implemented` |
| Phase 3A | [embedding_and_sequence.md](embedding_and_sequence.md) | `ai::Embedding`, `CharTokenizer`, `WordTokenizer`, `SequenceDataset`, and `pad_collate` | `Implemented` |
| Phase 3A | [rnn.md](rnn.md) | `RNNCell`, `RNN`, `GRUCell`, `GRU`, `LSTMCell`, `LSTM`, and `Bidirectional<LayerT>` | `Implemented` |
| Phase 3A | [attention.md](attention.md) | `BahdanauAttention` and `LuongAttention` (`Dot` / `General`) | `Implemented` |
| Phase 3B | [stage3_rnn.md](stage3_rnn.md) | Stage 3 RNN + Attention library and CLI (`ai_rnn_lib`, `ai_rnn`) | `Implemented` |
| Phase 4A | [transformer.md](transformer.md) | `LayerNorm`, `RMSNorm`, Sinusoidal/RoPE, `ScaledDotProductAttention`, `MultiHeadAttention` (GQA), `FeedForward`, `SwiGLU`, and Pre-Norm blocks | `Implemented` |
| Phase 4B | [stage4_transformer.md](stage4_transformer.md) | Stage 4 Transformer library and CLI (`ai_transformer_lib`, `ai_transformer`), shared `sequence_task_data` extraction | `Implemented` |
| Phase 5A | [llm_primitives.md](llm_primitives.md) | `BPETokenizer`, `TokenDataset`, `KVCache`, incremental `forward_cached`, `perplexity`, and `Sampler` | `Implemented` |
| Phase 5B | [stage5_mini_llm.md](stage5_mini_llm.md) | Stage 5 Mini-LLM library and CLI (`ai_llm_lib`, `ai_llm`), weight tying, streaming `KVCache` generation, and `read_checkpoint_metadata` hook | `Implemented` |

## Feature Spec Template

```markdown
# Feature: <Feature Name>

- **Status:** `Draft` | `In Progress` | `Implemented`
- **Target Headers:** `core/include/ai/<header>.hpp`
- **Target Sources:** `core/src/<source>.cpp`, `models/<stage>/...`
- **Target Tests:** `tests/test_<feature>.cpp`

## 1. Overview & Scope
Concise summary of the feature goal, `core/` vs `models/` boundaries, and non-goals.

## 2. Public API & Contracts
Exact C++20 namespaces, classes, structs, and method responsibilities (`Parameter`, `Module`, `Optimizer`, loaders, etc.) described concisely without code snippets.

## 3. Tensor / Matrix Shapes & Memory Layout
Input, output, parameter, and gradient dimensions for batched execution (for example, `(B, D_in)` -> `(B, D_out)` using `Eigen::MatrixXf`), plus ownership/view lifetimes.

## 4. Mathematical Formulation & Numerical Invariants
- **Forward pass:** Exact equations.
- **Backward pass:** Exact analytic gradients (`dX`, `dW`, `db`, etc.).
- **Initialization & RNG:** Weight initialization rule and explicit seed requirements.
- **Numerical stability:** Log-sum-exp, epsilon, or clipping invariants.

## 5. Error Handling & Edge Cases
Shape mismatches, empty batches, invalid inputs/files, and expected assertions or exceptions.

## 6. Verification Plan (Spec-TDD)
- **Unit Tests (Red -> Green):** Deterministic shape, value, and edge-case checks registered in `tests/CMakeLists.txt`.
- **Finite-Difference Gradient Checks:** Perturbation step (`eps`) and relative/absolute tolerances for parameter and input gradients.
- **Quality Gate:** Zero compiler warnings (`/W4 /permissive-` or `-Wall -Wextra -Wpedantic`) and 100% `ctest --test-dir build --output-on-failure` pass rate.
```
