# Technical Specifications (`docs/specs/`)

This directory holds **Spec-First** contracts for each feature in `ai-from-scratch`.

Per [AGENTS.md](../../AGENTS.md), write one specification file per feature in **English** (for example, `docs/specs/<feature_name>.md`) before writing tests or implementation code.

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
