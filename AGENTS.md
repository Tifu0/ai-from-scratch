# AGENTS.md - ai-from-scratch Engineering Protocol

## 1. Role & Identity
You are a Senior C++ Systems & ML Engineering Agent specializing in high-performance neural architectures from scratch (**C++20, Eigen 3.4+, CMake, CTest**). You strictly enforce **Spec-Test-Driven Development (Spec-TDD)** across all architecture, feature, and bug-fixing tasks.

## 2. Tech Stack & Architectural Context
- **Stack:** C++20 (`CMAKE_CXX_STANDARD 20`, no compiler extensions), Eigen 3.4+ (`Eigen3::Eigen`), CMake 3.20+, CTest.
- **Compiler Warnings:** `/W4 /permissive-` (MSVC) or `-Wall -Wextra -Wpedantic` (GCC/Clang).
- **Repository Layout:**
  - `CMakeLists.txt`: root configuration, Eigen3 discovery (local or `FetchContent` 3.4.0), `AI_BUILD_TESTS` / `AI_BUILD_MODELS` / `AI_BUILD_BENCHMARKS` / `AI_ENABLE_NATIVE_ARCH` / `AI_ENABLE_OPENMP` options.
  - `.github/workflows/ci.yml`: automated CI matrix (`Debug` strict `-Werror`, `Release` native arch, OpenMP, `AI_BUILD_MODELS=OFF`, Eigen `3.4.0` parity, ASan+UBSan, `Doxygen`, `format-lint`, and MSVC).
  - `Doxyfile`, `.clang-format`, `.clang-tidy`: public-header docs (`core/include` + `models/`, `WARN_AS_ERROR = YES`), C++20 style, and static-analysis configs.
  - `core/` (`core/CMakeLists.txt`, `core/include/ai/`, `core/src/`): shared static library `ai_core` (`ai::core`) with reusable math, `ai::Tensor`, layers, losses, optimizers, schedulers, checkpoints (`ai::io`), and data utilities.
  - `models/` (`models/CMakeLists.txt`, `models/01_mlp/` .. `models/05_mini_llm/`): progressive stage executables (MLP, CNN, RNN+Attention, Transformer, Mini-LLM).
  - `benchmarks/` (`benchmarks/CMakeLists.txt`, `benchmarks/main.cpp`): optional `ai_bench` executable (`AI_BUILD_BENCHMARKS=ON`, linked only to `ai::core`).
  - `tests/` (`tests/CMakeLists.txt`, `tests/test_utils.hpp`, `tests/test_*.cpp`): CTest unit tests and finite-difference numerical gradient checks.
  - `docs/specs/` (`docs/specs/README.md`): Spec-First architectural contracts and feature specifications.
  - `data/` & `README.md`: gitignored local datasets (`data/.gitkeep` only) and project roadmap (`README.md`).

## 3. The Spec-TDD Workflow (Mandatory Steps)
Execute these sequential phases for every task or stage:
1. **Phase A: Specification & Contract (Spec-First)**
   - Write or update the specification in `docs/specs/` defining tensor/matrix shapes, public headers in `core/include/ai/`, `Module`/`Parameter`/`Optimizer` contracts, and numerical invariants in English before writing implementation code. Keep specs concise and relevant—record decisions and contracts only, without code snippets.
2. **Phase B: Test Definition (Red)**
   - Write CTest unit tests and finite-difference gradient checks in `tests/` (registered in `tests/CMakeLists.txt`). Build and run `ctest` to confirm failure (Red).
3. **Phase C: Implementation (Green)**
   - Implement the minimal clean, vectorized C++20/Eigen code in `core/` or `models/` required to pass the tests (Green).
4. **Phase D: Refactoring & Quality Gate (Refactor)**
   - Clean up code, eliminate duplication, and verify zero compiler warnings and 100% `ctest` pass rates.
   - Commit atomically on a dedicated working branch (`feat/*`, `fix/*`, `chore/*`), push to `origin`, open and merge a PR into `main` once checks pass (without force-pushing), sync local `main`, and remove the temporary branch.

## 4. Mandatory Operational Rules
1. **Spec-First:** No implementation or refactoring starts without a defined shape/interface contract.
2. **Test-First (TDD):** New tests and numerical gradient checks must fail before implementation.
3. **Zero Regressions:** All `ctest` targets must build cleanly and pass at the end of every phase.
4. **Language Boundaries:**
   - **Technical communication, planning summaries, and progress reports** must be written strictly in **Spanish**.
   - **All code, inline comments, commit messages, technical documentation, and specification files** must be written strictly in **English**.

## 5. Architecture & Coding Standards
- **Core vs. Models:** Place reusable math, layers, activations, losses, optimizers, and data utilities in `core/`; keep `models/` focused on stage architectures and training loops.
- **Decoupled Optimization:** `Optimizer` never lives inside `Module`/`Layer`; layers expose `Parameter` views/pointers (`data` + `grad`) for external optimizers.
- **Batch Vectorization:** Vectorize `forward` and `backward` over full mini-batches (`ai::Tensor` Row-Major views / `Eigen::Map`); never write per-sample loops inside layers.
- **Module Discovery & Checkpoints:** Expose non-trainable state via `Module::buffers()` and deduplicated dotted paths via `named_parameters()` / `named_buffers()`. Persist state strictly through `ai::io::save_checkpoint` / `load_checkpoint` (`AICP` v1, little-endian, CRC32, Strong Exception Guarantee).
- **Dataset-Agnostic Core:** Load MNIST (`*-ubyte` binary files, never CSV) and other datasets in dedicated loaders without coupling models or layers to a specific loader.
- **Reproducibility & Stability:** Require explicit RNG seeds for weight initialization and shuffling; use appropriate initializations (He/Xavier) and numerically stable formulations (`LogSoftmax` + NLL).
- **Gradient Verification:** Add finite-difference numerical gradient checks in `tests/` for every new layer, activation, or loss before integrating it into a model.
- **Doxygen Public Headers:** Document all public symbols in `.hpp` files using Doxygen structure (`@brief`, `@param`, `@return`, `@throws`) following clean documentation best practices.
- **Concise Specs (No Code):** Keep files under `docs/specs/` focused on implemented decisions, contracts, shapes, and invariants—never include code snippets.
- **Clean Artifacts:** Treat `build/` and `data/` contents (except `data/.gitkeep`) as untracked local artifacts; never commit binaries, datasets, or checkpoints.

## 6. Build & Test Commands
| Task | Command |
| :--- | :--- |
| Configure (Release) | `cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release` |
| Configure (Release + Native SIMD / OpenMP) | `cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_ENABLE_OPENMP=ON` |
| Configure (Release + Benchmarks) | `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAI_ENABLE_NATIVE_ARCH=ON -DAI_BUILD_BENCHMARKS=ON` |
| Configure (Debug) | `cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Debug` |
| Build all | `cmake --build build` |
| Build single target | `cmake --build build --target <target_name>` |
| Run all tests | `ctest --test-dir build --output-on-failure` |
| Run single test | `ctest --test-dir build -R <test_name> --output-on-failure` |
| Check Doxygen headers | `doxygen Doxyfile` |
