# ai-from-scratch agent guide

Neural networks from scratch in C++20 and Eigen: a shared library, `ai_core`, and one executable per stage, from an MLP to a Mini-LLM.

## Workflow: spec, test, code

1. **Spec.** Before any implementation or refactor, write or update the contract in `docs/specs/`: shapes, public headers, invariants. Decisions and contracts only, no code snippets. Template: `docs/specs/README.md`.
2. **Red.** Write the CTest tests, register them in `tests/CMakeLists.txt` and see them fail. Every new layer, activation or loss needs a finite-difference gradient check (`tests/grad_check.hpp`) before a model uses it.
3. **Green.** Write the minimum vectorized code that passes.
4. **Refactor.** Finish with no compiler warnings and the whole `ctest` suite passing.

Commit atomically on a `feat/*`, `fix/*` or `chore/*` branch, open a PR into `main` and merge it once checks pass. Never force-push. Then sync local `main` and delete the branch.

## Language

- Talk to the user in Spanish: plans, summaries and progress.
- Write code, comments, commits, specs and documentation in English.

## Architecture invariants

- `core/` holds everything reusable. `models/` holds only stage architectures and training loops.
- An `Optimizer` never lives inside a `Module`. Layers expose `Parameter` (data and gradient) and the optimizer works from outside.
- `forward` and `backward` work on whole mini-batches. No per-sample loops inside layers.
- Expose non-trainable state through `Module::buffers()`, or checkpoints will miss it. Save and load only through `ai::io::save_checkpoint` and `load_checkpoint`.
- Models and layers do not know which dataset they use. Each dataset has its own loader; MNIST is read from its `*-ubyte` files, never CSV.
- Weight initialization and shuffling take an explicit seed. Use `LogSoftmax` with NLL rather than the log of a softmax.
- Document every public symbol with Doxygen (`@brief`, `@param`, `@return`, `@throws`). CI treats a missing one as an error.

## Commands

| Task | Command |
| :--- | :--- |
| Configure | `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release` |
| Build all, or one target | `cmake --build build`, `cmake --build build --target <target>` |
| All tests | `ctest --test-dir build --output-on-failure` |
| One test | `ctest --test-dir build -R <name> --output-on-failure` |
| Check public docs | `doxygen Doxyfile` |

Options to add when configuring: `-DAI_ENABLE_NATIVE_ARCH=ON`, `-DAI_ENABLE_OPENMP=ON`, `-DAI_BUILD_BENCHMARKS=ON`. Use `-DCMAKE_BUILD_TYPE=Debug` in a separate directory, such as `build-debug`.

## Gotchas

- A build directory keeps its first generator. Configuring it again with another one (`Ninja`, `MinGW Makefiles`) fails; use a new directory.
- On Windows from Git Bash, tests that exit with `0xc0000139` are loading the C++ runtime bundled with Git, not a broken build. Run `ctest` from PowerShell, or put the compiler first: `PATH="/c/mingw64/bin:$PATH"`.
- `build/` and `data/` are local. Never commit binaries, datasets or checkpoints.

## Read when relevant

- Read `docs/PRODUCT.md` before trading clarity for speed, adding a dependency or widening the API.
- Read the matching file in `docs/specs/` before changing a component. `serialization.md` covers the checkpoint format and corrupt files.
- Read `docs/specs/build_and_ci.md` before changing CMake options, CI or lint configuration.
