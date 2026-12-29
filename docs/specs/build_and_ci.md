# Feature: Build Performance Options, CI Matrix, and Quality Tooling

- **Status:** `Implemented`
- **Target Build Files:** `CMakeLists.txt`, `core/CMakeLists.txt`
- **Target CI & Tooling Files:** `.github/workflows/ci.yml`, `Doxyfile`, `.clang-format`, `.clang-tidy`
- **Target Documentation:** `README.md`, `AGENTS.md`

## 1. Overview & Scope
This specification defines the build-system performance options, Eigen `3.4.0` compatibility enforcement, automated continuous integration (CI) pipeline, and static-quality/documentation tooling for `ai-from-scratch` (`AUD-003`, `AUD-006`, `AUD-024`, `AUD-025`).

- **In scope:**
  - Opt-in CMake options for native CPU SIMD architecture (`AI_ENABLE_NATIVE_ARCH`) and OpenMP (`AI_ENABLE_OPENMP`) propagated through `ai_core` target usage requirements.
  - System-include treatment for `FetchContent`-supplied Eigen `3.4.0` headers so strict warning-as-error builds audit project sources cleanly.
  - Automated GitHub Actions workflow covering `Debug` strict warnings, `Release` with native ISA flags, `AI_BUILD_MODELS=OFF`, explicit Eigen `3.4.0` parity, Linux ASan/UBSan sanitizers, and Doxygen verification.
  - Repository-root `Doxyfile`, `.clang-format`, and `.clang-tidy` configuration aligned with existing project conventions without mass-reformatting existing files.
- **Out of scope:**
  - Algorithmic or memory-layout optimizations in `Dropout`, `Linear`, `Optimizer`, or `TensorDataset` (handled outside the build/CI configuration contract).
  - Refactoring existing C++ logic solely to satisfy non-bug style preferences.

## 2. Build System & CMake Contracts
- **Root Options (`CMakeLists.txt`):**
  - `AI_ENABLE_NATIVE_ARCH` (`BOOL`, default `OFF` for portable distribution and CI): when `ON`, enables native CPU instruction-set optimization in non-`Debug` configurations only (`-march=native` on GCC and Clang; `/arch:AVX2` on MSVC), omitted in `Debug` builds so debugging accuracy and baseline diagnostics remain uncompromised.
  - `AI_BUILD_BENCHMARKS` (`BOOL`, default `OFF`): when `ON`, adds `benchmarks/` and builds the optional `ai_bench` executable linked strictly to `ai::core`.
  - `AI_ENABLE_OPENMP` (`BOOL`, default `OFF`): when `ON`, requires `find_package(OpenMP REQUIRED)` at configure time and links `OpenMP::OpenMP_CXX` publicly to `ai_core`.
- **Target Propagation (`core/CMakeLists.txt`):**
  - All `AI_ENABLE_NATIVE_ARCH` compile flags and `OpenMP::OpenMP_CXX` dependencies attach to `ai_core` via `target_compile_options(ai_core PUBLIC ...)` and `target_link_libraries(ai_core PUBLIC ...)` rather than mutating global `CMAKE_CXX_FLAGS`.
  - `PUBLIC` propagation ensures `ai_core`, `ai_models_common`, `ai_mlp_lib`, `ai_mlp`, `ai_cnn_lib`, `ai_cnn`, `ai_rnn_lib`, `ai_rnn`, `ai_transformer_lib`, `ai_transformer`, `ai_llm_lib`, `ai_llm`, optional `ai_bench` (when `-DAI_BUILD_BENCHMARKS=ON`), and all CTest executables linked against `ai::core` compile Eigen expressions with identical ABI, alignment, and vectorization flags.
- **Eigen Discovery & System Include Contract (`CMakeLists.txt`):**
  - When `Eigen3::Eigen` is absent locally (or disabled via `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON`) and fetched at tag `3.4.0` via `FetchContent`, its `INTERFACE_INCLUDE_DIRECTORIES` must be propagated to `INTERFACE_SYSTEM_INCLUDE_DIRECTORIES` on the `eigen` target.
  - Treating third-party Eigen headers as system includes guarantees strict warning flags (`-Wconversion`, `-Wsign-conversion`, `-Wold-style-cast`, `-Werror`) evaluate project code without failing on Eigen `3.4.0` internal headers.

## 3. Continuous Integration Contract (`.github/workflows/ci.yml`)
The CI workflow runs on pushes to `main` and all pull requests targeting `main` (using `actions/checkout@v5` for the Node.js 24 runtime), enforcing at minimum the following checks on `ubuntu-latest`:
- **Debug + Strict Warnings:** `CMAKE_BUILD_TYPE=Debug` with `-DAI_ENABLE_NATIVE_ARCH=ON -DAI_BUILD_BENCHMARKS=ON` and `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror`, full build (including `ai_bench`), and full `ctest --output-on-failure`.
- **Release + Native Arch:** `CMAKE_BUILD_TYPE=Release` with `-DAI_ENABLE_NATIVE_ARCH=ON -DAI_BUILD_BENCHMARKS=ON`, full build (including `ai_bench`), and full `ctest --output-on-failure`.
- **OpenMP Build Verification:** `CMAKE_BUILD_TYPE=Release` with `-DAI_ENABLE_OPENMP=ON -DAI_BUILD_BENCHMARKS=ON`, full build (including `ai_bench`), and full `ctest --output-on-failure`.
- **Core-Only Build (`AI_BUILD_MODELS=OFF`):** `CMAKE_BUILD_TYPE=Release -DAI_BUILD_MODELS=OFF`, full build, and `ctest --output-on-failure` (36 core test suites).
- **Eigen `3.4.0` Parity:** Explicit `FetchContent` verification passing `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON -DAI_BUILD_BENCHMARKS=ON` in both strict-warning `Debug` (`-Werror`) and `Release` (`-DAI_ENABLE_NATIVE_ARCH=ON`) modes with full build (including `ai_bench`) and full `ctest`.
- **ASan + UBSan:** Linux sanitizer build with `-DAI_BUILD_BENCHMARKS=ON` using `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all` and strict runtime fail-fast environment options (`ASAN_OPTIONS`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`), building `ai_bench` and executing full `ctest`.
- **Doxygen Gate:** Executes `doxygen Doxyfile` with `WARN_AS_ERROR = YES`, failing if any header warning occurs.
- **Format & Whitespace Check (`format-lint`):** Runs `git diff --check` and `clang-format --dry-run --Werror` scoped to added or modified `.hpp`/`.cpp` hunk lines in each PR (or `HEAD~1..HEAD` on pushes to `main`).
- **Clang-Tidy (`clang-tidy`):** Configures `Debug` with `clang++`, `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON` (`FetchContent` Eigen `3.4.0`), `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, and `-DAI_BUILD_TESTS=ON -DAI_BUILD_MODELS=ON -DAI_BUILD_BENCHMARKS=ON`, then runs `clang-tidy -p build --quiet --warnings-as-errors='*'` across all `.cpp` files in `core/src`, `models`, `tests`, and `benchmarks`.
- **Windows MSVC (Debug & Release AVX2):** Runs on `windows-latest` with `CXXFLAGS=/WX`, `-DAI_ENABLE_NATIVE_ARCH=ON`, and `-DAI_BUILD_BENCHMARKS=ON`, building (including `ai_bench`) and executing full `ctest --output-on-failure` for both `Debug` and `Release` configurations.

## 4. Tooling & Documentation Hygiene (`AUD-025`)
- **`Doxyfile`:** Targets `core/include` and `models` recursively (`*.hpp`), writes HTML output into gitignored `build/doxygen` (`OUTPUT_DIRECTORY = build`, `HTML_OUTPUT = doxygen`), sets `EXTRACT_ALL = NO`, enables `WARN_IF_UNDOCUMENTED = YES`, `WARN_IF_DOC_ERROR = YES`, `WARN_IF_INCOMPLETE_DOC = YES`, `WARN_NO_PARAMDOC = YES`, and enforces `WARN_AS_ERROR = YES`.
- **`.clang-format`:** Follows Google-derived C++20 style aligned with existing files (4-space indentation, no tabs, 100-column limit, left-aligned pointers/references, attached braces, case-sensitive include sorting, `ReflowComments: false`, `BinPackParameters: false`, `BinPackArguments: false`).
- **`.clang-tidy`:** Enables high-signal bug, performance, modernization, and narrowing checks (`bugprone-*` excluding `bugprone-easily-swappable-parameters`, `performance-*`, `readability-redundant-*`, `modernize-use-nullptr`, `modernize-use-override`, `cppcoreguidelines-narrowing-conversions`) with `WarningsAsErrors: '*'` scoped to repository headers (`core/include`, `models`, `tests`, and `benchmarks`).
- **CI `format-lint` job:** Runs `git diff --check` and `clang-format --dry-run --Werror` scoped to added or modified `.hpp`/`.cpp` hunk lines in each PR (or `HEAD~1..HEAD` on pushes to `main`), preventing regressions without requiring mass reformatting of untouched legacy files.

## 5. Verification Plan (Spec-TDD)
- **Red -> Green CMake Parity:** Confirm Eigen `3.4.0` (`-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON`) fails strict `-Werror` before adding system-include propagation, then passes cleanly with zero project warnings after updating `CMakeLists.txt`.
- **Quality Gate Matrix:** Verify `Release` (with and without `-DAI_ENABLE_NATIVE_ARCH=ON`, `-DAI_ENABLE_OPENMP=ON`, and `-DAI_BUILD_BENCHMARKS=ON`), `Debug`, `-DAI_BUILD_MODELS=OFF`, strict warnings (`0` warnings), `doxygen Doxyfile` (`0` warnings), and `clang-tidy` sanity.
- **MNIST Baseline Benchmark:** Measure 1-epoch MNIST (`dropout=0.0`, `batch_size=64`, fixed seed) comparing `AI_ENABLE_NATIVE_ARCH=OFF` vs `AI_ENABLE_NATIVE_ARCH=ON` and `AI_ENABLE_OPENMP=ON`, documenting measured wall-clock throughput and OpenMP thread-overhead behavior objectively.
