# Feature: CNN Primitives, Pooling, Residual Blocks, and CIFAR-10 Image Pipeline

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/spatial.hpp`, `core/include/ai/conv2d.hpp`, `core/include/ai/pooling.hpp`, `core/include/ai/blocks.hpp`, `core/include/ai/cifar10.hpp`, `core/include/ai/transforms.hpp`
- **Target Sources:** `core/src/conv2d.cpp`, `core/src/pooling.cpp`, `core/src/blocks.cpp`, `core/src/cifar10.cpp`, `core/src/transforms.cpp`, `benchmarks/main.cpp`
- **Target Tests:** `tests/test_conv2d.cpp`, `tests/test_pooling.cpp`, `tests/test_blocks.cpp`, `tests/test_cifar10.cpp`, `tests/test_transforms.cpp`

## 1. Overview & Scope
This specification defines the reusable, dataset-agnostic convolutional primitives, spatial pooling and flatten layers, residual building block, CIFAR-10 binary loader, and deterministic image transform pipeline in `ai_core` (namespace `ai`). All spatial operators strictly follow the contiguous Row-Major `NCHW` tensor convention `(B, C, H, W)`.

- **In scope (`core/` and `benchmarks/`):**
  - `ai::Size2D`: lightweight shared spatial pair `(h, w)` eliminating duplicated parameter-swap errors across convolution, pooling, and cropping operators without coupling their headers.
  - `ai::Conv2D`: 2D convolution supporting arbitrary `kernel_size`, `stride`, `padding`, `dilation`, optional bias, `He`/`Xavier` initialization with explicit RNG seed, chunked/per-sample reusable `im2col`/`col2im` workspace, `1x1` direct-GEMM fast-path, OpenMP sample-level parallelism under `AI_ENABLE_OPENMP`, and `NoGradGuard` compliance.
  - `ai::MaxPool2D`, `ai::AvgPool2D`, `ai::AdaptiveAvgPool2D`, and `ai::Flatten`: spatial downsampling and zero-copy reshape layers.
  - `ai::ResidualBlock`: `Conv -> BN -> Act -> Conv -> BN + Skip` block with automatic `1x1` projection + `BatchNorm2D` when channel counts differ or `stride != 1`.
  - `ai::CIFAR10Loader`: portable binary loader for CIFAR-10 `3073`-byte records yielding `ai::TensorDataset` with `(N, 3, 32, 32)` `NCHW` inputs.
  - `ai::ImageTransform`, `ai::Normalize`, `ai::RandomHorizontalFlip`, `ai::RandomCrop`, and `ai::ImageDataset`: composable transform pipeline driven by a single explicit `std::mt19937` seed.
  - `Conv2D` micro-benchmarks in `ai_bench` (`benchmarks/main.cpp`) comparing `1x1` fast-path against direct `ai::detail::conv2d_forward_im2col` / `conv2d_backward_im2col` (same FLOPs without dilation workarounds) and `3x3` `im2col`.
- **Out of scope:**
  - Full CNN model architectures and training loops under `models/02_cnn/`.
  - Grouped/depthwise convolution, transposed convolution, dilated pooling, NHWC layout, PNG/JPEG decoding, or multi-threaded dataset prefetching.
  - Changes to `ai::Tensor`, `ai::Module`, `ai::Dataset`, `ai::DataLoader`, or `ai::io` checkpoint format (`BatchNorm2D` integrates via existing `buffers()`/`named_buffers()`).

## 2. Public API & Contracts
Namespace: `ai`

### 2.1 Shared Spatial Extent (`core/include/ai/spatial.hpp`)
- **`struct Size2D`:**
  - Public fields: `Eigen::Index h{1}` and `Eigen::Index w{1}`.
  - Constructors: defaulted default constructor, non-explicit single-value `constexpr Size2D(Eigen::Index hw)` assigning both `h` and `w`, and `constexpr Size2D(Eigen::Index height, Eigen::Index width)`.
  - Defaulted equality comparison (`operator==`).
  - Rationale: matches `Linear` and `DataLoader` signed-index validation so negative arguments are caught at runtime via `std::invalid_argument` instead of wrapping to `SIZE_MAX`.

### 2.2 2D Convolution (`core/include/ai/conv2d.hpp`)
- **`struct Conv2DOptions`:**
  - Public fields with defaults: `Size2D stride{1}`, `Size2D padding{0}`, `Size2D dilation{1}`, and `bool use_bias{true}`.
  - Enables concise C++20 designated initializers (e.g., setting `padding = 1` or `stride = 2` without spelling unrelated intermediate arguments) while keeping `init_strategy` and `seed` explicitly required on `Conv2D`.
- **`class Conv2D : public Module`:**
  - Constructor: `Conv2D(Eigen::Index in_channels, Eigen::Index out_channels, Size2D kernel_size, InitStrategy init_strategy, std::uint32_t seed, const Conv2DOptions& options = {})`. Mirrors `Linear`'s convention where `init_strategy` and explicit `seed` are mandatory (no silent default seed). Passed by const reference to avoid unnecessary stack copies of the multi-field struct.
  - Lifecycle: inherits non-copyable, non-movable semantics from `ai::Module`, preserving stable `Parameter*` addresses.
  - Overridden `Module` interface:
    - `forward(const Tensor& input) -> Tensor`: validates rank 4, non-empty, `C_in == in_channels()`, and overflow-checked output spatial dimensions `>= 1`. Caches contiguous input only when `is_grad_enabled()` is `true`; otherwise uses a temporary contiguous copy only if input is non-contiguous and leaves `cached_input_` empty. Uses the `1x1` direct-GEMM fast-path when `is_1x1_fast_path()` holds; otherwise delegates to `ai::detail::conv2d_forward_im2col` using a reusable per-thread workspace.
    - `backward(const Tensor& grad_output) -> Tensor`: validates prior grad-enabled `forward()`, exact `grad_output` shape, and atomically validates `weight_` and (if enabled) `bias_` parameter invariants before mutating gradients. Accumulates `weight_.grad` and `bias_.grad` additively across repeated calls. Uses direct GEMM on the `1x1` fast-path; otherwise delegates to `ai::detail::conv2d_backward_im2col`.
    - `parameters() -> std::vector<Parameter*>`: `{&weight_, &bias_}` when `has_bias()`, else `{&weight_}`.
    - `named_parameters() -> std::vector<NamedParameter>`: `{{"weight", &weight_}, {"bias", &bias_}}` when `has_bias()`, else `{{"weight", &weight_}}`.
  - Const inspection getters (`const noexcept`): `in_channels()`, `out_channels()`, `kernel_size()`, `stride()`, `padding()`, `dilation()`, `has_bias()`, `is_1x1_fast_path()`, `weight()`, `bias()`.
  - `is_1x1_fast_path()` returns `true` if and only if `kernel_size == {1, 1}`, `stride == {1, 1}`, `padding == {0, 0}`, and `dilation == {1, 1}`.
  - Internal `ai::detail` seam (documented for Doxygen, excluded from `Conv2D`'s public methods):
    - `struct Conv2DBackwardWorkspace`: owns reusable contiguous 64-byte-aligned scratch buffers for per-thread `dW` (`Tensor dw_scratch`) and `db` (`std::vector<double, AlignedAllocator<double, kTensorAlignment>> db_scratch`) gradient accumulation, resized monotonically only when capacity grows and zero-filled before each accumulation pass.
    - `ai::detail::conv2d_forward_im2col(input, weight, bias_ptr, stride, padding, dilation, workspace) -> Tensor`
    - `ai::detail::conv2d_backward_im2col(grad_output, input, weight, weight_grad, bias_grad_ptr, stride, padding, dilation, workspace, grad_workspace = nullptr) -> Tensor`
    - Shared directly by `Conv2D`'s general path, unit parity tests, and `ai_bench` so `1x1` fast-path vs `im2col` verification never relies on dilation workarounds.

### 2.3 Pooling & Flatten (`core/include/ai/pooling.hpp`)
- **`class MaxPool2D final : public Module`:**
  - Constructor: `MaxPool2D(Size2D kernel_size, std::optional<Size2D> stride = std::nullopt, Size2D padding = 0)`. When `stride` is `std::nullopt`, `stride` defaults to `kernel_size`.
  - Enforces `kernel_size.{h,w} > 0`, `stride.{h,w} > 0`, and `0 <= padding.{h,w} <= kernel_size.{h,w} / 2` (ensuring every output window contains at least one valid input element).
  - Caches compact `std::int32_t` flat plane indices (`ih * W + iw`) in an internal `IntTensor` (`argmax_indices_`) together with `cached_input_shape_` and `cached_output_shape_` when `is_grad_enabled()`. Backward scatters `dY` into zero-initialized `dX` in O(1) per output element with additive accumulation (`+=`).
  - Const getters (`const noexcept`): `kernel_size()`, `stride()`, `padding()`.
- **`class AvgPool2D final : public Module`:**
  - Constructor: `AvgPool2D(Size2D kernel_size, std::optional<Size2D> stride = std::nullopt, Size2D padding = 0, bool count_include_pad = true)`. When `stride` is `std::nullopt`, `stride` defaults to `kernel_size`.
  - Same `kernel_size`, `stride`, and `padding <= kernel_size / 2` validation as `MaxPool2D`.
  - Accumulates window sums in `double` during `forward` and scales distributed gradients in `double` during `backward`. Caches only input and output shapes when `is_grad_enabled()`.
  - Const getters (`const noexcept`): `kernel_size()`, `stride()`, `padding()`, `count_include_pad()`.
- **`class AdaptiveAvgPool2D final : public Module`:**
  - Constructor: `explicit AdaptiveAvgPool2D(Size2D output_size)` requiring `output_size.h > 0 && output_size.w > 0`.
  - Uses deterministic integer bin boundaries covering both downsampling, `(1, 1)` global average pooling (dedicated mean fast-path), and upsampling (`output_size > input_size`).
  - Accumulates bin sums in `double` during `forward` and distributes gradients in `double` during `backward`. Caches only input and output shapes when `is_grad_enabled()`.
  - Const getter (`const noexcept`): `output_size()`.
- **`class Flatten final : public Module`:**
  - Default constructor `Flatten()`; collapses all axes after the batch axis (`(d_0, d_1, ..., d_{k-1}) -> (d_0, prod_{i>=1} d_i)` for any rank `>= 2`).
  - `forward` returns `input.reshape(output_shape)`, which is an O(1) zero-copy view sharing storage when `input.is_contiguous()` and safely materializes otherwise.
  - `backward` returns `grad_output.reshape(cached_input_shape_)`, also zero-copy when `grad_output.is_contiguous()`.
  - Note: because `Flatten` returns a view sharing `input`'s storage on contiguous inputs, callers must not mutate the returned tensor in place if the original input is still referenced elsewhere.

### 2.4 Residual Block (`core/include/ai/blocks.hpp`)
- **`class ResidualBlock final : public Module`:**
  - Constructor: `ResidualBlock(Eigen::Index in_channels, Eigen::Index out_channels, std::uint32_t seed, Eigen::Index stride = 1, ActivationType activation = ActivationType::ReLU, float bn_eps = 1e-5f, float bn_momentum = 0.1f)`.
  - Topology: `conv1 (3x3, stride=stride, pad=1, no bias) -> bn1 -> act1 -> conv2 (3x3, stride=1, pad=1, no bias) -> bn2`, summed element-wise with skip branch (identity if `in_channels == out_channels && stride == 1`, otherwise `downsample_conv (1x1, stride=stride, pad=0, no bias) -> downsample_bn`). No final activation is applied after the skip addition.
  - Weight initialization uses `recommended_init(activation)` for every `Conv2D` child; distinct child seeds are derived once from a local `std::mt19937(seed)` via a private delegating constructor.
  - Residual addition accumulates in place onto the uniquely owned `main_out` (`forward`) and `d_main` (`backward`) tensors without allocating separate zero-filled outputs.
  - Exposes deduplicated `parameters()`, `buffers()`, `named_parameters()`, and `named_buffers()` using dotted prefixes: `conv1.*`, `bn1.*`, `conv2.*`, `bn2.*`, and (when projected) `downsample.conv.*` and `downsample.bn.*`.
  - `set_training(bool)` propagates to `Module::set_training` and every owned child module.
  - Const getters (`const noexcept`): `in_channels()`, `out_channels()`, `stride()`, `has_projection()`.

### 2.5 CIFAR-10 Binary Loader (`core/include/ai/cifar10.hpp`)
- **`class CIFAR10Loader` (non-instantiable static utility, default constructor deleted):**
  - Constants: `kChannels = 3`, `kHeight = 32`, `kWidth = 32`, `kImageBytes = 3072`, `kRecordBytes = 3073`, `kNumClasses = 10`.
  - `load_batch(batch_path, normalize = true, max_samples = std::nullopt) -> TensorDataset`: reads a single CIFAR-10 binary batch file (`data_batch_*.bin` or `test_batch.bin`).
  - `load_batches(batch_paths, normalize = true, max_samples = std::nullopt) -> TensorDataset`: validates metadata and byte sizes sequentially (without keeping all file streams open simultaneously), allocates write-only output buffers via `Tensor::uninitialized` and `IntTensor::uninitialized`, then opens, reads, validates, and closes each batch file one at a time; `max_samples`, when present, caps total returned samples after full integrity verification of every listed file.
  - `load_train(dataset_dir, normalize = true, max_samples = std::nullopt) -> TensorDataset`: loads `data_batch_1.bin` through `data_batch_5.bin` from `dataset_dir`.
  - `load_test(dataset_dir, normalize = true, max_samples = std::nullopt) -> TensorDataset`: loads `test_batch.bin` from `dataset_dir`.

### 2.6 Image Transforms & Dataset (`core/include/ai/transforms.hpp`)
- **`class ImageTransform` (abstract base):**
  - Non-copyable, non-movable, virtual destructor.
  - `output_shape(const TensorShape& batch_shape) const -> TensorShape`: default returns `batch_shape`; overridden by shape-changing transforms (`RandomCrop`).
  - `apply(Tensor& images, std::mt19937& rng) const = 0`: mutates a contiguous `NCHW` batch `(B, C, H, W)` in place using the caller-owned PRNG.
- **`class Normalize final : public ImageTransform`:**
  - Constructor: `Normalize(std::vector<float> mean, std::vector<float> std)` requiring non-empty equal-length vectors, finite `mean`, and finite strictly positive `std`.
  - Applies per-channel standardization vectorized across each `(b, c)` plane; leaves `rng` untouched.
- **`class RandomHorizontalFlip final : public ImageTransform`:**
  - Constructor: `explicit RandomHorizontalFlip(float p = 0.5f)` requiring finite `p` in `[0.0f, 1.0f]`.
  - Independently flips each sample horizontally across columns with probability `p`; `p == 0.0f` never draws and never flips, `p == 1.0f` flips every sample without drawing.
- **`class RandomCrop final : public ImageTransform`:**
  - Constructor: `RandomCrop(Size2D crop_size, Size2D padding = 0, float pad_value = 0.0f)` requiring positive `crop_size`, non-negative `padding`, and finite `pad_value`.
  - Overrides `output_shape` to return `(B, C, crop_size.h, crop_size.w)`.
  - For each sample, draws `(top, left)` uniformly over valid crop origins inside the padded frame `(H + 2 * pad_h, W + 2 * pad_w)`. Uses row-level `std::memcpy` for in-bounds segments and `std::fill_n` for padded borders; acts as a no-op when `padding == {0, 0}` and `crop_size == {H, W}`.
- **`class ImageDataset final : public Dataset`:**
  - Constructor: `ImageDataset(const Dataset& base, std::vector<std::unique_ptr<ImageTransform>> transforms, std::uint32_t seed)`.
  - Rvalue constructors accepting `const Dataset&&` or `Dataset&&` are deleted (matching `DataLoader`) to forbid dangling temporary references.
  - Non-copyable and non-movable; owns the ordered transform list and a single `mutable std::mt19937 rng_` seeded explicitly with `seed` (single-threaded sequential determinism consistent with `Dataset`'s `const` batch interface).
  - Precomputes `sample_shape_` and `feature_dim_` by chaining `transform->output_shape(...)` over `base.sample_shape()`, keeping metadata truthful under `RandomCrop`.
  - `get_batch` / `get_batch_into` gather from `base_` into the destination `Batch` and apply every transform in order without mutating `base_`.

## 3. Tensor / Matrix Shapes & Memory Layout
- **Layout:** strictly contiguous Row-Major `NCHW` for all 4D activations and gradients; `Conv2D` weights use `(C_out, C_in, K_h, K_w)` viewed O(1) as `(C_out, C_in * K_h * K_w)` Row-Major.
- **Conv2D shapes:**
  - Input `X`: `(B, C_in, H, W)`.
  - Output `Y`: `(B, C_out, H_out, W_out)`.
  - `weight_`: `(C_out, C_in, K_h, K_w)`; `bias_`: `(C_out)` when enabled, else empty.
  - Workspace (`im2col` / `col2im`): strictly `O(num_threads * K * S)` floats where `K = C_in * K_h * K_w` and `S = H_out * W_out`, backed by 64-byte-aligned `Tensor` storage resized in place and reused across calls. Full `(B * S, K)` batch expansion is strictly prohibited.
  - Backward gradient workspace: `Conv2D` persists a `detail::Conv2DBackwardWorkspace` holding contiguous 64-byte-aligned per-thread `dW` and `db` slices (padded to 64-byte cache-line stride when `num_threads > 1` to avoid false sharing), eliminating per-call heap allocations in `backward()` while preserving deterministic thread-index reduction order.
  - Write-only outputs: `output` in both `1x1` and `im2col` forward passes and `grad_input` in `1x1` backward are allocated with `Tensor::uninitialized` because Eigen's `.noalias() =` overwrites the full buffer before reading. `grad_input` in `im2col` backward remains zero-initialized because `col2im_sample` accumulates via `+=`.
  - Under `NoGradGuard`, `cached_input_` is never populated (remains empty), `grad_workspace_` is untouched, and `im2col` workspace is kept transient (not retained permanently if not previously allocated for training).
- **Pooling shapes:**
  - Input `X`: `(B, C, H, W)`; Output `Y`: `(B, C, H_out, W_out)`.
  - `MaxPool2D::argmax_indices_`: `IntTensor` of shape `(B, C, H_out, W_out)` storing compact `std::int32_t` plane offsets in `[0, H * W - 1]`.
- **Flatten shapes:** `(d_0, d_1, ..., d_{k-1})` -> `(d_0, prod_{i>=1} d_i)` sharing storage on contiguous tensors.
- **ResidualBlock shapes:**
  - Input `X`: `(B, C_in, H, W)`; Output `Y`: `(B, C_out, H_out, W_out)` with `H_out = (H - 1) / stride + 1` and `W_out = (W - 1) / stride + 1` (identical across `3x3 pad=1` and `1x1 pad=0` for all `H, W >= 1` and `stride >= 1`).
- **CIFAR-10 shapes:** `inputs` `(N_out, 3, 32, 32)` `float32`, `targets` `(N_out)` `int32` in `[0, 9]`.
- **Ownership & lifetimes:** all modules own their parameters, buffers, caches, and workspace by value; `ImageDataset` holds a non-owning `const Dataset&` that must outlive it.

## 4. Mathematical Formulation & Numerical Invariants
- **Conv2D output dimensions:**
  - Effective kernel: $K_{h,\text{eff}} = d_h (K_h - 1) + 1$, $K_{w,\text{eff}} = d_w (K_w - 1) + 1$.
  - Output extents: $H_{\text{out}} = \lfloor (H + 2 p_h - K_{h,\text{eff}}) / s_h \rfloor + 1$, $W_{\text{out}} = \lfloor (W + 2 p_w - K_{w,\text{eff}}) / s_w \rfloor + 1$.
- **Conv2D forward (per sample `b`):**
  - `1x1` fast-path: $Y_b = W_{\text{mat}} X_b$ (with $W_{\text{mat}} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$, $X_b \in \mathbb{R}^{C_{\text{in}} \times (H W)}$), then vectorized column-wise bias addition `out_mat.colwise() += b_vec` if enabled.
  - General path: build $C_b = \text{im2col}(X_b) \in \mathbb{R}^{K \times S}$ (zero-filled for out-of-bounds padded positions), compute $Y_b = W_{\text{mat}} C_b$ via `.noalias()`, then vectorized column-wise bias addition `out_mat.colwise() += b_vec` if enabled.
- **Conv2D backward (per sample `b`):**
  - Bias gradient (if enabled): accumulate $\sum_{b, h, w} dY_{b, c, h, w}$ in `double` across the batch before adding once to `bias_.grad[c]`.
  - Weight gradient: accumulate $\sum_b dY_b C_b^T$ (or $\sum_b dY_b X_b^T$ on `1x1` fast-path) without data races under OpenMP using thread-local accumulators reduced deterministically in thread-index order after the parallel loop.
  - Input gradient: on `1x1` fast-path, $dX_b = W_{\text{mat}}^T dY_b$; on general path, $dC_b = W_{\text{mat}}^T dY_b$ and $dX_b = \text{col2im}(dC_b)$ accumulated additively (`+=`) into zero-initialized $dX_b$.
  - Repeated `backward()` calls without `zero_grad()` additively accumulate `weight_.grad` and `bias_.grad`.
- **Conv2D initialization & RNG:**
  - `fan_in = C_in * K_h * K_w`, `fan_out = C_out * K_h * K_w`.
  - `InitStrategy::He`: normal distribution with mean `0` and stddev $\sqrt{2 / \text{fan\_in}}$.
  - `InitStrategy::Xavier`: normal distribution with mean `0` and stddev $\sqrt{2 / (\text{fan\_in} + \text{fan\_out})}$.
  - Bias initialized to `0.0f`. Driven strictly by `std::mt19937(seed)` in deterministic Row-Major traversal order.
- **MaxPool2D:**
  - Window intersection: $[ih_0, ih_1) = [\max(0, oh \cdot s_h - p_h), \min(H, oh \cdot s_h - p_h + K_h))$ and symmetrically for width.
  - Forward picks the maximum over valid in-bounds pixels using strict `>` in Row-Major scan order (first maximum wins ties deterministically).
  - Backward scatters $dX_{b, c}[\text{argmax}_{b, c, p}] \mathrel{+}= dY_{b, c, p}$ in O(1) per output element.
- **AvgPool2D:**
  - Forward sums valid in-bounds pixels in `double` and divides by $K_h K_w$ when `count_include_pad` is `true`, or by $(ih_1 - ih_0)(iw_1 - iw_0)$ when `false`.
  - Backward adds $dY_{b, c, oh, ow} / \text{divisor}$ (computed in `double`) to every valid pixel in the window.
- **AdaptiveAvgPool2D:**
  - Bin bounds: $ih_0 = \lfloor oh \cdot H / H_{\text{out}} \rfloor$, $ih_1 = \lceil (oh + 1) \cdot H / H_{\text{out}} \rceil$ (overflow-safe integer division), and symmetrically for width.
  - Forward averages each bin in `double`; backward adds $dY / ((ih_1 - ih_0)(iw_1 - iw_0))$ to every element in the bin. Global `(1, 1)` pooling reduces directly over the full `(H, W)` plane.
- **ResidualBlock:**
  - Forward: $Y = \text{main}(X) + \text{skip}(X)$.
  - Backward: $dX = \text{main.backward}(dY) + \text{skip.backward}(dY)$.
- **CIFAR-10 scaling & layout:**
  - Record layout: byte `0` is class label (`0..9`), bytes `1..1024` are Red plane row-major, `1025..2048` Green plane, `2049..3072` Blue plane (already `CHW` planar).
  - When `normalize == true`, scales each byte by `1.0f / 255.0f` into `[0.0f, 1.0f]`; otherwise casts to `[0.0f, 255.0f]`.
- **Complexity summary:**
  - `Conv2D`: `O(B * C_out * K * S)` FLOPs, `O(num_threads * K * S)` workspace memory.
  - `MaxPool2D`: forward `O(B * C * H_out * W_out * K_h * K_w)`, backward `O(B * C * H_out * W_out)`.
  - `AvgPool2D` / `AdaptiveAvgPool2D`: forward and backward `O(B * C * sum_windows)`.
  - `Flatten`: `O(1)` view when contiguous.
- **Eigen 3.4.0 & strict warnings:** uses only Eigen 3.4.0 `Eigen::Map`, `noalias()`, and `Array`/`Matrix` expressions; zero implicit narrowing/sign conversions, zero old-style casts, zero double-promotion warnings.

## 5. Error Handling & Edge Cases
- **Conv2D:**
  - Constructor throws `std::invalid_argument` if `in_channels <= 0`, `out_channels <= 0`, `kernel_size.{h,w} <= 0`, `stride.{h,w} <= 0`, `padding.{h,w} < 0`, `dilation.{h,w} <= 0`, invalid `InitStrategy`, or shape/fan-in arithmetic overflow.
  - `forward` throws `std::invalid_argument` if empty, `rank != 4`, `dim(1) != in_channels`, `H + 2 * pad_h < K_h_eff` (or width), or spatial output calculation overflows.
  - `backward` throws `std::logic_error` if called before grad-enabled `forward()` (including after `NoGradGuard`), or if `weight_` / `bias_` invariants fail (checked atomically before mutating any gradient); throws `std::invalid_argument` if `grad_output.shape()` mismatches forward output shape.
- **Pooling:**
  - `MaxPool2D` / `AvgPool2D` throw `std::invalid_argument` if `kernel_size <= 0`, `stride <= 0`, `padding < 0`, or `padding > kernel_size / 2`; `forward` throws `std::invalid_argument` if empty, `rank != 4`, or padded spatial extent is smaller than kernel; `MaxPool2D::forward` throws `std::overflow_error` if `H * W > INT32_MAX` when grad is enabled.
  - `AdaptiveAvgPool2D` throws `std::invalid_argument` if `output_size <= 0`, or if `forward` input is empty or `rank != 4`.
  - `backward` throws `std::logic_error` before grad-enabled `forward()`, and `std::invalid_argument` on mismatched `grad_output` shape.
- **Flatten:**
  - `forward` throws `std::invalid_argument` if empty or `rank < 2`.
  - `backward` throws `std::logic_error` before grad-enabled `forward()`, and `std::invalid_argument` on mismatched `grad_output` shape.
- **ResidualBlock:**
  - Constructor throws `std::invalid_argument` if `in_channels <= 0`, `out_channels <= 0`, `stride <= 0`, invalid `ActivationType`, or invalid `BatchNorm2D` parameters.
  - Propagates `Conv2D`/`BatchNorm2D` runtime shape validation (e.g., `B * H * W == 1` in training mode throws `std::invalid_argument`).
- **CIFAR10Loader:**
  - Throws `std::invalid_argument` if `max_samples <= 0` or `batch_paths` is empty.
  - Throws `std::runtime_error` (with path and reason) if a file does not exist, is not a regular file (rejecting directories, FIFOs, devices), cannot be opened, is empty, has byte size not divisible by `3073`, changes size while reading, overflows allocation bounds, or contains any label byte `>= 10`. Full file integrity is verified even when `max_samples` is smaller than record count.
- **Transforms & ImageDataset:**
  - `Normalize`: throws `std::invalid_argument` on empty, mismatched lengths, non-finite `mean`, or non-finite / `<= 0` `std`.
  - `RandomHorizontalFlip`: throws `std::invalid_argument` on non-finite `p`, `p < 0`, or `p > 1`.
  - `RandomCrop`: throws `std::invalid_argument` on non-positive `crop_size`, negative `padding`, non-finite `pad_value`, or padded input smaller than `crop_size`.
  - All transforms throw `std::invalid_argument` if input is empty, non-contiguous, `rank != 4`, or channel mismatch (`Normalize`).
  - `ImageDataset`: throws `std::invalid_argument` if `base.size() <= 0`, `base.sample_shape().rank() != 3`, or any transform pointer is `nullptr`; rejects rvalue `Dataset` temporaries at compile time.

## 6. Verification Plan (Spec-TDD)
- **Unit & gradient tests (Red -> Green, registered in `tests/CMakeLists.txt`):**
  - `tests/test_conv2d.cpp`: shape math (`3x3`, rectangular kernels, stride, padding, dilation), `Size2D` square and rectangular construction, `Conv2DOptions` designated initializers, RNG determinism and `He`/`Xavier` variance sanity, exact `1x1` fast-path vs `ai::detail::conv2d_forward_im2col` / `conv2d_backward_im2col` forward/backward/parameter-grad parity, bias and no-bias modes, gradient accumulation and `zero_grad()`, non-contiguous inputs, `NoGradGuard` leaving `cached_input_` empty, workspace capacity reuse, atomic parameter-invariant failure, and central finite-difference checks (`tests/grad_check.hpp`) on `X`, `W`, and `b` for `3x3` (with padding/stride/dilation) and `1x1` (with and without bias).
  - `tests/test_pooling.cpp`: `MaxPool2D` tie-breaking, overlapping windows (`stride < kernel`), `AvgPool2D` with `count_include_pad = true/false`, `AdaptiveAvgPool2D` for `(1, 1)`, downsampling, non-divisible sizes, and upsampling, `Flatten` zero-copy `data()` pointer equality on contiguous tensors vs materialization on permuted tensors, `NoGradGuard` behavior, error paths, and central finite-difference checks for `MaxPool2D` (tie-free inputs with minimum gap `> 2 * eps`), `AvgPool2D` (both pad modes), and `AdaptiveAvgPool2D`.
  - `tests/test_blocks.cpp`: `ResidualBlock` identity path (no projection params/buffers) and `1x1` projection path (`in_channels != out_channels` and `stride = 2`), `named_parameters()`/`named_buffers()` dotted hierarchy, `set_training()` propagation, `NoGradGuard`, AICP checkpoint round-trip, and central finite-difference checks on `X` and parameters for both identity and projected stride-2 blocks.
  - `tests/test_cifar10.cpp`: RAII temp directory with synthetic `3073`-byte binary batch files; verifies planar RGB `NCHW` ordering, `[0, 1]` and `[0, 255]` scaling, `max_samples`, `load_train` (`1..5`), `load_test`, `load_batches`, `DataLoader` composition, and all corrupt/truncated/trailing-byte/invalid-label/non-regular-file errors.
  - `tests/test_transforms.cpp`: `Normalize` exact values and invariance to RNG, `RandomHorizontalFlip` (`p = 0`, `p = 0.5`, `p = 1`), `RandomCrop` (with/without padding, custom `pad_value`, no-op fast-path, `sample_shape()` update in `ImageDataset`), exact reproducibility for identical seeds, divergence across distinct seeds, non-mutation of base `TensorDataset`, and error paths (plus compile-time rvalue `static_assert`).
- **Benchmark (`benchmarks/main.cpp`):**
  - Add `Conv2D` forward/backward median timings for `3x3` (`B=32, C=32->64, 16x16, pad=1`), and `1x1` fast-path vs `ai::detail::conv2d_forward_im2col` / `conv2d_backward_im2col` at both `(B=32, C=64->128, 16x16)` and `(B=16, C=64->16, 56x56)`, empirically confirming `1x1` fast-path outperforms `im2col`.
- **Quality gate:**
  - Debug strict `-Werror`, Release `-DAI_ENABLE_NATIVE_ARCH=ON`, core-only `-DAI_BUILD_MODELS=OFF`, `doxygen Doxyfile` (0 warnings), `clang-format` on changed lines, and 100% `ctest --output-on-failure`.
