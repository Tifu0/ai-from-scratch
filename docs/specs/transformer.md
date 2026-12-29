# Feature: Transformer Primitives (Norms, Positional Encoding, MHA/GQA, SwiGLU, Pre-Norm Blocks)

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/normalization.hpp`, `core/include/ai/positional.hpp`, `core/include/ai/mha.hpp`, `core/include/ai/transformer.hpp`
- **Target Sources:** `core/src/normalization.cpp`, `core/src/positional.cpp`, `core/src/mha.cpp`, `core/src/transformer.cpp`, `core/src/transformer_common.hpp`
- **Target Tests:** `tests/test_layer_rms_norm.cpp`, `tests/test_positional.cpp`, `tests/test_mha.cpp`, `tests/test_transformer.cpp`
- **Target Benchmarks:** `benchmarks/main.cpp` (`ai_bench`)

## 1. Overview & Scope
This feature adds the reusable Transformer building blocks in `ai_core` designed directly as the core engine for the Stage 5 Mini-LLM while also supporting encoder and encoder-decoder stacks.

- **In scope (`core/`):**
  - Last-dimension normalizations: `ai::LayerNorm` (optional affine `gamma`/`beta`) and `ai::RMSNorm` (optional `gamma` only), appended to `core/include/ai/normalization.hpp` without modifying `ai::BatchNorm2D`.
  - Positional encodings: `ai::SinusoidalPositionalEncoding` (precomputed table with O(1) slicing and `position_offset`) and `ai::RotaryPositionalEmbedding` (**RoPE**, pairwise `(2i, 2i + 1)` rotation over `(B, H, T, d_k)` with precomputed `cos`/`sin` tables, explicit `position_offset`, and stateless inverse-rotation backward).
  - Attention: `ai::ScaledDotProductAttention` (scale `1/sqrt(d_k)`, causal masking, padding masking with strict mask isolation, native Grouped-Query Attention without duplicating `K`/`V`, and attention `Dropout` honoring `NoGradGuard`) and `ai::MultiHeadAttention` (fused QKV projection for self-attention, separate Q/K/V projections for cross-attention, optional GQA where `n_kv_heads` divides `n_heads`, optional owned RoPE, OpenMP head parallelism, and `position_offset` seam used by `KVCache` incremental decoding).
  - FFN and Pre-Norm blocks: `ai::FeedForward` (GELU), `ai::SwiGLU` (reusing `ai::SiLU`), `ai::TransformerEncoderBlock`, and `ai::TransformerDecoderBlock` (strictly Pre-Norm, configurable `LayerNorm` vs `RMSNorm`, `GELU` vs `SwiGLU`, optional RoPE, optional cross-attention disabled by default for decoder-only LLMs).
  - Benchmarks in `ai_bench` for `MultiHeadAttention` (MHA and GQA) and `TransformerDecoderBlock` (forward and backward).
- **Out of scope:**
  - `KVCache` runtime storage and incremental decode loops (provided separately in `core/include/ai/kv_cache.hpp` and specified in `llm_primitives.md`).
  - Tokenizers, language-model heads, weight tying, FlashAttention tiling, mixed precision, Post-Norm blocks, `GroupNorm`, or `InstanceNorm`.
  - Dataset-specific logic inside `core/`.

## 2. Public API & Contracts
Namespace: `ai`. All public symbols require complete Doxygen documentation (`@brief`, `@param`, `@return`, `@throws`). All layer and attention classes are non-copyable and non-movable to preserve stable `Parameter*` and buffer addresses.

### 2.1 Normalization (`core/include/ai/normalization.hpp`)
- **`class LayerNorm final : public Module`**
  - Constructor: `(Eigen::Index normalized_dim, float eps = 1e-5f, bool use_affine = true)`. Validates `normalized_dim > 0` and finite `eps > 0.0f`. Initializes `gamma_` to `1.0f` and `beta_` to `0.0f` of shape `(normalized_dim)` when `use_affine` is `true`, otherwise leaves both as empty rank-0 `Parameter` instances.
  - `forward(const Tensor& input) -> Tensor`: normalizes along the last axis `D` over a contiguous `(N_leading, D)` view. Updates backward cache only when `is_grad_enabled()` is `true`.
  - `backward(const Tensor& grad_output) -> Tensor`: computes analytical `dX` and additively accumulates `gamma_.grad` and `beta_.grad` (when affine) using `double`-precision reductions and reusable scratch vectors.
  - `parameters()` returns `{&gamma_, &beta_}` if affine else `{}`. `named_parameters()` returns `{{"gamma", &gamma_}, {"beta", &beta_}}` if affine else `{}`. `buffers()` and `named_buffers()` return `{}`.
  - Const getters (`const noexcept`): `normalized_dim()`, `eps()`, `has_affine()`, `gamma()`, `beta()`.
- **`class RMSNorm final : public Module`**
  - Constructor: `(Eigen::Index normalized_dim, float eps = 1e-6f, bool use_affine = true)`. Validates `normalized_dim > 0` and finite `eps > 0.0f`. Initializes `gamma_` to `1.0f` of shape `(normalized_dim)` when `use_affine` is `true`, otherwise empty. Has no `beta_` parameter.
  - `forward(const Tensor& input) -> Tensor` and `backward(const Tensor& grad_output) -> Tensor`: root-mean-square normalization along the last axis without mean centering or bias shift.
  - `parameters()` returns `{&gamma_}` if affine else `{}`. `named_parameters()` returns `{{"gamma", &gamma_}}` if affine else `{}`. `buffers()` and `named_buffers()` return `{}`.
  - Const getters (`const noexcept`): `normalized_dim()`, `eps()`, `has_affine()`, `gamma()`.

### 2.2 Positional Encoding (`core/include/ai/positional.hpp`)
Both classes precompute immutable trigonometric tables in `double` precision at construction and store them as `float` tensors. Because the tables are deterministic functions of constructor hyperparameters and never mutate during training, `buffers()` remains empty so checkpoints are not bloated with reproducible constants.

- **`class SinusoidalPositionalEncoding final : public Module`**
  - Constructor: `(Eigen::Index d_model, Eigen::Index max_len, float base = 10000.0f)`. Validates `d_model > 0`, `max_len > 0`, and finite `base > 1.0f`. Supports odd `d_model` cleanly by emitting `cos` only when `2k + 1 < d_model`.
  - `forward(const Tensor& input) -> Tensor` override: delegates to `forward(input, 0)`.
  - `forward(const Tensor& input, std::size_t position_offset) -> Tensor`: adds the O(1) table slice `[position_offset, position_offset + T)` broadcast across batch `B` to rank-3 `(B, T, d_model)` inputs. Records `cached_shape_` only when `is_grad_enabled()` is `true`.
  - `backward(const Tensor& grad_output) -> Tensor` override: validates cached shape and returns an isolated contiguous clone of `grad_output`.
  - Const getters (`const noexcept`): `d_model()`, `max_len()`, `base()`, `table()`.
- **`class RotaryPositionalEmbedding`** (standalone, non-copyable, non-movable)
  - Constructor: `(Eigen::Index head_dim, Eigen::Index max_seq_len, float base = 10000.0f)`. Validates `head_dim > 0`, `head_dim % 2 == 0`, `max_seq_len > 0`, and finite `base > 1.0f`. Precomputes `cos_table_` and `sin_table_` of shape `(max_seq_len, head_dim / 2)`.
  - `forward(const Tensor& x, std::size_t position_offset = 0) const -> Tensor`: applies pairwise `(2i, 2i + 1)` 2D rotation to rank-4 `(B, H, T, head_dim)` tensors using rows `[position_offset, position_offset + T)`. Pure `const` and stateless so one instance safely rotates both `Q` and `K` (including differing head counts in GQA or differing offsets during `KVCache` incremental decode).
  - `backward(const Tensor& grad_output, std::size_t position_offset = 0) const -> Tensor`: applies the exact inverse rotation (transpose of the orthogonal 2D rotation matrix) using the same `position_offset`. Pure `const` and stateless; requires no input activation cache.
  - Const getters (`const noexcept`): `head_dim()`, `max_seq_len()`, `base()`, `cos_table()`, `sin_table()`.

### 2.3 Attention (`core/include/ai/mha.hpp`)
- **Shared structs:**
  - `SDPAOutput`: `Tensor output` of shape `(B, H, T_q, d_v)` and `Tensor weights` of shape `(B, H, T_q, T_k)` (post-dropout weights actually applied to `V`, or empty when `need_weights == false`).
  - `SDPABackward`: `Tensor grad_query` `(B, H, T_q, d_k)`, `Tensor grad_key` `(B, H_kv, T_k, d_k)`, and `Tensor grad_value` `(B, H_kv, T_k, d_v)`.
  - `MHACrossBackward`: `Tensor grad_query` `(B, T_q, D)`, `Tensor grad_key` `(B, T_k, D)`, and `Tensor grad_value` `(B, T_k, D)`.
  - `MultiHeadAttentionConfig`: `embed_dim` (`Eigen::Index`), `n_heads` (`Eigen::Index`), `n_kv_heads` (`Eigen::Index`, default `0` meaning `n_heads`), `is_cross_attention` (`bool`, default `false`), `is_causal` (`bool`, default `false`), `attn_dropout` (`float`, default `0.0f`), `use_bias` (`bool`, default `false`), `use_rope` (`bool`, default `false`), `rope_max_seq_len` (`Eigen::Index`, default `0`), `rope_base` (`float`, default `10000.0f`), `seed` (`std::uint32_t`, default `0`).
- **`class ScaledDotProductAttention`** (standalone, non-copyable, non-movable)
  - Constructor: `(float attn_dropout = 0.0f, std::uint32_t seed = 0)`. Validates finite `attn_dropout` in `[0.0f, 1.0f)`. Owns an `ai::Dropout` applied only when `attn_dropout > 0.0f`, initialized in training mode.
  - `forward(const Tensor& query, const Tensor& key, const Tensor& value, bool is_causal = false, const std::optional<IntTensor>& key_padding_mask = std::nullopt, std::size_t query_position_offset = 0, bool need_weights = true) -> SDPAOutput`: validates rank-4 inputs, matching `B` and `d_k`, matching `(B, H_kv, T_k)` between `key` and `value`, divisibility `H % H_kv == 0`, optional `key_padding_mask` `(B, T_k)` with values strictly in `{0, 1}` (`1` = `<pad>`, `0` = valid), and when `is_causal` is `true`, validates `query_position_offset + T_q <= T_k` (overflow-safe) because `query_position_offset` expresses the position of `Q[0]` relative to `K[0]`. Scales by `1 / sqrt(d_k)`. Accepts rank-4 `query`, `key`, and `value` views whose inner `(T, d)` planes are contiguous (such as `KVCache` slices along `axis = 2` where `strides[1] = max_seq_len * d != T_k * d`) without calling `.contiguous()`. When `need_weights` is `false`, returns an empty `weights` tensor, avoids defensive `probs`/`weights` cloning during grad-enabled passes, and under `NoGradGuard` with inactive dropout fuses row-wise softmax and context accumulation using `O(T_k)` per-thread scratch without materializing `(B, H, T_q, T_k)`. Applies `attn_dropout_` serially outside the OpenMP head loop on the contiguous pre-dropout probability tensor when `is_training()` and `attn_dropout > 0.0f` for race-free, thread-count-invariant determinism. Updates caches (including `Dropout` mask) only when `is_grad_enabled()` is `true`; under `NoGradGuard`, leaves any active backward cache untouched.
  - `backward(const Tensor& grad_output) -> SDPABackward`: propagates through `P_drop * V`, optional `Dropout::backward`, exact masked `double`-precision softmax Jacobian using pre-dropout probabilities, and accumulates `grad_key` and `grad_value` across query heads in each GQA group. In causal and padding-masked paths, skips query rows whose upstream `grad_output` row is identically zero so `0.0f * NaN`/`±Inf` from unpadded future tokens outside loss support cannot contaminate earlier keys/values.
  - `clear_cache() noexcept -> void`: explicitly releases retained forward/backward tensors (`Q`, `K`, `V`, probabilities, weights, mask), resets cached shapes/flags, and releases persistent per-thread scratch buffers. Calling `backward()` afterwards without a new grad-enabled `forward()` throws `std::logic_error`.
  - `set_training(bool training) -> void`, `is_training() const noexcept -> bool`, `attn_dropout() const noexcept -> float`.
- **`class MultiHeadAttention`** (standalone, non-copyable, non-movable)
  - Constructor: `explicit MultiHeadAttention(const MultiHeadAttentionConfig& config)`. Validates `embed_dim > 0`, `n_heads > 0`, `embed_dim % n_heads == 0`, `n_kv_heads >= 0`, resolved `H_kv` divides `n_heads`, valid `attn_dropout`, and if `use_rope` is `true`, rejects `is_cross_attention == true`, requires even `head_dim`, `rope_max_seq_len > 0`, and finite `rope_base > 1.0f`. Derives deterministic child seeds from `config.seed` via `std::mt19937`.
  - Self-attention (`!is_cross_attention`): allocates fused `qkv_proj_` of type `Linear(D, (H + 2 * H_kv) * d_k)` and `o_proj_` of type `Linear(D, D)`, both with `InitStrategy::Xavier` and `config.use_bias`.
  - Cross-attention (`is_cross_attention`): allocates separate `q_proj_`, `k_proj_` (`D -> H_kv * d_k`), `v_proj_` (`D -> H_kv * d_k`), and `o_proj_` (`D -> D`), all with `InitStrategy::Xavier` and `config.use_bias`.
  - `forward(const Tensor& input, const std::optional<IntTensor>& key_padding_mask = std::nullopt, std::size_t position_offset = 0) -> Tensor`: self-attention mode; throws `std::logic_error` if `is_cross_attention()` is `true`. Validates `key_padding_mask` once against `(B, T_k)` (with `T_k == T_q` when no `KVCache` is supplied) and validates RoPE `position_offset + T <= max_seq_len` before invoking `qkv_proj_->forward(input)`, ensuring errors leave projection backward caches intact. Applies `position_offset` to RoPE for both `Q` and `K`, and passes `0` as `query_position_offset` and `need_weights = false` to `sdpa_` via pre-validated internal dispatch (avoiding double mask validation). Incremental `KVCache` decoding is exposed through `forward_cached()` (specified in `llm_primitives.md`), which appends rotated `K` and raw `V` into `KVCache` and passes `cache_len` as `query_position_offset`.
  - `forward_cross(const Tensor& query, const Tensor& key, const Tensor& value, const std::optional<IntTensor>& key_padding_mask = std::nullopt) -> Tensor`: cross-attention mode; throws `std::logic_error` if `!is_cross_attention()`. Validates `key_padding_mask` once against `(B, T_k)` before running projections and passes `need_weights = false` to `sdpa_`.
  - `backward(const Tensor& grad_output) -> Tensor`: self-attention backward returning `grad_input` `(B, T, D)`. Throws `std::logic_error` if called before a grad-enabled self-attention `forward()`.
  - `backward_cross(const Tensor& grad_output) -> MHACrossBackward`: cross-attention backward returning `{grad_query, grad_key, grad_value}`. Throws `std::logic_error` if called before a grad-enabled `forward_cross()`.
  - `clear_cache() noexcept -> void`: releases internal SDPA attention caches/scratch buffers and resets cached attention mode/shapes without modifying trainable parameters.
  - `parameters()`, `named_parameters()`, `zero_grad()`, `set_training(bool)`, `is_training()`. Canonical dotted names: self-attention uses `qkv_proj.*` and `o_proj.*`; cross-attention uses `q_proj.*`, `k_proj.*`, `v_proj.*`, and `o_proj.*`.
  - Const getters (`const noexcept`): `embed_dim()`, `n_heads()`, `n_kv_heads()`, `head_dim()`, `is_cross_attention()`, `is_causal()`, `has_bias()`, `has_rope()`, `attn_dropout()`.

### 2.4 FFN & Pre-Norm Transformer Blocks (`core/include/ai/transformer.hpp`)
- **Enums & config structs:**
  - `enum class NormType`: `LayerNorm`, `RMSNorm`. Free helper `to_string(NormType) noexcept -> std::string_view` returns `"layernorm"`, `"rmsnorm"`, or `"unknown"`.
  - `enum class FFNType`: `GELU`, `SwiGLU`. Free helper `to_string(FFNType) noexcept -> std::string_view` returns `"gelu"`, `"swiglu"`, or `"unknown"`.
  - `struct TransformerBlockConfig`: `d_model`, `n_heads`, `n_kv_heads` (`0` = `n_heads`), `d_ff`, `norm_type` (`NormType::LayerNorm`), `ffn_type` (`FFNType::GELU`), `gelu_approx` (`GeluApproximation::Exact`), `norm_eps` (`1e-5f`), `attn_dropout` (`0.0f`), `ffn_dropout` (`0.0f`), `resid_dropout` (`0.0f`), `use_bias` (`false`), `use_rope` (`false`), `rope_max_seq_len` (`0`), `rope_base` (`10000.0f`), `has_cross_attention` (`false`), `seed` (`0`).
  - `struct TransformerDecoderBackward`: `Tensor grad_input` `(B, T_q, D)` and `Tensor grad_memory` `(B, T_k, D)`.
- **`class FeedForward final : public Module`**
  - Constructor: `(Eigen::Index d_model, Eigen::Index d_ff, std::uint32_t seed, float dropout = 0.0f, bool use_bias = true, GeluApproximation gelu_approx = GeluApproximation::Exact)`. Composes `fc1_` (`Linear(d_model, d_ff, He)`), `act_` (`ai::GELU`), optional `dropout_` (`ai::Dropout`, applied only when `dropout > 0.0f`), and `fc2_` (`Linear(d_ff, d_model, Xavier)`).
  - `clear_cache() noexcept -> void`: resets cached forward shape state without modifying parameters or training mode so a subsequent `backward()` without a new grad-enabled `forward()` throws `std::logic_error`. Child layers (`Linear`, `GELU`, `Dropout`) do not expose `clear_cache()`, so their internal buffers remain until overwritten or destroyed.
  - Canonical `named_parameters()`: `fc1.*`, `fc2.*`. Propagates `set_training(bool)` to `dropout_`.
  - Const getters (`const noexcept`): `d_model()`, `d_ff()`, `dropout()`, `has_bias()`, `gelu_approx()`.
- **`class SwiGLU final : public Module`**
  - Constructor: `(Eigen::Index d_model, Eigen::Index d_ff, std::uint32_t seed, float dropout = 0.0f, bool use_bias = false)`. Composes `fc_gate_` (`Linear(d_model, d_ff, He)`), `fc_up_` (`Linear(d_model, d_ff, Xavier)`), optional `dropout_` (`ai::Dropout`, applied only when `dropout > 0.0f`), and `fc_down_` (`Linear(d_ff, d_model, Xavier)`). Evaluates the exact branch-stabilized SiLU activation without double-caching input/sigmoid/output tensors across sibling layers; owns a single `cached_input_` `(N_leading, d_model)` shared by `fc_gate_` and `fc_up_`, moves `g`, `u`, and `h` into `cached_gate_`, `cached_up_`, and `cached_h_` with zero extra deep copies, leaves all caches untouched under `NoGradGuard`, and reuses `d_h` as `d_u` in `backward()`.
  - `clear_cache() noexcept -> void`: explicitly releases `cached_input_`, `cached_gate_`, `cached_up_`, `cached_h_`, and resets `cached_shape_` without modifying parameters or training mode. Calling `backward()` afterwards without a new grad-enabled `forward()` throws `std::logic_error`.
  - Canonical `named_parameters()`: `fc_gate.*`, `fc_up.*`, `fc_down.*`. Propagates `set_training(bool)` to `dropout_`.
  - Const getters (`const noexcept`): `d_model()`, `d_ff()`, `dropout()`, `has_bias()`.
- **`class TransformerEncoderBlock final : public Module`**
  - Constructor: `explicit TransformerEncoderBlock(const TransformerBlockConfig& config)`. Rejects `config.has_cross_attention == true` with `std::invalid_argument`. Composes strictly Pre-Norm non-causal `norm1_`, `self_attn_`, `resid_drop1_`, `norm2_`, `ffn_`, and `resid_drop2_`.
  - `forward(const Tensor& input) -> Tensor` override: delegates to `forward(input, std::nullopt, 0)`.
  - `forward(const Tensor& input, const std::optional<IntTensor>& padding_mask, std::size_t position_offset = 0) -> Tensor`.
  - `backward(const Tensor& grad_output) -> Tensor` override.
  - Canonical `named_parameters()`: `norm1.*`, `self_attn.*`, `norm2.*`, `ffn.*`. Propagates `set_training(bool)` to all children.
- **`class TransformerDecoderBlock final : public Module`**
  - Constructor: `explicit TransformerDecoderBlock(const TransformerBlockConfig& config)`. Forces causal `self_attn_` (`is_causal = true`). When `config.has_cross_attention` is `false` (default, decoder-only LLMs), allocates neither `cross_norm_` nor `cross_attn_` nor `resid_drop_cross_`. When `true`, allocates `cross_norm_`, non-causal non-RoPE `cross_attn_`, and `resid_drop_cross_`.
  - `forward(const Tensor& input) -> Tensor` override: decoder-only mode, delegates to `forward(input, std::nullopt, 0)`. Throws `std::logic_error` when `has_cross_attention()` is `true`.
  - `forward(const Tensor& input, const std::optional<IntTensor>& padding_mask, std::size_t position_offset = 0) -> Tensor`: decoder-only mode; throws `std::logic_error` when `has_cross_attention()` is `true`.
  - `forward_cross(const Tensor& input, const Tensor& memory, const std::optional<IntTensor>& self_padding_mask = std::nullopt, const std::optional<IntTensor>& memory_padding_mask = std::nullopt, std::size_t position_offset = 0) -> Tensor`: encoder-decoder mode; throws `std::logic_error` when `!has_cross_attention()`.
  - `backward(const Tensor& grad_output) -> Tensor` override: decoder-only backward; throws `std::logic_error` if called before a grad-enabled decoder-only `forward()`.
  - `backward_cross(const Tensor& grad_output) -> TransformerDecoderBackward`: encoder-decoder backward summing `cross_grads.grad_key + cross_grads.grad_value` into `grad_memory`; throws `std::logic_error` if called before a grad-enabled `forward_cross()`.
  - Canonical `named_parameters()`: `norm1.*`, `self_attn.*`, optional `cross_norm.*` and `cross_attn.*`, `norm2.*`, `ffn.*`. Propagates `set_training(bool)` to all children.
  - Const getters (`const noexcept`): `d_model()`, `d_ff()`, `n_heads()`, `n_kv_heads()`, `has_cross_attention()`, `norm_type()`, `ffn_type()`, `has_rope()`.

## 3. Tensor / Matrix Shapes, Memory Layout & Complexity
- **Normalization (`LayerNorm`, `RMSNorm`):** input/output any contiguous or strided rank `>= 1` `Tensor` with `dim(rank - 1) == D`; internally viewed as `(N_leading, D)` with `N_leading = numel / D`. Parameters `(D)`. `forward()` validates `.data` invariants only (skipping `.grad`), allocates write-only outputs via `Tensor::uninitialized`, casts `gamma`/`beta` to `double` once per call and each input row once per row (stack buffer up to `D <= 256`, reusable heap fallback otherwise) while keeping all reductions in `double`. Caches `cached_x_hat_` `(N_leading, D)` in `float` (via `resize_in_place`) and `cached_inv_std_` / `cached_inv_rms_` of length `N_leading` in `double`, plus reusable padded per-thread `double` gradient-accumulation scratch vectors of length `D` (64-byte padded stride to avoid false sharing). Under `AI_ENABLE_OPENMP`, row loops parallelize with `#pragma omp for schedule(static)` when `N_leading >= 64` and `N_leading * D >= 16384`. Time and memory: $O(N_{\text{leading}} \cdot D)$.
- **Positional Encodings:**
  - `SinusoidalPositionalEncoding`: table `(max_len, d_model)`; input/output `(B, T, d_model)`. Time: $O(B \cdot T \cdot D)$; table memory: $O(\text{max\_len} \cdot D)$.
  - `RotaryPositionalEmbedding`: `cos_table_` and `sin_table_` of shape `(max_seq_len, head_dim / 2)`; input/output `(B, H, T, head_dim)`. Pairwise `(2i, 2i + 1)` views map each row as a `(head_dim / 2, 2)` Row-Major `Eigen::Map` using strided column Eigen expressions (zero per-element scalar loops and zero heap temporaries). Time: $O(B \cdot H \cdot T \cdot d_k)$; table memory: $O(\text{max\_seq\_len} \cdot d_k)$.
- **Attention:**
  - `ScaledDotProductAttention`: `Q` `(B, H, T_q, d_k)`, `K` `(B, H_kv, T_k, d_k)`, `V` `(B, H_kv, T_k, d_v)`, optional `key_padding_mask` `(B, T_k)` (`IntTensor`, `1` = `<pad>`, `0` = valid), output `(B, H, T_q, d_v)`, weights `(B, H, T_q, T_k)`. Caches contiguous `Q`, `K`, `V`, pre-dropout probabilities `(B, H, T_q, T_k)`, optional mask, `is_causal`, and `query_position_offset`. Time: $O(B \cdot H \cdot T_q \cdot T_k \cdot (d_k + d_v))$ (roughly halved under causal masking because upper-triangular positions are skipped). Memory: $O(B \cdot H \cdot T_q \cdot T_k + B \cdot (H \cdot T_q + H_{kv} \cdot T_k) \cdot (d_k + d_v))$.
  - OpenMP parallelism (under `AI_ENABLE_OPENMP`): parallel regions in `ScaledDotProductAttention` and head split/merge helpers are gated by minimum total work thresholds (`32768` attention ops / `16384` copy elements) to avoid fork-join overhead on small tensors. Each `ScaledDotProductAttention` instance owns persistent per-thread scratch buffers reused across calls until `clear_cache()` or destruction. `ScaledDotProductAttention::forward` computes pre-dropout probabilities in parallel across `(b, h)` (or `(b, kv_h)` when padding-masked so valid `K`/`V` blocks are gathered once per KV head), runs attention `Dropout::forward` strictly **outside** the OpenMP region on the contiguous `(B, H, T_q, T_k)` tensor (no shared mutable RNG across threads; bitwise identical between 1 and N threads), and then accumulates `P_drop * V` in parallel across `(b, h)` (or `(b, kv_h)` when masked). `backward` computes `d_P_drop` and `dV` in parallel across `(b, kv_h)`, runs `Dropout::backward` serially outside the OpenMP region when active, and then computes `d_scores`, `dQ`, and `dK` in parallel across `(b, kv_h)` so each thread exclusively accumulates `grad_key[b, kv_h]` and `grad_value[b, kv_h]` across its `H / H_kv` query heads with zero atomics and deterministic summation order. Head split/merge copies contiguous `d_k`-float slices with `std::memcpy`, parallelized across batch `b` when above threshold.
  - `MultiHeadAttention`: input/output `(B, T, D)`. Self-attention `qkv_proj_` weight shape `((H + 2 * H_kv) * d_k, D)`, bias `((H + 2 * H_kv) * d_k)` if enabled; `o_proj_` weight `(D, D)`. Cross-attention `q_proj_` `(D, D)`, `k_proj_` / `v_proj_` `(H_kv * d_k, D)`, `o_proj_` `(D, D)`.
- **FFN & Blocks:**
  - `FeedForward` / `SwiGLU`: rank `>= 2` with last dim `d_model`. Time: $O(N_{\text{leading}} \cdot d_{\text{model}} \cdot d_{\text{ff}})$ (`SwiGLU` has 3 linear projections instead of 2). `SwiGLU` invokes child `Linear` projections under `NoGradGuard` so it stores a single `cached_input_` `(N_leading, d_model)` plus moved `cached_gate_`, `cached_up_`, and `cached_h_` `(N_leading, d_ff)` (zero deep copies for `g`, `u`, `h`, and no redundant `SiLU` or duplicate input caches). `SwiGLU::backward` pre-validates all child projection parameter invariants atomically before mutating gradients, recomputes branch-stabilized sigmoid in fixed-size L1-resident chunks (one `exp` per element, zero heap allocations), reuses `d_h` in place as `d_u`, and accumulates `dX = d_g W_g + d_u W_u` directly into a single uninitialized destination tensor.
  - `TransformerEncoderBlock` / `TransformerDecoderBlock`: rank-3 `(B, T, d_model)` inputs and outputs. Residual connections accumulate in place into the freshly returned exclusive sublayer outputs (matching `ResidualBlock`) in both forward and backward passes.
- **Ownership & lifetimes:** all owned `Parameter` and child module instances live by value or `std::unique_ptr` inside their owning class; returned `Parameter*` pointers remain valid for the owner's lifetime. Non-contiguous input tensors are materialized via `.contiguous()` without mutating caller tensors.

## 4. Mathematical Formulation & Numerical Invariants
All variance, mean, RMS, softmax, Jacobian reduction, and trigonometric precomputation steps run in IEEE-754 `double` precision.

- **`LayerNorm`** (per row $x \in \mathbb{R}^D$):
  - Forward: $\mu = \frac{1}{D} \sum_j x_j$, centered two-pass variance $\sigma^2 = \frac{1}{D} \sum_j (x_j - \mu)^2$, $r = (\sigma^2 + \epsilon)^{-1/2}$, $\hat{x}_j = (x_j - \mu) r$, $y_j = \gamma_j \hat{x}_j + \beta_j$ (or $\hat{x}_j$ when non-affine).
  - Backward: if affine, $d\gamma_j \mathrel{+}= \sum_n dy_{n,j} \hat{x}_{n,j}$, $d\beta_j \mathrel{+}= \sum_n dy_{n,j}$, and $\tilde{dy}_j = dy_j \gamma_j$; else $\tilde{dy}_j = dy_j$. With $s_1 = \sum_j \tilde{dy}_j$ and $s_2 = \sum_j \tilde{dy}_j \hat{x}_j$, $dx_j = \frac{r}{D}(D \tilde{dy}_j - s_1 - \hat{x}_j s_2)$.
  - Two-pass centering avoids catastrophic cancellation on large constant offsets; `D == 1` is valid ($\hat{x} = 0$, $dx = 0$).
- **`RMSNorm`** (per row $x \in \mathbb{R}^D$):
  - Forward: $\text{ms} = \frac{1}{D} \sum_j x_j^2$ (cast to `double` before squaring to prevent `float` overflow), $r = (\text{ms} + \epsilon)^{-1/2}$, $\hat{x}_j = x_j r$, $y_j = \gamma_j \hat{x}_j$ (or $\hat{x}_j$ when non-affine).
  - Backward: if affine, $d\gamma_j \mathrel{+}= \sum_n dy_{n,j} \hat{x}_{n,j}$ and $\tilde{dy}_j = dy_j \gamma_j$; else $\tilde{dy}_j = dy_j$. With $c = \frac{1}{D} \sum_j \tilde{dy}_j \hat{x}_j$, $dx_j = r (\tilde{dy}_j - \hat{x}_j c)$.
- **`SinusoidalPositionalEncoding`:**
  - $\omega_k = \exp(-2k \ln(\text{base}) / d_{\text{model}})$; $PE(p, 2k) = \sin(p \omega_k)$, $PE(p, 2k+1) = \cos(p \omega_k)$ (omitted if $2k + 1 = d_{\text{model}}$). Output $Y = X + PE[\text{offset} : \text{offset} + T]$. Backward $dX = dY$.
- **`RotaryPositionalEmbedding` (RoPE):**
  - For pair index $i \in [0, d_k / 2)$ and global position $p = \text{offset} + t$: $\theta_{p,i} = p \cdot \text{base}^{-2i / d_k}$, $c = \cos\theta_{p,i}$, $s = \sin\theta_{p,i}$.
  - Forward: $y_{2i} = x_{2i} c - x_{2i+1} s$, $y_{2i+1} = x_{2i} s + x_{2i+1} c$.
  - Backward (inverse orthogonal rotation): $dx_{2i} = dy_{2i} c + dy_{2i+1} s$, $dx_{2i+1} = -dy_{2i} s + dy_{2i+1} c$.
  - Invariants: preserves per-vector L2 norm ($\|R_p x\|_2 = \|x\|_2$) and satisfies $\langle R_m q, R_n k \rangle = \langle q, R_{n-m} k \rangle$ (depends solely on relative distance $m - n$).
- **`ScaledDotProductAttention`:**
  - Scale $\alpha = 1 / \sqrt{d_k}$. For query index $i \in [0, T_q)$ and key index $j \in [0, T_k)$, define global query position $p_i = \text{query\_position\_offset} + i$. Position $j$ is valid iff (`!is_causal` or $j \le p_i$) AND (`!key_padding_mask` or `mask[b, j] == 0`).
  - Let $V_{b,i}$ be the valid key set for batch $b$, query $i$.
    - If $V_{b,i}$ is empty: $P[b, h, i, :] = 0$, $O[b, h, i, :] = 0$, and $dS[b, h, i, :] = 0$ strictly without `NaN`/`Inf`.
    - Otherwise, for $j \in V_{b,i}$: $S_{i,j} = \alpha \langle Q_{b,h,i}, K_{b,h_{kv},j} \rangle$, $m_i = \max_{j \in V_{b,i}} S_{i,j}$, $e_j = \exp(S_{i,j} - m_i)$ in `double`, $Z_i = \sum_{j \in V_{b,i}} e_j$ in `double`, $P_{i,j} = \text{float}(e_j / Z_i)$, and $P_{i,j} = 0$ strictly for $j \notin V_{b,i}$.
  - Inverted dropout (when `is_training()` and `attn_dropout > 0.0f`): $P^{\text{drop}} = \text{Dropout}(P)$, then $O_{b,h,i} = \sum_{j \in V_{b,i}} P^{\text{drop}}_{i,j} V_{b,h_{kv},j}$ (explicitly skipping invalid keys so `0 * NaN` cannot occur).
  - Backward given $dO$: accumulate $dV_{b,h_{kv},j} \mathrel{+}= P^{\text{drop}}_{i,j} dO_{b,h,i}$ and $dP^{\text{drop}}_{i,j} = \langle dO_{b,h,i}, V_{b,h_{kv},j} \rangle$ strictly over $j \in V_{b,i}$. Apply `Dropout::backward` on $dP^{\text{drop}}$ when active (yielding $dP$, keeping invalid entries strictly `0.0f`). Compute $\text{dot}_i = \sum_{j \in V_{b,i}} P_{i,j} dP_{i,j}$ in `double` and $dS_{i,j} = \text{float}(P_{i,j} (dP_{i,j} - \text{dot}_i))$ for $j \in V_{b,i}$. Accumulate $dQ_{b,h,i} \mathrel{+}= \alpha \sum_{j \in V_{b,i}} dS_{i,j} K_{b,h_{kv},j}$ and $dK_{b,h_{kv},j} \mathrel{+}= \alpha \sum_{i : j \in V_{b,i}} dS_{i,j} Q_{b,h,i}$.
  - **Strict causal & padding mask isolation:**
    - Causal-only path uses contiguous `valid_len = min(T_k, p_i + 1)` prefix slices (`.head(valid_len)` / `.topRows(valid_len)`), never reading keys or values at `j > p_i`. Modifying any future token `t > i` produces **strictly `0.0f` delta** in outputs at `<= i` and in gradients at `<= i` for losses supported on `<= i`.
    - Padding-masked path gathers strictly valid key/value rows (`mask[b, j] == 0`) once per `(b, kv_h)` and executes contiguous Eigen GEMMs (non-causal) or causal prefix slices (causal) over valid blocks without reading `<pad>` rows of `K` or `V`, guaranteeing **strictly `0.0f` delta** even when `<pad>` entries contain `±1e30f`, `±Inf`, or `NaN`.
    - Backward causal and padding-masked paths skip query rows with identically zero upstream `grad_output` rows so `0.0f * NaN`/`±Inf` from unpadded future tokens outside loss support cannot contaminate earlier key/value gradients.
    - Unmasked path uses full contiguous Eigen GEMMs (`batched_matmul` / `Eigen::Map` Row-Major products) with no mask overhead.
- **`SwiGLU`:**
  - Forward: $g = X W_g^T (+ b_g)$, $u = X W_u^T (+ b_u)$, $s = \text{SiLU}(g)$, $h = s \odot u$, $h_d = \text{Dropout}(h)$, $Y = h_d W_d^T (+ b_d)$.
  - Backward: $dh_d = dY W_d$, $dh = \text{Dropout}^{-1}(dh_d)$, $ds = dh \odot u$, $du = dh \odot s$, $dg = \text{SiLU}^{-1}(ds)$, $dX = dX_{\text{gate}}(dg) + dX_{\text{up}}(du)$.
- **Pre-Norm blocks:**
  - Residual sublayer formulation: $H = X + \text{Drop}(\text{Sublayer}(\text{Norm}(X)))$, ensuring unimpeded gradient flow along the identity skip path.
- **Initialization & RNG:**
  - Explicit `std::uint32_t seed` passed to `std::mt19937` to derive deterministic, **strictly distinct** child seeds for sibling projections (e.g., `fc_gate` vs `fc_up` in `SwiGLU`, and `q_proj` vs `k_proj` vs `v_proj` in cross-attention `MultiHeadAttention`) and `Dropout` streams. No global or nondeterministic RNG is used.
- **Eigen 3.4.0 & strict warnings:**
  - Only Eigen 3.4.0 APIs are used. All sources must compile warning-free under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` (GCC/Clang) and `/W4 /permissive-` (MSVC).

## 5. Error Handling & Edge Cases
- **Normalization (`LayerNorm`, `RMSNorm`):** throw `std::invalid_argument` if `normalized_dim <= 0`, `eps` is non-finite or `<= 0.0f`, `input` is empty, `input.dim(rank - 1) != normalized_dim`, or `grad_output.shape() != cached_shape_`. Throw `std::logic_error` if `backward()` precedes a grad-enabled `forward()` or if owned `gamma_`/`beta_` invariants fail (checked atomically before mutating any gradient). `D == 1` is valid and returns zero `x_hat` and zero `dx` for `LayerNorm`.
- **Positional Encodings:**
  - `SinusoidalPositionalEncoding`: throws `std::invalid_argument` on non-positive `d_model`/`max_len`, non-finite or `<= 1.0f` `base`, non-rank-3 or mismatched `d_model` input, or mismatched `grad_output`; throws `std::out_of_range` if `position_offset > max_len` or `T > max_len - position_offset` (overflow-safe); throws `std::logic_error` if `backward()` precedes a grad-enabled `forward()`.
  - `RotaryPositionalEmbedding`: throws `std::invalid_argument` on non-positive or odd `head_dim`, non-positive `max_seq_len`, non-finite or `<= 1.0f` `base`, or non-rank-4 / wrong `head_dim` input; throws `std::out_of_range` if `position_offset > max_seq_len` or `T > max_seq_len - position_offset`.
- **Attention (`ScaledDotProductAttention`, `MultiHeadAttention`):**
  - `TransformerEncoderBlock` and `TransformerDecoderBlock` propagate `set_training(bool)` (plus `parameters()`, `named_parameters()`, and `zero_grad()`) to standalone `MultiHeadAttention` -> `ScaledDotProductAttention` -> `attn_dropout_`, ensuring eval mode actually disables `attn_dropout`.
  - Throws `std::invalid_argument` on invalid hyperparameters (`attn_dropout`, `embed_dim % n_heads != 0`, `n_heads % n_kv_heads != 0`, negative `n_kv_heads`, `use_rope` with `is_cross_attention`, odd `head_dim` with `use_rope`, `rope_max_seq_len <= 0` with `use_rope`), mismatched tensor ranks/dimensions, `query_position_offset + T_q > T_k` when `is_causal == true` in `ScaledDotProductAttention`, or `key_padding_mask` shape mismatch or values outside `{0, 1}`.
  - Throws `std::logic_error` on wrong-mode calls (`forward` on cross-attention MHA, `forward_cross` on self-attention MHA, `backward` before grad-enabled `forward`, or mismatched `backward`/`backward_cross`), or violated owned parameter invariants.
  - All-padded query rows emit strictly `0.0f` weights, outputs, and gradients without `NaN`/`Inf`. `T_q == 1` and `T_k == 1` work in both causal and unmasked modes, including `query_position_offset > 0` with `T_q == 1` and `T_k == query_position_offset + 1`.
  - Under `NoGradGuard`, member caches and `Dropout` masks are untouched (a subsequent `backward()` throws `std::logic_error` if no prior grad-enabled `forward()` exists).
- **FFN & Blocks:**
  - Validate positive dimensions, valid enum values (`NormType`, `FFNType`, `GeluApproximation`), finite dropouts in `[0.0f, 1.0f)`, and `has_cross_attention == false` on `TransformerEncoderBlock`.
  - `TransformerDecoderBlock` enforces decoder-only vs cross-attention API separation with `std::logic_error`. Both blocks validate non-empty rank-3 `(B, T, d_model)` inputs and propagate `set_training(bool)` across all sublayers.

## 6. Verification Plan (Spec-TDD)
All tests are registered in `tests/CMakeLists.txt` and verified via Red -> Green -> Refactor.

- **Unit & edge-case tests:**
  - `tests/test_layer_rms_norm.cpp`: affine/non-affine `LayerNorm` and `RMSNorm`, shapes `(D)`, `(B, D)`, `(B, T, D)`, `(B, H, T, D)`, `D == 1`, large constant offset stability (`1e5f + delta`), large magnitude `RMSNorm` overflow safety (`1e20f`), non-contiguous inputs, `NoGradGuard`, repeated `backward()` accumulation, `zero_grad()`, atomic invariant failures, error paths.
  - `tests/test_positional.cpp`: `SinusoidalPositionalEncoding` even/odd `d_model`, O(1) offset slicing, `position_offset + T == max_len` boundary, overflow/bounds rejection, `NoGradGuard`, error paths; `RotaryPositionalEmbedding` even/odd rejection, `position_offset`, non-contiguous inputs, `T == 1`, `max_seq_len` bounds.
  - `tests/test_mha.cpp`: `ScaledDotProductAttention` (`T_q == 1`, `T_k == 1`, `T_q == 1` with `query_position_offset > 0`, `query_position_offset + T_q > T_k` rejection under causal mode, unmasked, causal, padding, causal + padding including **empty causal prefix intersection** where leading `<pad>` keys leave early queries with zero valid keys and strictly `0.0f` outputs/weights/gradients without `NaN`/`Inf`, all-padded rows, invalid mask rejection, `Dropout` train/eval/`NoGradGuard`/determinism across threads); `MultiHeadAttention` (fused QKV self-attention, cross-attention with distinct sibling `q_proj`/`k_proj`/`v_proj` weights, GQA, RoPE + `position_offset > 0` verifying causal masking remains intact because `sdpa_` receives `0`, non-contiguous inputs, mode-mismatch errors, `named_parameters()`).
  - `tests/test_transformer.cpp`: `FeedForward` (`Exact` and `Tanh` GELU, dropout), `SwiGLU` (bias/no-bias, dropout, distinct sibling `fc_gate`/`fc_up` weights), `TransformerEncoderBlock` and `TransformerDecoderBlock` across `LayerNorm`/`RMSNorm`, `GELU`/`SwiGLU`, `RoPE`/no-`RoPE`, `GQA`/MHA, decoder-only and encoder-decoder cross-attention, `set_training(false)` propagation disabling `attn_dropout` inside standalone `MultiHeadAttention` -> `ScaledDotProductAttention`, `NoGradGuard`, mode/API errors, and `AICP` checkpoint round-trip (`ai::io::save_checkpoint` / `load_checkpoint`) verifying bitwise equality and identical eval outputs.
- **Property-based tests:**
  - **Strict causality (SDPA, MHA, `TransformerDecoderBlock`):** across seeded random configurations, modifying any token `t > i` produces **strictly `0.0f` delta** in output at `<= i` and in input gradients at `<= i` for losses supported solely on `<= i`.
  - **Strict padding-mask isolation (SDPA, MHA):** perturbing `<pad>` positions (including `±1e30f`, `±Inf`, and `NaN`) produces **strictly `0.0f` delta** in outputs, weights, parameter gradients, `grad_query`, and valid entries of `grad_key`/`grad_value`, with padded gradients strictly `0.0f`.
  - **RoPE invariants:** preserves vector L2 norm within `float32` tolerance (`||RoPE(x, p)|| == ||x||`) and dot-product shift invariance (`<RoPE(q, m), RoPE(k, n)> == <RoPE(q, m + d), RoPE(k, n + d)>` across random `(m, n, d)`).
  - **GQA equivalence:** `MultiHeadAttention` with `n_kv_heads == n_heads` produces bitwise identical output and parameter gradients to default `n_kv_heads == 0` standard MHA under identical seeds.
- **Finite-difference gradient checks (`tests/grad_check.hpp`):**
  - Central finite differences on inputs and all trainable parameters for: `LayerNorm` (affine & non-affine), `RMSNorm` (affine & non-affine), `RotaryPositionalEmbedding` (with `position_offset > 0`), `ScaledDotProductAttention` (unmasked, causal, padding, causal + padding, GQA, and `query_position_offset > 0`), `MultiHeadAttention` (self, cross, GQA, RoPE), `FeedForward`, `SwiGLU`, `TransformerEncoderBlock`, and `TransformerDecoderBlock` (decoder-only with `RMSNorm + RoPE + GQA + SwiGLU` and encoder-decoder with cross-attention).
- **Benchmarks (`benchmarks/main.cpp`):**
  - Add `MultiHeadAttention` (MHA and GQA) and `TransformerDecoderBlock` (`RMSNorm + RoPE + GQA + SwiGLU`) forward and backward timings to `ai_bench`.
- **Quality gate:**
  - Debug strict `-Werror` (all CI warning flags) + `ctest --output-on-failure`.
  - Release `-DAI_ENABLE_NATIVE_ARCH=ON` + `ctest --output-on-failure`.
  - Core-only `-DAI_BUILD_MODELS=OFF` + `ctest --output-on-failure`.
  - Release `-DAI_ENABLE_OPENMP=ON` + `ai_bench`.
  - `doxygen Doxyfile` (0 warnings).
  - `clang-format` and `git diff --check` clean on changed lines.
