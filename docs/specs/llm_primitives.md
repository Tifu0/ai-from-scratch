# Feature: Core LLM Primitives (`BPETokenizer`, `TokenDataset`, `KVCache`, `perplexity`, and `Sampler`)

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/bpe.hpp`, `core/include/ai/token_dataset.hpp`, `core/include/ai/kv_cache.hpp`, `core/include/ai/mha.hpp`, `core/include/ai/transformer.hpp`, `core/include/ai/metrics.hpp`, `core/include/ai/sampling.hpp`
- **Target Sources:** `core/src/bpe.cpp`, `core/src/token_dataset.cpp`, `core/src/kv_cache.cpp`, `core/src/mha.cpp`, `core/src/transformer.cpp`, `core/src/metrics.cpp`, `core/src/sampling.cpp`
- **Target Tests:** `tests/test_bpe.cpp`, `tests/test_token_dataset.cpp`, `tests/test_kv_cache.cpp`, `tests/test_sampling.cpp`
- **Target Benchmarks:** `benchmarks/main.cpp` (`ai_bench`)

## 1. Overview & Scope
This specification defines the reusable Stage 5A Mini-LLM infrastructure in `ai_core`: deterministic byte-level Byte-Pair Encoding tokenization, pre-tokenized binary dataset windowing, preallocated per-layer KV-cache incremental decoding, overflow-safe perplexity, and seeded autoregressive logit sampling.

- **In scope (`core/`):**
  - `ai::BPETokenizer`: byte-level BPE over the 256 raw byte alphabet with configurable special tokens, deterministic training, `O(N log N)` rank-ordered encoding, lossless decoding, and integrity-checked binary save/load.
  - `ai::TokenDataset` and `ai::TokenBatch`: compact pre-tokenized binary reader/writer (`uint16_t` or `uint32_t` little-endian payload with explicit header) and in-memory sliding-window `(B, T)` batch sampler yielding `IntTensor` pairs with exact `+1` target offset and zero `float` expansion.
  - `ai::KVCache`: preallocated contiguous per-layer `(B, n_kv_heads, max_seq_len, head_dim)` storage with per-layer sequence length cursors, zero-copy `slice` views, and reallocation-free `reset()`/`append()`.
  - `MultiHeadAttention::forward_cached()` and `TransformerDecoderBlock::forward_cached()`: prefill (`T > 1`) and incremental decode (`T == 1`) integrating `KVCache`, RoPE with `position_offset = cache.seq_len(layer_idx)`, GQA, and mandatory `NoGradGuard` enforcement.
  - `ai::perplexity(double mean_nll)`: overflow-safe double-precision exponentiation.
  - `ai::Sampler` and `ai::SamplingConfig`: explicitly seeded last-position logit sampler supporting Greedy, Temperature, Top-K, Top-P (nucleus), and CTRL-style Repetition Penalty with reusable zero-allocation steady-state scratch buffers.
  - Decode throughput benchmark in `ai_bench` comparing `KVCache` incremental decoding against full prefix recomputation in `tokens/s`.
- **Out of scope:**
  - Full Mini-LLM model assembly, weight tying, CLI training loops, or stage-specific datasets (Stage 5B in `models/`).
  - Regex pre-tokenization, Unicode normalization, speculative decoding, beam search, batched multi-sequence sampling, or paged/quantized KV-cache layouts.
  - Coupling any `core/` component to a specific corpus or model architecture.

## 2. Public API & Contracts
Namespace: `ai`. All public symbols require complete Doxygen documentation (`@brief`, `@param`, `@return`, `@throws`).

### 2.1 Byte-Level BPE Tokenizer (`core/include/ai/bpe.hpp`)
- **`class BPETokenizer`** (regular copyable/movable value type; owns no `Parameter` or `Module` state):
  - **Token ID Layout:**
    - IDs `[0, S)` hold the configured special tokens in constructor order. Default special tokens are `{"<pad>", "<bos>", "<eos>"}` yielding IDs `0`, `1`, and `2`, matching `kPadTokenId`, `kBosTokenId`, and `kEosTokenId` in `tokenizer.hpp`.
    - IDs `[S, S + 256)` hold the 256 raw single-byte tokens `0x00 .. 0xFF`. Because every byte is always present, arbitrary UTF-8 (and raw binary) input encodes with zero `<unk>` tokens.
    - IDs `[S + 256, S + 256 + M)` hold learned merge tokens in strict creation/rank order. Merge rank `r` maps a validated pair `(left_id, right_id)` to token ID `S + 256 + r`.
  - **Constructor:** `explicit BPETokenizer(std::vector<std::string> special_tokens = {kPadToken, kBosToken, kEosToken})`. Rejects empty special token literals, duplicates, or counts exceeding `int32_t` capacity after reserving 256 base bytes.
  - **Training:** `train(std::string_view text, std::size_t vocab_size, std::size_t min_frequency = 2) -> void`. Resets any previously learned merges so repeated calls are deterministic and independent of prior state while keeping configured special tokens fixed. Requires `vocab_size >= base_vocab_size()` and `vocab_size <= INT32_MAX` and `min_frequency >= 1`. Iteratively counts adjacent pairs in `uint64_t`, selects the pair with maximum frequency breaking ties by lexicographically smallest `(left_id, right_id)`, stops early when no pair reaches `min_frequency` or `text` has fewer than 2 bytes, and applies left-to-right non-overlapping replacement.
  - **Encoding:** `encode(std::string_view text, bool add_bos = false, bool add_eos = false) const -> std::vector<std::int32_t>`. Always treats `text` purely as raw bytes (never scanning literal substrings inside `text` as special tokens), guaranteeing lossless round-trip even when `text` contains literal marker text such as `"<eos>"`. Throws `std::invalid_argument` if `add_bos` is true without `"<bos>"` configured or `add_eos` is true without `"<eos>"` configured. Applies learned merges in strict ascending merge-rank order with left-to-right tie-breaking for equal-rank occurrences using an indexed doubly-linked list and min-heap.
  - **Decoding:** `decode(std::span<const std::int32_t> ids, bool skip_special = true) const -> std::string`. Validates every ID lies in `[0, vocab_size() - 1]` (throws `std::out_of_range` otherwise). When `skip_special` is true, omits special token IDs in `[0, S)`; when false, emits their literal strings. Emits raw byte sequences verbatim for all byte and merge IDs without inserting spaces or performing UTF-8 replacement.
  - **Serialization (`save` / `load`):**
    - `save(const std::filesystem::path& path) const -> void`: writes portable little-endian binary format `AIBP` v1 atomically via sibling temporary file, flush, close, and rename (rejecting special tokens exceeding `UINT32_MAX` bytes).
    - `static load(const std::filesystem::path& path) -> BPETokenizer`: parses and validates magic, version, counts, payload bounds, exact EOF length (zero trailing bytes), trailing IEEE CRC32, special token uniqueness/non-emptiness, merge operand bounds (`S <= left, right < S + 256 + r`), duplicate-pair absence, and a 256 MiB expanded-vocabulary guard against exponential merge bombs into temporaries before constructing and returning the tokenizer (Strong Exception Guarantee). Reconstructs byte table, pair-rank map, and special-token map deterministically from validated merge pairs so vocabulary bytes and merge rules can never disagree.
  - **Const getters (`const noexcept`):** `vocab_size()`, `base_vocab_size()`, `num_merges()`, `special_tokens()`, `pad_id()`, `bos_id()`, `eos_id()`, `special_token_id(std::string_view)`, `id_to_token(std::int32_t)` (checked, throws `std::out_of_range`). The `pad_id()`, `bos_id()`, and `eos_id()` helpers return `std::optional<std::int32_t>` so custom special-token configurations without a given token never report a fabricated ID.

### 2.2 Pre-Tokenized Causal LM Dataset (`core/include/ai/token_dataset.hpp`)
- **`enum class TokenDType : std::uint32_t`**: `UInt16 = 1`, `UInt32 = 2`.
- **`struct TokenBatch`**: `IntTensor input_ids` of shape `(B, T)` and `IntTensor target_ids` of shape `(B, T)`, both contiguous Row-Major 32-bit integer tensors with zero `float` expansion.
- **`class TokenDataset`** (non-copyable, noexcept movable; does not inherit from `ai::Dataset` because it yields integer token-window pairs rather than floating-point sample batches):
  - **In-memory constructor:** `TokenDataset(std::vector<std::int32_t> tokens, std::size_t seq_len)`. Validates `seq_len > 0`, `tokens.size() > seq_len`, and every token ID `>= 0`.
  - **Binary file factory:** `static from_bin(const std::filesystem::path& path, std::size_t seq_len) -> TokenDataset`. Reads portable little-endian binary format `AITD` v1 (`magic = "AITD"`, `version = 1`, `dtype`, `reserved = 0`, `uint64_t num_tokens`, total header size 24 bytes, followed by exactly `num_tokens` elements of `uint16_t` or `uint32_t`, and a trailing 4-byte little-endian IEEE 802.3 CRC32 computed over header plus payload). Validates file readability, non-directory path, magic, version, dtype, zero reserved field, overflow-safe byte size, exact EOF (zero trailing bytes, zero truncation), streaming CRC32 trailer match, `num_tokens > seq_len`, and for `UInt32` every token ID `<= INT32_MAX` (no narrowing/wraparound).
  - **Binary file writer:** `static save_bin(const std::filesystem::path& path, std::span<const std::int32_t> tokens, TokenDType dtype = TokenDType::UInt32) -> void`. Validates valid `dtype`, every token ID `>= 0`, and for `UInt16` every token ID `<= 65535` (an empty span writes a valid 28-byte 0-token `AITD` frame consisting of the 24-byte header plus 4-byte CRC32 trailer, which `from_bin` intentionally rejects because `0 <= seq_len`). Streams chunks and updates CRC32 atomically via sibling temporary file and rename without double-buffering the full payload in memory.
  - **Window extraction:**
    - `get_batch(std::span<const std::size_t> start_indices) const -> TokenBatch`
    - `get_batch_into(std::span<const std::size_t> start_indices, TokenBatch& out) const -> void` (reuses `IntTensor` capacity via `resize_in_place`).
    - Both validate non-empty `start_indices` and every `start < num_windows()`. Row `b` with start index `i` copies `tokens[i .. i + seq_len - 1]` into `input_ids[b, :]` and `tokens[i + 1 .. i + seq_len]` into `target_ids[b, :]` via `std::memcpy`.
  - **Seeded random sampling:**
    - `sample_batch(std::size_t batch_size, std::mt19937& rng) const -> TokenBatch`
    - `sample_batch_into(std::size_t batch_size, std::mt19937& rng, TokenBatch& out) const -> void`
    - Both validate `batch_size > 0` and draw `batch_size` uniform start indices in `[0, num_windows() - 1]` from the caller-supplied PRNG.
  - **Const getters (`const noexcept`):** `num_tokens()`, `seq_len()`, `num_windows()` (equal to `num_tokens() - seq_len()`), `tokens()` (`std::span<const std::int32_t>`).

### 2.3 `KVCache` & Incremental Attention (`core/include/ai/kv_cache.hpp`, `mha.hpp`, `transformer.hpp`)
- **`class KVCache`** (standalone, non-copyable, noexcept movable):
  - **Constructor:** `KVCache(std::size_t num_layers, std::size_t batch_size, std::size_t n_kv_heads, std::size_t max_seq_len, std::size_t head_dim)`. Validates all five dimensions are strictly positive and overflow-safe before allocating one contiguous 64-byte-aligned key `Tensor` and one value `Tensor` of shape `(batch_size, n_kv_heads, max_seq_len, head_dim)` per layer, plus per-layer sequence length cursors initialized to `0`.
  - **Per-layer cursor invariant:** Storing an independent cursor per layer prevents layer `l` from corrupting the read offset or RoPE position of layer `l + 1` during a multi-layer prefill or decode sweep.
  - **`reset() noexcept -> void`**: resets every layer cursor to `0` without freeing or reallocating any underlying storage buffer (buffer base pointers remain identical).
  - **`append(std::size_t layer_idx, const Tensor& k, const Tensor& v) -> void`**: validates `layer_idx < num_layers()`, non-empty rank-4 `k` and `v` matching `(batch_size, n_kv_heads, T_new, head_dim)` with equal `T_new > 0`, and overflow-safe capacity `seq_len(layer_idx) + T_new <= max_seq_len()` before mutating cache memory. Materializes non-contiguous inputs only when inner `(T_new, head_dim)` planes are not contiguous. Copies each `(b, kv_h)` slice into `[pos, pos + T_new)` with a single `std::memcpy` and advances that layer's cursor to `pos + T_new`.
  - **Views & inspection:**
    - `keys(std::size_t layer_idx) const -> Tensor` and `values(std::size_t layer_idx) const -> Tensor`: return O(1) zero-copy `slice(2, 0, seq_len(layer_idx))` views (inner `(T, head_dim)` planes contiguous; `strides[1] = max_seq_len * head_dim`) when `seq_len(layer_idx) > 0`, or an empty `Tensor` when `seq_len(layer_idx) == 0`.
    - `key_storage(std::size_t layer_idx) const -> const Tensor&` and `value_storage(std::size_t layer_idx) const -> const Tensor&`: expose read-only access to the full preallocated layer tensors so callers and tests can inspect buffer base pointers even when `seq_len == 0`.
    - `seq_len(std::size_t layer_idx = 0) const -> std::size_t` (bounds-checked), plus `noexcept` getters `num_layers()`, `batch_size()`, `n_kv_heads()`, `max_seq_len()`, `head_dim()`.
- **`MultiHeadAttention::forward_cached`** (`core/include/ai/mha.hpp`):
  - Signature: `forward_cached(const Tensor& input, KVCache& kv_cache, std::size_t layer_idx, const std::optional<IntTensor>& key_padding_mask = std::nullopt) -> Tensor`.
  - Preconditions checked atomically before mutating `kv_cache` or invoking projections:
    - `!is_grad_enabled()` (throws `std::logic_error` if called outside `NoGradGuard`).
    - `!is_cross_attention()` (throws `std::logic_error`).
    - `!is_training()` (throws `std::logic_error` if called outside evaluation mode).
    - `is_causal()` (throws `std::logic_error` on non-causal self-attention layers).
    - Non-empty rank-3 `input` of shape `(B, T, embed_dim())`.
    - `layer_idx < kv_cache.num_layers()`, `B == kv_cache.batch_size()`, `n_kv_heads() == kv_cache.n_kv_heads()`, and `head_dim() == kv_cache.head_dim()`.
    - Overflow-safe capacity: `pos_offset = kv_cache.seq_len(layer_idx)` satisfies `pos_offset + T <= kv_cache.max_seq_len()`.
    - When `has_rope()`, `pos_offset + T <= rope_->max_seq_len()`.
    - When `key_padding_mask` is provided, shape matches `(B, pos_offset + T)` with values strictly in `{0, 1}`.
  - Behavior: runs fused `qkv_proj_` under active `NoGradGuard`, splits heads, applies `RoPE` (if enabled) with `position_offset = pos_offset` to both `Q` and `K`, appends rotated `K` and raw `V` into `kv_cache` at `layer_idx`, obtains zero-copy `keys(layer_idx)` and `values(layer_idx)` views of length `pos_offset + T`, invokes pre-validated `sdpa_` with `is_causal = is_causal_`, `query_position_offset = pos_offset`, and `need_weights = false` (engaging the fused online no-grad path when dropout is inactive), merges heads, and applies `o_proj_`. Never touches backward caches or `kv_cache` capacity. Equivalence with full-sequence `forward()` holds for causal self-attention (`is_causal() == true`).
- **`TransformerDecoderBlock::forward_cached`** (`core/include/ai/transformer.hpp`):
  - Signature: `forward_cached(const Tensor& input, KVCache& kv_cache, std::size_t layer_idx, const std::optional<IntTensor>& key_padding_mask = std::nullopt) -> Tensor`.
  - Validates `!is_grad_enabled()` (throws `std::logic_error`), `!has_cross_attention()` (throws `std::logic_error`), and non-empty rank-3 `(B, T, d_model())` up front before calling `norm1_`, `self_attn_.forward_cached(...)`, residual add, `norm2_`, `ffn_`, and residual add. Under `NoGradGuard` with eval mode (`set_training(false)`), zero backward activation caches and zero `(B, H, T_q, T_k)` attention weight buffers are allocated.

### 2.4 Perplexity & Sampling (`core/include/ai/metrics.hpp`, `core/include/ai/sampling.hpp`)
- **`perplexity(double mean_nll) -> double`** (`core/include/ai/metrics.hpp`):
  - Throws `std::invalid_argument` if `mean_nll` is `NaN` or strictly negative (`< 0.0`). Note that `-0.0` is accepted and returns `1.0`.
  - If `mean_nll` is `+infinity` or `>= std::log(std::numeric_limits<double>::max())`, returns `+infinity` directly without triggering floating-point overflow or `ERANGE`.
  - Otherwise returns `std::exp(mean_nll)` in IEEE-754 `double` precision.
- **`struct SamplingConfig`** (`core/include/ai/sampling.hpp`):
  - `float temperature = 1.0f` (`0.0f` selects deterministic Greedy argmax; must be finite and `>= 0.0f`).
  - `std::size_t top_k = 0` (`0` disables Top-K; `1` is strictly equivalent to Greedy argmax; values `> V` clamp to `V`).
  - `float top_p = 1.0f` (`1.0f` disables nucleus filtering; must be finite and in `(0.0f, 1.0f]`).
  - `float repetition_penalty = 1.0f` (`1.0f` disables penalty; must be finite and `> 0.0f`; values `> 1.0f` penalize repeated tokens).
  - Static convenience factory `greedy()` returning a config with `temperature = 0.0f`.
- **`class Sampler`** (non-copyable, noexcept movable; owns explicit `std::mt19937` state and reusable scratch buffers):
  - Constructor: `explicit Sampler(std::uint32_t seed)` (explicit RNG seed; no global or nondeterministic RNG).
  - `sample(const Tensor& logits, const SamplingConfig& config, std::span<const std::int32_t> generated_tokens = {}) -> std::int32_t`.
  - Accepts non-empty contiguous or strided `logits` of shape `(V,)`, `(1, V)`, or `(1, T, V)` with `V >= 1` and `T >= 1`; always reads the **last position** (`[V]`, `[0, :]`, or `[0, T - 1, :]`). Throws `std::invalid_argument` for unsupported ranks, `batch != 1`, empty tensors, invalid `SamplingConfig`, `NaN` logits in the selected row, or all-`-inf` logits after filtering. Throws `std::out_of_range` if any ID in `generated_tokens` lies outside `[0, V - 1]`.
  - Execution order (strictly defined):
    1. Copy the last-position row into a reusable `double` buffer.
    2. Apply CTRL/HuggingFace repetition penalty once per unique token present in `generated_tokens` (using a reusable byte marker buffer of length `V`, zero hash-table allocation) before Greedy/Temperature/Top-K/Top-P so even Greedy honors repetition penalty.
    3. If `temperature == 0.0f` or `top_k == 1`, return deterministic argmax (breaking ties toward the lowest token index) without advancing the PRNG.
    4. Divide logits by `double(temperature)`.
    5. If `0 < top_k < V`, retain the top `top_k` candidates using `std::partial_sort` ordered by descending logit and ascending token ID for deterministic tie-breaking.
    6. Compute numerically stable `double`-precision softmax over the candidate set (if `max_logit == +inf`, assign uniform probability across all `+inf` candidates).
    7. If `top_p < 1.0f`, ensure candidates are sorted by descending probability (ties broken by ascending token ID), retain the minimal prefix whose cumulative probability is `>= double(top_p)` (always keeping at least the top-1 candidate), and renormalize kept probabilities in `double`.
    8. Draw one token from the kept candidate distribution via `std::uniform_real_distribution<double>(0.0, 1.0)` over `std::mt19937`, falling back to the last kept candidate on cumulative-sum rounding edges.

## 3. Tensor / Matrix Shapes, Memory Layout & Complexity
- **`BPETokenizer`:**
  - Training: worst-case time depends on merge count `M` and shrinking sequence length `N` (incremental or direct adjacent-pair scan over contiguous integer buffers); space `O(N + M)`.
  - Encoding: `O(N log N)` time and `O(N)` auxiliary memory via indexed doubly-linked list + lazy min-heap keyed by `(merge_rank, left_index)` with per-node version counters to skip stale entries. Because every newly merged token receives a strictly larger ID than both operands, any merge involving the new token has strictly higher rank than the current step, guaranteeing exact equivalence to rank-by-rank left-to-right BPE passes.
  - Decoding: `O(total_output_bytes)` time and space.
- **`TokenDataset`:**
  - Storage: `std::vector<std::int32_t>` of length `num_tokens`. Binary header is 24 bytes; payload is `2 * num_tokens` (`UInt16`) or `4 * num_tokens` (`UInt32`) bytes; trailing IEEE 802.3 CRC32 checksum is 4 bytes.
  - `get_batch_into` / `sample_batch_into`: `(B, T)` `IntTensor` outputs, `O(B * T)` time via row-wise `std::memcpy`, zero intermediate `float` buffers and zero heap allocations once `TokenBatch` capacity is warmed.
- **`KVCache` & incremental decoding:**
  - Preallocated memory: `2 * num_layers * B * n_kv_heads * max_seq_len * head_dim * sizeof(float)` bytes, allocated strictly once at construction with 64-byte alignment.
  - Per-layer `append` for `T_new` tokens: `O(B * n_kv_heads * T_new * head_dim)` via contiguous `std::memcpy` per `(b, kv_h)` slot; zero allocations.
  - Per-token decode (`T == 1`, `L` layers, current cache length `T_k`): `O(L * (D^2 + H * T_k * d_k))` compute with zero recomputation of prior K/V projections or prior FFN outputs, versus `O(L * (T_k * D^2 + H * T_k^2 * d_k))` per step under full prefix recomputation. Over generating `G` tokens, total work drops from `O(G^2)` FFN/projection work and `O(G^3)` attention work to `O(G)` projection/FFN work and `O(G^2)` attention work.
- **`Sampler`:**
  - Reuses internal `double`, candidate, and `uint8_t` seen buffers across calls (`O(V)` steady-state capacity, zero heap allocations per token after first call at vocabulary size `V`).
  - Time per token: `O(V + len(generated_tokens))` for Greedy; `O(V log k + len(generated_tokens))` for Top-K; `O(V log V + len(generated_tokens))` for full-vocabulary Top-P.

## 4. Mathematical Formulation & Numerical Invariants
- **BPE lossless round-trip invariant:** For every byte sequence `s` (empty, ASCII, accented UTF-8, multi-byte emoji, newlines, arbitrary raw bytes `0x00..0xFF`), `decode(encode(s, false, false), true) == s` and `decode(encode(s, false, false), false) == s`.
- **BPE deterministic serialization invariant:** Loading a saved `AIBP` v1 file produces identical `vocab_size()`, `special_tokens()`, `encode(s)`, and `decode(ids)` output to the original instance.
- **TokenDataset causal shift invariant:** For every row `b` with start index `i` and every position `t` in `[0, T - 1]`, `target_ids[b, t] == tokens[i + t + 1] == input_ids[b, t + 1]` (for `t < T - 1`), and `input_ids[b, 0] == tokens[i]`.
- **RoPE + KVCache equivalence invariant:** Because RoPE rotates key `k_p` once at global position `p` before storage and rotates query `q_t` at global position `t = cache.seq_len(layer_idx)` during decode, the dot product between rotated `q_t` and cached rotated `k_p` equals the exact full-sequence causal dot product at relative distance `t - p`. Therefore, for any causal `MultiHeadAttention` or `TransformerDecoderBlock` (with or without RoPE, with or without GQA, in eval mode with `NoGradGuard`), prefilling `[0, k)` and decoding `[k, T)` token-by-token produces logits matching full-sequence `forward([0, T))` within `float32` tolerance `< 1e-4` at every step without reallocating any `KVCache` storage buffer.
- **Perplexity:** For finite `mean_nll >= 0.0`, `perplexity(mean_nll) = exp(mean_nll)` in `double`, satisfying `perplexity(0.0) == 1.0` and `perplexity(ln(V)) == V`, and returning `+infinity` cleanly for `mean_nll >= ln(DBL_MAX)`.
- **Repetition Penalty (CTRL):** For each unique token `t` in `generated_tokens` and finite `p > 0`: if `z_t > 0`, `z'_t = z_t / p`; else `z'_t = z_t * p`. For `p > 1`, repeated tokens always receive strictly smaller (or equal when `0`) adjusted logits.
- **Top-P (Nucleus) invariant:** Given descending sorted probabilities `p_(0) >= p_(1) >= ...`, the retained nucleus is the shortest prefix `{0, ..., m}` such that `sum_{j=0..m} p_(j) >= top_p` (with `m >= 0` always). No token outside `{0, ..., m}` can ever be sampled.
- **Eigen 3.4.0 & strict warnings:** Only Eigen 3.4.0 APIs are used. All headers and sources compile cleanly with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` (GCC/Clang) and `/W4 /permissive-` (MSVC). All public symbols pass `doxygen Doxyfile` with `WARN_AS_ERROR = YES`.

## 5. Error Handling & Edge Cases
- **`BPETokenizer`:** rejects empty/duplicate special tokens, `vocab_size < base_vocab_size()`, `vocab_size > INT32_MAX`, `min_frequency == 0`, missing `<bos>`/`<eos>` when requested in `encode`, out-of-range IDs in `decode`/`id_to_token`, and corrupt `AIBP` files (bad magic, unsupported version, truncated payload, trailing bytes, CRC32 mismatch, overflowed counts/lengths, invalid or duplicate merge operands, duplicate or empty special tokens) while leaving existing objects unmutated on load failure. Empty text encodes to `{}` (or `{bos}` / `{eos}` when requested) and decodes to `""`.
- **`TokenDataset`:** rejects `seq_len == 0`, `num_tokens <= seq_len` (including `num_tokens == seq_len` and empty files), negative token IDs in memory or `save_bin`, IDs `> 65535` for `UInt16`, IDs `> INT32_MAX` for `UInt32`, missing/directory paths, bad `AITD` magic/version/dtype/non-zero reserved field, truncation, trailing bytes, CRC32 mismatch, empty `start_indices`, out-of-range start indices, and `batch_size == 0`.
- **`KVCache` / `forward_cached`:** rejects zero dimensions or overflow at `KVCache` construction, out-of-range `layer_idx`, calls outside `NoGradGuard` (`std::logic_error`), cross-attention layers (`std::logic_error`), training mode (`std::logic_error`), non-causal self-attention (`std::logic_error`), mismatched `batch_size`/`n_kv_heads`/`head_dim`, capacity overflow (`pos_offset + T > max_seq_len`), RoPE bound overflow (`pos_offset + T > rope_max_seq_len`), and invalid `key_padding_mask` shapes or values outside `{0, 1}`. All preconditions fail atomically before modifying cache contents or cursors. Resetting an already-empty cache is a safe no-op.
- **`perplexity`:** rejects `NaN` and strictly negative `mean_nll` (`std::invalid_argument`); returns `+infinity` for overflow inputs (`mean_nll >= ln(DBL_MAX)` or `+infinity`).
- **`Sampler`:** rejects non-finite or negative `temperature`, non-finite or out-of-range `top_p` outside `(0.0f, 1.0f]`, non-finite or non-positive `repetition_penalty`, unsupported `logits` rank or `batch != 1`, empty `logits`, `NaN` logits, all-`-inf` rows, and `generated_tokens` IDs outside `[0, V - 1]`. Handles `V == 1`, `top_k > V`, `top_k == 1`, `temperature == 0.0f`, duplicate IDs in `generated_tokens` (penalized strictly once per unique ID), and `+inf` logits cleanly.

## 6. Verification Plan (Spec-TDD)
All four test binaries are registered in `tests/CMakeLists.txt` and follow Red -> Green -> Refactor.

- **`tests/test_bpe.cpp`:**
  - Special token layout (`<pad>=0`, `<bos>=1`, `<eos>=2` default and custom lists), empty/duplicate special token rejection.
  - Deterministic training on repeated corpora, tie-breaking, `min_frequency`, early stop on short/empty text, idempotent retraining.
  - Property-based round-trip checks across seeded ASCII, accented Latin/Spanish UTF-8, multi-byte emojis, newlines, NUL bytes, arbitrary raw byte sequences, empty string, and literal `"<eos>"` text verifying `decode(encode(s)) == s` for both `skip_special = true` and `skip_special = false`.
  - Binary `AIBP` v1 save/load round-trip verifying identical vocabulary, merges, `encode`, and `decode`, plus corruption tests (bad magic, bad version, bit flip/CRC mismatch, truncation, trailing bytes, invalid merge operand, duplicate merge, duplicate special token, overflowed length).
- **`tests/test_token_dataset.cpp`:**
  - In-memory and binary (`UInt16` and `UInt32`) round-trip verifying exact `+1` shift between `input_ids` and `target_ids`, `num_windows() == len - seq_len`, `get_batch_into` buffer reuse, and seeded `sample_batch` reproducibility.
  - Error checks: `len == seq_len`, `len < seq_len`, empty file, 0-token framed 28-byte CRC32 file, `seq_len == 0`, bad magic/version/dtype/reserved, truncation, trailing bytes, CRC32 mismatch and single-bit flip sweeps (including payload bit flips on valid-range `UInt16` and `UInt32` token IDs that specifically trigger the `AITD` CRC32 error), negative IDs, `UInt16` overflow, `UInt32` > `INT32_MAX`, out-of-range start indices, `batch_size == 0`.
- **`tests/test_kv_cache.cpp`:**
  - **Critical numerical equivalence test:** full-sequence causal `forward(0..T)` compared against `prefill(0..k)` + token-by-token `decode(k..T-1)` and chunked prefill across `MultiHeadAttention` and `TransformerDecoderBlock` (both standard MHA and GQA, both with and without RoPE, both `LayerNorm`/`RMSNorm` + `GELU`/`SwiGLU`, and multi-layer stacks `L >= 2`). Asserts max absolute error `< 1e-4` at every step AND identical `key_storage(l).data()` / `value_storage(l).data()` base pointers before prefill, after prefill, after every decode step, and after `reset()`.
  - Padding mask test under `forward_cached` with shape `(B, pos_offset + T)`.
  - `NoGradGuard` enforcement (`std::logic_error` outside `NoGradGuard`), cross-attention rejection, capacity overflow / RoPE overflow leaving cache cursor unmutated, `layer_idx` bounds, `reset()` cursor restoration, and `batch_size > 1` support.
- **`tests/test_sampling.cpp`:**
  - `perplexity`: `0.0 -> 1.0`, `-0.0 -> 1.0`, `log(V) -> V`, huge finite loss (`1000.0`) and `+inf` returning `+inf` without `NaN`/error, `NaN` and negative values throwing `std::invalid_argument`.
  - `Sampler`: Greedy always picks deterministic argmax (lowest-index tie-break); `top_k == 1` matches Greedy across arbitrary temperatures; `top_p` across repeated seeded draws never samples any token outside the minimal cumulative-probability `>= top_p` nucleus (including edge case where top-1 probability already exceeds `top_p`); `repetition_penalty` matches exact CTRL formula for positive, zero, and negative logits and applies strictly once per unique repeated token (including under Greedy); last-position selection for `(V,)`, `(1, V)`, and `(1, T, V)`; exact sequence reproducibility with identical seeds; `V == 1`, `top_k > V`, `+inf` logits, and error cases.
- **Benchmarks (`benchmarks/main.cpp`):**
  - Multi-layer `TransformerDecoderBlock` stack (`RMSNorm + RoPE + GQA + SwiGLU`) under `NoGradGuard` and eval mode comparing `KVCache` prefill + incremental decode vs full prefix recomputation across generated tokens, reporting both `tokens/s` and measured speedup ratio.
- **Quality gate:**
  - Debug with full CI strict `-Werror` flags + `ctest --output-on-failure`.
  - Release with `-DAI_ENABLE_NATIVE_ARCH=ON` + `ctest --output-on-failure` + `ai_bench`.
  - Core-only `-DAI_BUILD_MODELS=OFF` + `ctest --output-on-failure`.
  - `doxygen Doxyfile` (0 warnings).
  - `git diff --check` and `clang-format` clean on changed C++ lines.
