# Feature: Embedding, Tokenizers, and Sequence Data Pipeline

- **Status:** `Implemented`
- **Target Headers:** `core/include/ai/embedding.hpp`, `core/include/ai/tokenizer.hpp`, `core/include/ai/sequence_data.hpp`
- **Target Sources:** `core/src/embedding.cpp`, `core/src/tokenizer.cpp`, `core/src/sequence_data.cpp`
- **Target Tests:** `tests/test_embedding.cpp`, `tests/test_tokenizer.cpp`, `tests/test_sequence_data.cpp`

## 1. Overview & Scope
This feature introduces reusable sequence representation and batching primitives in `ai_core`: a trainable lookup table (`ai::Embedding`) with sparse scatter-add backward, deterministic character- and word-level tokenizers (`ai::CharTokenizer`, `ai::WordTokenizer`) sharing identical reserved token IDs, and a variable-length sequence container and padding collator (`ai::SequenceDataset`, `ai::pad_collate`).

- **In scope (`core/`):**
  - `ai::Embedding`: contiguous row-copy forward over arbitrary rank `>= 1` `ai::IntTensor` indices, optional `padding_idx` pinned to zero in both value and gradient, and sparse row-wise scatter-add backward without allocating a dense one-hot matrix.
  - `ai::CharTokenizer` and `ai::WordTokenizer`: deterministic vocabulary construction, encoding with optional `<bos>` / `<eos>`, decoding with optional special-token filtering, and shared reserved ID constants (`<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3`).
  - `ai::SequenceSample`, `ai::PaddedBatch`, `ai::SequenceDataset`, and `ai::pad_collate`: variable-length sequence collation into `(B, T_max)` `IntTensor` batches, explicit input/target padding masks, and `ignore_index` target filling.
- **Out of scope:**
  - Dataset-specific corpus loaders or downloads (kept outside `core/`), subword tokenizers (BPE/WordPiece), positional encodings (Stage 4), `SequenceDataLoader` wrappers, or sparse optimizer updates (`Optimizer` continues updating dense `Parameter::grad`).

## 2. Public API & Contracts
Namespace: `ai`

### 2.1 `core/include/ai/embedding.hpp`
- **Type:** `class Embedding` (standalone, non-copyable, non-movable). Does not inherit from `ai::Module` because `forward` consumes discrete `ai::IntTensor` indices rather than `ai::Tensor` floats and `backward` returns `void` (non-differentiable integer inputs). Exposes the same parameter-discovery contract (`parameters()`, `named_parameters()`, `zero_grad()`) so enclosing `Module` classes can register and serialize it seamlessly via `ai::io`.
- **Constructor:** `Embedding(Eigen::Index num_embeddings, Eigen::Index embedding_dim, std::uint32_t seed, std::optional<std::int32_t> padding_idx = std::nullopt)`: validates positive dimensions and optional `padding_idx` inside `[0, num_embeddings - 1]`. Initializes `weight_` of shape `(V, D)` deterministically from `std::mt19937(seed)` using `std::normal_distribution<float>(0.0f, 1.0f / sqrt(D))` in row-major `(row, col)` order, then zeroes row `*padding_idx` if provided.
- **Methods:**
  - `forward(const IntTensor& indices) -> Tensor`: validates non-empty rank `>= 1` indices, validates `weight_` parameter invariants, checks every index satisfies `0 <= idx < V` atomically before updating cache, caches an exclusive contiguous copy in `cached_indices_` only when `is_grad_enabled()` is `true`, and returns a contiguous `Tensor` of shape `(d_0, ..., d_{k-1}, D)` populated via contiguous row `std::memcpy`.
  - `backward(const Tensor& grad_output) -> void`: validates a prior grad-enabled `forward()`, exact `grad_output` shape `(*cached_indices_.shape, D)`, and `weight_` invariants atomically before mutating `weight_.grad`. Accumulates rows via sparse scatter-add into `weight_.grad` (handling repeated indices additively) using vectorized Eigen row views, skips `*padding_idx`, and explicitly zeroes row `*padding_idx` of `weight_.grad` when `padding_idx` is set.
  - `parameters() -> std::vector<Parameter*>`: returns `{&weight_}`.
  - `named_parameters() -> std::vector<NamedParameter>`: returns `{{"weight", &weight_}}`.
  - `zero_grad() -> void`: resets `weight_.grad` to zero.
- **Const getters (`const noexcept`):** `num_embeddings() -> Eigen::Index`, `embedding_dim() -> Eigen::Index`, `padding_idx() -> std::optional<std::int32_t>`, `weight() -> const Parameter&`.

### 2.2 `core/include/ai/tokenizer.hpp`
- **Reserved constants (`inline constexpr`):**
  - `kPadTokenId = 0`, `kBosTokenId = 1`, `kEosTokenId = 2`, `kUnkTokenId = 3`.
  - `kPadToken = "<pad>"`, `kBosToken = "<bos>"`, `kEosToken = "<eos>"`, `kUnkToken = "<unk>"`.
- **Type:** `class CharTokenizer` (value type, copyable and movable).
  - Constructor: `explicit CharTokenizer(std::span<const std::string> corpus = {})`: seeds the 4 reserved tokens and optionally calls `fit(corpus)`.
  - `fit(std::span<const std::string> corpus) -> void`: collects all unseen byte values across `corpus`, orders them ascending by `unsigned char` value (`0..255`), and assigns contiguous IDs starting at the current `vocab_size()`.
  - `encode(std::string_view text, bool add_bos = false, bool add_eos = false) const -> std::vector<std::int32_t>`: emits optional `kBosTokenId`, maps each byte to its token ID or `kUnkTokenId`, and emits optional `kEosTokenId`.
  - `decode(std::span<const std::int32_t> ids, bool skip_special = true) const -> std::string`: validates every ID lies in `[0, vocab_size() - 1]`. When `skip_special` is `true`, omits `<pad>`, `<bos>`, and `<eos>` while preserving `"<unk>"` markers; when `false`, emits the literal token string for every ID.
  - `token_to_id(std::string_view token) const noexcept -> std::int32_t`: matches reserved token strings or single-byte tokens; returns `kUnkTokenId` if absent.
  - `id_to_token(std::int32_t id) const -> std::string_view`: returns the token string for `id`, throwing `std::out_of_range` if out of range.
  - Const getters (`const noexcept`): `vocab_size() -> std::size_t` (always `>= 4`), `pad_id()`, `bos_id()`, `eos_id()`, `unk_id()` (all `std::int32_t`).
- **Type:** `class WordTokenizer` (value type, copyable and movable).
  - Splits strictly on locale-independent ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`, `'\f'`, `'\v'`) after casting bytes to `unsigned char`. When `lowercase` is `true`, folds strictly ASCII `'A'..'Z'` to `'a'..'z'` across `fit`, `encode`, and `token_to_id`.
  - Constructor: `explicit WordTokenizer(std::span<const std::string> corpus = {}, std::size_t min_freq = 1, bool lowercase = false)`: validates `min_freq >= 1`, seeds the 4 reserved tokens, and optionally calls `fit(corpus, min_freq)`.
  - `fit(std::span<const std::string> corpus, std::size_t min_freq = 1) -> void`: validates `min_freq >= 1`, counts unseen non-reserved tokens (skipping literals matching `<pad>`, `<bos>`, `<eos>`, `<unk>`), filters by `count >= min_freq`, sorts deterministically by descending frequency then ascending lexicographic order, and assigns contiguous IDs.
  - `encode(std::string_view text, bool add_bos = false, bool add_eos = false) const -> std::vector<std::int32_t>`: emits optional `<bos>`, maps each whitespace-delimited token to its ID or `kUnkTokenId`, and emits optional `<eos>`.
  - `decode(std::span<const std::int32_t> ids, bool skip_special = true) const -> std::string`: validates every ID lies in `[0, vocab_size() - 1]`, omits `<pad>`, `<bos>`, and `<eos>` when `skip_special` is `true` (retaining `"<unk>"`), and joins emitted tokens with a single `' '` separator.
  - `token_to_id(std::string_view token) const noexcept -> std::int32_t`, `id_to_token(std::int32_t id) const -> std::string_view`.
  - Const getters (`const noexcept`): `vocab_size() -> std::size_t`, `lowercase() -> bool`, `pad_id()`, `bos_id()`, `eos_id()`, `unk_id()`.

### 2.3 `core/include/ai/sequence_data.hpp`
- **Struct:** `SequenceSample` holding `std::vector<std::int32_t> input` and `std::vector<std::int32_t> target` (either or both may be empty).
- **Struct:** `PaddedBatch` holding:
  - `IntTensor inputs`: shape `(B, T_in_max)` filled with `pad_id` on trailing pad positions.
  - `IntTensor targets`: shape `(B, T_tgt_max)` filled with `ignore_index` on trailing pad positions.
  - `IntTensor padding_mask`: shape `(B, T_in_max)` with value `1` on `<pad>` positions and `0` on valid positions.
  - `IntTensor target_padding_mask`: shape `(B, T_tgt_max)` with value `1` on `<pad>`/ignored positions and `0` on valid positions (identical convention to `padding_mask`).
  - `std::vector<std::size_t> input_lengths`: original unpadded input lengths of size `B`.
  - `std::vector<std::size_t> target_lengths`: original unpadded target lengths of size `B`.
- **Function:** `pad_collate(std::span<const SequenceSample> samples, std::int32_t pad_id = kPadTokenId, std::int32_t ignore_index = kPadTokenId) -> PaddedBatch`: validates `!samples.empty()` and `pad_id >= 0` (`ignore_index` may be any `std::int32_t`, including negative sentinels such as `-100`), computes `T_in_max` and `T_tgt_max`, handles `T_in_max == 0` or `T_tgt_max == 0` by returning empty `{B, 0}` `IntTensor` instances without dereferencing `data()`, and copies valid elements via `std::memcpy` with zero undefined behavior.
- **Type:** `class SequenceDataset` (non-copyable, move-constructible, move-assignable). Does not inherit from `ai::Dataset` because samples are variable-length integer sequences rather than fixed-shape float tensors.
  - Constructor: `explicit SequenceDataset(std::vector<SequenceSample> samples)`.
  - Methods: `size() const noexcept -> std::size_t`, `empty() const noexcept -> bool`, `at(std::size_t index) const -> const SequenceSample&`, `operator[](std::size_t index) const noexcept -> const SequenceSample&`, `get_batch(std::span<const std::size_t> indices, std::int32_t pad_id = kPadTokenId, std::int32_t ignore_index = kPadTokenId) const -> PaddedBatch`.

## 3. Tensor / Matrix Shapes & Memory Layout
- **`Embedding`:**
  - `weight_` (`Parameter`): contiguous Row-Major `(V, D)`.
  - `indices` (`IntTensor`): arbitrary rank `k >= 1` shape `(d_0, ..., d_{k-1})`, total tokens `N = prod(d_i)`. Non-contiguous views are materialized via `.contiguous()`.
  - Output (`Tensor`): contiguous Row-Major `(d_0, ..., d_{k-1}, D)`.
  - `grad_output` (`Tensor`): shape `(d_0, ..., d_{k-1}, D)` matching the last grad-enabled `forward()`.
- **`PaddedBatch`:**
  - `inputs`, `padding_mask`: contiguous Row-Major `IntTensor` of shape `(B, T_in_max)`. When `T_in_max == 0`, shape is `(B, 0)` with `data() == nullptr`.
  - `targets`, `target_padding_mask`: contiguous Row-Major `IntTensor` of shape `(B, T_tgt_max)`. When `T_tgt_max == 0`, shape is `(B, 0)` with `data() == nullptr`.
- **Ownership & lifetimes:**
  - `Embedding` owns `weight_` and `cached_indices_` by value; `parameters()` returns stable non-owning `Parameter*` pointers for the object lifetime.
  - `SequenceDataset` owns its `std::vector<SequenceSample>`; `PaddedBatch` owns independent `IntTensor` buffers and length vectors.

## 4. Mathematical Formulation & Numerical Invariants
- **`Embedding` forward:** For every flat token position `i` in `[0, N - 1]`, row `i` of output equals row `idx_i` of `weight_.data`. Complexity: `O(N * D)` time and memory.
- **`Embedding` backward (sparse scatter-add):** For every flat token position `i` in `[0, N - 1]`, if `padding_idx` is unset or `idx_i != *padding_idx`, row `idx_i` of `weight_.grad` accumulates `grad_output[i]` additively. If `padding_idx` is set, row `*padding_idx` of `weight_.grad` is explicitly set to `0.0f`. Repeated indices in the same batch sum all corresponding gradient rows. Complexity: `O(N * D)` time, `O(1)` auxiliary memory (no `(N, V)` one-hot matrix).
- **Initialization & RNG:** `Embedding` uses `std::mt19937(seed)` and `std::normal_distribution<float>(0.0f, 1.0f / sqrt(double(D)))` in deterministic row-major order so initial embedding norms remain bounded across embedding dimensions `D`. Row `*padding_idx` is set strictly to `0.0f` after sampling.
- **Mask convention:** Across `sequence_data.hpp` and `attention.hpp`, `padding_mask` uses `1` to denote `<pad>` (masked out) and `0` to denote a valid token, matching `tokens[b, t] == pad_id ? 1 : 0`.
- **Determinism:** Both tokenizers assign IDs deterministically without relying on hash-map iteration order or C locale state.

## 5. Error Handling & Edge Cases
- **`Embedding`:**
  - Constructor throws `std::invalid_argument` if `num_embeddings <= 0`, `embedding_dim <= 0`, or `padding_idx` is negative or `>= num_embeddings`.
  - `forward` throws `std::invalid_argument` if `indices` is empty or any entry is negative or `>= num_embeddings` (checked atomically before modifying `cached_indices_`). Throws `std::logic_error` if `weight_` shape/contiguity invariants are violated.
  - `backward` throws `std::logic_error` if called before a grad-enabled `forward()` (including after `NoGradGuard`), or if `weight_` invariants fail (atomic failure before gradient mutation). Throws `std::invalid_argument` if `grad_output.shape()` differs from `(*cached_indices_.shape, D)`.
- **Tokenizers:**
  - `WordTokenizer` throws `std::invalid_argument` if `min_freq == 0`.
  - `id_to_token` and `decode` throw `std::out_of_range` on negative IDs or IDs `>= vocab_size()`.
  - Empty strings encode to `{}` when `add_bos == false && add_eos == false`, and `{kBosTokenId, kEosTokenId}` when both flags are `true`.
  - Unknown characters/words map silently to `kUnkTokenId` during `encode`.
- **`pad_collate` & `SequenceDataset`:**
  - `pad_collate` throws `std::invalid_argument` if `samples.empty()` or `pad_id < 0`.
  - Empty sequences mixed with non-empty sequences produce padded rows whose mask entries are all `1` and recorded length is `0`.
  - Batches where all sequences are empty produce `{B, 0}` `IntTensor` instances with zero pointer dereferences or UB.
  - `SequenceDataset::at` throws `std::out_of_range` on `index >= size()`. `get_batch` throws `std::invalid_argument` on empty `indices` and `std::out_of_range` on any out-of-range sample index.

## 6. Verification Plan (Spec-TDD)
- **Unit tests:**
  - `tests/test_embedding.cpp`: construction, getters, RNG determinism, `padding_idx` initialized to zero, rank-1 `(N)` and rank-2 `(B, T)` forward, non-contiguous index views, `NoGradGuard`, sparse scatter-add with repeated indices in the same batch, `padding_idx` gradient strictly `0.0f` even across repeated backward calls and corrupted initial pad gradient, `zero_grad()`, negative and `>= V` index exceptions preserving prior cache, corrupted `weight_` invariants, and central finite-difference checks on `weight_.data` (with non-zero upstream weights and repeated indices + `padding_idx`).
  - `tests/test_tokenizer.cpp`: consistent reserved IDs (`0..3`), deterministic vocab ordering for `CharTokenizer` and `WordTokenizer`, `min_freq`, ASCII `lowercase`, reserved-token collision immunity, `<bos>`/`<eos>` flags, `<unk>` fallback, `decode` with `skip_special` true/false, empty strings, whitespace-only strings, and out-of-range exceptions.
  - `tests/test_sequence_data.cpp`: variable lengths, identical lengths, single empty sequence mixed with non-empty sequences, all-empty batch (`T_max == 0`) without UB, negative `ignore_index` (e.g. `-100`), `SequenceDataset` move semantics and bounds checking, and error paths.
- **Quality gate:** Debug strict `-Werror`, Release `-DAI_ENABLE_NATIVE_ARCH=ON`, core-only `-DAI_BUILD_MODELS=OFF`, `doxygen Doxyfile` (0 warnings), `clang-format` on changed lines, and 100% `ctest --output-on-failure`.
