# Feature: Stage 5 Mini-LLM (`models/05_mini_llm/`)

- **Status:** `Implemented`
- **Target Headers:** `models/05_mini_llm/llm_model.hpp`, `models/05_mini_llm/llm_trainer.hpp`, `models/05_mini_llm/llm_generate.hpp`, `models/05_mini_llm/llm_cli.hpp`, `core/include/ai/serialization.hpp` (metadata inspection hook)
- **Target Sources:** `models/05_mini_llm/llm_model.cpp`, `models/05_mini_llm/llm_trainer.cpp`, `models/05_mini_llm/llm_generate.cpp`, `models/05_mini_llm/llm_cli.cpp`, `models/05_mini_llm/main.cpp`, `core/src/serialization.cpp`
- **Target Build Files:** `models/CMakeLists.txt`, `models/05_mini_llm/CMakeLists.txt`, `tests/CMakeLists.txt`
- **Target Tests:** `tests/test_serialization.cpp` (metadata hook), `tests/test_llm_model.cpp` (`llm_model`), `tests/test_llm_e2e.cpp` (`llm_e2e`)

## 1. Overview & Scope
Stage 5B delivers the capstone Mini-LLM static library (`ai_llm_lib`) and CLI executable (`ai_llm`) under namespace `ai::llm`, composing the Stage 5A (`llm_primitives.md`) and Phase 4A (`transformer.md`) `ai_core` primitives into an end-to-end byte-level causal language model pipeline: corpus tokenization (`tokenize`), pre-tokenized causal LM training with gradient accumulation and exact checkpoint resume (`train`), and streaming autoregressive decoding with `KVCache` (`generate`).

The only addition to `core/` is a minimal metadata-inspection hook (`ai::io::read_checkpoint_metadata`) in `serialization.hpp`/`.cpp` so `ai_llm generate` can reconstruct the exact `MiniLLMConfig` from an `AICP` v1 checkpoint without requiring the user to repeat architecture flags on the command line or duplicating `AICP` binary parsing inside `models/`.

- **In scope:**
  - `MiniLLM` decoder-only architecture (`TokenEmbedding -> [Embedding Dropout] -> N x TransformerDecoderBlock (Pre-Norm RMSNorm/LayerNorm, RoPE, MHA/GQA, SwiGLU/GELU) -> FinalNorm -> weight-tied LMHead`) with a dual forward interface: parallel training `forward()` and cached inference `forward_cached()`.
  - Strict embedding/head **weight tying** sharing a single `(V, D)` `Parameter*` (`padding_idx = std::nullopt`) with zero duplicated parameters in `parameters()` / `named_parameters()`, single canonical name `"embedding.weight"`, and additive gradient accumulation from both the output projection and token lookup paths.
  - Reusable training engine (`train_llm`, `evaluate_llm`) with automatic 2D+ weight-decay `AdamW` `ParamGroup`s, per-step `WarmupCosineLR`, global L2 `clip_grad_norm`, `grad_accum_steps`, overflow-safe `perplexity`, deterministic step-seeded window sampling for exact `--resume`, structured interval logging, and separate `best.ckpt` / `latest.ckpt` atomic `AICP` v1 checkpoints.
  - Streaming inference helper (`generate_stream`) running strictly under `TrainingModeGuard(false)` and `NoGradGuard`, using exact-capacity `KVCache` prefill plus token-by-token decode and `ai::Sampler`.
  - Strict CLI executable `ai_llm` implementing subcommands `tokenize`, `train`, and `generate`.
  - `README.md` project closure summarizing all 5 completed stages, `ai_llm` usage examples, and real CPU-measured `tokens/s` for training and `KVCache` generation.
- **Out of scope:**
  - Untied embedding/head modes, Sinusoidal positional encoding variants, speculative factories/registries, or multi-sequence batched generation.
  - Any modification to `Embedding`, `Linear`, `TransformerDecoderBlock`, `KVCache`, `BPETokenizer`, `TokenDataset`, `Sampler`, or `models/04_transformer/`.
  - Distributed/GPU execution, mixed precision, or beam search.

## 2. Public API & Contracts
Acyclic intra-stage header order: `llm_model.hpp` has no intra-stage dependencies; `llm_trainer.hpp` and `llm_generate.hpp` include only `llm_model.hpp`; `llm_cli.hpp` includes `llm_model.hpp`; `main.cpp` orchestrates all four headers. All public symbols require complete Doxygen documentation (`@brief`, `@param`, `@return`, `@throws`).

### 2.1 `core/` Hook (`core/include/ai/serialization.hpp`)
- **`ai::io::read_checkpoint_metadata(const std::filesystem::path& path) -> Metadata`:**
  - Validates file existence, non-directory path, 24-byte `AICP` v1 header (magic, version, allowed flags, known section mask, required parameter section bit), exact `payload_size` against EOF (zero trailing bytes), and IEEE 802.3 CRC32 trailer when flagged.
  - Parses and returns the key-sorted `Metadata` section if the metadata section bit is set (rejecting duplicate keys or truncated/overflowed lengths), or an empty `Metadata` map otherwise. Leaves full tensor/optimizer/scheduler validation to `load_checkpoint()`.

### 2.2 `models/05_mini_llm/llm_model.hpp`
Namespace: `ai::llm`.

- **`to_string(ai::NormType)` / `to_string(ai::FFNType)` (`noexcept`):** Return canonical lowercase strings (`"rmsnorm"`, `"layernorm"`, `"swiglu"`, `"gelu"`) or `"unknown"`.
- **`default_d_ff(Eigen::Index d_model, ai::FFNType ffn_type) -> Eigen::Index`:** Computes default FFN hidden width when omitted by CLI: `4 * d_model` for `GELU`, and `((8 * d_model / 3 + 7) / 8) * 8` (minimum `8`) rounded up to a multiple of `8` for `SwiGLU`. Rejects `d_model <= 0` or invalid `FFNType`.
- **`struct MiniLLMConfig`:**
  - `vocab_size` (`Eigen::Index`, default `0`; must be in `[1, INT32_MAX]`).
  - `d_model` (`Eigen::Index`, default `128`), `n_layers` (`std::size_t`, default `4`), `n_heads` (`Eigen::Index`, default `4`), `n_kv_heads` (`Eigen::Index`, default `0`, meaning `n_heads`), `d_ff` (`Eigen::Index`, default `0`, resolved via `default_d_ff` when `0`).
  - `max_seq_len` (`Eigen::Index`, default `128`), `norm_type` (`ai::NormType`, default `ai::NormType::RMSNorm`), `ffn_type` (`ai::FFNType`, default `ai::FFNType::SwiGLU`), `dropout` (`float`, default `0.0f`), `rope_base` (`float`, default `10000.0f`), `seed` (`std::uint32_t`, default `42U`).
- **`validate_config(const MiniLLMConfig& config)`:** Rejects invalid enums, `vocab_size` outside `[1, INT32_MAX]`, non-positive `d_model`, `n_layers`, `n_heads`, `max_seq_len`, negative `n_kv_heads` or `d_ff`, `d_model % n_heads != 0`, `n_heads % resolved_kv_heads != 0`, odd `head_dim` (`d_model / n_heads`), non-finite or out-of-range `dropout` outside `[0.0f, 1.0f)`, and non-finite or `<= 1.0f` `rope_base`.
- **`build_param_groups(ai::Module& model, float weight_decay) -> std::vector<ai::ParamGroup>`:** Validates finite `weight_decay >= 0.0f`, deduplicates `model.named_parameters()`, and places all parameters named `"bias"`, ending in `".bias"`, or having `data.rank() == 1` into `no_decay` (`weight_decay = 0.0f`); all remaining 2D+ tensors (including the single tied `"embedding.weight"` matrix) go into `decay` (`weight_decay = weight_decay`). Preserves first-appearance order and omits empty groups.
- **`class MiniLLM final : public ai::Module`:**
  - Non-copyable, non-movable (via `Module`) owning `embedding_` (`ai::Embedding(vocab_size, d_model, seed_0, std::nullopt)` with `padding_idx = std::nullopt` so vocabulary row `0` participates fully in tied `LMHead` projection and gradients), `emb_drop_` (`ai::Dropout`, applied when `dropout > 0.0f`), `n_layers` causal decoder-only `ai::TransformerDecoderBlock`s (`has_cross_attention = false`, `use_rope = true`, `use_bias = false`, `norm_eps = 1e-6f` for `RMSNorm` / `1e-5f` for `LayerNorm`), and `final_norm_` (`RMSNorm` or `LayerNorm`). Child seeds derive deterministically via `ai::models::derive_seed`.
  - Holds a validated non-owning `Parameter*` (`tied_weight_`) obtained from `embedding_.parameters()` representing the shared `(V, D)` matrix used by both lookup and the bias-free output projection `logits = h * W^T`.
  - **`forward_tokens(const ai::IntTensor& input_ids) -> ai::Tensor`:** Validates non-empty rank-2 `(B, T)`, `T <= max_seq_len`, and all token IDs in `[0, V - 1]`. Runs embedding, optional dropout, causal decoder blocks at offset `0`, `final_norm_`, and tied `LMHead` projection returning contiguous `(B, T, V)` logits. When `ai::is_grad_enabled()`, stores an owned contiguous copy of post-norm hidden states `h` in a reusable buffer for backward and records `cached_logits_shape_`.
  - **`backward_tokens(const ai::Tensor& grad_logits) -> void`:** Requires prior grad-enabled `forward_tokens()` and active `ai::is_grad_enabled()` (`std::logic_error` otherwise). Validates `grad_logits.shape() == cached_logits_shape_` and `tied_weight_` shape/contiguity invariants atomically before mutating gradients. Computes `d_h = dy_2d * W`, accumulates `tied_weight_->grad += dy_2d^T * h_2d` via `accumulate_grad_noalias`, propagates backward through `final_norm_`, reverse `blocks_`, optional `emb_drop_`, and finally calls `embedding_.backward(d_h)` which scatter-adds into the exact same `tied_weight_->grad` buffer without zeroing any row.
  - **`forward_cached(const ai::IntTensor& input_ids, ai::KVCache& kv_cache) -> ai::Tensor`:** Requires `!ai::is_grad_enabled()` and `!is_training()` (`std::logic_error` otherwise). Validates atomically before mutating `kv_cache`: non-empty rank-2 `(B, T)`, all token IDs in `[0, V - 1]`, `kv_cache.num_layers() == n_layers`, `kv_cache.batch_size() == B`, `kv_cache.n_kv_heads() == resolved_kv_heads`, `kv_cache.head_dim() == head_dim`, uniform layer cursor `pos_offset == kv_cache.seq_len(l)` across all layers `l`, overflow-safe `pos_offset + T <= kv_cache.max_seq_len()`, and overflow-safe `pos_offset + T <= max_seq_len`. Runs embedding, optional dropout, `blocks_[l]->forward_cached(h, kv_cache, l)`, `final_norm_`, and tied `LMHead` projection returning contiguous `(B, T, V)` logits without touching any backward activation cache.
  - **`make_kv_cache(std::size_t batch_size = 1, std::size_t max_seq_len = 0) const -> ai::KVCache`:** Convenience factory constructing a `KVCache` matching `(n_layers, batch_size, resolved_kv_heads, resolved_max_seq_len, head_dim)`, using `config().max_seq_len` when `max_seq_len == 0`.
  - `Module::forward(const Tensor&)` and `Module::backward(const Tensor&)` throw `std::logic_error` directing callers to `forward_tokens()` / `backward_tokens()`.
  - `parameters()` / `named_parameters()`: deduplicated lists under prefixes `"embedding."`, `"blocks.<i.>."`, `"final_norm."`. The tied `(V, D)` weight appears exactly once as `"embedding.weight"`.
  - `set_training(bool)` propagates to `emb_drop_`, all blocks, and `final_norm_`.
  - `config() const noexcept -> const MiniLLMConfig&`, `resolved_kv_heads() const noexcept -> Eigen::Index`, `head_dim() const noexcept -> Eigen::Index`.

### 2.3 `models/05_mini_llm/llm_trainer.hpp`
Namespace: `ai::llm`.

- **`struct TokenSplit` & `split_tokens_contiguous(std::span<const std::int32_t> tokens, std::size_t seq_len, float val_split) -> TokenSplit`:**
  - Validates `seq_len > 0` and finite `val_split` in `[0.0f, 1.0f)`.
  - When `val_split == 0.0f`, disables validation splitting and puts the entire token stream in `train`.
  - When `val_split > 0.0f`, computes `val_len = floor(tokens.size() * val_split)` and splits the token stream **contiguously** (prefix `[0, tokens.size() - val_len)` for `train`, suffix `[tokens.size() - val_len, tokens.size())` for `val`) with zero overlapping windows between splits whenever both `val_len > seq_len` and `tokens.size() - val_len > seq_len`. If the corpus is too short for a valid split, returns all tokens in `train` and leaves `val` empty.
- **`struct LLMTrainOptions`:**
  - `total_steps` (`std::size_t`, default `500`), `start_step` (`std::size_t`, default `0`), `stop_at_step` (`std::optional<std::size_t>`, stops cleanly after saving `latest.ckpt` at that step when set).
  - `batch_size` (`std::size_t`, default `16`), `grad_accum_steps` (`std::size_t`, default `1`).
  - `clip_norm` (`std::optional<double>`, default `1.0`).
  - `log_every` (`std::size_t`, default `10`), `eval_every` (`std::size_t`, default `50`), `eval_batches` (`std::size_t`, default `8`), `save_every` (`std::size_t`, default `50`).
  - `seed` (`std::uint32_t`, default `42U`).
  - `save_dir` (`std::optional<std::filesystem::path>`), `checkpoint_metadata` (`ai::io::Metadata`), `initial_best_loss` (`float`, default `+inf`).
- **`struct LLMStepMetrics`:**
  - `step` (`std::size_t`, 1-based cumulative), `total_steps` (`std::size_t`), `loss` (`double`, mean step cross-entropy), `val_loss` (`std::optional<double>`), `perplexity` (`double`, `ai::perplexity(val_loss.value_or(loss))`), `lr` (`float`, effective LR applied at this step), `grad_norm` (`double`, pre-clip total norm or `0.0` when unclipped), `tokens_per_sec` (`double`, interval training tokens/s), `skipped` (`bool`, true if non-finite grad norm skipped the optimizer step).
- **`struct LLMEvalResult`:** `loss` (`double`), `perplexity` (`double`).
- **`struct LLMTrainResult`:** `final_step` (`std::size_t`), `last_loss` (`double`), `last_val_loss` (`std::optional<double>`), `best_loss` (`float`), `best_step` (`std::size_t`), `skipped_steps` (`std::size_t`), `saved_best` (`bool`), `saved_latest` (`bool`).
- **`evaluate_llm(MiniLLM& model, const ai::TokenDataset& val_dataset, std::size_t batch_size, std::size_t num_batches, std::uint32_t seed) -> LLMEvalResult`:** Runs strictly under `TrainingModeGuard(model, false)` and `NoGradGuard`. Reuses a single `ai::TokenBatch` buffer across batches, samples `num_batches` deterministic windows from `std::mt19937(seed)`, evaluates `CrossEntropyLoss(Reduction::Sum)` accumulated in `double`, divides by total target tokens (`num_batches * batch_size * seq_len`), and returns `{mean_loss, ai::perplexity(mean_loss)}`.
- **`train_llm(...) -> LLMTrainResult`:**
  - Accepts `MiniLLM&`, `ai::Optimizer&`, `const ai::TokenDataset& train_dataset`, `const LLMTrainOptions&`, optional `ai::LRScheduler* scheduler`, optional `const ai::TokenDataset* val_dataset`, optional `StepCallback on_log`, and optional `StepCallback on_eval`.
  - Validates datasets match `model.config().max_seq_len >= dataset.seq_len()`, `total_steps >= start_step`, `batch_size > 0`, `grad_accum_steps > 0`, positive finite `clip_norm` when set, positive `log_every`/`eval_every`/`eval_batches`/`save_every`, finite or `+inf` `initial_best_loss`, and non-empty `save_dir` when set (creating missing directories via `std::filesystem::create_directories` and rejecting existing regular files).
  - For each optimizer step `s` from `start_step + 1` to `total_steps`:
    1. Derives deterministic per-step PRNG `std::mt19937(ai::models::derive_seed(options.seed, static_cast<std::uint32_t>(s)))` so resuming from any completed step replays the exact same future mini-batches as an uninterrupted run.
    2. Calls `optimizer.zero_grad()`, accumulates `grad_accum_steps` micro-batches into a reused `ai::TokenBatch`, runs `forward_tokens` -> `CrossEntropyLoss(Reduction::Mean)` -> scales `grad_logits` in place by `1.0f / float(grad_accum_steps)` -> `backward_tokens`.
    3. Clips gradients via `ai::clip_grad_norm(optimizer.parameters(), *clip_norm)` when enabled. If `grad_norm` is finite, captures `last_lr = optimizer.lr()`, executes `optimizer.step()`, and calls `scheduler->step()` if non-null; otherwise marks `skipped = true` and leaves weights and scheduler unchanged.
    4. Tracks interval active tokens (`batch_size * seq_len * grad_accum_steps` per step) and elapsed wall time using `std::chrono::steady_clock` excluding evaluation time.
    5. Triggers `evaluate_llm` at `s % eval_every == 0` or `s == end_step` (when `val_dataset != nullptr`). Updates `best.ckpt` atomically strictly on validation evaluation steps (monitoring `val_loss`) when `val_dataset != nullptr`, or on every step (monitoring step `loss`) when `val_dataset == nullptr`, whenever finite monitored loss strictly improves over `best_loss`.
    6. Writes `latest.ckpt` atomically at `s % save_every == 0` or `s == total_steps`, recording metadata `"step"`, `"best_loss"` (float32 round-trip), `"loss"`, optional `"val_loss"`, and `"perplexity"` (IEEE-754 `double` round-trip so `perplexity` never overflows `float` when `loss > 88.72`), plus `"seed"`, `"batch_size"`, and `"grad_accum_steps"`.
    7. Invokes `on_log` at `s == start_step + 1`, `s % log_every == 0`, or `s == total_steps`, and `on_eval` whenever evaluation runs.

### 2.4 `models/05_mini_llm/llm_generate.hpp`
Namespace: `ai::llm`.

- **`using TokenStreamCallback = std::function<void(std::int32_t token_id, std::string_view text_piece)>;`**
- **`class Utf8StreamBuffer`:** Small stateful UTF-8 framing helper retaining incomplete trailing multi-byte UTF-8 codepoint bytes between consecutive token pieces. `push(std::string_view)` returns only complete UTF-8 sequences (releasing invalid standalone bytes immediately so streaming never stalls), and `flush()` returns any trailing incomplete bytes at end of generation.
- **`struct GenerateResult`:** `prompt_ids` (`std::vector<std::int32_t>`), `generated_ids` (`std::vector<std::int32_t>`), `stopped_on_eos` (`bool`), `stopped_on_max_seq_len` (`bool`), `prompt_tokens` (`std::size_t`), `generated_tokens` (`std::size_t`), `prefill_seconds` (`double`), `decode_seconds` (`double`).
- **`evaluate_llm` & `generate_stream` eval-mode invariant:** Both unconditionally acquire `ai::TrainingModeGuard(model, false)` together with `ai::NoGradGuard`, guaranteeing that a model configured with `dropout > 0.0f` never applies dropout during evaluation or `KVCache` generation, and restoring the caller's prior training mode on normal return or exception.
- **`generate_stream(MiniLLM& model, const ai::BPETokenizer& tokenizer, std::string_view prompt, std::size_t max_new_tokens, const ai::SamplingConfig& sampling_config, std::uint32_t seed, const TokenStreamCallback& on_token = {}) -> GenerateResult`:**
  - Validates `tokenizer.vocab_size() == model.config().vocab_size` and validates `sampling_config` (`temperature`, `top_p`, `repetition_penalty`) **before** any early return when `max_new_tokens == 0`. Encodes `prompt` via `tokenizer.encode(prompt, false, false)`. If the encoded prompt is empty, starts with `{*tokenizer.bos_id()}` when `<bos>` is configured; otherwise throws `std::invalid_argument` explicitly.
  - Validates `prompt_ids.size() <= model.config().max_seq_len` before allocating `KVCache` or running prefill (throws `std::out_of_range` if the prompt exceeds `max_seq_len`).
  - Enters `ai::TrainingModeGuard(model, false)` and `ai::NoGradGuard`.
  - When `max_new_tokens == 0`, returns immediately without allocating a `KVCache`.
  - Otherwise computes overflow-safe exact capacity `cache_cap = min(max_seq_len, prompt_ids.size() + max_new_tokens - 1)`, allocates a single `KVCache` via `model.make_kv_cache(1, cache_cap)`, prefills `prompt_ids` as `(1, T_prompt)`, seeds `ai::Sampler(seed)` and `seen_ids` (initialized with `prompt_ids` so CTRL repetition penalty covers prompt context too), and runs up to `max_new_tokens` decode iterations:
    - Samples `next_id` from the last-position logits.
    - Stops immediately without emitting when `tokenizer.eos_id().has_value() && next_id == *tokenizer.eos_id()`, setting `stopped_on_eos = true`.
    - Appends `next_id` to `generated_ids` and `seen_ids`, decodes `{&next_id, 1}` with `skip_special = true`, and invokes `on_token(next_id, piece)` immediately for streaming output.
    - Stops cleanly if `t + 1 == max_new_tokens`.
    - If `cache.seq_len(0) >= model.config().max_seq_len`, stops cleanly setting `stopped_on_max_seq_len = true` instead of throwing after tokens have already been streamed.
    - Otherwise feeds `(1, 1)` `next_id` into `model.forward_cached(step_ids, cache)` for the next iteration.
  - Records separate `prefill_seconds` and `decode_seconds` using `std::chrono::steady_clock`.

### 2.5 `models/05_mini_llm/llm_cli.hpp` & `main.cpp`
Namespace: `ai::llm`.

- **`enum class Subcommand`:** `Help`, `Tokenize`, `Train`, `Generate`.
- **`struct TokenizeConfig`:** `input_path`, `vocab_size` (default `512`), `min_freq` (default `2`), `dtype` (`ai::TokenDType::UInt32`), `out_tokenizer_path`, `out_tokens_path`.
- **`struct TrainConfig`:** `tokens_path`, `tokenizer_path`, `val_tokens_path` (optional), `val_split` (default `0.1f`, finite in `[0.0f, 1.0f)`, `0.0f` disables splitting; rejected if explicitly combined with `val_tokens_path`), `val_split_explicit` (`bool`), `n_layers` (default `4`), `n_heads` (default `4`), `n_kv_heads` (default `0`), `d_model` (default `128`), `d_ff` (default `0`), `seq_len` (default `128`), `norm_type` (`RMSNorm`), `ffn_type` (`SwiGLU`), `dropout` (default `0.0f`), `batch_size` (default `16`), `grad_accum_steps` (default `1`), `steps` (default `500`, total target steps), `stop_at_step` (optional, must be in `[1, steps]`), `lr` (default `3e-4f`, plus `lr_explicit`), `min_lr` (optional, defaults to `0.1f * lr`, plus `min_lr_explicit`), `weight_decay` (default `0.01f`, plus `weight_decay_explicit`), `warmup_steps` (optional, defaults to `min(steps, max(1, steps / 10))`), `clip_norm` (default `1.0f`), `log_every` (default `10`), `eval_every` (default `50`), `eval_batches` (default `8`), `save_every` (default `50`), `save_dir` (`std::filesystem::path`, default `"ckpts"`), `resume_path` (optional), `seed` (default `42U`).
- **`struct GenerateConfig`:** `checkpoint_path`, `tokenizer_path`, `prompt` (`std::string`), `max_new_tokens` (default `64`), `sampling` (`ai::SamplingConfig`: default `temperature = 0.8f`, `top_k = 40`, `top_p = 0.9f`, `repetition_penalty = 1.1f`), `seed` (default `42U`).
- **`struct CLIConfig`:** holds `subcommand` and the three config structs.
- **`parse_args(int argc, char* argv[]) -> CLIConfig`:** Uses `ai::models` strict `std::from_chars` helpers (`cli_utils.hpp`). Requires a valid first subcommand (`tokenize`, `train`, `generate`, or `-h`/`--help`). Rejects missing required flags, unknown/positional args, empty paths, invalid enums, malformed numbers, domain violations (including `--kv-heads` and `--d-ff` exceeding `[0, INT32_MAX]`, and `--min-lr > --lr` on non-resume runs or when `--lr` is explicitly provided), and `MiniLLMConfig` divisibility/even-`head_dim` failures upfront. `usage_text()` documents `-h, --help` and the exact default `--warmup-steps` formula `min(steps, max(1, steps/10))`.
- **`compute_tokenizer_fingerprint(const ai::BPETokenizer& tokenizer) -> std::string`:** Computes a deterministic 64-bit FNV-1a hex fingerprint over `special_tokens` and all length-prefixed `id_to_token(i)` entries in `[0, vocab_size())`, stored in checkpoint metadata as `"tokenizer_hash"` to catch tokenizer mismatches on `--resume` and `generate`.
- **`compute_dataset_crc32(std::span<const std::int32_t> tokens) -> std::string`:** Computes a deterministic 8-character lowercase hex IEEE 802.3 CRC32 checksum over the little-endian `uint32_t` representation of `tokens`, stored as `"dataset_crc32"` (and `"val_dataset_crc32"` when `--val-tokens` is provided) alongside `"num_tokens"` (and `"val_num_tokens"`) to detect dataset changes on `--resume`.
- **`main.cpp` checkpoint metadata keys:** `"arch"` (`"mini_llm"`), `"vocab_size"`, `"layers"`, `"heads"`, `"kv_heads"`, `"d_model"`, `"d_ff"`, `"seq_len"`, `"norm"`, `"ffn"`, `"dropout"`, `"rope_base"`, `"tie_weights"` (`"true"`), `"tokenizer_hash"`, `"seed"`, `"batch_size"`, `"grad_accum_steps"`, `"val_split"` (float32 round-trip or `"external"` with `--val-tokens`), `"num_tokens"`, `"dataset_crc32"` (plus optional `"val_num_tokens"`, `"val_dataset_crc32"`), `"step"`, `"best_loss"`, `"loss"`, optional `"val_loss"`, `"perplexity"`.
- **Logging & streaming output:**
  - `tokenize`: prints corpus bytes, vocab size, merges, token count, compression ratio, and output paths.
  - `train`: prints model header (`params`, architecture fields, split sizes), structured log lines `step=<S>/<T> | loss=<L> | val_loss=<V|n/a> | ppl=<P> | lr=<LR> | grad_norm=<GN> | tok/s=<TPS>`, and final saved paths. On `--resume`, strictly rejects mismatched `--steps != scheduler.total_steps()`, mismatched `val_split`, or mismatched dataset fingerprint (`num_tokens`, `dataset_crc32`, and external `val_num_tokens`/`val_dataset_crc32`) before step 1; warns on `std::cerr` if explicit optimizer/scheduler flags (`--lr`, `--min-lr`, `--weight-decay`, `--warmup-steps`) are overridden by checkpoint state or if `seed`, `batch_size`, or `grad_accum_steps` differ from (or are absent in) checkpoint metadata; and exits `0` cleanly with a notice when the restored `step >= steps` without overwriting checkpoints.
  - `generate`: reconstructs `MiniLLM` directly from `ai::io::read_checkpoint_metadata`, loads weights-only checkpoint, verifies `"arch"`, `"tie_weights"`, `"vocab_size"`, and `"tokenizer_hash"`, streams output through `Utf8StreamBuffer` (emitting `cfg.prompt` only after `generate_stream` passes all pre-checks so error exits leave `stdout` clean, flushing only complete UTF-8 sequences during decoding and draining any trailing incomplete bytes at end of generation), prints trailing newline, and writes brief decode throughput stats (`prefill tok/s`, `decode tok/s`) to `std::cerr` so stdout contains clean generated text.

## 3. Tensor / Matrix Shapes, Memory Layout & Complexity
- **Token windows (`TokenBatch`):** contiguous Row-Major `ai::IntTensor` `(B, T)` with zero padding and zero `float` expansion.
- **Hidden activations:** contiguous Row-Major `ai::Tensor` `(B, T, D)`.
- **Logits:** contiguous Row-Major `ai::Tensor` `(B, T, V)` computed via flattened `(B * T, D) * (D, V)` GEMM against transposed `(V, D)` `tied_weight_`.
- **Weight-tied parameter count:** single `(V, D)` parameter matrix saves `V * D * sizeof(float)` bytes of weights, gradients, and AdamW moments (`m`, `v`).
- **Cached backward state (`MiniLLM`):** retains one reusable `(B, T, D)` tensor of post-norm hidden states in `forward_tokens()` when grad is enabled; `forward_cached()` never allocates or modifies backward caches.
- **Complexity:**
  - Training step: `O(grad_accum * n_layers * (B * T * D * d_ff + B * T^2 * D) + grad_accum * B * T * D * V)` with all matrix multiplications vectorized over mini-batches via Eigen `noalias()`.
  - Inference decode step (`T == 1`, cache length `T_k`): `O(n_layers * (D * d_ff + H * T_k * d_k) + D * V)` with zero prefix recomputation.

## 4. Mathematical Formulation & Numerical Invariants
- **Weight tying gradient identity:** For scalar loss `L(logits)` with `h = f(E[x])`, `logits = h * W^T`, and `E = W`: the exact total gradient with respect to `W` is `dL/dW = (dL/dlogits)^T * h + scatter_add(x, dL/dE)`. Setting `padding_idx = std::nullopt` ensures row `0` retains its full additive gradient from both terms.
- **Exact `forward_cached` equivalence:** For any causal `MiniLLM` in eval mode under `NoGradGuard`, prefilling `[0, k)` and decoding `[k, T)` token-by-token (or in arbitrary chunks) matches full-sequence `forward_tokens([0, T))` within `float32` tolerance `< 1e-4` across every position and leaves `KVCache` storage base pointers identical throughout.
- **Loss, perplexity & gradient accumulation:** `CrossEntropyLoss` composes stabilized `LogSoftmax` + `NLLLoss`. Equal-size unpadded micro-batches scale `grad_logits` by `1.0 / grad_accum_steps` prior to backward, mathematically matching the gradient of the mean loss across the effective batch `B * grad_accum_steps * T`. Losses, gradient norms, perplexity, and throughput accumulate in IEEE-754 `double`.
- **Decoupled weight decay & exact resume:** `AdamW` applies weight decay strictly to the 2D+ `decay` group (`embedding.weight` included once; 1D norm weights and biases strictly in `no_decay`). Step-seeded `derive_seed(seed, step)` window sampling combined with `AICP` v1 checkpointing of model + `AdamW` + `WarmupCosineLR` + `best_loss` guarantees exact continuation on `--resume`.
- **Eigen 3.4.0 & strict warnings:** Uses only Eigen 3.4.0 APIs. Compiles cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` (GCC/Clang) and `/W4 /permissive-` (MSVC). All public symbols pass `doxygen Doxyfile` with `WARN_AS_ERROR = YES`.

## 5. Error Handling & Edge Cases
- **`MiniLLM`:** rejects invalid configs (including `vocab_size > INT32_MAX`), odd `head_dim`, non-rank-2 or empty `input_ids`, out-of-range token IDs, `T > max_seq_len`, calls to `backward_tokens()` before grad-enabled forward or under `NoGradGuard`, calls to `forward_cached()` outside `NoGradGuard` or while `is_training()` is true, mismatched `KVCache` dimensions, non-uniform per-layer `KVCache` cursors, capacity overflow (`pos_offset + T > cache.max_seq_len()` or `> config.max_seq_len`), and unsupported `Module::forward`/`backward` overloads. All `forward_cached` checks execute atomically before mutating `kv_cache`.
- **`train_llm` / `evaluate_llm`:** rejects empty/mismatched datasets (`seq_len > max_seq_len`), zero batch/accum/interval/eval counts, `total_steps < start_step`, invalid `clip_norm`, `NaN`/`-inf` `initial_best_loss`, and file-path collisions on `save_dir`. Skips optimizer and scheduler steps on non-finite gradient norm without corrupting model weights.
- **`generate_stream`:** rejects tokenizer/model vocabulary mismatch, empty prompt with no `<bos>` token configured (`std::invalid_argument`), and prompts strictly longer than `max_seq_len` (`std::out_of_range`, thrown before prefill). Reaching `max_seq_len` during autoregressive decoding stops cleanly (`stopped_on_max_seq_len = true`) rather than throwing after tokens have already been streamed. Handles `max_new_tokens == 0`, immediate `<eos>`, and raw multi-byte UTF-8 byte tokens split across consecutive BPE pieces cleanly.
- **`parse_args` / `main.cpp`:** rejects unknown subcommands, missing flags, conflicting values (including explicit `--val-split` with `--val-tokens`), out-of-range sampling/training params (including `--val-split` outside `[0.0, 1.0)` and `--stop-at-step` outside `[1, steps]`), empty corpus files in `tokenize`, corrupt or missing checkpoints, metadata/tokenizer fingerprint mismatches on `--resume` or `generate`, mismatched `--steps != scheduler.total_steps()` on `--resume`, and exits `1` with descriptive `stderr` diagnostics.
- **`read_checkpoint_metadata`:** rejects missing/directory paths, truncated headers, bad magic/version/flags/sections, `payload_size` mismatches, trailing bytes, CRC32 mismatches, duplicate metadata keys, and overflowed string lengths.

## 6. Verification Plan (Spec-TDD)
- **`tests/test_serialization.cpp` (hook tests):**
  - `read_checkpoint_metadata` round-trips sorted metadata, returns empty map when metadata section is absent, and rejects corrupt CRC32, truncation, trailing bytes, bad magic, and directory/missing paths.
- **`tests/test_llm_model.cpp` (registered as `llm_model` when `TARGET ai_llm_lib`):**
  - **Weight tying finite-difference check (`tests/grad_check.hpp`):** confirms `parameters()` / `named_parameters()` expose a single `"embedding.weight"` pointer, zero duplicate pointers, and central finite-difference gradient on the shared `(V, D)` weight matrix matches the analytic gradient (explicitly covering token ID `0` and repeated tokens) — proving neither doubled nor dropped contributions.
  - **`forward_cached` numerical equivalence:** full-sequence `forward_tokens(0..T)` vs prefill `(0..k)` + token-by-token decode `(k..T-1)` and chunked prefill across `RMSNorm + SwiGLU + GQA` and `LayerNorm + GELU + MHA`, asserting max abs error `< 1e-4` and invariant `KVCache` storage base pointers.
  - **Param groups & errors:** `build_param_groups` places tied `"embedding.weight"` once in `decay` and all 1D norm weights/biases in `no_decay`; `NoGradGuard` enforcement, non-uniform `KVCache` cursor rejection, capacity overflow leaving cursors unchanged, `Module::forward`/`backward` throwing `std::logic_error`.
  - **Trainer resume determinism:** uninterrupted `train_llm` over 12 steps vs 6 steps -> atomic checkpoint -> reload -> 6 resumed steps (same `total_steps = 12`) verifies bitwise-identical step-12 loss, LR, and final parameters, plus `grad_accum_steps > 1` equivalence against a single large batch when micro-batches concatenate.
  - **Eval/dropout RAII, generation edge cases & CLI parsing:** `evaluate_llm` and `generate_stream` force eval mode with `TrainingModeGuard` + `NoGradGuard` (deterministic repeated outputs even when `dropout > 0.0f`, training mode restored on exit); `generate_stream` seed determinism, temperature > 0 divergence on different seeds, `<eos>` early stop, `max_new_tokens == 0`, empty prompt with `<bos>` vs without `<bos>` (throws), prompt `> max_seq_len` (throws before prefill), autoregressive loop stopping cleanly upon reaching `max_seq_len` (`stopped_on_max_seq_len == true`, including `prompt.size() == max_seq_len`), contiguous `--val-split` non-overlap and `--val-split 0` disabling split, and full `parse_args` coverage across `tokenize`, `train`, `generate`, `--help`, and error paths.
- **`tests/test_llm_e2e.cpp` (registered as `llm_e2e` when `TARGET ai_llm`):**
  - Generates a synthetic repetitive mini-corpus in a unique temp directory:
    1. `ai_llm tokenize` creates valid `bpe.bin` (`AIBP` magic) and `data.bin` (`AITD` magic).
    2. `ai_llm train --steps 30 --stop-at-step 15` reduces `loss` and `perplexity` deterministically and saves `best.ckpt` and `latest.ckpt`.
    3. `ai_llm train --steps 30 --resume ckpts/latest.ckpt` continues cleanly from step 16 to 30 with continuous mid-cosine LR (no warmup reset) and no loss spike; mismatched `--steps 40 --resume` exits `1`; re-running `--steps 30 --resume` after completion exits `0` with no-op notice.
    4. `ai_llm generate --checkpoint ckpts/best.ckpt` reconstructs model config from checkpoint metadata without architecture flags, emits identical stdout for identical `--seed`, and distinct stdout for different `--seed` when `--temperature > 0`.
    5. Invalid flags, missing subcommands, and tokenizer/config mismatches exit `1`.
- **Closure & benchmarks (`README.md`):** update `README.md` documenting all 5 stages, `ai_llm` CLI guide, and real CPU-measured train/decode `tokens/s`.
- **Quality gate:**
  1. Debug with full CI strict `-Werror` flags + `ctest --output-on-failure`.
  2. Release with `-DAI_ENABLE_NATIVE_ARCH=ON` + `ctest --output-on-failure`.
  3. Core-only `-DAI_BUILD_MODELS=OFF` + `ctest --output-on-failure`.
  4. `doxygen Doxyfile` (0 warnings).
  5. `git diff --check` and `clang-format` clean on changed C++ lines.
