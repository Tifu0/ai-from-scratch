# Feature: Stage 4 Transformer (`models/04_transformer/`)

- **Status:** `Implemented`
- **Target Headers:** `models/common/sequence_task_data.hpp`, `models/03_rnn_attention/rnn_data.hpp`, `models/04_transformer/transformer_model.hpp`, `models/04_transformer/transformer_trainer.hpp`, `models/04_transformer/transformer_cli.hpp`
- **Target Sources:** `models/common/sequence_task_data.cpp`, `models/04_transformer/transformer_model.cpp`, `models/04_transformer/transformer_trainer.cpp`, `models/04_transformer/transformer_cli.cpp`, `models/04_transformer/main.cpp`
- **Target Build Files:** `models/common/CMakeLists.txt`, `models/03_rnn_attention/CMakeLists.txt`, `models/04_transformer/CMakeLists.txt`, `models/CMakeLists.txt`, `tests/CMakeLists.txt`
- **Target Tests:** `tests/test_transformer_model.cpp` (registered as `transformer_model` when `TARGET ai_transformer_lib` exists), `tests/test_transformer_e2e.cpp` (registered as `transformer_e2e` when `TARGET ai_transformer` exists)

## 1. Overview & Scope
Stage 4 delivers a standalone static library (`ai_transformer_lib`) and CLI executable (`ai_transformer`) under namespace `ai::transformer`, composing the Phase 4A `ai_core` Transformer primitives (`LayerNorm`, `RMSNorm`, `SinusoidalPositionalEncoding`, `TransformerEncoderBlock`, `TransformerDecoderBlock`, `Embedding`, `Linear`, `AdamW`, `ParamGroup`, `WarmupCosineLR`, `CrossEntropyLoss`, `clip_grad_norm`, and `AICP` v1 checkpointing) with zero changes to `ai_core`.

To share the exact Stage 3 algorithmic tasks (`reverse`, `sort`, `add`, `file`) without duplicating code or coupling `ai_transformer_lib` to `ai_rnn_lib`, the dataset generator, TSV loader, vocabulary hex serializer, and target shifter are extracted verbatim into `ai_models_common` (`models/common/sequence_task_data.hpp/.cpp` under namespace `ai::models`). `models/03_rnn_attention/rnn_data.hpp` becomes a thin forwarding header preserving full API compatibility for `ai_rnn_lib` and its existing tests.

- **In scope:**
  - Extraction of `rnn_data.hpp/.cpp` into `models/common/sequence_task_data.hpp/.cpp` with forwarding header in `models/03_rnn_attention/rnn_data.hpp` and removal of `models/03_rnn_attention/rnn_data.cpp`.
  - Configurable `encoder_decoder` (Pre-Norm Encoder + Pre-Norm Decoder with causal self-attention and encoder-decoder cross-attention) and `decoder_only` (pure causal autoregressive sequence model serving as the direct bridge to Stage 5).
  - Architectural toggles: normalization (`layernorm` or `rmsnorm`), positional encoding (`sinusoidal` or `rope`), feed-forward network (`gelu` or `swiglu`), layer count, query heads, key/value heads (GQA), model width, FFN hidden width, and dropout.
  - Decoupled `AdamW` optimization with two `ParamGroup`s strictly excluding biases and 1D normalization weights (`gamma`, `beta`) from weight decay, per-step `WarmupCosineLR`, and global L2 `clip_grad_norm`.
  - Causal sequence packing for `decoder_only` using existing tokenized pairs (`src + <eos> + <bos> + tgt + <eos>`) so arbitrary vocabularies and file datasets work without separator collisions or tokenizer changes.
  - Strict CLI parser (`transformer_cli`), `AICP` v1 best-loss checkpointing saving model + optimizer + scheduler + metadata (including `vocab_bytes_hex`), `--resume` compatibility checks, greedy autoregressive decoding, and controlled Stage 3 vs Stage 4 benchmarking in `docs/benchmarks.md`.
- **Out of scope:**
  - Modifications to `core/` (blast radius on `ai_core` stays zero).
  - `KVCache` incremental decoding storage (specified separately in `llm_primitives.md`).
  - Weight tying between embeddings and `lm_head`, beam search, sampling/temperature decoding, mixed precision, or speculative model registries/factories.
  - Building `models/` when `-DAI_BUILD_MODELS=OFF`.

## 2. Public API & Contracts
Acyclic header dependency order: `transformer_model.hpp` has no intra-stage dependency; `transformer_trainer.hpp` includes `transformer_model.hpp` and `sequence_task_data.hpp`; `transformer_cli.hpp` includes `transformer_model.hpp` and `sequence_task_data.hpp`; `main.cpp` consumes all three.

### 2.1 Shared Sequence Task Data (`models/common/sequence_task_data.hpp`)
Namespace: `ai::models`. Moves verbatim the Stage 3 contracts (`TaskType`, `ModelMode`, `to_string`, `TaskSplits`, `DecoderBatchTensors`, `generate_task_data`, `load_tsv_task_data`, `encode_vocab_bytes_hex`, `split_decoder_targets`) from `models/03_rnn_attention/rnn_data.hpp`. `models/03_rnn_attention/rnn_data.hpp` includes `sequence_task_data.hpp` and re-exports matching types and inline forwarders into `ai::rnn`. `models/03_rnn_attention/CMakeLists.txt` removes `rnn_data.cpp` and links `ai_models_common` as `PUBLIC` so transitive header consumers resolve `sequence_task_data.hpp`.

### 2.2 `models/04_transformer/transformer_model.hpp`
Namespace: `ai::transformer`.

- **`enum class TransformerArch`:** `EncoderDecoder`, `DecoderOnly`.
- **`enum class PositionalType`:** `Sinusoidal`, `RoPE`.
- **`to_string(TransformerArch)` / `to_string(PositionalType)` / `to_string(ai::NormType)` / `to_string(ai::FFNType)` (`noexcept`):** Return canonical lowercase strings (`"encoder_decoder"`, `"decoder_only"`, `"sinusoidal"`, `"rope"`, `"layernorm"`, `"rmsnorm"`, `"gelu"`, `"swiglu"`) or `"unknown"`; `ai::NormType` and `ai::FFNType` overloads are re-exported from `ai::to_string` (`core/include/ai/transformer.hpp`).
- **`struct TransformerConfig`:**
  - `arch` (`TransformerArch`, default `EncoderDecoder`).
  - `src_vocab_size` (`Eigen::Index`, default `0`; must be `> 0`).
  - `tgt_vocab_size` (`Eigen::Index`, default `0`; `0` defaults to `src_vocab_size` for `DecoderOnly`; must be `> 0` after resolution, and equal to `src_vocab_size` for `DecoderOnly`).
  - `d_model` (`Eigen::Index`, default `64`), `n_layers` (`std::size_t`, default `2`), `n_heads` (`Eigen::Index`, default `4`), `n_kv_heads` (`Eigen::Index`, default `0`, meaning `n_heads`), `d_ff` (`Eigen::Index`, default `128`).
  - `norm_type` (`ai::NormType`, default `ai::NormType::LayerNorm`), `pos_type` (`PositionalType`, default `PositionalType::Sinusoidal`), `ffn_type` (`ai::FFNType`, default `ai::FFNType::GELU`).
  - `dropout` (`float`, default `0.0f`), `max_seq_len` (`Eigen::Index`, default `128`), `seed` (`std::uint32_t`, default `42U`).
- **`validate_config(const TransformerConfig& config)`:**
  - Rejects invalid enum values, non-positive `src_vocab_size`, resolved `tgt_vocab_size`, `d_model`, `n_layers`, `n_heads`, `d_ff`, or `max_seq_len`, negative `n_kv_heads`, `tgt_vocab_size != src_vocab_size` in `DecoderOnly` mode, `d_model % n_heads != 0`, `n_heads % resolved_kv_heads != 0`, odd `head_dim` (`d_model / n_heads`) when `pos_type == PositionalType::RoPE`, and non-finite or out-of-range `dropout` outside `[0.0f, 1.0f)`. Throws `std::invalid_argument`.
- **`build_param_groups(ai::Module& model, float weight_decay) -> std::vector<ai::ParamGroup>`:** Re-exported from `ai::models::build_param_groups` (`models/common/trainer_utils.hpp`).
  - Validates finite `weight_decay >= 0.0f`.
  - Partitions `model.named_parameters()` into two ordered non-overlapping groups preserving first-appearance order:
    - `decay` group (`weight_decay = weight_decay`): all trainable parameters whose name is neither `"bias"` nor ends with `".bias"` and whose `data.rank() != 1` (i.e., 2D embedding, attention, FFN, and `lm_head` weight matrices).
    - `no_decay` group (`weight_decay = 0.0f`): all parameters whose name equals `"bias"` or ends with `".bias"`, OR whose `data.rank() == 1` (capturing all `LayerNorm` `gamma`/`beta`, `RMSNorm` `gamma`, and bias vectors).
  - Omits an empty group only if zero parameters belong to it; for all affine Transformer models both groups are non-empty, with `decay` first and `no_decay` second.
- **`class EncoderDecoderTransformer final : public ai::Module`:**
  - Non-copyable, non-movable (via `Module`) owning `src_embedding_`, `tgt_embedding_` (both with `padding_idx = ai::kPadTokenId`), optional `src_pos_enc_` and `tgt_pos_enc_` (`SinusoidalPositionalEncoding` when `pos_type == Sinusoidal`), `src_emb_drop_` and `tgt_emb_drop_` (`Dropout` applied when `dropout > 0.0f`), `n_layers` `TransformerEncoderBlock`s, `encoder_norm_` (`LayerNorm` or `RMSNorm`), `n_layers` `TransformerDecoderBlock`s (`has_cross_attention = true`), `decoder_norm_`, and `lm_head_` (`Linear(d_model, tgt_vocab_size, Xavier, use_bias = false)`). Child seeds derive deterministically via `ai::models::derive_seed`.
  - `forward_seq2seq(const ai::IntTensor& src_ids, const std::optional<ai::IntTensor>& src_padding_mask, const ai::IntTensor& dec_inputs, const std::optional<ai::IntTensor>& dec_padding_mask = std::nullopt) -> ai::Tensor`: validates rank-2 non-empty `(B, T_src)` and `(B, T_tgt)` with matching `B`, bounds `T_src <= max_seq_len` and `T_tgt <= max_seq_len`, optional masks matching shapes with values in `{0, 1}`. Scales embeddings by `sqrt(d_model)` and adds sinusoidal PE when `pos_type == Sinusoidal` (scale `1.0f` when `RoPE`), applies embedding dropout, encodes `src_ids` once through `encoder_blocks_` and `encoder_norm_` to produce `memory`, then runs `decoder_blocks_` (`forward_cross`), `decoder_norm_`, and `lm_head_` returning logits `(B, T_tgt, tgt_vocab_size)`. Caches backward metadata only when `ai::is_grad_enabled()`.
  - `backward_seq2seq(const ai::Tensor& grad_logits) -> void`: requires prior grad-enabled `forward_seq2seq()` and active `ai::is_grad_enabled()` (throws `std::logic_error` otherwise). Validates `grad_logits` shape `(B, T_tgt, tgt_vocab_size)` atomically. Runs `lm_head_` -> `decoder_norm_` -> reverse `decoder_blocks_` (`backward_cross`, accumulating `grad_memory` across all decoder layers) -> `encoder_norm_` -> reverse `encoder_blocks_` -> optional positional/dropout/scaling -> `tgt_embedding_` and `src_embedding_`.
  - `decode_greedy(const ai::IntTensor& src_ids, const std::optional<ai::IntTensor>& src_padding_mask, std::size_t max_len, std::int32_t bos_id = ai::kBosTokenId, std::int32_t eos_id = ai::kEosTokenId) -> std::vector<std::vector<std::int32_t>>`: runs strictly under `ai::TrainingModeGuard(*this, false)` and `ai::NoGradGuard` so outputs are deterministic and training caches stay untouched. Encodes `src_ids` once, validates `max_len <= max_seq_len` (returning empty vectors when `max_len == 0`), iteratively extends `(B, step + 1)` from `bos_id`, selects `argmax` at the last step, excludes both `bos_id` and `eos_id` and any token emitted after `eos_id`, and exits early once all rows finish.
  - `Module::forward(const Tensor&)` and `Module::backward(const Tensor&)` throw `std::logic_error` directing callers to `forward_seq2seq` / `backward_seq2seq`.
  - Canonical `named_parameters()` prefixes: `"src_embedding."`, `"tgt_embedding."`, `"encoder.<i.>."`, `"encoder_norm."`, `"decoder.<i.>."`, `"decoder_norm."`, `"lm_head."`.
  - `config() const noexcept -> const TransformerConfig&`.
- **`class DecoderOnlyTransformer final : public ai::Module`:**
  - Non-copyable, non-movable (via `Module`) owning `embedding_` (`padding_idx = ai::kPadTokenId`), optional `pos_enc_` (`SinusoidalPositionalEncoding` when `pos_type == Sinusoidal`), `emb_drop_`, `n_layers` causal `TransformerDecoderBlock`s (`has_cross_attention = false`), `final_norm_`, and `lm_head_` (`Linear(d_model, vocab_size, Xavier, use_bias = false)`).
  - `forward_tokens(const ai::IntTensor& token_ids, const std::optional<ai::IntTensor>& padding_mask = std::nullopt, std::size_t position_offset = 0) -> ai::Tensor`: validates rank-2 non-empty `(B, T)`, `position_offset + T <= max_seq_len` (overflow-safe), optional mask `(B, T)` in `{0, 1}`. Applies embedding (scaled by `sqrt(d_model)` when `Sinusoidal`), optional sinusoidal PE with `position_offset`, optional dropout, causal decoder blocks, `final_norm_`, and `lm_head_`, returning logits `(B, T, vocab_size)`.
  - `backward_tokens(const ai::Tensor& grad_logits) -> void`: requires prior grad-enabled `forward_tokens()` and active `ai::is_grad_enabled()`. Validates shape atomically and propagates backward in exact reverse order into `embedding_`.
  - `decode_greedy(const std::vector<std::vector<std::int32_t>>& prompts, std::size_t max_new_tokens, std::int32_t eos_id = ai::kEosTokenId) -> std::vector<std::vector<std::int32_t>>`: validates `eos_id` in `[0, vocab_size - 1]` first (returning empty vector immediately if `prompts.empty()`), then validates every prompt is non-empty, every prompt token is in `[0, vocab_size - 1]`, and when `max_new_tokens > 0`, overflow-safe `prompt.size() + max_new_tokens <= max_seq_len` (the final forward sees length `prompt.size() + max_new_tokens - 1`). Returns `prompts.size()` empty vectors immediately when `max_new_tokens == 0` (before entering guards). Otherwise runs strictly under `ai::TrainingModeGuard(*this, false)` and `ai::NoGradGuard`, groups prompt indices by identical prompt length, and executes vectorized batched greedy decoding per length group (`forward_tokens(seq, std::nullopt, 0U)`) with zero padding shift for both `Sinusoidal` and `RoPE`. Per step, selects `argmax` at the last sequence position, stops each row upon emitting `eos_id` (excluding `eos_id` and any subsequent tokens while feeding `eos_id` for already-finished rows until the group finishes), omits `ai::kBosTokenId` from output if emitted (without terminating the row unless `eos_id == ai::kBosTokenId`), exits each group early once all rows finish or `max_new_tokens` steps are reached, and restores original prompt order.
  - `Module::forward(const Tensor&)` and `Module::backward(const Tensor&)` throw `std::logic_error` directing callers to `forward_tokens` / `backward_tokens`.
  - Canonical `named_parameters()` prefixes: `"embedding."`, `"blocks.<i.>."`, `"final_norm."`, `"lm_head."`.
  - `config() const noexcept -> const TransformerConfig&`.

### 2.3 `models/04_transformer/transformer_trainer.hpp`
Namespace: `ai::transformer`.

- **`struct CausalDatasetPair`:** Holds `full_sequence` (`std::vector<std::int32_t>`, equal to `src + <eos> + <bos> + tgt + <eos>`), `prompt` (`std::vector<std::int32_t>`, equal to `src + <eos> + <bos>`), and `expected_completion` (`std::vector<std::int32_t>`, unpadded target content excluding `<bos>` and `<eos>`).
- **`build_causal_samples(const ai::SequenceDataset& dataset) -> std::vector<CausalDatasetPair>`:** Converts Stage 3/shared Seq2Seq samples into causal LM training sequences and greedy evaluation prompt/target pairs without modifying the tokenizer.
- **`struct TransformerTrainOptions`:** `epochs` (`int`, default `25`), `batch_size` (`Eigen::Index`, default `32`), `seed` (`std::uint32_t`, default `42U`), `clip_norm` (`std::optional<double>`, default `1.0`), `max_decode_len` (`std::size_t`, default `16`), `save_checkpoint_path` (`std::optional<std::filesystem::path>`), `start_epoch` (`int`, default `0`), `checkpoint_metadata` (`ai::io::Metadata`), `initial_best_loss` (`float`, default `+inf`).
- **`struct TransformerEpochMetrics`:** `epoch` (`int`, cumulative 1-based), `train_loss` (`float`), `val_loss` (`std::optional<float>`), `val_exact_match` (`std::optional<float>`), `grad_norm` (`double`), `lr` (`float`, effective LR used on the last applied step or current LR if skipped), `tokens_per_sec` (`double`, train-only non-pad tokens/s excluding validation: target tokens `dec_labels` in `encoder_decoder`, and all non-pad shifted labels of the packed sequence `src + <eos> + <bos> + tgt + <eos>` excluding index 0 in `decoder_only`), `elapsed_seconds` (`double`, wall-clock epoch duration including validation), `skipped_steps` (`std::size_t`, batches skipped due to non-finite gradient norm).
- **`struct TransformerEvalResult`:** `loss` (`float`), `exact_match` (`float`).
- **`struct TransformerTrainResult`:** `history` (`std::vector<TransformerEpochMetrics>`), `final_test_loss` (`std::optional<float>`), `final_test_exact_match` (`std::optional<float>`), `best_epoch` (`int`), `best_loss` (`float`), `saved_checkpoint` (`bool`).
- **`evaluate_encoder_decoder(...)` / `evaluate_decoder_only(...)`:** Run under `ai::TrainingModeGuard(model, false)` and `ai::NoGradGuard`. Accumulate token-weighted mean cross-entropy loss (`Reduction::Sum`, `ignore_index = ai::kPadTokenId`) in `double` and compute `exact_match` strictly via autoregressive `decode_greedy` (never teacher forcing).
- **`train_encoder_decoder(...)` / `train_decoder_only(...)`:**
  - Accept an `ai::Optimizer&` and optional `ai::LRScheduler*` (advanced **per optimizer step** immediately after `optimizer.step()`).
  - Validate options identically to Stage 3 (`epochs > 0`, `batch_size > 0`, non-empty datasets, `start_epoch >= 0`, `initial_best_loss` finite or `+inf`, positive finite `clip_norm` when set, non-empty `save_checkpoint_path` when set).
  - Shuffle deterministically per epoch via `std::mt19937(options.seed)`.
  - Per batch: `optimizer.zero_grad()`, forward (`dec_input_mask` aligned to `dec_inputs` for encoder-decoder; shifted `[0..T-2] -> [1..T-1]` for decoder-only), `CrossEntropyLoss(Reduction::Mean, ai::kPadTokenId)`, backward, optional `ai::clip_grad_norm`, `optimizer.step()`, optional `scheduler->step()`.
  - Saves atomic `AICP` v1 checkpoint (model + optimizer + optional scheduler + metadata including `"epoch"`, `"best_loss"`, and optional `"best_metric"`) whenever finite monitored loss (`val_loss` if present, else `train_loss`) strictly improves over running best.
  - Invokes optional epoch callback after checkpoint tracking.

### 2.4 `models/04_transformer/transformer_cli.hpp` & `main.cpp`
Namespace: `ai::transformer`.

- **`struct CLIConfig`:**
  - `task` (`ai::models::TaskType`, default `Reverse`), `data_file` (`std::optional<std::filesystem::path>`).
  - `arch` (`TransformerArch`, default `EncoderDecoder`), `norm` (`ai::NormType`, default `ai::NormType::LayerNorm`), `pos` (`PositionalType`, default `PositionalType::Sinusoidal`), `ffn` (`ai::FFNType`, default `ai::FFNType::GELU`).
  - `n_layers` (`std::size_t`, default `2`), `n_heads` (`Eigen::Index`, default `4`), `n_kv_heads` (`Eigen::Index`, default `0`), `d_model` (`Eigen::Index`, default `64`), `d_ff` (`Eigen::Index`, default `128`), `dropout` (`float`, default `0.0f`).
  - `epochs` (`int`, default `25`), `batch_size` (`Eigen::Index`, default `32`), `lr` (`float`, default `3e-3f`), `lr_explicit` (`bool`, default `false`), `weight_decay` (`float`, default `0.01f`), `weight_decay_explicit` (`bool`, default `false`), `warmup_steps` (`std::optional<std::size_t>`), `clip_norm` (`float`, default `1.0f`).
  - `save_checkpoint_path` (`std::optional<std::filesystem::path>`), `resume_path` (`std::optional<std::filesystem::path>`).
  - `seed` (`std::uint32_t`, default `42U`), `show_help` (`bool`, default `false`).
- **`parse_args(int argc, char* argv[])`:**
  - Reuses `ai::models` strict `std::from_chars` helpers (`models/common/cli_utils.hpp`).
  - Parses `--task`, `--data-file`, `--arch`, `--norm`, `--pos`, `--ffn`, `--layers`, `--heads`, `--kv-heads`, `--d-model`, `--d-ff`, `--dropout`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--warmup-steps`, `--clip-norm`, `--save-checkpoint`, `--resume`, `--seed`, `-h`/`--help`.
  - Validates conflicts and divisibility upfront: `--task file` requires `--data-file` and vice versa; `d_model % heads == 0`; `heads % kv_heads == 0` when `kv_heads > 0`; even `d_model / heads` when `--pos rope`; finite `dropout` in `[0.0f, 1.0f)`; finite `weight_decay >= 0.0f`; finite `clip_norm > 0.0f`; positive `layers`, `heads`, `d_model`, `d_ff`, `epochs`, `batch_size`; non-negative `kv_heads`, `lr`, `warmup_steps`; `seed` in `[0, UINT32_MAX]`.
- **`main.cpp`:**
  - Loads identical splits (`512 / 128 / 128`, lengths `2..6`) via `ai::models::generate_task_data` / `load_tsv_task_data`.
  - Derives `max_seq_len` safely as `max(128, max_observed_seq_len + 4)`.
  - Builds `EncoderDecoderTransformer` or `DecoderOnlyTransformer`, partitions parameters via `build_param_groups(model, config.weight_decay)`, creates `ai::AdamW(ParamGroups::from_vector(groups), config.lr, 0.9f, 0.999f, 1e-8f, config.weight_decay)` and `ai::WarmupCosineLR` with `total_steps = ceil(N_train / batch_size) * epochs`, `warmup_steps = config.warmup_steps.value_or(max(1, total_steps / 10))`, `min_lr = 0.0f`, and `start_factor = (warmup_steps > 0) ? (1.0f / warmup_steps) : 0.0f`. Enforces `warmup_steps <= total_steps` only on fresh runs; `--resume` omits that validation and constructs the scheduler with `init_total_steps = max(total_steps, warmup_steps)` before restoring the authoritative scheduler state from checkpoint.
  - Persists canonical metadata (`arch`, `task`, `norm`, `pos`, `ffn`, `layers`, `heads`, `kv_heads`, `d_model`, `d_ff`, `dropout`, `src_vocab_size`, `tgt_vocab_size`, `vocab_bytes_hex`). On `--resume`, validates exact match across all metadata keys before Epoch 1, loads model + optimizer + scheduler, warns on `std::cerr` if `--lr`, `--weight-decay`, or `--warmup-steps` was explicitly passed or if the restored scheduler has already reached `total_steps`, and continues training.
  - Prints total parameter count, per-epoch metrics (including `tok/s` and `s`), final test metrics, and up to 3 sample greedy predictions (`src -> pred [target]`).

## 3. Tensor / Matrix Shapes, Memory Layout & Complexity
- **Token IDs & masks:** Row-Major `ai::IntTensor` of shape `(B, T)` with masks strictly in `{0, 1}` (`1 = <pad>`, `0 = valid`).
- **Hidden activations:** Row-Major `ai::Tensor` of shape `(B, T, d_model)`.
- **Logits:** Row-Major `ai::Tensor` of shape `(B, T, vocab_size)`.
- **Encoder-decoder decoder masks:** `dec_inputs = targets[:, 0..T_tgt-2]`, `dec_input_mask = target_padding_mask[:, 0..T_tgt-2]`, `dec_labels = targets[:, 1..T_tgt-1]`, `dec_label_mask = target_padding_mask[:, 1..T_tgt-1]`.
- **Decoder-only causal packing:** `full_sequence = [s_0..s_{m-1}, <eos>, <bos>, t_0..t_{n-1}, <eos>]`, shifted during collation into `inputs = full[:, 0..L-2]`, `input_mask = mask[:, 0..L-2]`, `labels = full[:, 1..L-1]`.
- **Complexity per forward pass:** `O(n_layers * (B * T * d_model * d_ff + B * T^2 * d_model))` (fully vectorized across mini-batches with zero per-sample loops in layers).
- **Ownership:** Both model classes own all child layers via value/`std::unique_ptr` and remain non-copyable/non-movable so `Parameter*` addresses registered in `AdamW` `ParamGroup`s stay valid.

## 4. Mathematical Formulation & Numerical Invariants
- **Embedding scaling:** When `pos_type == Sinusoidal`, embeddings are multiplied by `sqrt(d_model)` (matching standard unit-variance sinusoidal addition), with exact scalar gradient scaling in backward. When `pos_type == RoPE`, scale is `1.0f`.
- **Pre-Norm & residual stability:** All blocks follow `ai_core` Pre-Norm residual formulation (`LayerNorm` `eps = 1e-5f`, `RMSNorm` `eps = 1e-6f`). Final output passes through `encoder_norm_` / `decoder_norm_` / `final_norm_` before `lm_head_`.
- **Weight-decay exclusion:** `AdamW` applies decoupled weight decay strictly to the 2D `decay` group; biases and 1D normalization weights (`gamma`, `beta`) always receive `weight_decay = 0.0f`.
- **Loss, clipping & accumulation:** `CrossEntropyLoss` uses `LogSoftmax` + `NLLLoss` with `ignore_index = ai::kPadTokenId`. Losses, gradient norms, and throughput rates accumulate in IEEE-754 `double`.
- **Causality & padding isolation:** Future tokens never affect causal outputs or earlier gradients (`TransformerDecoderBlock`), and `<pad>` keys/values produce strictly `0.0f` attention weight and gradient contribution (`ScaledDotProductAttention`).
- **Determinism:** Weight init, dropout, dataset generation, shuffling, and decoding are fully deterministic from explicit seeds.
- **Eigen 3.4.0 & strict warnings:** Compiles cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` (GCC/Clang) and `/W4 /permissive-` (MSVC) with zero Eigen 3.5-only APIs.

## 5. Error Handling & Edge Cases
- Invalid hyperparameters (`d_model % n_heads != 0`, `n_heads % n_kv_heads != 0`, odd `head_dim` with `RoPE`, non-positive dims, bad dropout, bad enums), empty batches/datasets, rank/shape mismatches, out-of-range token IDs, invalid mask values, and sequence lengths exceeding `max_seq_len` throw `std::invalid_argument` or `std::out_of_range`.
- Calling `backward_seq2seq`/`backward_tokens` without a prior grad-enabled forward, calling them under `NoGradGuard`, or calling `Module::forward`/`Module::backward` directly throws `std::logic_error`.
- `parse_args` throws `std::invalid_argument` on all conflicts, divisibility errors, malformed values, empty paths, unknown/positional args, and null `argv`.
- `main.cpp` throws before Epoch 1 on corrupt/missing resume checkpoints or metadata/vocabulary mismatch and exits `1`.
- `decode_greedy` safely returns empty vectors when `max_len == 0` / `max_new_tokens == 0`, handles mixed-length causal prompts via length grouping without position shifts, and leaves caller training mode and backward caches untouched.

## 6. Verification Plan (Spec-TDD)
- **Unit & Gradient Tests (`tests/test_transformer_model.cpp`, registered as `transformer_model`):**
  - `transformer_cli`: defaults, all flags, `--arch`, `--norm`, `--pos`, `--ffn`, `--kv-heads`, `--warmup-steps`, `--weight-decay`, `--task file --data-file`, `--help`, conflict rejections (`file` without `--data-file`, `--data-file` with non-file task), divisibility rejections (`d_model % heads != 0`, `heads % kv_heads != 0`, odd `head_dim` with `rope`), out-of-range bounds, malformed numbers, empty paths, unknown/positional args, null `argv`.
  - `transformer_param_groups`: verifies `build_param_groups` using both a synthetic module (standalone `"bias"`, nested `".bias"`, and 1D `gamma`) and real `EncoderDecoderTransformer` and `DecoderOnlyTransformer` models with both `LayerNorm` and `RMSNorm`, confirming all 1D weights (including `gamma`/`beta`) and bias names live strictly in `no_decay` with `weight_decay == 0.0f`, all 2D weight matrices live in `decay` with `weight_decay == configured_wd`, their disjoint union equals `model.named_parameters()`, and a zero-gradient `AdamW::step()` leaves `no_decay` bitwise identical while shrinking `decay` parameters.
  - `transformer_models`: forward/backward shapes across `EncoderDecoder` & `DecoderOnly` × `LayerNorm`/`RMSNorm` × `Sinusoidal`/`RoPE` × `GELU`/`SwiGLU` × MHA/GQA; `NoGradGuard` cache safety & `backward_*` throwing under `NoGradGuard`; `Module::forward`/`backward` throwing `std::logic_error`; central finite-difference gradient checks (`tests/grad_check.hpp`) on both `EncoderDecoderTransformer` (checking `src_embedding`, `tgt_embedding`, `encoder`, `decoder`, `norm`, `lm_head` with `src_padding_mask` and `dec_padding_mask`) and `DecoderOnlyTransformer` (with `RMSNorm + RoPE + GQA + SwiGLU` and `padding_mask`); `DecoderOnlyTransformer` causal invariance property check; `decode_greedy` `<bos>`/`<eos>` exclusion, `max_len` cap, mixed-length prompt grouping, and `TrainingModeGuard` restoration.
  - `transformer_convergence_and_checkpoint`: fast deterministic E2E-in-CTest training of `EncoderDecoderTransformer` on `reverse` verifying sharp loss drop and validation exact-match convergence (`>= 80%`), fast deterministic E2E-in-CTest training of `DecoderOnlyTransformer` on causal `reverse` sequence verifying loss drop and exact-match convergence (`>= 80%`), plus full `AICP` v1 round-trip (`model + AdamW + WarmupCosineLR`) producing bit-identical `decode_greedy` outputs.
- **CLI End-to-End Tests (`tests/test_transformer_e2e.cpp`, registered as `transformer_e2e`):**
  - `--help` (exit `0`, all flags present), `encoder_decoder` `reverse` with `--save-checkpoint` -> `--resume` (exit `0`, epoch counter advances, `tok/s` and sample predictions printed), `--lr` warning on resume, mismatched `--norm`/`--pos`/`--ffn`/`--heads`/`--layers` failing pre-Epoch-1 (exit `1`), `decoder_only` run (exit `0`), `--task file` TSV run (exit `0`), and conflict/divisibility flags exiting `1`.
- **Comparative Benchmark & Documentation (`docs/benchmarks.md`):**
  - Run controlled `Release` (`-DAI_ENABLE_NATIVE_ARCH=ON`) benchmark comparing `ai_rnn` (Seq2Seq + Attention) vs `ai_transformer` (Encoder-Decoder) with identical task, seed, splits, epoch budget, and matched parameter count, reporting `params`, `tok/s`, `s/epoch`, `val_loss`, `val_exact`, `test_loss`, and `test_exact` in `docs/benchmarks.md`.
- **Quality Gate:**
  - Debug strict `-Werror` (all CI warning flags) + `ctest --output-on-failure`.
  - Release `-DAI_ENABLE_NATIVE_ARCH=ON` + `ctest --output-on-failure`.
  - Core-only `-DAI_BUILD_MODELS=OFF` + `ctest --output-on-failure`.
  - `doxygen Doxyfile` (0 warnings).
  - `clang-format` and `git diff --check` on changed lines.
