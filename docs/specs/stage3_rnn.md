# Feature: Stage 3 RNN + Attention (`models/03_rnn_attention/`)

- **Status:** `Implemented`
- **Target Headers:** `models/03_rnn_attention/rnn_data.hpp`, `models/03_rnn_attention/rnn_model.hpp`, `models/03_rnn_attention/rnn_trainer.hpp`, `models/03_rnn_attention/rnn_cli.hpp`
- **Target Sources:** `models/common/sequence_task_data.cpp`, `models/03_rnn_attention/rnn_model.cpp`, `models/03_rnn_attention/rnn_trainer.cpp`, `models/03_rnn_attention/rnn_cli.cpp`, `models/03_rnn_attention/main.cpp`
- **Target Build Files:** `models/03_rnn_attention/CMakeLists.txt`, `models/CMakeLists.txt`, `tests/CMakeLists.txt`
- **Target Tests:** `tests/test_rnn_model.cpp` (registered as `rnn` when `TARGET ai_rnn_lib` exists), `tests/test_rnn_e2e.cpp` (registered as `rnn_e2e` when `TARGET ai_rnn` exists)

## 1. Overview & Scope
Stage 3 delivers a standalone static library (`ai_rnn_lib`) and CLI executable (`ai_rnn`) under namespace `ai::rnn` composing existing `ai_core` sequence, recurrence, attention, loss, clipping, optimizer, and checkpointing primitives while reusing `ai_models_common` for strict CLI parsing and deterministic seed derivation. No changes to `ai_core` are required.

- **In scope (`models/03_rnn_attention/`):**
  - Reproducible synthetic algorithmic dataset generators (`reverse`, `sort`, `add`) for both `classify` and `seq2seq` modes without external dependencies, plus strict tab-separated `.tsv`/`.txt` file loading (`file`).
  - `SequenceClassifier` (`Embedding -> RNN/GRU/LSTM [or Bidirectional] -> valid-length state gather -> Linear`) inheriting from `ai::Module` for checkpoint compatibility.
  - `Seq2Seq` encoder-decoder (`Embedding -> Encoder -> optional bidirectional tanh-Linear state bridge -> step-by-step Decoder Cell with optional BahdanauAttention or LuongAttention -> Linear`) inheriting from `ai::Module`, supporting deterministic configurable teacher forcing (`[0.0, 1.0]`), strict `<pad>` masking, exact single-step recomputed BPTT across all decoder steps, and `NoGradGuard`-protected greedy decoding until `<eos>` or `max_len`.
  - Stage 3 training and evaluation routines (`train_classifier`, `evaluate_classifier`, `train_seq2seq`, `evaluate_seq2seq`) using `ai::AdamW`, `ai::CrossEntropyLoss` (`ignore_index = ai::kPadTokenId` in `seq2seq`), `ai::clip_grad_norm`, `double`-precision metric accumulation, exact-match sequence accuracy, and atomic best-loss `AICP` v1 checkpoint saving.
  - Strict CLI parser (`rnn_cli`) and entrypoint (`main.cpp`) supporting all Stage 3 flags, strict conflict checks, resume metadata compatibility verification (including lossless vocabulary hex verification), and sample greedy decoding output.
- **Out of scope:**
  - Modifications to `ai_core` headers or libraries (blast radius on `core/` stays zero).
  - Speculative abstractions (no generic model registry, no templated model builders, no beam search, no LR schedulers or extra optimizer flags beyond the requested Stage 3 surface).
  - Coupling `ai_rnn_lib` to `ai_mlp_lib` or `ai_cnn_lib`, or building `models/` when `-DAI_BUILD_MODELS=OFF`.

## 2. Public API & Contracts
Namespace: `ai::rnn`

Acyclic header dependency order: `rnn_data.hpp` and `rnn_model.hpp` have no mutual dependency; `rnn_trainer.hpp` includes both; `rnn_cli.hpp` includes all three; `main.cpp` consumes the public API.

### 2.1 `models/03_rnn_attention/rnn_data.hpp`
- **`enum class TaskType`:** `Reverse`, `Sort`, `Add`, `File`.
- **`enum class ModelMode`:** `Seq2Seq`, `Classify`.
- **`to_string(TaskType)` / `to_string(ModelMode)` (`noexcept`):** Return canonical lowercase strings (`"reverse"`, `"sort"`, `"add"`, `"file"`, `"seq2seq"`, `"classify"`) or `"unknown"`.
- **`struct TaskSplits`:** Owns `train`, `val`, and `test` `ai::SequenceDataset` instances, fitted `ai::CharTokenizer` (fitted strictly on the training split to prevent validation/test leakage), `num_classes` (`Eigen::Index`; `0` for `seq2seq`, `>= 1` for `classify`), and `max_target_len` (`std::size_t`; maximum unpadded target content length observed across splits for default decoding cap in `seq2seq`).
- **`generate_task_data(TaskType task, ModelMode mode, std::size_t num_train, std::size_t num_val, std::size_t num_test, std::uint32_t seed, std::size_t min_len = 2, std::size_t max_len = 6)`:**
  - Generates deterministic algorithmic samples using `std::mt19937(seed)` without external dependencies. Rejects `TaskType::File`, zero split sizes, `min_len == 0`, or `min_len > max_len`.
  - **`Seq2Seq` mappings (digits `'0'..'9'`):**
    - `Reverse`: reverses the input digit string (length in `[min_len, max_len]`).
    - `Sort`: sorts input digits in non-decreasing ascending order (length in `[min_len, max_len]`).
    - `Add`: formats `"a+b"` where each operand has length in `[1, max(1, max_len / 2)]` (default `1..3` digits for `max_len = 6`, bounded so domain stays rich and fast) and target is the natural-order decimal sum string.
    - Encodes `sample.input` with `add_bos = false, add_eos = true` and `sample.target` with `add_bos = true, add_eos = true`.
  - **`Classify` mappings (binary labels `0`/`1`, balanced 50/50):**
    - `Reverse`: palindrome check (`1` if palindrome, `0` otherwise).
    - `Sort`: non-decreasing order check (`1` if sorted, `0` otherwise).
    - `Add`: parity of decimal sum `a + b` (`1` if odd, `0` if even).
    - Encodes `sample.input` with `add_bos = false, add_eos = false` and `sample.target` as single-element vector `{label}`.
  - Avoids putting identical input strings into both train, val, and test by deduplicating on the raw input string across all splits (throwing `std::invalid_argument` if the configured domain cardinality cannot satisfy the requested unique counts within a bounded sampling budget).
- **`load_tsv_task_data(const std::filesystem::path& path, ModelMode mode, std::uint32_t seed)`:**
  - Parses non-empty UTF-8/byte lines strictly delimited by a single tab (`\t`), skipping blank/CR-only lines. Rejects missing file, lines missing `\t`, empty source or target fields, non-integer/negative labels in `Classify` mode, and fewer than 3 valid lines (so train/val/test are all non-empty). In `Classify` mode, allows `>= 1` class by inferring `num_classes = max_train_label + 1` and validating that val/test labels fall in `[0, num_classes - 1]`.
  - Shuffles deterministically via Fisher-Yates using `std::mt19937(seed)` and splits 80% train / 10% val / 10% test (guaranteeing at least 1 sample per split when `N >= 3`).
  - Fits `CharTokenizer` strictly on training source strings (plus training target strings in `Seq2Seq` mode).
- **`encode_vocab_bytes_hex(const ai::CharTokenizer& tokenizer)`:**
  - Encodes the tokenizer's non-reserved vocabulary entries (IDs `4 .. vocab_size() - 1`, single bytes in deterministic ascending unsigned char order) into lowercase hexadecimal string representation for lossless `AICP` v1 metadata persistence and resume verification.
- **`struct DecoderBatchTensors`:** Holds `dec_inputs` (`IntTensor` `(B, T_tgt - 1)`), `dec_labels` (`IntTensor` `(B, T_tgt - 1)`), and `target_padding_mask` (`IntTensor` `(B, T_tgt - 1)`).
- **`split_decoder_targets(const ai::PaddedBatch& batch)`:**
  - Slices `batch.targets` and `batch.target_padding_mask` along axis 1 into shifted teacher inputs `[0, T_tgt - 1)` and labels `[1, T_tgt)`. Throws `std::invalid_argument` if `batch.targets` has rank != 2 or length `< 2`.

### 2.2 `models/03_rnn_attention/rnn_model.hpp`
- **`enum class CellType`:** `RNN`, `GRU`, `LSTM`.
- **`enum class AttentionType`:** `None`, `Bahdanau`, `Luong`.
- **`to_string(CellType)` / `to_string(AttentionType)` (`noexcept`):** Return canonical lowercase names (`"rnn"`, `"gru"`, `"lstm"`, `"none"`, `"bahdanau"`, `"luong"`) or `"unknown"`.
- **`struct ClassifierConfig`:** `vocab_size` (`Eigen::Index`), `embed_dim` (`Eigen::Index`), `hidden_size` (`Eigen::Index`), `num_classes` (`Eigen::Index`), `cell` (`CellType`, default `GRU`), `bidirectional` (`bool`, default `false`), `seed` (`std::uint32_t`, default `42U`).
- **`struct Seq2SeqConfig`:** `src_vocab_size` (`Eigen::Index`), `tgt_vocab_size` (`Eigen::Index`), `embed_dim` (`Eigen::Index`), `hidden_size` (`Eigen::Index`), `cell` (`CellType`, default `GRU`), `attention` (`AttentionType`, default `Bahdanau`), `bidirectional` (`bool`, default `false`), `seed` (`std::uint32_t`, default `42U`).
- **`struct Seq2SeqOutput`:** `logits` (`Tensor` `(B, T_tgt, tgt_vocab_size)`), `attn_weights` (`std::optional<Tensor>` `(B, T_tgt, T_src)` when attention is active; `std::nullopt` when `AttentionType::None`).
- **`backward_tokens` / `backward_seq2seq` return type:** Both return `void` because discrete integer token IDs have no input gradients; all trainable parameter gradients accumulate inside `parameters()` (no empty speculative backward struct).
- **`class SequenceClassifier final : public ai::Module`:**
  - Non-copyable, non-movable (via `Module`) using Pimpl to hide the internal recurrent layer variant (`RNN`, `GRU`, `LSTM`, or `Bidirectional<...>`).
  - Child seeds derived deterministically via `ai::models::derive_seed(config.seed, index)`.
  - `forward_tokens(const ai::IntTensor& token_ids, const std::vector<std::size_t>& lengths)` returns logits `Tensor` `(B, num_classes)`. Runs encoder with `return_sequences = true` and gathers each sequence's last valid forward step `lengths[b] - 1` (and backward step `0` concatenated when bidirectional). For unidirectional encoders, trailing `<pad>` tokens never affect representations or gradients. For bidirectional encoders, because `ai::Bidirectional` runs its backward branch over trailing `<pad>` timesteps with non-zero biases (without modifying `ai_core`), `h_bwd[0]` is not strictly `<pad>`-invariant.
  - `backward_tokens(const ai::Tensor& grad_logits)` validates cache, active `ai::is_grad_enabled()`, and shape atomically, scatters `grad_logits` into the exact gathered timesteps (leaving ungathered timesteps strictly `0.0f`), invokes encoder `backward_seq`, and calls `embedding.backward`.
  - `Module::forward(const Tensor&)` and `Module::backward(const Tensor&)` throw `std::logic_error` directing callers to `forward_tokens` / `backward_tokens` (while `parameters()`, `named_parameters()`, `buffers()`, `named_buffers()`, `zero_grad()`, and `set_training()` integrate directly with `Optimizer` and `ai::io`).
  - Canonical parameter prefixes: `"embedding."`, `"encoder."`, `"head."`.
- **`class Seq2Seq final : public ai::Module`:**
  - Non-copyable, non-movable (via `Module`) using Pimpl to encapsulate `src_embedding_`, `tgt_embedding_`, encoder (`RNN`/`GRU`/`LSTM` or `Bidirectional<...>`, always `return_sequences = true`), optional bidirectional state bridges (`enc_to_dec_h_` as `Linear(2*H, H, Xavier)` followed by `tanh`, and for LSTM `enc_to_dec_c_` as `Linear(2*H, H, Xavier)` without `tanh` so cell state stays unbounded), decoder cell (`RNNCell`/`GRUCell`/`LSTMCell`), optional attention (`BahdanauAttention(H, enc_out_dim, H)` or `LuongAttention(H, enc_out_dim, LuongScore::General)`), and `output_proj_` (`Linear(H + enc_out_dim, tgt_vocab_size, Xavier)` with attention, or `Linear(H, tgt_vocab_size, Xavier)` without attention).
  - **`LuongAttention` scoring choice:** Uses `LuongScore::General` uniformly for `AttentionType::Luong` so both unidirectional (`D_q == D_k`) and bidirectional (`D_k == 2 * D_q`) encoders operate cleanly without incompatible `Dot` shape failures.
  - **`forward_seq2seq(const ai::IntTensor& src_ids, const std::optional<ai::IntTensor>& src_padding_mask, const ai::IntTensor& dec_inputs, float teacher_forcing_ratio = 1.0f, std::mt19937* rng = nullptr)`:**
    - Validates shapes, `teacher_forcing_ratio` finite in `[0.0f, 1.0f]`, and `rng != nullptr` when `0.0f < teacher_forcing_ratio < 1.0f`. Never advances `rng` when ratio is exactly `0.0f` or `1.0f`.
    - Encodes `src_ids` once (`encoder.forward_seq`). Derives per-sample last valid index `last_valid[b]` from `src_padding_mask` (or `T_src - 1` when unmasked). Builds `enc_h_init` from `enc_outputs[b, last_valid[b], 0..H)` (concatenated with `enc_outputs[b, 0, H..2H)` when bidirectional), leaving `enc_h_init[b] = 0` for all-padded rows. For unidirectional encoders, `dec_h0` equals `enc_h_init`, so all-padded rows emit strictly zero `dec_h0` and receive zero gradient on encoder `h`. For bidirectional encoders, `dec_h0 = tanh(enc_to_dec_h_(enc_h_init))`, so an all-padded row yields `tanh(enc_to_dec_h.bias)` (non-zero once the bias is trained) and propagates gradient into `enc_to_dec_h.bias` during backward (while contributing zero to `enc_to_dec_h.weight` and skipping `d_enc_outputs` scatter for that row). This documents the exact runtime behavior and preserves compatibility with existing checkpoints. For LSTM, `dec_c0` uses `enc_out.state.c` (unidirectional, since `ai::LSTM::forward_seq` does not return intermediate `c_t`) or `enc_to_dec_c_(enc_out.state.c)` without `tanh` (bidirectional).
    - Runs step loop `t = 0 .. T_tgt - 1`: at `t = 0`, always consumes `dec_inputs[:, 0]` (`<bos>`); at `t > 0`, selects ground-truth `dec_inputs[:, t]` when teacher forcing fires for step `t` (batch-level Bernoulli coin flip at ratio `p`), or `argmax(logits_{t-1})` when free-running. Feeds `tgt_embedding(chosen_t)` `(B, D_emb)` to decoder cell, optionally computes masked attention over encoder outputs using `h_t` and `src_padding_mask`, projects `[h_t, context_t]` (or `h_t`) to logits `(B, tgt_vocab_size)`, and records minimal per-step inputs (`chosen_t`, `h_prev_t`, optional `c_prev_t`) for exact backward recomputation when `ai::is_grad_enabled()`.
  - **`backward_seq2seq(const ai::Tensor& grad_logits)`:**
    - Requires prior grad-enabled `forward_seq2seq()` and active `ai::is_grad_enabled()` (throws `std::logic_error` otherwise so single-step caches populate properly during recomputation without `NoGradGuard` active). Validates `grad_logits` shape `(B, T_tgt, tgt_vocab_size)` atomically before mutating any gradients.
    - Iterates `t = T_tgt - 1` down to `0`: recomputes step `t`'s single-step forwards on saved `(chosen_t, h_prev_t, c_prev_t)` (never touching `encoder_` or `src_embedding_` caches!), immediately executes `.backward()` in reverse order (`output_proj_` -> optional `attention_` -> `decoder_cell_` -> `tgt_embedding_`), accumulates `d_enc_outputs` `(B, T_src, enc_out_dim)` and incoming `(d_h_next, d_c_next)` across steps.
    - Applies `tanh` derivative + `enc_to_dec_h_` backward (and linear `enc_to_dec_c_` backward without `tanh` for LSTM) when bidirectional, scatters `d_enc_h_init[b]` into `d_enc_outputs[b, last_valid[b], 0..H)` (and `d_enc_outputs[b, 0, H..2H)` when bidirectional, skipping all-padded rows), then executes `encoder_.backward_seq(d_enc_outputs, d_enc_final_state)` and `src_embedding_.backward(d_src_emb)`.
  - **`decode_greedy(const ai::IntTensor& src_ids, const std::optional<ai::IntTensor>& src_padding_mask, std::size_t max_len, std::int32_t bos_id = ai::kBosTokenId, std::int32_t eos_id = ai::kEosTokenId)`:**
    - Runs strictly inside `ai::NoGradGuard` so backward caches are never overwritten or polluted.
    - Encodes `src_ids` once, initializes `(h_0, c_0)` identically to `forward_seq2seq`, reuses `(h_t, c_t)` step-by-step from `bos_id` for up to `max_len` steps, appends `argmax(logits_t)` per unfinished sequence (excluding both `bos_id` and `eos_id` and anything after `eos_id`), and exits early once every sequence in the batch has emitted `eos_id`. Returns `std::vector<std::vector<std::int32_t>>` of size `B`.
  - Canonical parameter prefixes: `"src_embedding."`, `"tgt_embedding."`, `"encoder."`, optional `"enc_to_dec_h."` / `"enc_to_dec_c."`, `"decoder_cell."`, optional `"attention."`, `"output_proj."`.
  - `Module::forward(const Tensor&)` and `Module::backward(const Tensor&)` throw `std::logic_error` directing callers to `forward_seq2seq` / `backward_seq2seq`.

### 2.3 `models/03_rnn_attention/rnn_trainer.hpp`
- **`struct RNNTrainOptions`:** `epochs` (`int`, default `20`), `batch_size` (`Eigen::Index`, default `32`), `seed` (`std::uint32_t`, default `42U`), `teacher_forcing` (`float`, default `0.5f`), `clip_norm` (`std::optional<double>`, default `5.0`), `max_decode_len` (`std::size_t`, default `16`), `save_checkpoint_path` (`std::optional<std::filesystem::path>`), `start_epoch` (`int`, default `0`), `checkpoint_metadata` (`ai::io::Metadata`), `initial_best_loss` (`float`, default `+inf`).
- **`struct RNNEpochMetrics`:** `epoch` (`int`, cumulative 1-based), `train_loss` (`float`), `val_loss` (`std::optional<float>`), `val_metric` (`std::optional<float>`; classification accuracy for `classify`, exact-match sequence accuracy for `seq2seq`), `grad_norm` (`double`; mean pre-clip gradient norm over batches in `double`), `lr` (`float`), `elapsed_seconds` (`double`).
- **`struct RNNTrainResult`:** `history` (`std::vector<RNNEpochMetrics>`), `final_test_loss` (`std::optional<float>`), `final_test_metric` (`std::optional<float>`), `best_epoch` (`int`), `best_loss` (`float`), `saved_checkpoint` (`bool`).
- **`evaluate_classifier(SequenceClassifier& model, const ai::SequenceDataset& dataset, Eigen::Index batch_size)`:**
  - Runs under `ai::NoGradGuard` and restores `is_training()` via RAII. Accumulates sample-weighted mean cross-entropy loss (`Reduction::Sum` divided by total samples, one class index per sample) and accuracy in `double`.
- **`evaluate_seq2seq(Seq2Seq& model, const ai::SequenceDataset& dataset, Eigen::Index batch_size, std::size_t max_decode_len)`:**
  - Runs under `ai::NoGradGuard` and restores `is_training()` via RAII. Computes `val_loss` strictly with teacher forcing (`1.0f`, `ignore_index = ai::kPadTokenId`, token-weighted mean in `double`). Computes `exact_match` strictly via autoregressive `decode_greedy` (never teacher forcing), comparing returned token vectors (excluding both `<bos>` and `<eos>`) against unpadded ground-truth target content tokens (likewise excluding `<bos>`, `<eos>`, and `<pad>`).
- **`train_classifier(...)` / `train_seq2seq(...)`:**
  - Validate options (`epochs > 0`, `batch_size > 0`, non-empty dataset, `start_epoch >= 0`, `initial_best_loss` not `NaN`/`-inf`, `clip_norm` finite and `> 0.0` when engaged, `teacher_forcing` finite in `[0.0, 1.0]`, non-empty `save_checkpoint_path` when engaged).
  - Resets sample indices to identity and shuffles deterministically per epoch using `std::mt19937(ai::models::derive_seed(options.seed, cumulative_epoch))` so resuming from any epoch reproduces the exact same epoch ordering as continuous training; teacher forcing uses an independent deterministic `std::mt19937` stream (`ai::models::splitmix32(options.seed ^ 0x5A5A5A5AU)`).
  - Per batch: `optimizer.zero_grad()`, forward, `CrossEntropyLoss` (`ignore_index = ai::kPadTokenId` for `seq2seq`), backward, optional `ai::clip_grad_norm(model.parameters(), *options.clip_norm)`, `optimizer.step()`.
  - Saves atomic `AICP` v1 checkpoint whenever finite monitored loss (`val_loss` if val set provided, else `train_loss`) strictly improves over running best, writing `"epoch"`, `"best_loss"`, and `"best_metric"` alongside base metadata.
  - Invokes optional `std::function<void(const RNNEpochMetrics&)>` observer after checkpoint tracking.

### 2.4 `models/03_rnn_attention/rnn_cli.hpp` & `main.cpp`
- **`struct CLIConfig`:**
  - `task` (`TaskType`, default `Reverse`), `mode` (`ModelMode`, default `Seq2Seq`), `cell` (`CellType`, default `GRU`), `attention` (`AttentionType`, default `Bahdanau` for `Seq2Seq` and `None` for `Classify`), `bidirectional` (`bool`, default `false`).
  - `data_file` (`std::optional<std::filesystem::path>`).
  - `hidden_size` (`Eigen::Index`, default `64`), `embed_dim` (`Eigen::Index`, default `32`).
  - `teacher_forcing` (`float`, default `0.5f`), `clip_norm` (`float`, default `5.0f`).
  - `epochs` (`int`, default `20`), `batch_size` (`Eigen::Index`, default `32`), `lr` (`float`, default `5e-3f`), `lr_explicit` (`bool`, default `false`).
  - `save_checkpoint_path` (`std::optional<std::filesystem::path>`), `resume_path` (`std::optional<std::filesystem::path>`).
  - `seed` (`std::uint32_t`, default `42U`), `show_help` (`bool`, default `false`).
- **`parse_args(int argc, char* argv[])`:**
  - Parses `--task`, `--data-file`, `--mode`, `--cell`, `--attention`, `--bidirectional`, `--hidden`, `--embed-dim`, `--teacher-forcing`, `--clip-norm`, `--epochs`, `--batch-size`, `--lr`, `--save-checkpoint`, `--resume`, `--seed`, and `-h`/`--help`.
  - Uses `ai::models` strict `std::from_chars` helpers (`models/common/cli_utils.hpp`).
  - Enforces strict conflict validation:
    - `--task file` requires `--data-file`; `--data-file` is rejected when `--task != file`.
    - `--mode classify` rejects explicit `--attention bahdanau` or `--attention luong`.
    - `--mode classify` rejects explicit `--teacher-forcing`.
    - `--teacher-forcing` must be finite and in `[0.0f, 1.0f]`.
    - `--clip-norm` must be finite and `> 0.0f`.
    - `--hidden`, `--embed-dim`, `--epochs`, `--batch-size` must be `> 0`; `--lr` must be finite and `>= 0.0f`; `--seed` must be non-negative and fit in `std::uint32_t`.
    - Empty paths on `--data-file`, `--save-checkpoint`, `--resume`, unknown flags, positional args, missing option values, and null `argv` entries are rejected with `std::invalid_argument`.
  - Flag-order independent default for `--attention`: defaults to `Bahdanau` when `mode == Seq2Seq` and `None` when `mode == Classify` unless `--attention` was explicitly specified.
- **`usage_text(std::string_view program_name)`:** Returns concise help listing all flags and defaults.
- **`main.cpp`:**
  - Builds dataset splits from task/file, constructs model and `ai::AdamW` optimizer, builds canonical metadata (`mode`, `task`, `cell`, `attention`, `bidirectional`, `hidden`, `embed_dim`, `src_vocab_size`, `tgt_vocab_size`, `vocab_bytes_hex`, and `num_classes` for `classify`).
  - On `--resume`, loads via `ai::io::load_checkpoint`, validates exact match on all metadata keys before Epoch 1, restores `start_epoch` and `initial_best_loss`, and warns on `std::cerr` if `--lr` was explicitly passed on CLI (overridden by checkpoint state).
  - Trains and evaluates, prints per-epoch metrics and final test metrics, and for `seq2seq` prints up to 3 sample greedy predictions (`src -> pred [target]`). Catches `std::exception` and exits `1`.

## 3. Tensor / Matrix Shapes & Memory Layout
- **Token IDs & masks:** Row-Major `ai::IntTensor`:
  - `src_ids`: `(B, T_src)` with IDs in `[0, src_vocab_size - 1]`.
  - `src_padding_mask`: `(B, T_src)` strictly in `{0, 1}` (`1 = <pad>`, `0 = valid`).
  - `dec_inputs` / `dec_labels`: `(B, T_tgt)` shifted by 1 from padded targets (`T_tgt >= 1`).
  - Per-step decoder token IDs: `IntTensor` of shape `(B)` -> `tgt_embedding` output `(B, D_emb)`.
- **Encoder representations:**
  - `enc_out_dim = bidirectional ? 2 * H : H`.
  - `enc_outputs`: `(B, T_src, enc_out_dim)`.
  - `enc_h_n` (and `enc_c_n` for LSTM): `(B, enc_out_dim)`.
- **Classifier:** `pooled` `(B, enc_out_dim)` -> `head` logits `(B, num_classes)`.
- **Seq2Seq step `t`:**
  - `h_t` (and `c_t` for LSTM): `(B, H)`.
  - `context_t` (when attention enabled): `(B, enc_out_dim)`, `weights_t`: `(B, T_src)` with strictly `0.0f` on `<pad>`.
  - `proj_in_t`: `(B, H + enc_out_dim)` with attention, or `(B, H)` without attention.
  - Step logits: `(B, tgt_vocab_size)`; stacked output logits: `(B, T_tgt, tgt_vocab_size)`.
- **Memory & recomputation complexity:**
  - Backward recomputation stores only `(chosen_t, h_prev_t, optional c_prev_t)` across `T_tgt` steps (`O(T_tgt * B * H)`), avoiding any modifications to single-step caches in `ai_core` and adding zero per-sample loops over matrix/embedding math.
- **Ownership:** `SequenceClassifier` and `Seq2Seq` own all child layers, embeddings, cells, attention, and parameters via Pimpl; `ai::Optimizer` holds non-owning `Parameter*` pointers and must not outlive the model.

## 4. Mathematical Formulation & Numerical Invariants
- **Cross-entropy loss & masking:** `ai::CrossEntropyLoss(Reduction::Mean, ai::kPadTokenId)` computes `LogSoftmax` + `NLLLoss` in `double`-precision accumulation while emitting strictly `0.0f` loss contribution and gradient on `<pad>` targets.
- **Gradient clipping:** `ai::clip_grad_norm(model.parameters(), max_norm)` accumulates the global L2 norm in `double` and scales gradients only when the finite norm exceeds `max_norm`.
- **Teacher forcing:** At step `t = 0`, input is always `dec_inputs[:, 0]` (`<bos>`). For `t >= 1`, `teacher_forcing == 1.0f` strictly selects `dec_inputs[:, t]`, `teacher_forcing == 0.0f` strictly selects `argmax(logits_{t-1})`, and intermediate values sample a deterministic Bernoulli coin flip from the explicit teacher-forcing RNG stream.
- **Padding isolation:** `Embedding` pins row `ai::kPadTokenId` to `0.0f` with zero gradient; `BahdanauAttention` and `LuongAttention` strictly mask `<pad>` positions to `0.0f` in forward weights and backward gradients; unidirectional `SequenceClassifier` and unidirectional `Seq2Seq` initial `h_0` gather strictly valid final timesteps so trailing `<pad>` never affects forward outputs or backward gradients. Bidirectional backward branches run across trailing `<pad>` timesteps with non-zero biases (due to unchanged `ai::Bidirectional`) so `h_bwd[0]` is not strictly `<pad>`-invariant; unidirectional LSTM `c_n` likewise reflects `T - 1` because `ai::LSTM::forward_seq` returns only final `c_n`.
- **Bidirectional bridge:** `dec_h0 = tanh(enc_h_init * W_h^T + b_h)` with analytic backward `d_pre_h = d_dec_h0 * (1 - dec_h0^2)`, and for LSTM `dec_c0 = enc_c_n * W_c^T + b_c` (linear, no `tanh`) with direct linear backward `enc_to_dec_c_.backward(d_dec_c0)`.
- **Determinism & precision:** All RNG streams (`init`, shuffle, teacher forcing, data generation) derive from explicit seeds. Losses, accuracies, and gradient norms accumulate in `double`.
- **Eigen 3.4.0 & strict warnings:** Compiles cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wold-style-cast -Werror` (GCC/Clang) and `/W4 /permissive-` (MSVC) with zero Eigen 3.5-only APIs.

## 5. Error Handling & Edge Cases
- Invalid dimensions (`<= 0`), invalid enum values, empty datasets, empty batches, mismatched tensor shapes, out-of-range token IDs, invalid `teacher_forcing` (`NaN`, `< 0`, `> 1`), invalid `clip_norm` (`<= 0` or non-finite), or `rng == nullptr` when `0 < teacher_forcing < 1` throw `std::invalid_argument`.
- Calling `backward_tokens`/`backward_seq2seq` before a grad-enabled forward pass, calling `backward_tokens`/`backward_seq2seq` while `!ai::is_grad_enabled()`, or calling `Module::forward`/`Module::backward` directly throws `std::logic_error`.
- `load_tsv_task_data` throws `std::runtime_error` on missing/unreadable files and `std::invalid_argument` on malformed rows, empty fields, invalid labels, or insufficient lines (`< 3`).
- `parse_args` throws `std::invalid_argument` on all conflict rules, invalid syntax/bounds, and unknown/positional arguments.
- `main.cpp` throws before Epoch 1 on missing/corrupt resume checkpoints or any metadata/vocabulary mismatch.
- `SequenceClassifier` and `Seq2Seq` validate non-empty `lengths[b] >= 1` and `lengths[b] <= T_src` in `forward_tokens`, and validate `src_padding_mask` matches `(B, T_src)` when provided.

## 6. Verification Plan (Spec-TDD)
- **Unit & Integration Tests (`tests/test_rnn_model.cpp`, registered as `rnn`):**
  - `rnn_cli`: default config, all flags, `--mode classify` defaults `--attention none`, `--mode seq2seq` defaults `--attention bahdanau`, flag-order independence, `--task file --data-file path`, `--help`, strict conflict rejections (`file` without `--data-file`, `--data-file` with non-file task, `classify` with explicit attention or explicit `--teacher-forcing`), out-of-range bounds, malformed/hex/whitespace floats, empty paths, unknown/positional args, `argc == 0`/null `argv`.
  - `rnn_data`: deterministic generation for `reverse`, `sort`, `add` in both `seq2seq` and `classify` modes, mandatory disjointness across train, val, and test (throwing `std::invalid_argument` if the domain is exhausted within the sampling budget), balanced classify labels, `CharTokenizer` fitted strictly on train, `encode_vocab_bytes_hex` uniqueness/stability, `load_tsv_task_data` valid and malformed inputs (missing tab, empty field, invalid label, `< 3` lines), `split_decoder_targets` shift and mask alignment.
  - `rnn_model`: `SequenceClassifier` forward/backward shapes and unidirectional `<pad>` invariance across `rnn`/`gru`/`lstm` (plus bidir shapes/non-zero finite gradients); `Seq2Seq` forward/backward shapes across `rnn`/`gru`/`lstm` × `bahdanau`/`luong`/`none` × uni/bidir; teacher forcing `1.0` and `0.0` verifying finite non-zero gradients flow all the way to `src_embedding` (and `tgt_embedding`, `encoder`, `attention`, `decoder_cell`, `output_proj`); deterministic intermediate teacher forcing (`0.5`) with explicit RNG seed; `backward_seq2seq` throws under `NoGradGuard`; finite-difference gradient check (`tests/grad_check.hpp`) on `Seq2Seq` rematerialized BPTT with `teacher_forcing = 1.0` (covering `Bahdanau`, `Luong`, masked `src_padding_mask`, and `Bidirectional<LSTM>` linear `enc_to_dec_c_` / tanh `enc_to_dec_h_` bridge) and on `SequenceClassifier`; `decode_greedy` `<bos>`/`<eos>` exclusion, `max_len` cap, and `NoGradGuard` cache safety; `Module` direct `forward`/`backward` throws `std::logic_error`.
  - `rnn_convergence_and_checkpoint`: fast deterministic E2E-in-CTest training of `Seq2Seq` + attention on short `reverse` verifying loss drops sharply and validation exact-match accuracy exceeds `85%`, plus exact round-trip `save_checkpoint -> load_checkpoint -> decode_greedy` producing bit-identical outputs; also quick convergence verification for `classify`.
- **CLI End-to-End Tests (`tests/test_rnn_e2e.cpp`, registered as `rnn_e2e`):**
  - Verifies `--help` (exit `0`, all required flags present), `seq2seq` `reverse` run with `--save-checkpoint` -> `--resume` (exit `0`, decreasing loss, epoch counter advancing, sample decoded output printed), `classify` run (exit `0`), `--task file` using a temp `.tsv` file (exit `0`), and pre-Epoch-1 failure (exit `1`) on conflict flags or resume metadata mismatch.
- **Documentation & Real Convergence Results (`docs/benchmarks.md`):**
  - Mark Phase 3 completed and record actual measured `Release` (`-DAI_ENABLE_NATIVE_ARCH=ON`) convergence metrics for `reverse`, `sort`, `add`, and `classify`.
- **Quality Gate:**
  - Debug strict `-Werror` + `ctest`, Release `-DAI_ENABLE_NATIVE_ARCH=ON` + `ctest`, core-only `-DAI_BUILD_MODELS=OFF` + `ctest`, `doxygen Doxyfile` (0 warnings), `clang-format` check on changed lines, and `graphify` refresh after major implementation.
