/**
 * @file llm_generate.hpp
 * @brief Streaming autoregressive decoding using `MiniLLM`, `KVCache`, and `ai::Sampler`.
 */

#pragma once

#include "ai/bpe.hpp"
#include "ai/sampling.hpp"
#include "llm_model.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace ai::llm {

/// Callback invoked immediately as each non-`<eos>` token is generated and decoded.
using TokenStreamCallback = std::function<void(std::int32_t token_id, std::string_view text_piece)>;

/**
 * @brief Stateful UTF-8 byte accumulator for flicker-free multi-byte streaming output.
 *
 * Buffers incomplete trailing bytes of valid UTF-8 sequences split across consecutive BPE token
 * pieces and emits only complete UTF-8 codepoint sequences. Invalid standalone continuation,
 * overlong, surrogate, or out-of-range bytes are emitted immediately so streaming never stalls.
 */
class Utf8StreamBuffer {
public:
    /**
     * @brief Appends a raw byte chunk and returns all newly completed UTF-8 prefix bytes.
     * @param chunk Newly decoded token byte piece (may begin or end mid-codepoint).
     * @return Complete UTF-8 byte sequence ready to write and flush (may be empty).
     */
    [[nodiscard]] std::string push(std::string_view chunk);

    /**
     * @brief Returns and clears any trailing incomplete UTF-8 bytes remaining at end of stream.
     * @return Buffered trailing bytes (empty if the stream ended on a codepoint boundary).
     */
    [[nodiscard]] std::string flush();

private:
    std::string pending_;
};

/**
 * @brief Generated token history and timing breakdown returned by `generate_stream()`.
 */
struct GenerateResult {
    std::vector<std::int32_t> prompt_ids;     ///< Encoded prompt IDs (or `{<bos>}` if empty).
    std::vector<std::int32_t> generated_ids;  ///< Newly emitted token IDs excluding `<eos>`.
    bool stopped_on_eos{false};               ///< True if generation halted upon emitting `<eos>`.
    bool stopped_on_max_seq_len{false};       ///< True if halted cleanly at `max_seq_len`.
    std::size_t prompt_tokens{0U};            ///< Number of prompt tokens prefilled.
    std::size_t generated_tokens{0U};         ///< Number of newly emitted tokens.
    double prefill_seconds{0.0};              ///< Wall-clock prefill duration in seconds.
    double decode_seconds{0.0};               ///< Wall-clock decode loop duration in seconds.
};

/**
 * @brief Generates tokens autoregressively with `KVCache` prefill and streaming token callbacks.
 *
 * Unconditionally forces evaluation mode via `ai::TrainingModeGuard(model, false)` and disables
 * gradient caching via `ai::NoGradGuard`, guaranteeing dropout is inactive even when the model
 * uses `dropout > 0.0f` and restoring the caller's training mode on return or exception.
 *
 * Edge-case contracts:
 * - If @p prompt encodes to zero tokens, starts with `{*tokenizer.bos_id()}` when `<bos>` is
 *   configured, or throws `std::invalid_argument` explicitly otherwise.
 * - If the encoded prompt strictly exceeds `model.config().max_seq_len`, throws
 *   `std::out_of_range` before allocating `KVCache` or running prefill.
 * - If the autoregressive loop reaches `model.config().max_seq_len`, stops cleanly with
 *   `stopped_on_max_seq_len == true` instead of throwing after tokens have already been streamed.
 *
 * @param model Target weight-tied `MiniLLM`.
 * @param tokenizer `BPETokenizer` matching `model.config().vocab_size`.
 * @param prompt Input UTF-8/byte prompt string (may be empty if tokenizer defines `<bos>`).
 * @param max_new_tokens Maximum new tokens to emit (`0` returns immediately without cache alloc).
 * @param sampling_config Sampling hyperparameters (temperature, top-k, top-p, repetition penalty).
 * @param seed Explicit PRNG seed passed to `ai::Sampler`.
 * @param on_token Optional streaming callback invoked with each generated token ID and byte piece.
 * @return `GenerateResult` summarizing generated tokens, stop reason, and timing breakdown.
 * @throws std::invalid_argument If tokenizer/model vocabulary sizes differ, prompt is empty
 *         without `<bos>`, or @p sampling_config is invalid.
 * @throws std::out_of_range If encoded prompt length strictly exceeds `model.config().max_seq_len`.
 */
GenerateResult generate_stream(MiniLLM& model,
                               const ai::BPETokenizer& tokenizer,
                               std::string_view prompt,
                               std::size_t max_new_tokens,
                               const ai::SamplingConfig& sampling_config,
                               std::uint32_t seed,
                               const TokenStreamCallback& on_token = {});

}  // namespace ai::llm
