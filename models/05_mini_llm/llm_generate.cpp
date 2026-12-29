/**
 * @file llm_generate.cpp
 * @brief Implementation of streaming `KVCache` autoregressive decoding for `MiniLLM`.
 */

#include "llm_generate.hpp"

#include "ai/kv_cache.hpp"
#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai::llm {
namespace {

void validate_sampling_config(const ai::SamplingConfig& config) {
    if (!std::isfinite(config.temperature) || config.temperature < 0.0f) {
        throw std::invalid_argument("Sampler temperature must be finite and >= 0.0f");
    }
    if (!std::isfinite(config.top_p) || config.top_p <= 0.0f || config.top_p > 1.0f) {
        throw std::invalid_argument("Sampler top_p must be finite and in (0.0f, 1.0f]");
    }
    if (!std::isfinite(config.repetition_penalty) || config.repetition_penalty <= 0.0f) {
        throw std::invalid_argument("Sampler repetition_penalty must be finite and > 0.0f");
    }
}

[[nodiscard]] bool is_utf8_cont(std::uint8_t byte) noexcept {
    return byte >= 0x80U && byte <= 0xBFU;
}

[[nodiscard]] std::uint8_t to_byte(char ch) noexcept {
    return static_cast<std::uint8_t>(static_cast<unsigned char>(ch));
}

[[nodiscard]] std::size_t utf8_complete_prefix_len(std::string_view data) noexcept {
    std::size_t i = 0U;
    const std::size_t n = data.size();
    while (i < n) {
        const std::uint8_t b0 = to_byte(data[i]);
        if (b0 < 0x80U) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (n - i < 2U) {
                break;
            }
            i += is_utf8_cont(to_byte(data[i + 1U])) ? 2U : 1U;
            continue;
        }
        if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (n - i >= 2U) {
                const std::uint8_t b1 = to_byte(data[i + 1U]);
                const bool valid_b1 = (b0 == 0xE0U)   ? (b1 >= 0xA0U && b1 <= 0xBFU)
                                      : (b0 == 0xEDU) ? (b1 >= 0x80U && b1 <= 0x9FU)
                                                      : is_utf8_cont(b1);
                if (!valid_b1) {
                    ++i;
                    continue;
                }
            }
            if (n - i >= 3U) {
                i += is_utf8_cont(to_byte(data[i + 2U])) ? 3U : 1U;
                continue;
            }
            break;
        }
        if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (n - i >= 2U) {
                const std::uint8_t b1 = to_byte(data[i + 1U]);
                const bool valid_b1 = (b0 == 0xF0U)   ? (b1 >= 0x90U && b1 <= 0xBFU)
                                      : (b0 == 0xF4U) ? (b1 >= 0x80U && b1 <= 0x8FU)
                                                      : is_utf8_cont(b1);
                if (!valid_b1) {
                    ++i;
                    continue;
                }
            }
            if (n - i >= 3U && !is_utf8_cont(to_byte(data[i + 2U]))) {
                ++i;
                continue;
            }
            if (n - i >= 4U) {
                i += is_utf8_cont(to_byte(data[i + 3U])) ? 4U : 1U;
                continue;
            }
            break;
        }
        // Standalone continuation, overlong lead (0xC0..0xC1), or byte > 0xF4: emit immediately.
        ++i;
    }
    return i;
}

}  // namespace

std::string Utf8StreamBuffer::push(std::string_view chunk) {
    pending_.append(chunk);
    const std::size_t ready_len = utf8_complete_prefix_len(pending_);
    if (ready_len == 0U) {
        return {};
    }
    std::string out = pending_.substr(0U, ready_len);
    pending_.erase(0U, ready_len);
    return out;
}

std::string Utf8StreamBuffer::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

GenerateResult generate_stream(MiniLLM& model,
                               const ai::BPETokenizer& tokenizer,
                               std::string_view prompt,
                               std::size_t max_new_tokens,
                               const ai::SamplingConfig& sampling_config,
                               std::uint32_t seed,
                               const TokenStreamCallback& on_token) {
    if (tokenizer.vocab_size() != static_cast<std::size_t>(model.config().vocab_size)) {
        throw std::invalid_argument(
            "generate_stream tokenizer vocab_size does not match model config().vocab_size");
    }
    validate_sampling_config(sampling_config);

    std::vector<std::int32_t> prompt_ids = tokenizer.encode(prompt, false, false);
    if (prompt_ids.empty()) {
        const std::optional<std::int32_t> bos = tokenizer.bos_id();
        if (!bos.has_value()) {
            throw std::invalid_argument(
                "Empty prompt requires a tokenizer with a configured <bos> token");
        }
        prompt_ids.push_back(*bos);
    }

    const std::size_t max_seq_len = static_cast<std::size_t>(model.config().max_seq_len);
    if (prompt_ids.size() > max_seq_len) {
        throw std::out_of_range("Encoded prompt length exceeds model config().max_seq_len");
    }

    GenerateResult result;
    result.prompt_ids = prompt_ids;
    result.prompt_tokens = prompt_ids.size();
    if (max_new_tokens == 0U) {
        return result;
    }

    ai::TrainingModeGuard mode_guard(model, false);
    ai::NoGradGuard no_grad;

    // Overflow-safe exact KV-cache capacity: the last emitted token does not need to be fed back.
    const std::size_t extra_needed = max_new_tokens - 1U;
    const std::size_t remaining_cap = max_seq_len - prompt_ids.size();
    const std::size_t cache_cap =
        (extra_needed >= remaining_cap) ? max_seq_len : (prompt_ids.size() + extra_needed);

    ai::KVCache cache = model.make_kv_cache(1U, cache_cap);
    ai::IntTensor prefill_ids(ai::TensorShape({1U, prompt_ids.size()}));
    for (std::size_t i = 0U; i < prompt_ids.size(); ++i) {
        prefill_ids.data()[i] = prompt_ids[i];
    }

    const auto prefill_t0 = std::chrono::steady_clock::now();
    ai::Tensor logits = model.forward_cached(prefill_ids, cache);
    const auto prefill_t1 = std::chrono::steady_clock::now();
    result.prefill_seconds = std::chrono::duration<double>(prefill_t1 - prefill_t0).count();

    ai::Sampler sampler(seed);
    std::vector<std::int32_t> seen_tokens = prompt_ids;
    seen_tokens.reserve(prompt_ids.size() +
                        std::min<std::size_t>(max_new_tokens, remaining_cap + 1U));
    result.generated_ids.reserve(std::min<std::size_t>(max_new_tokens, remaining_cap + 1U));
    const std::optional<std::int32_t> eos_id = tokenizer.eos_id();
    ai::IntTensor step_ids(ai::TensorShape({1U, 1U}));

    const auto decode_t0 = std::chrono::steady_clock::now();
    for (std::size_t step = 0U; step < max_new_tokens; ++step) {
        const std::int32_t next_id = sampler.sample(logits, sampling_config, seen_tokens);
        if (eos_id.has_value() && next_id == *eos_id) {
            result.stopped_on_eos = true;
            break;
        }

        result.generated_ids.push_back(next_id);
        seen_tokens.push_back(next_id);
        if (on_token) {
            const std::int32_t single[1] = {next_id};
            const std::string piece =
                tokenizer.decode(std::span<const std::int32_t>(single, 1U), true);
            on_token(next_id, piece);
        }

        if (step + 1U == max_new_tokens) {
            break;
        }
        if (cache.seq_len(0U) >= max_seq_len) {
            result.stopped_on_max_seq_len = true;
            break;
        }

        step_ids.data()[0] = next_id;
        logits = model.forward_cached(step_ids, cache);
    }
    const auto decode_t1 = std::chrono::steady_clock::now();
    result.decode_seconds = std::chrono::duration<double>(decode_t1 - decode_t0).count();
    result.generated_tokens = result.generated_ids.size();
    return result;
}

}  // namespace ai::llm
