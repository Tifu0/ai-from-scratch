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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai::llm {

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
