/**
 * @file sampling.hpp
 * @brief Explicitly seeded autoregressive last-position logit sampler.
 */

#pragma once

#include "ai/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace ai {

/**
 * @brief Hyperparameters controlling autoregressive next-token logit sampling.
 */
struct SamplingConfig {
    /// Softmax temperature; must be finite and >= 0.0f (0.0f selects deterministic Greedy argmax).
    float temperature{1.0f};
    /// Top-K cutoff (0 disables Top-K; 1 equals Greedy; values > V clamp to V).
    std::size_t top_k{0};
    /// Nucleus cumulative probability threshold; must be finite and in (0.0f, 1.0f] (1.0f disables).
    float top_p{1.0f};
    /// CTRL repetition penalty factor; must be finite and > 0.0f (1.0f disables; > 1.0f penalizes).
    float repetition_penalty{1.0f};

    /**
     * @brief Returns a deterministic Greedy decoding configuration (temperature == 0.0f).
     * @return SamplingConfig configured for argmax decoding with all stochastic filters disabled.
     */
    [[nodiscard]] static constexpr SamplingConfig greedy() noexcept {
        return SamplingConfig{
            .temperature = 0.0f,
            .top_k = 0,
            .top_p = 1.0f,
            .repetition_penalty = 1.0f,
        };
    }
};

/**
 * @brief Stateful, explicitly seeded last-position logit sampler with reusable scratch buffers.
 *
 * Supports Greedy decoding, Temperature scaling, Top-K filtering, Top-P (nucleus) filtering,
 * and CTRL sign-dependent Repetition Penalty over contiguous or strided logits of shape
 * (V,), (1, V), or (1, T, V). Non-copyable and nothrow movable.
 */
class Sampler {
public:
    /**
     * @brief Constructs a Sampler seeded explicitly for deterministic token generation.
     * @param seed Explicit PRNG seed initializing the internal std::mt19937 engine.
     */
    explicit Sampler(std::uint32_t seed);

    /**
     * @brief Copy construction is deleted because Sampler owns mutable PRNG state and buffers.
     */
    Sampler(const Sampler&) = delete;

    /**
     * @brief Copy assignment is deleted because Sampler owns mutable PRNG state and buffers.
     * @return Unused deleted assignment result.
     */
    Sampler& operator=(const Sampler&) = delete;

    /**
     * @brief Move-constructs a Sampler, transferring PRNG state and scratch buffer capacity.
     * @param other Source Sampler moved from.
     */
    Sampler(Sampler&& other) noexcept = default;

    /**
     * @brief Move-assigns a Sampler, transferring PRNG state and scratch buffer capacity.
     * @param other Source Sampler moved from.
     * @return Reference to this Sampler.
     */
    Sampler& operator=(Sampler&& other) noexcept = default;

    /**
     * @brief Destroys the Sampler and releases its reusable scratch buffers.
     */
    ~Sampler() = default;

    /**
     * @brief Samples one token ID from the last sequence position of logits.
     *
     * Execution order: validates config, shape, and generated_tokens, copies the last-position
     * row into double precision, rejects NaN and all-(-infinity) rows, applies CTRL repetition
     * penalty once per unique seen token, returns lowest-index argmax without advancing the PRNG
     * when temperature == 0.0f or top_k == 1, scales logits by temperature, applies Top-K,
     * computes numerically stable double-precision softmax, applies Top-P nucleus filtering, and
     * draws one token from the renormalized distribution.
     *
     * @param logits Non-empty contiguous or strided logit Tensor of shape (V,), (1, V), or
     *        (1, T, V) with V >= 1 and T >= 1.
     * @param config Sampling hyperparameters (temperature, top_k, top_p, repetition_penalty).
     * @param generated_tokens Optional previously emitted token IDs used for repetition penalty;
     *        every element is validated to lie in [0, V - 1].
     * @return Selected token ID in [0, V - 1].
     * @throws std::invalid_argument If config fields are invalid, logits is empty or has an
     *         unsupported shape or batch != 1, or the selected logit row contains NaN or is
     *         entirely -infinity.
     * @throws std::out_of_range If any ID in generated_tokens lies outside [0, V - 1].
     */
    [[nodiscard]] std::int32_t sample(const Tensor& logits,
                                      const SamplingConfig& config,
                                      std::span<const std::int32_t> generated_tokens = {});

private:
    struct Candidate {
        double value;
        std::int32_t id;
    };

    std::mt19937 rng_;
    std::vector<double> logits_buf_;
    std::vector<Candidate> candidates_buf_;
    std::vector<std::uint8_t> seen_buf_;
    std::vector<std::int32_t> touched_ids_buf_;
};

}  // namespace ai
