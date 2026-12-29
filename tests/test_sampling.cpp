#include "ai/metrics.hpp"
#include "ai/sampling.hpp"
#include "ai/tensor.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

static_assert(!std::is_copy_constructible_v<ai::Sampler>, "Sampler must not be copy constructible");
static_assert(!std::is_copy_assignable_v<ai::Sampler>, "Sampler must not be copy assignable");
static_assert(std::is_nothrow_move_constructible_v<ai::Sampler>,
              "Sampler must be nothrow move constructible");
static_assert(std::is_nothrow_move_assignable_v<ai::Sampler>,
              "Sampler must be nothrow move assignable");

constexpr ai::SamplingConfig kGreedyConfig = ai::SamplingConfig::greedy();
static_assert(kGreedyConfig.temperature == 0.0f, "greedy() must set temperature to 0.0f");
static_assert(kGreedyConfig.top_k == 0, "greedy() must leave top_k disabled");
static_assert(kGreedyConfig.top_p == 1.0f, "greedy() must leave top_p disabled");
static_assert(kGreedyConfig.repetition_penalty == 1.0f,
              "greedy() must leave repetition_penalty disabled");

struct CandidateProb {
    std::int32_t id;
    double prob;
};

std::vector<std::int32_t> compute_reference_nucleus(std::span<const float> logits,
                                                    const ai::SamplingConfig& config) {
    const std::size_t vocab = logits.size();
    std::vector<CandidateProb> candidates;
    candidates.reserve(vocab);

    const double temp = static_cast<double>(config.temperature);
    for (std::size_t i = 0; i < vocab; ++i) {
        candidates.push_back(
            CandidateProb{static_cast<std::int32_t>(i), static_cast<double>(logits[i]) / temp});
    }

    auto descending_logit_then_id = [](const CandidateProb& a, const CandidateProb& b) {
        if (a.prob != b.prob) {
            return a.prob > b.prob;
        }
        return a.id < b.id;
    };

    if (config.top_k > 0 && config.top_k < candidates.size()) {
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(config.top_k),
                          candidates.end(),
                          descending_logit_then_id);
        candidates.resize(config.top_k);
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    for (const CandidateProb& c : candidates) {
        max_logit = std::max(max_logit, c.prob);
    }

    if (std::isinf(max_logit) && max_logit > 0.0) {
        std::size_t inf_count = 0;
        for (const CandidateProb& c : candidates) {
            if (std::isinf(c.prob) && c.prob > 0.0) {
                ++inf_count;
            }
        }
        const double uniform_p = 1.0 / static_cast<double>(inf_count);
        for (CandidateProb& c : candidates) {
            c.prob = (std::isinf(c.prob) && c.prob > 0.0) ? uniform_p : 0.0;
        }
    } else {
        double sum_exp = 0.0;
        for (CandidateProb& c : candidates) {
            c.prob = std::exp(c.prob - max_logit);
            sum_exp += c.prob;
        }
        for (CandidateProb& c : candidates) {
            c.prob /= sum_exp;
        }
    }

    if (config.top_p < 1.0f) {
        std::sort(candidates.begin(), candidates.end(), descending_logit_then_id);
        const double threshold = static_cast<double>(config.top_p);
        double cumulative = 0.0;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            cumulative += candidates[i].prob;
            keep = i + 1;
            if (cumulative >= threshold) {
                break;
            }
        }
        candidates.resize(std::max<std::size_t>(1, keep));
    }

    std::vector<std::int32_t> kept_ids;
    kept_ids.reserve(candidates.size());
    for (const CandidateProb& c : candidates) {
        if (c.prob > 0.0) {
            kept_ids.push_back(c.id);
        }
    }
    return kept_ids;
}

bool contains_id(std::span<const std::int32_t> ids, std::int32_t target) {
    return std::find(ids.begin(), ids.end(), target) != ids.end();
}

void test_perplexity_values_and_overflow() {
    AI_CHECK_MSG(ai::perplexity(0.0) == 1.0, "perplexity(0.0) must be exactly 1.0");
    AI_CHECK_MSG(ai::perplexity(-0.0) == 1.0, "perplexity(-0.0) must be accepted and return 1.0");

    for (const double vocab_size : {2.0, 100.0, 32000.0}) {
        const double ppl = ai::perplexity(std::log(vocab_size));
        AI_CHECK_MSG(ai::test::approx_equal_double(ppl, vocab_size, 1e-9, 1e-12),
                     "perplexity(log(V)) must equal V");
    }

    const double expected_1_5 = std::exp(1.5);
    AI_CHECK_MSG(ai::test::approx_equal_double(ai::perplexity(1.5), expected_1_5, 1e-12, 1e-12),
                 "perplexity(1.5) must match std::exp(1.5)");

    const double max_log = std::log(std::numeric_limits<double>::max());
    const std::array<double, 4> overflow_inputs = {
        max_log,
        max_log + 1.0,
        1000.0,
        std::numeric_limits<double>::infinity(),
    };
    for (const double val : overflow_inputs) {
        const double ppl = ai::perplexity(val);
        AI_CHECK_MSG(!std::isnan(ppl), "perplexity overflow input must never return NaN");
        AI_CHECK_MSG(std::isinf(ppl) && ppl > 0.0,
                     "perplexity overflow input must return +infinity");
    }

    const std::array<double, 5> invalid_inputs = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::signaling_NaN(),
        -1e-12,
        -1.0,
        -std::numeric_limits<double>::infinity(),
    };
    for (const double val : invalid_inputs) {
        ai::test::expect_throws<std::invalid_argument>(
            [val]() { static_cast<void>(ai::perplexity(val)); },
            "perplexity must throw std::invalid_argument on NaN or strictly negative input");
    }
}

void test_sampler_greedy_and_top_k_one() {
    ai::Sampler sampler(123U);

    // Clear unique argmax across mixed-sign logits.
    {
        const ai::Tensor logits(ai::TensorShape({5}),
                                std::vector<float>{-4.0f, 1.5f, 7.25f, 7.20f, -0.5f});
        for (int i = 0; i < 16; ++i) {
            AI_CHECK_MSG(sampler.sample(logits, ai::SamplingConfig::greedy()) == 2,
                         "Greedy must always return exact argmax");
        }
    }

    // Deterministic lowest-index tie-breaking.
    {
        const ai::Tensor all_tied(ai::TensorShape({3}), std::vector<float>{5.0f, 5.0f, 5.0f});
        const ai::Tensor neg_tied(ai::TensorShape({4}),
                                  std::vector<float>{-2.0f, -1.0f, -1.0f, -3.0f});
        const ai::Tensor zero_tied(ai::TensorShape({2}), std::vector<float>{0.0f, 0.0f});
        const ai::Tensor mid_tied(ai::TensorShape({4}), std::vector<float>{1.0f, 2.0f, 2.0f, 1.0f});

        AI_CHECK_MSG(sampler.sample(all_tied, ai::SamplingConfig::greedy()) == 0,
                     "Greedy tie-break on {5, 5, 5} must pick 0");
        AI_CHECK_MSG(sampler.sample(neg_tied, ai::SamplingConfig::greedy()) == 1,
                     "Greedy tie-break on {-2, -1, -1, -3} must pick 1");
        AI_CHECK_MSG(sampler.sample(zero_tied, ai::SamplingConfig::greedy()) == 0,
                     "Greedy tie-break on {0, 0} must pick 0");
        AI_CHECK_MSG(sampler.sample(mid_tied, ai::SamplingConfig::greedy()) == 1,
                     "Greedy tie-break on {1, 2, 2, 1} must pick 1");
    }

    // top_k == 1 is strictly equivalent to Greedy across arbitrary positive temperatures.
    {
        const ai::Tensor logits(ai::TensorShape({5}),
                                std::vector<float>{0.2f, 3.5f, 3.5f, 1.0f, -2.0f});
        for (const float temp : {0.1f, 1.0f, 50.0f}) {
            const ai::SamplingConfig cfg{.temperature = temp, .top_k = 1};
            for (int i = 0; i < 32; ++i) {
                AI_CHECK_MSG(sampler.sample(logits, cfg) == 1,
                             "top_k == 1 must match Greedy argmax across arbitrary temperatures");
            }
        }
    }

    // Neither Greedy nor top_k == 1 may advance the RNG state.
    {
        const ai::Tensor uniform(ai::TensorShape({8}), std::vector<float>(8, 0.0f));
        const ai::Tensor skewed(ai::TensorShape({4}), std::vector<float>{1.0f, 4.0f, 2.0f, 3.0f});

        ai::Sampler baseline(777U);
        ai::Sampler with_greedy(777U);

        for (int i = 0; i < 10; ++i) {
            AI_CHECK_MSG(with_greedy.sample(skewed, ai::SamplingConfig::greedy()) == 1,
                         "Greedy draw mismatch");
            AI_CHECK_MSG(with_greedy.sample(
                             skewed, ai::SamplingConfig{.temperature = 5.0f, .top_k = 1}) == 1,
                         "top_k == 1 draw mismatch");
            AI_CHECK_MSG(
                with_greedy.sample(
                    skewed, ai::SamplingConfig{.temperature = 2.0f, .top_k = 1, .top_p = 0.5f}) ==
                    1,
                "top_k == 1 with top_p draw mismatch");
        }

        const ai::SamplingConfig stochastic{.temperature = 1.0f};
        for (int i = 0; i < 32; ++i) {
            AI_CHECK_MSG(
                with_greedy.sample(uniform, stochastic) == baseline.sample(uniform, stochastic),
                "Greedy and top_k == 1 must not advance the Sampler RNG state");
        }
    }
}

void test_sampler_top_k() {
    // top_k = 2 restricts draws strictly to the top-2 logits.
    {
        const ai::Tensor logits(ai::TensorShape({5}),
                                std::vector<float>{1.0f, 5.0f, 3.0f, 2.0f, -1.0f});
        const ai::SamplingConfig cfg{.temperature = 2.0f, .top_k = 2};
        ai::Sampler sampler(101U);
        std::array<std::size_t, 5> counts{};
        for (int i = 0; i < 1000; ++i) {
            const std::int32_t tok = sampler.sample(logits, cfg);
            AI_CHECK_MSG(tok == 1 || tok == 2, "top_k = 2 must never sample outside {1, 2}");
            ++counts[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts[1] > 0 && counts[2] > 0,
                     "top_k = 2 should sample both kept candidates over 1000 draws");
    }

    // Deterministic lowest-index tie-break inside top_k boundary.
    {
        const ai::Tensor logits(ai::TensorShape({5}),
                                std::vector<float>{2.0f, 5.0f, 2.0f, 2.0f, 1.0f});
        const ai::SamplingConfig cfg{.temperature = 1.5f, .top_k = 2};
        ai::Sampler sampler(202U);
        std::array<std::size_t, 5> counts{};
        for (int i = 0; i < 1000; ++i) {
            const std::int32_t tok = sampler.sample(logits, cfg);
            AI_CHECK_MSG(tok == 0 || tok == 1,
                         "top_k tie-break must prefer lowest token ID (0 before 2 and 3)");
            ++counts[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts[0] > 0 && counts[1] > 0,
                     "Both tied top_k = 2 winners should be sampled");
    }

    // All-tied logits with top_k = 3 keep strictly {0, 1, 2}.
    {
        const ai::Tensor logits(ai::TensorShape({4}), std::vector<float>{4.0f, 4.0f, 4.0f, 4.0f});
        const ai::SamplingConfig cfg{.temperature = 1.0f, .top_k = 3};
        ai::Sampler sampler(303U);
        std::array<std::size_t, 4> counts{};
        for (int i = 0; i < 1000; ++i) {
            const std::int32_t tok = sampler.sample(logits, cfg);
            AI_CHECK_MSG(tok >= 0 && tok < 3, "top_k = 3 on all-tied row must keep {0, 1, 2}");
            ++counts[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts[0] > 0 && counts[1] > 0 && counts[2] > 0,
                     "All three tied top_k candidates should be sampled");
    }

    // top_k > V clamps safely to V.
    {
        const ai::Tensor logits(ai::TensorShape({4}), std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f});
        const ai::SamplingConfig cfg{.temperature = 1.0f, .top_k = 100};
        ai::Sampler sampler(404U);
        std::array<std::size_t, 4> counts{};
        for (int i = 0; i < 400; ++i) {
            const std::int32_t tok = sampler.sample(logits, cfg);
            AI_CHECK_MSG(tok >= 0 && tok < 4, "top_k > V produced out-of-range token");
            ++counts[static_cast<std::size_t>(tok)];
        }
        for (const std::size_t count : counts) {
            AI_CHECK_MSG(count > 0, "Clamped top_k > V must leave all uniform tokens reachable");
        }
    }
}

void test_sampler_top_p_and_combined() {
    // Top-1 probability already exceeds top_p -> strictly top-1 only.
    {
        const std::vector<float> vals{10.0f, 1.0f, 0.0f, -1.0f};
        const ai::Tensor logits(ai::TensorShape({vals.size()}), vals);
        const ai::SamplingConfig cfg{.temperature = 1.0f, .top_p = 0.5f};
        ai::Sampler sampler(505U);
        for (int i = 0; i < 500; ++i) {
            AI_CHECK_MSG(sampler.sample(logits, cfg) == 0,
                         "top_p must return only top-1 when p_0 >= top_p");
        }
    }

    // Nucleus strictly excludes tail tokens across 2000 seeded draws.
    {
        const std::vector<float> vals{2.0f, 1.5f, 1.0f, -2.0f, -3.0f};
        const ai::Tensor logits(ai::TensorShape({vals.size()}), vals);
        const ai::SamplingConfig cfg{.temperature = 1.0f, .top_p = 0.85f};
        const std::vector<std::int32_t> expected_nucleus = compute_reference_nucleus(vals, cfg);
        AI_CHECK_MSG(expected_nucleus.size() > 1 && expected_nucleus.size() < vals.size(),
                     "Test setup must produce a proper multi-token nucleus");

        ai::Sampler sampler(606U);
        std::vector<std::size_t> counts(vals.size(), 0);
        for (int i = 0; i < 2000; ++i) {
            const std::int32_t tok = sampler.sample(logits, cfg);
            AI_CHECK_MSG(contains_id(expected_nucleus, tok),
                         "top_p sampled a token outside the minimal cumulative nucleus");
            ++counts[static_cast<std::size_t>(tok)];
        }
        for (const std::int32_t id : expected_nucleus) {
            AI_CHECK_MSG(counts[static_cast<std::size_t>(id)] > 0,
                         "Every token in the nucleus should be observed over 2000 draws");
        }
    }

    // Exact tie and cumulative-probability boundary cases (p = 0.25 each).
    {
        const ai::Tensor uniform(ai::TensorShape({4}), std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
        ai::Sampler sampler(707U);

        const ai::SamplingConfig p25{.temperature = 1.0f, .top_p = 0.25f};
        for (int i = 0; i < 500; ++i) {
            AI_CHECK_MSG(sampler.sample(uniform, p25) == 0,
                         "top_p = 0.25 on 4-way tie must keep strictly lowest ID {0}");
        }

        const ai::SamplingConfig p50{.temperature = 1.0f, .top_p = 0.5f};
        std::array<std::size_t, 4> counts50{};
        for (int i = 0; i < 1000; ++i) {
            const std::int32_t tok = sampler.sample(uniform, p50);
            AI_CHECK_MSG(tok == 0 || tok == 1,
                         "top_p = 0.50 on 4-way tie must keep strictly {0, 1}");
            ++counts50[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts50[0] > 0 && counts50[1] > 0,
                     "Both {0, 1} must be sampled under top_p = 0.50");

        const ai::SamplingConfig p51{.temperature = 1.0f, .top_p = 0.51f};
        std::array<std::size_t, 4> counts51{};
        for (int i = 0; i < 1000; ++i) {
            const std::int32_t tok = sampler.sample(uniform, p51);
            AI_CHECK_MSG(tok >= 0 && tok <= 2,
                         "top_p = 0.51 on 4-way tie must keep strictly {0, 1, 2}");
            ++counts51[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts51[0] > 0 && counts51[1] > 0 && counts51[2] > 0,
                     "All of {0, 1, 2} must be sampled under top_p = 0.51");
    }

    // Combined temperature + top_k + top_p.
    {
        const std::vector<float> vals{4.0f, 3.6f, 3.2f, 2.8f, 0.0f};
        const ai::Tensor logits(ai::TensorShape({vals.size()}), vals);
        const ai::SamplingConfig cfg{.temperature = 0.5f, .top_k = 3, .top_p = 0.85f};
        const std::vector<std::int32_t> expected_nucleus = compute_reference_nucleus(vals, cfg);
        AI_CHECK_MSG(expected_nucleus.size() >= 1 && expected_nucleus.size() < 3,
                     "Combined top_k + top_p + temperature setup should prune within top_k");

        ai::Sampler sampler(808U);
        std::vector<std::size_t> counts(vals.size(), 0);
        for (int i = 0; i < 2000; ++i) {
            const std::int32_t tok = sampler.sample(logits, cfg);
            AI_CHECK_MSG(contains_id(expected_nucleus, tok),
                         "Combined temperature + top_k + top_p sampled outside valid nucleus");
            ++counts[static_cast<std::size_t>(tok)];
        }
        for (const std::int32_t id : expected_nucleus) {
            AI_CHECK_MSG(counts[static_cast<std::size_t>(id)] > 0,
                         "Every combined-nucleus token should be sampled over 2000 draws");
        }
    }

    // Higher temperature flattens distribution relative to low temperature.
    {
        const ai::Tensor logits(ai::TensorShape({3}), std::vector<float>{3.0f, 2.0f, 1.0f});
        ai::Sampler low_t_sampler(909U);
        ai::Sampler high_t_sampler(909U);
        std::size_t low_t_argmax = 0;
        std::size_t high_t_argmax = 0;
        for (int i = 0; i < 1000; ++i) {
            if (low_t_sampler.sample(logits, ai::SamplingConfig{.temperature = 0.2f}) == 0) {
                ++low_t_argmax;
            }
            if (high_t_sampler.sample(logits, ai::SamplingConfig{.temperature = 5.0f}) == 0) {
                ++high_t_argmax;
            }
        }
        AI_CHECK_MSG(low_t_argmax > high_t_argmax + 200,
                     "Lower temperature must concentrate probability mass on the top logit");
    }
}

void test_sampler_repetition_penalty() {
    ai::Sampler sampler(1111U);

    // Positive logit: z' = z / p.
    {
        const ai::Tensor logits(ai::TensorShape({3}), std::vector<float>{6.0f, 4.0f, 0.0f});
        const std::array<std::int32_t, 1> seen{0};

        // 6.0 / 2.0 = 3.0 < 4.0 -> flips Greedy to token 1.
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 2.0f},
                           seen) == 1,
            "Positive logit repetition penalty (p = 2.0) must flip Greedy to token 1");

        // 6.0 / 1.4 = 4.2857 > 4.0 -> stays token 0.
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 1.4f},
                           seen) == 0,
            "Positive logit repetition penalty (p = 1.4) must keep token 0 on top");

        // Duplicate token IDs must be penalized strictly ONCE (not 6.0 / 1.4^5).
        const std::array<std::int32_t, 5> dup_seen{0, 0, 0, 0, 0};
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 1.4f},
                           dup_seen) == 0,
            "Duplicate IDs in generated_tokens must be penalized strictly once (positive)");
    }

    // Zero logit stays 0.0.
    {
        const ai::Tensor logits(ai::TensorShape({3}), std::vector<float>{0.0f, -0.1f, -0.2f});
        const std::array<std::int32_t, 2> seen{0, 0};
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 5.0f},
                           seen) == 0,
            "Zero logit must remain 0.0 under repetition penalty");

        const ai::Tensor tied_zero(ai::TensorShape({2}), std::vector<float>{0.0f, 0.0f});
        AI_CHECK_MSG(
            sampler.sample(tied_zero,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 5.0f},
                           seen) == 0,
            "Zero logit tie must keep token 0 under repetition penalty");
    }

    // Negative logit: z' = z * p.
    {
        const ai::Tensor logits(ai::TensorShape({3}), std::vector<float>{-2.0f, -3.0f, -5.0f});
        const std::array<std::int32_t, 1> seen{0};

        // -2.0 * 2.0 = -4.0 < -3.0 -> flips Greedy to token 1.
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 2.0f},
                           seen) == 1,
            "Negative logit repetition penalty (p = 2.0) must push token 0 below token 1");

        // -2.0 * 1.4 = -2.8 > -3.0 -> stays token 0.
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 1.4f},
                           seen) == 0,
            "Negative logit repetition penalty (p = 1.4) must keep token 0 on top");

        // Duplicate IDs penalized strictly ONCE (not -2.0 * 1.4^4).
        const std::array<std::int32_t, 4> dup_seen{0, 0, 0, 0};
        AI_CHECK_MSG(
            sampler.sample(logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 1.4f},
                           dup_seen) == 0,
            "Duplicate IDs in generated_tokens must be penalized strictly once (negative)");
    }

    // Exact stochastic equivalence with manually CTRL-adjusted logits.
    {
        const ai::Tensor raw(ai::TensorShape({5}),
                             std::vector<float>{3.0f, 0.0f, -1.5f, 2.5f, -0.5f});
        const ai::Tensor adjusted(ai::TensorShape({5}),
                                  std::vector<float>{1.5f, 0.0f, -3.0f, 2.5f, -0.5f});
        const std::array<std::int32_t, 6> seen{0, 1, 2, 0, 2, 1};

        ai::Sampler s_penalized(2222U);
        ai::Sampler s_manual(2222U);
        const ai::SamplingConfig cfg_pen{
            .temperature = 0.9f, .top_k = 4, .top_p = 0.9f, .repetition_penalty = 2.0f};
        const ai::SamplingConfig cfg_man{
            .temperature = 0.9f, .top_k = 4, .top_p = 0.9f, .repetition_penalty = 1.0f};
        for (int i = 0; i < 64; ++i) {
            AI_CHECK_MSG(
                s_penalized.sample(raw, cfg_pen, seen) == s_manual.sample(adjusted, cfg_man),
                "Stochastic repetition penalty must match exact CTRL adjustment");
        }
    }

    // repetition_penalty == 1.0f is a no-op.
    {
        const ai::Tensor logits(ai::TensorShape({4}), std::vector<float>{2.5f, 1.0f, -1.0f, 0.0f});
        const std::array<std::int32_t, 4> seen{0, 1, 2, 3};
        ai::Sampler s1(3333U);
        ai::Sampler s2(3333U);
        const ai::SamplingConfig cfg{.temperature = 1.2f, .repetition_penalty = 1.0f};
        for (int i = 0; i < 64; ++i) {
            AI_CHECK_MSG(s1.sample(logits, cfg, seen) == s2.sample(logits, cfg),
                         "repetition_penalty == 1.0f must be an exact no-op");
        }
    }

    // Valid repetition_penalty in (0, 1) boosts repeated tokens.
    {
        const ai::Tensor pos_logits(ai::TensorShape({2}), std::vector<float>{2.0f, 3.0f});
        const ai::Tensor neg_logits(ai::TensorShape({2}), std::vector<float>{-2.0f, -1.5f});
        const std::array<std::int32_t, 1> seen{0};
        // 2.0 / 0.5 = 4.0 > 3.0; -2.0 * 0.5 = -1.0 > -1.5.
        AI_CHECK_MSG(
            sampler.sample(pos_logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 0.5f},
                           seen) == 0,
            "repetition_penalty < 1.0 must amplify positive logit");
        AI_CHECK_MSG(
            sampler.sample(neg_logits,
                           ai::SamplingConfig{.temperature = 0.0f, .repetition_penalty = 0.5f},
                           seen) == 0,
            "repetition_penalty < 1.0 must move negative logit toward zero");
    }
}

void test_sampler_shapes_and_strided_views() {
    // Shape (V,), (1, V), and (1, T, V) reading strictly position T - 1.
    {
        const std::vector<float> last_row{0.1f, 0.2f, 0.3f, 8.0f};
        const ai::Tensor t1d(ai::TensorShape({4}), last_row);
        const ai::Tensor t2d(ai::TensorShape({1, 4}), last_row);
        const ai::Tensor t3d(ai::TensorShape({1, 4, 4}),
                             std::vector<float>{
                                 9.0f,
                                 0.0f,
                                 0.0f,
                                 0.0f,  // pos 0 -> argmax 0
                                 0.0f,
                                 9.0f,
                                 0.0f,
                                 0.0f,  // pos 1 -> argmax 1
                                 0.0f,
                                 0.0f,
                                 9.0f,
                                 0.0f,  // pos 2 -> argmax 2
                                 0.1f,
                                 0.2f,
                                 0.3f,
                                 8.0f  // pos 3 (T - 1) -> argmax 3
                             });

        ai::Sampler s1(4444U);
        ai::Sampler s2(4444U);
        ai::Sampler s3(4444U);

        AI_CHECK_MSG(s1.sample(t1d, ai::SamplingConfig::greedy()) == 3,
                     "Shape (V,) Greedy mismatch");
        AI_CHECK_MSG(s2.sample(t2d, ai::SamplingConfig::greedy()) == 3,
                     "Shape (1, V) Greedy mismatch");
        AI_CHECK_MSG(s3.sample(t3d, ai::SamplingConfig::greedy()) == 3,
                     "Shape (1, T, V) must read strictly position T - 1");

        const ai::SamplingConfig cfg{.temperature = 2.0f};
        for (int i = 0; i < 32; ++i) {
            const std::int32_t a = s1.sample(t1d, cfg);
            const std::int32_t b = s2.sample(t2d, cfg);
            const std::int32_t c = s3.sample(t3d, cfg);
            AI_CHECK_MSG(a == b && b == c,
                         "Stochastic draws on matching last-position rows must be identical");
        }
    }

    // Non-contiguous sliced view along vocab axis and sequence axis.
    {
        const ai::Tensor base(
            ai::TensorShape({1, 4, 5}),
            std::vector<float>{
                1.0f, 9.0f, 0.0f, 0.0f, 1.0f,  // pos 0
                1.0f, 0.0f, 9.0f, 0.0f, 1.0f,  // pos 1
                1.0f, 0.5f, 1.5f, 4.0f, 1.0f,  // pos 2 -> slice(2, 1, 4) = {0.5, 1.5, 4.0}
                1.0f, 9.0f, 0.0f, 0.0f, 1.0f   // pos 3 (excluded by slice(1, 0, 3))
            });
        const ai::Tensor sliced = base.slice(1, 0, 3).slice(2, 1, 4);
        AI_CHECK_MSG(!sliced.is_contiguous(), "Sliced view must be non-contiguous");

        const ai::Tensor expected(ai::TensorShape({3}), std::vector<float>{0.5f, 1.5f, 4.0f});
        ai::Sampler s_view(5555U);
        ai::Sampler s_flat(5555U);
        AI_CHECK_MSG(s_view.sample(sliced, ai::SamplingConfig::greedy()) == 2,
                     "Non-contiguous sliced (1, T, V) Greedy mismatch");

        const ai::SamplingConfig cfg{.temperature = 1.5f};
        for (int i = 0; i < 32; ++i) {
            AI_CHECK_MSG(s_view.sample(sliced, cfg) == s_flat.sample(expected, cfg),
                         "Non-contiguous sliced view must match contiguous equivalent");
        }
    }

    // Non-contiguous permuted view with non-unit stride on last axis.
    {
        const ai::Tensor base(ai::TensorShape({4, 1, 3}),
                              std::vector<float>{
                                  1.0f,
                                  0.0f,
                                  0.2f,  // vocab 0 across T=0..2
                                  0.0f,
                                  2.0f,
                                  3.0f,  // vocab 1 across T=0..2
                                  0.0f,
                                  0.0f,
                                  1.0f,  // vocab 2 across T=0..2
                                  5.0f,
                                  0.0f,
                                  -1.0f  // vocab 3 across T=0..2
                              });
        const ai::Tensor permuted = base.permute({1, 2, 0});  // shape (1, 3, 4)
        AI_CHECK_MSG(!permuted.is_contiguous(), "Permuted view must be non-contiguous");
        AI_CHECK_MSG(permuted.strides()[2] != 1,
                     "Permuted view must have non-unit stride along last axis");

        // Last position (t = 2): {0.2, 3.0, 1.0, -1.0} -> argmax 1.
        const ai::Tensor expected(ai::TensorShape({4}),
                                  std::vector<float>{0.2f, 3.0f, 1.0f, -1.0f});
        ai::Sampler s_perm(6666U);
        ai::Sampler s_flat(6666U);
        AI_CHECK_MSG(s_perm.sample(permuted, ai::SamplingConfig::greedy()) == 1,
                     "Permuted strided (1, T, V) Greedy mismatch");

        const ai::SamplingConfig cfg{.temperature = 1.2f};
        for (int i = 0; i < 32; ++i) {
            AI_CHECK_MSG(s_perm.sample(permuted, cfg) == s_flat.sample(expected, cfg),
                         "Permuted view must match contiguous equivalent");
        }
    }
}

void test_sampler_reproducibility_and_edge_cases() {
    // Identical seeds emit identical mixed-config sequences; different seeds diverge.
    {
        const ai::Tensor logits(ai::TensorShape({6}),
                                std::vector<float>{1.0f, 1.2f, 0.8f, 1.1f, 0.9f, 1.0f});
        const std::array<std::int32_t, 2> seen{1, 3};
        ai::Sampler a(42U);
        ai::Sampler b(42U);

        for (int step = 0; step < 40; ++step) {
            const int mode = step % 4;
            ai::SamplingConfig cfg;
            std::span<const std::int32_t> history{};
            if (mode == 0) {
                cfg = ai::SamplingConfig::greedy();
            } else if (mode == 1) {
                cfg = ai::SamplingConfig{.temperature = 1.3f, .top_k = 4};
            } else if (mode == 2) {
                cfg = ai::SamplingConfig{.temperature = 0.8f, .top_p = 0.7f};
            } else {
                cfg = ai::SamplingConfig{.temperature = 1.1f, .repetition_penalty = 1.5f};
                history = seen;
            }
            AI_CHECK_MSG(a.sample(logits, cfg, history) == b.sample(logits, cfg, history),
                         "Same seed must produce identical sequence across mixed configs");
        }

        const ai::Tensor uniform(ai::TensorShape({16}), std::vector<float>(16, 0.0f));
        ai::Sampler s1(1U);
        ai::Sampler s2(2U);
        bool diverged = false;
        for (int i = 0; i < 64; ++i) {
            if (s1.sample(uniform, ai::SamplingConfig{.temperature = 1.0f}) !=
                s2.sample(uniform, ai::SamplingConfig{.temperature = 1.0f})) {
                diverged = true;
            }
        }
        AI_CHECK_MSG(diverged, "Different seeds must diverge on uniform logits");
    }

    // Move construction and move assignment preserve RNG stream.
    {
        const ai::Tensor uniform(ai::TensorShape({12}), std::vector<float>(12, 0.0f));
        ai::Sampler expected(999U);
        ai::Sampler original(999U);
        const ai::SamplingConfig cfg{.temperature = 1.0f};
        for (int i = 0; i < 8; ++i) {
            AI_CHECK_MSG(original.sample(uniform, cfg) == expected.sample(uniform, cfg),
                         "Pre-move RNG sequence mismatch");
        }
        ai::Sampler moved_ctor(std::move(original));
        for (int i = 0; i < 8; ++i) {
            AI_CHECK_MSG(moved_ctor.sample(uniform, cfg) == expected.sample(uniform, cfg),
                         "Move-constructed Sampler must preserve RNG sequence");
        }
        ai::Sampler moved_assign(0U);
        moved_assign = std::move(moved_ctor);
        for (int i = 0; i < 8; ++i) {
            AI_CHECK_MSG(moved_assign.sample(uniform, cfg) == expected.sample(uniform, cfg),
                         "Move-assigned Sampler must preserve RNG sequence");
        }
    }

    // V == 1 edge case across all modes.
    {
        const ai::Tensor single(ai::TensorShape({1}), std::vector<float>{-3.0f});
        const std::array<std::int32_t, 2> seen{0, 0};
        ai::Sampler sampler(77U);
        AI_CHECK_MSG(sampler.sample(single, ai::SamplingConfig::greedy()) == 0,
                     "V == 1 Greedy must return 0");
        AI_CHECK_MSG(
            sampler.sample(single, ai::SamplingConfig{.temperature = 2.0f, .top_k = 5}) == 0,
            "V == 1 top_k > V must return 0");
        AI_CHECK_MSG(
            sampler.sample(single, ai::SamplingConfig{.temperature = 0.5f, .top_p = 0.1f}) == 0,
            "V == 1 low top_p must return 0");
        AI_CHECK_MSG(
            sampler.sample(single,
                           ai::SamplingConfig{.temperature = 1.0f, .repetition_penalty = 2.0f},
                           seen) == 0,
            "V == 1 with repetition_penalty must return 0");
    }

    // +inf logits (single and tied, with repetition penalty and top_p).
    {
        const float pos_inf = std::numeric_limits<float>::infinity();
        const ai::Tensor single_inf(ai::TensorShape({3}), std::vector<float>{1.0f, pos_inf, 5.0f});
        ai::Sampler sampler(88U);
        AI_CHECK_MSG(sampler.sample(single_inf, ai::SamplingConfig::greedy()) == 1,
                     "Single +inf Greedy must pick index 1");
        for (int i = 0; i < 64; ++i) {
            AI_CHECK_MSG(sampler.sample(single_inf, ai::SamplingConfig{.temperature = 1.0f}) == 1,
                         "Single +inf stochastic draw must pick index 1");
        }

        const ai::Tensor multi_inf(ai::TensorShape({4}),
                                   std::vector<float>{-1.0f, pos_inf, 0.0f, pos_inf});
        AI_CHECK_MSG(sampler.sample(multi_inf, ai::SamplingConfig::greedy()) == 1,
                     "Multiple +inf Greedy tie-break must pick lowest index (1)");
        std::array<std::size_t, 4> counts{};
        for (int i = 0; i < 500; ++i) {
            const std::int32_t tok =
                sampler.sample(multi_inf, ai::SamplingConfig{.temperature = 1.0f});
            AI_CHECK_MSG(tok == 1 || tok == 3,
                         "Multiple +inf stochastic draw must only sample +inf candidates");
            ++counts[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts[1] > 0 && counts[3] > 0,
                     "Both tied +inf candidates must be sampled uniformly");

        const ai::Tensor two_inf(ai::TensorShape({2}), std::vector<float>{pos_inf, pos_inf});
        for (int i = 0; i < 64; ++i) {
            AI_CHECK_MSG(sampler.sample(
                             two_inf, ai::SamplingConfig{.temperature = 1.0f, .top_p = 0.4f}) == 0,
                         "Tied +inf with top_p = 0.4 must keep lowest ID 0");
        }

        const std::array<std::int32_t, 1> seen{1};
        AI_CHECK_MSG(
            sampler.sample(single_inf,
                           ai::SamplingConfig{.temperature = 1.0f, .repetition_penalty = 2.0f},
                           seen) == 1,
            "+inf under repetition penalty must remain +inf without NaN");
    }

    // Valid -inf masked tokens mixed with finite tokens.
    {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const ai::Tensor masked(ai::TensorShape({4}),
                                std::vector<float>{neg_inf, 2.0f, neg_inf, 1.0f});
        ai::Sampler sampler(99U);
        std::array<std::size_t, 4> counts{};
        for (int i = 0; i < 1000; ++i) {
            const std::int32_t tok = sampler.sample(
                masked, ai::SamplingConfig{.temperature = 1.0f, .top_k = 4, .top_p = 0.99f});
            AI_CHECK_MSG(tok == 1 || tok == 3, "Masked -inf tokens must never be sampled");
            ++counts[static_cast<std::size_t>(tok)];
        }
        AI_CHECK_MSG(counts[1] > 0 && counts[3] > 0,
                     "Finite unmasked tokens must remain reachable");

        const ai::Tensor all_neg_except_one(ai::TensorShape({3}),
                                            std::vector<float>{neg_inf, -5.0f, neg_inf});
        AI_CHECK_MSG(sampler.sample(all_neg_except_one, ai::SamplingConfig::greedy()) == 1,
                     "Greedy must select the sole finite token when others are -inf");
    }

    // Extreme finite logits stay numerically stable.
    {
        const ai::Tensor large_pos(ai::TensorShape({3}),
                                   std::vector<float>{1000.0f, 1001.0f, 999.0f});
        const ai::Tensor large_neg(ai::TensorShape({3}),
                                   std::vector<float>{-1000.0f, -999.0f, -1001.0f});
        ai::Sampler sampler(1212U);
        for (int i = 0; i < 64; ++i) {
            const std::int32_t tp =
                sampler.sample(large_pos, ai::SamplingConfig{.temperature = 1.0f});
            const std::int32_t tn =
                sampler.sample(large_neg, ai::SamplingConfig{.temperature = 1.0f});
            AI_CHECK_MSG(tp >= 0 && tp < 3, "Extreme positive logits produced invalid token");
            AI_CHECK_MSG(tn >= 0 && tn < 3, "Extreme negative logits produced invalid token");
        }
    }

    // +/-FLT_MAX logits with subnormal temperature and repetition_penalty remain stable and
    // deterministic without NaN/Inf failures.
    {
        constexpr float kFltMax = std::numeric_limits<float>::max();
        constexpr float kSubnormMin = std::numeric_limits<float>::denorm_min();
        constexpr float kSubnormMid = kSubnormMin * 4.0f;
        AI_CHECK_MSG(std::fpclassify(kSubnormMin) == FP_SUBNORMAL,
                     "denorm_min() must be subnormal");
        AI_CHECK_MSG(std::fpclassify(kSubnormMid) == FP_SUBNORMAL,
                     "4 * denorm_min() must be subnormal");

        const ai::Tensor mixed_ext(ai::TensorShape({3}),
                                   std::vector<float>{-kFltMax, kFltMax, 0.0f});
        const ai::Tensor tied_pos_ext(ai::TensorShape({2}), std::vector<float>{kFltMax, kFltMax});
        const ai::Tensor tied_neg_ext(ai::TensorShape({2}), std::vector<float>{-kFltMax, -kFltMax});
        const ai::Tensor boost_pos(ai::TensorShape({2}), std::vector<float>{kFltMax, 1.0f});
        const ai::Tensor boost_neg(ai::TensorShape({2}), std::vector<float>{-kFltMax, -1.0f});
        const std::array<std::int32_t, 1> seen0{0};
        const std::array<std::int32_t, 1> seen1{1};
        const std::array<std::int32_t, 3> seen_all{0, 1, 2};

        ai::Sampler sa(1213U);
        ai::Sampler sb(1213U);

        // Greedy and subnormal temperature selection on +/-FLT_MAX logits.
        AI_CHECK_MSG(sa.sample(mixed_ext, ai::SamplingConfig::greedy()) == 1,
                     "Greedy on {-FLT_MAX, +FLT_MAX, 0} must select index 1");
        AI_CHECK_MSG(sa.sample(tied_neg_ext, ai::SamplingConfig::greedy()) == 0,
                     "Greedy tie-break on {-FLT_MAX, -FLT_MAX} must select index 0");

        for (const float sub_t : {kSubnormMin, kSubnormMid}) {
            const ai::SamplingConfig cfg_full{.temperature = sub_t};
            const ai::SamplingConfig cfg_top_p{.temperature = sub_t, .top_p = 0.4f};
            const ai::SamplingConfig cfg_combo{
                .temperature = sub_t, .top_k = 2, .top_p = 0.8f, .repetition_penalty = 2.0f};
            for (int i = 0; i < 32; ++i) {
                AI_CHECK_MSG(
                    sa.sample(mixed_ext, cfg_full) == 1 && sb.sample(mixed_ext, cfg_full) == 1,
                    "+FLT_MAX with subnormal temperature must select index 1");
                AI_CHECK_MSG(sa.sample(tied_pos_ext, cfg_top_p) == 0 &&
                                 sb.sample(tied_pos_ext, cfg_top_p) == 0,
                             "Tied +FLT_MAX with subnormal temperature and top_p=0.4 must pick 0");
                AI_CHECK_MSG(sa.sample(tied_neg_ext, cfg_top_p) == 0 &&
                                 sb.sample(tied_neg_ext, cfg_top_p) == 0,
                             "Tied -FLT_MAX with subnormal temperature and top_p=0.4 must pick 0");

                const std::int32_t ta = sa.sample(tied_pos_ext, cfg_full);
                const std::int32_t tb = sb.sample(tied_pos_ext, cfg_full);
                AI_CHECK_MSG(ta >= 0 && ta < 2 && ta == tb,
                             "Tied +FLT_MAX with subnormal temperature must be deterministic");

                const std::int32_t na = sa.sample(tied_neg_ext, cfg_full);
                const std::int32_t nb = sb.sample(tied_neg_ext, cfg_full);
                AI_CHECK_MSG(na >= 0 && na < 2 && na == nb,
                             "Tied -FLT_MAX with subnormal temperature must be deterministic");

                AI_CHECK_MSG(sa.sample(mixed_ext, cfg_combo, seen_all) == 1 &&
                                 sb.sample(mixed_ext, cfg_combo, seen_all) == 1,
                             "Mixed +/-FLT_MAX with subnormal temperature and penalty=2 must pick "
                             "index 1");
            }
        }

        // Subnormal repetition_penalty combined with +/-FLT_MAX and subnormal temperature.
        for (const float sub_p : {kSubnormMin, kSubnormMid}) {
            const ai::SamplingConfig greedy_pen{.temperature = 0.0f, .repetition_penalty = sub_p};
            const ai::SamplingConfig sub_pen{.temperature = kSubnormMin,
                                             .repetition_penalty = sub_p};
            // 1.0 / sub_p > FLT_MAX -> token 1 strictly wins over +FLT_MAX.
            AI_CHECK_MSG(sa.sample(boost_pos, greedy_pen, seen1) == 1 &&
                             sb.sample(boost_pos, greedy_pen, seen1) == 1,
                         "Subnormal repetition_penalty must boost positive logit past FLT_MAX");
            AI_CHECK_MSG(sa.sample(boost_pos, sub_pen, seen1) == 1 &&
                             sb.sample(boost_pos, sub_pen, seen1) == 1,
                         "Subnormal temp + penalty on boost_pos must deterministically pick 1");
            // -FLT_MAX * sub_p is tiny negative (> -1.0) -> token 0 strictly wins over -1.0.
            AI_CHECK_MSG(sa.sample(boost_neg, greedy_pen, seen0) == 0 &&
                             sb.sample(boost_neg, greedy_pen, seen0) == 0,
                         "Subnormal repetition_penalty must move -FLT_MAX toward zero");
            AI_CHECK_MSG(sa.sample(boost_neg, sub_pen, seen0) == 0 &&
                             sb.sample(boost_neg, sub_pen, seen0) == 0,
                         "Subnormal temp + penalty on boost_neg must deterministically pick 0");

            // Tied -FLT_MAX / +FLT_MAX with subnormal penalty and temperature stay deterministic.
            const ai::SamplingConfig combo_pen{
                .temperature = kSubnormMin, .top_k = 2, .top_p = 0.9f, .repetition_penalty = sub_p};
            const std::int32_t pa = sa.sample(tied_pos_ext, combo_pen, seen0);
            const std::int32_t pb = sb.sample(tied_pos_ext, combo_pen, seen0);
            AI_CHECK_MSG(pa == 0 && pb == 0,
                         "Boosted +FLT_MAX under subnormal penalty must deterministically pick 0");
            const std::int32_t ma = sa.sample(tied_neg_ext, combo_pen, seen0);
            const std::int32_t mb = sb.sample(tied_neg_ext, combo_pen, seen0);
            AI_CHECK_MSG(ma == 0 && mb == 0,
                         "Boosted -FLT_MAX under subnormal penalty must deterministically pick 0");
        }
    }

    // Varying vocab sizes across calls reuse scratch storage cleanly.
    {
        ai::Sampler sampler(1313U);
        for (const std::size_t vocab :
             {std::size_t{4}, std::size_t{32}, std::size_t{2}, std::size_t{16}}) {
            std::vector<float> data(vocab, 0.0f);
            data[vocab - 1] = 10.0f;
            const ai::Tensor logits(ai::TensorShape({vocab}), std::move(data));
            AI_CHECK_MSG(sampler.sample(logits, ai::SamplingConfig::greedy()) ==
                             static_cast<std::int32_t>(vocab - 1),
                         "Scratch reuse across varying vocab sizes failed");
        }
    }
}

void test_sampler_validation_errors() {
    ai::Sampler sampler(1414U);
    const ai::Tensor valid(ai::TensorShape({4}), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // NaN anywhere in the selected last-position row throws std::invalid_argument.
    for (const std::size_t nan_idx : {std::size_t{0}, std::size_t{2}, std::size_t{3}}) {
        std::vector<float> data{1.0f, 2.0f, 3.0f, 4.0f};
        data[nan_idx] = (nan_idx == 2) ? -qnan : qnan;
        const ai::Tensor nan_logits(ai::TensorShape({4}), std::move(data));
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(sampler.sample(nan_logits, ai::SamplingConfig::greedy())); },
            "NaN logit under Greedy must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(sampler.sample(
                    nan_logits, ai::SamplingConfig{.temperature = 1.0f, .top_k = 1}));
            },
            "NaN logit under top_k == 1 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(sampler.sample(
                    nan_logits,
                    ai::SamplingConfig{.temperature = 1.0f, .top_k = 2, .top_p = 0.5f}));
            },
            "NaN logit under top_k/top_p must throw std::invalid_argument");
    }

    // All -inf rows throw std::invalid_argument.
    {
        const ai::Tensor all_neg_inf_1(ai::TensorShape({1}), std::vector<float>{neg_inf});
        const ai::Tensor all_neg_inf_4(ai::TensorShape({4}), std::vector<float>(4, neg_inf));
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(sampler.sample(all_neg_inf_1, ai::SamplingConfig::greedy()));
            },
            "All -inf (V=1) row under Greedy must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(sampler.sample(all_neg_inf_4, ai::SamplingConfig::greedy()));
            },
            "All -inf (V=4) row under Greedy must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(
                    sampler.sample(all_neg_inf_4, ai::SamplingConfig{.temperature = 1.0f}));
            },
            "All -inf (V=4) row under stochastic sampling must throw std::invalid_argument");
    }

    // Out-of-range generated_tokens throw std::out_of_range.
    {
        const std::array<std::int32_t, 5> bad_ids{
            -1,
            4,
            14,
            std::numeric_limits<std::int32_t>::min(),
            std::numeric_limits<std::int32_t>::max(),
        };
        for (const std::int32_t bad_id : bad_ids) {
            const std::array<std::int32_t, 1> seen{bad_id};
            ai::test::expect_throws<std::out_of_range>(
                [&]() {
                    static_cast<void>(sampler.sample(
                        valid, ai::SamplingConfig{.repetition_penalty = 1.5f}, seen));
                },
                "Out-of-range token ID with repetition_penalty > 1 must throw std::out_of_range");
            ai::test::expect_throws<std::out_of_range>(
                [&]() {
                    static_cast<void>(sampler.sample(
                        valid, ai::SamplingConfig{.repetition_penalty = 1.0f}, seen));
                },
                "Out-of-range token ID with repetition_penalty == 1 must throw std::out_of_range");
        }
    }

    // Invalid SamplingConfig fields throw std::invalid_argument.
    for (const float bad_temp : {-0.1f, -1e-6f, qnan, pos_inf, neg_inf}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(
                    sampler.sample(valid, ai::SamplingConfig{.temperature = bad_temp}));
            },
            "Invalid temperature must throw std::invalid_argument");
    }
    for (const float bad_top_p : {0.0f, -0.0f, -0.5f, 1.0001f, 2.0f, qnan, pos_inf, neg_inf}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(sampler.sample(valid, ai::SamplingConfig{.top_p = bad_top_p}));
            },
            "Invalid top_p must throw std::invalid_argument");
    }
    for (const float bad_pen : {0.0f, -0.0f, -1.0f, qnan, pos_inf, neg_inf}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(
                    sampler.sample(valid, ai::SamplingConfig{.repetition_penalty = bad_pen}));
            },
            "Invalid repetition_penalty must throw std::invalid_argument");
    }

    // Unsupported logits shapes throw std::invalid_argument.
    const std::array<ai::Tensor, 7> bad_shapes = {
        ai::Tensor{},
        ai::Tensor(ai::TensorShape({0})),
        ai::Tensor(ai::TensorShape({1, 0})),
        ai::Tensor(ai::TensorShape({1, 0, 4})),
        ai::Tensor(ai::TensorShape({1, 1, 1, 4}), 0.0f),
        ai::Tensor(ai::TensorShape({2, 4}), 0.0f),
        ai::Tensor(ai::TensorShape({2, 3, 4}), 0.0f),
    };
    for (const ai::Tensor& bad_logits : bad_shapes) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(sampler.sample(bad_logits, ai::SamplingConfig::greedy())); },
            "Unsupported logits shape must throw std::invalid_argument");
    }
}

}  // namespace

int main() {
    test_perplexity_values_and_overflow();
    test_sampler_greedy_and_top_k_one();
    test_sampler_top_k();
    test_sampler_top_p_and_combined();
    test_sampler_repetition_penalty();
    test_sampler_shapes_and_strided_views();
    test_sampler_reproducibility_and_edge_cases();
    test_sampler_validation_errors();

    std::cout << "All sampling and perplexity tests passed!\n";
    return 0;
}
