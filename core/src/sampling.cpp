#include "ai/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ai {

namespace {

static_assert(std::is_nothrow_move_constructible_v<Sampler>,
              "Sampler must be nothrow move constructible");
static_assert(std::is_nothrow_move_assignable_v<Sampler>,
              "Sampler must be nothrow move assignable");

struct LogitRowView {
    const float* data;
    std::size_t vocab_size;
    std::size_t vocab_stride;
};

void validate_config(const SamplingConfig& config) {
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

LogitRowView extract_last_row(const Tensor& logits) {
    if (logits.empty()) {
        throw std::invalid_argument("Sampler logits must not be empty");
    }

    const std::size_t rank = logits.rank();
    const auto strides = logits.strides();
    const float* base = logits.data();

    LogitRowView view{};
    if (rank == 1) {
        view.data = base;
        view.vocab_size = logits.dim(0);
        view.vocab_stride = strides[0];
    } else if (rank == 2) {
        if (logits.dim(0) != 1) {
            throw std::invalid_argument("Sampler requires batch size == 1 for rank-2 logits");
        }
        view.data = base;
        view.vocab_size = logits.dim(1);
        view.vocab_stride = strides[1];
    } else if (rank == 3) {
        if (logits.dim(0) != 1) {
            throw std::invalid_argument("Sampler requires batch size == 1 for rank-3 logits");
        }
        const std::size_t seq_len = logits.dim(1);
        view.data = base + (seq_len - 1) * strides[1];
        view.vocab_size = logits.dim(2);
        view.vocab_stride = strides[2];
    } else {
        throw std::invalid_argument("Sampler logits must have shape (V,), (1, V), or (1, T, V)");
    }

    if (view.vocab_size == 0 ||
        view.vocab_size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Sampler vocabulary size must be in [1, INT32_MAX]");
    }
    return view;
}

}  // namespace

Sampler::Sampler(std::uint32_t seed) : rng_(seed) {}

std::int32_t Sampler::sample(const Tensor& logits,
                             const SamplingConfig& config,
                             std::span<const std::int32_t> generated_tokens) {
    validate_config(config);
    const LogitRowView row = extract_last_row(logits);

    const std::int32_t vocab_i32 = static_cast<std::int32_t>(row.vocab_size);
    for (const std::int32_t token_id : generated_tokens) {
        if (token_id < 0 || token_id >= vocab_i32) {
            throw std::out_of_range("Sampler generated_tokens contains an out-of-range token ID");
        }
    }

    logits_buf_.resize(row.vocab_size);
    bool has_valid_logit = false;
    if (row.vocab_stride == 1) {
        for (std::size_t i = 0; i < row.vocab_size; ++i) {
            const double val = static_cast<double>(row.data[i]);
            if (std::isnan(val)) {
                throw std::invalid_argument("Sampler logits must not contain NaN");
            }
            if (!(std::isinf(val) && val < 0.0)) {
                has_valid_logit = true;
            }
            logits_buf_[i] = val;
        }
    } else {
        for (std::size_t i = 0; i < row.vocab_size; ++i) {
            const double val = static_cast<double>(row.data[i * row.vocab_stride]);
            if (std::isnan(val)) {
                throw std::invalid_argument("Sampler logits must not contain NaN");
            }
            if (!(std::isinf(val) && val < 0.0)) {
                has_valid_logit = true;
            }
            logits_buf_[i] = val;
        }
    }

    if (!has_valid_logit) {
        throw std::invalid_argument("Sampler logits row must contain at least one logit > -inf");
    }

    if (config.repetition_penalty != 1.0f && !generated_tokens.empty()) {
        if (seen_buf_.size() < row.vocab_size) {
            seen_buf_.resize(row.vocab_size, 0);
        }
        if (touched_ids_buf_.capacity() < row.vocab_size) {
            touched_ids_buf_.reserve(row.vocab_size);
        }
        touched_ids_buf_.clear();
        const double penalty = static_cast<double>(config.repetition_penalty);
        for (const std::int32_t token_id : generated_tokens) {
            const std::size_t idx = static_cast<std::size_t>(token_id);
            if (seen_buf_[idx] != 0) {
                continue;
            }
            seen_buf_[idx] = 1;
            touched_ids_buf_.push_back(token_id);
            double& z = logits_buf_[idx];
            z = (z > 0.0) ? (z / penalty) : (z * penalty);
        }
        for (const std::int32_t token_id : touched_ids_buf_) {
            seen_buf_[static_cast<std::size_t>(token_id)] = 0;
        }
    }

    if (config.temperature == 0.0f || config.top_k == 1) {
        std::size_t best_idx = 0;
        double best_val = logits_buf_[0];
        for (std::size_t i = 1; i < row.vocab_size; ++i) {
            if (logits_buf_[i] > best_val) {
                best_val = logits_buf_[i];
                best_idx = i;
            }
        }
        return static_cast<std::int32_t>(best_idx);
    }

    const double temp = static_cast<double>(config.temperature);
    candidates_buf_.resize(row.vocab_size);
    for (std::size_t i = 0; i < row.vocab_size; ++i) {
        candidates_buf_[i] = Candidate{
            .value = logits_buf_[i] / temp,
            .id = static_cast<std::int32_t>(i),
        };
    }

    auto descending_value_then_id = [](const Candidate& a, const Candidate& b) noexcept {
        if (a.value != b.value) {
            return a.value > b.value;
        }
        return a.id < b.id;
    };

    if (config.top_k > 0 && config.top_k < candidates_buf_.size()) {
        std::partial_sort(candidates_buf_.begin(),
                          candidates_buf_.begin() + static_cast<std::ptrdiff_t>(config.top_k),
                          candidates_buf_.end(),
                          descending_value_then_id);
        candidates_buf_.resize(config.top_k);
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    for (const Candidate& c : candidates_buf_) {
        if (c.value > max_logit) {
            max_logit = c.value;
        }
    }

    if (std::isinf(max_logit) && max_logit > 0.0) {
        std::size_t inf_count = 0;
        for (const Candidate& c : candidates_buf_) {
            if (std::isinf(c.value) && c.value > 0.0) {
                ++inf_count;
            }
        }
        const double uniform_prob = 1.0 / static_cast<double>(inf_count);
        for (Candidate& c : candidates_buf_) {
            c.value = (std::isinf(c.value) && c.value > 0.0) ? uniform_prob : 0.0;
        }
    } else {
        double sum_exp = 0.0;
        for (Candidate& c : candidates_buf_) {
            c.value = std::exp(c.value - max_logit);
            sum_exp += c.value;
        }
        for (Candidate& c : candidates_buf_) {
            c.value /= sum_exp;
        }
    }

    if (config.top_p < 1.0f) {
        std::sort(candidates_buf_.begin(), candidates_buf_.end(), descending_value_then_id);
        const double threshold = static_cast<double>(config.top_p);
        double cumulative = 0.0;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < candidates_buf_.size(); ++i) {
            cumulative += candidates_buf_[i].value;
            keep = i + 1;
            if (cumulative >= threshold) {
                break;
            }
        }
        candidates_buf_.resize(std::max<std::size_t>(1, keep));

        double kept_sum = 0.0;
        for (const Candidate& c : candidates_buf_) {
            kept_sum += c.value;
        }
        for (Candidate& c : candidates_buf_) {
            c.value /= kept_sum;
        }
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng_);
    std::int32_t last_positive_id = candidates_buf_.front().id;
    double cumulative = 0.0;
    for (const Candidate& c : candidates_buf_) {
        if (c.value <= 0.0) {
            continue;
        }
        last_positive_id = c.id;
        cumulative += c.value;
        if (u < cumulative) {
            return c.id;
        }
    }
    return last_positive_id;
}

}  // namespace ai
