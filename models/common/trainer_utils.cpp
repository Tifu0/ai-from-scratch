/**
 * @file trainer_utils.cpp
 * @brief Implementation of shared training loop and counting helpers for model targets.
 */

#include "trainer_utils.hpp"

#include "ai/parameter.hpp"
#include "ai/tokenizer.hpp"

#include <numeric>

namespace ai::models {

std::vector<std::int32_t> extract_target_content(const std::vector<std::int32_t>& raw_target) {
    std::vector<std::int32_t> content;
    content.reserve(raw_target.size());
    for (const std::int32_t tok : raw_target) {
        if (tok == ai::kBosTokenId || tok == ai::kPadTokenId) {
            continue;
        }
        if (tok == ai::kEosTokenId) {
            break;
        }
        content.push_back(tok);
    }
    return content;
}

std::size_t count_non_ignored_tokens(const ai::IntTensor& labels, std::int32_t ignore_index) {
    std::size_t count = 0;
    const std::int32_t* ptr = labels.data();
    for (std::size_t i = 0; i < labels.numel(); ++i) {
        if (ptr[i] != ignore_index) {
            ++count;
        }
    }
    return count;
}

std::vector<std::size_t> make_indices(std::size_t n) {
    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return indices;
}

std::vector<std::size_t> slice_batch_indices(const std::vector<std::size_t>& all,
                                             std::size_t offset,
                                             std::size_t batch_size) {
    if (offset >= all.size() || batch_size == 0U) {
        return {};
    }
    const std::size_t end = (batch_size > all.size() - offset) ? all.size() : (offset + batch_size);
    return std::vector<std::size_t>(all.begin() + static_cast<std::ptrdiff_t>(offset),
                                    all.begin() + static_cast<std::ptrdiff_t>(end));
}

double compute_tok_per_sec(std::size_t active_tokens, double train_seconds) noexcept {
    if (train_seconds <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(active_tokens) / train_seconds;
}

std::size_t count_parameters(ai::Module& model) {
    std::size_t total = 0;
    for (const ai::Parameter* ptr : model.parameters()) {
        if (ptr != nullptr) {
            total += ptr->data.numel();
        }
    }
    return total;
}

}  // namespace ai::models
