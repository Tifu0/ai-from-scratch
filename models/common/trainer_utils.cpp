/**
 * @file trainer_utils.cpp
 * @brief Implementation of shared training loop and counting helpers for model targets.
 */

#include "trainer_utils.hpp"

#include "ai/parameter.hpp"
#include "ai/tokenizer.hpp"

#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ai::models {

namespace {

[[nodiscard]] bool ends_with(const std::string& text, const std::string& suffix) noexcept {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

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

std::vector<ai::ParamGroup> build_param_groups(ai::Module& model, float weight_decay) {
    if (!std::isfinite(weight_decay) || weight_decay < 0.0f) {
        throw std::invalid_argument("build_param_groups weight_decay must be finite and >= 0.0");
    }
    const std::vector<ai::NamedParameter> named =
        ai::collect_unique_named_parameters(model.named_parameters());

    std::vector<ai::Parameter*> decay_params;
    std::vector<ai::Parameter*> no_decay_params;
    decay_params.reserve(named.size());
    no_decay_params.reserve(named.size());

    for (const auto& [name, ptr] : named) {
        const bool is_bias = (name == "bias") || ends_with(name, ".bias");
        const bool is_1d = (ptr->data.rank() == 1);
        if (is_bias || is_1d) {
            no_decay_params.push_back(ptr);
        } else {
            decay_params.push_back(ptr);
        }
    }

    std::vector<ai::ParamGroup> groups;
    if (!decay_params.empty()) {
        groups.push_back(ai::ParamGroup{std::move(decay_params), std::nullopt, weight_decay});
    }
    if (!no_decay_params.empty()) {
        groups.push_back(ai::ParamGroup{std::move(no_decay_params), std::nullopt, 0.0f});
    }
    return groups;
}

}  // namespace ai::models
