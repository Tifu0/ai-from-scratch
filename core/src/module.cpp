#include "ai/module.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ai {

namespace {

thread_local std::size_t g_no_grad_depth = 0;

template <typename Ptr>
std::vector<Ptr*> collect_unique_ptrs(std::span<Ptr* const> items, const char* null_message) {
    std::vector<Ptr*> unique;
    unique.reserve(items.size());
    std::unordered_set<const Ptr*> seen;
    seen.reserve(items.size());
    for (Ptr* item : items) {
        if (item == nullptr) {
            throw std::logic_error(null_message);
        }
        if (seen.insert(item).second) {
            unique.push_back(item);
        }
    }
    return unique;
}

template <typename Ptr>
std::vector<std::pair<std::string, Ptr*>> collect_unique_named(
    std::span<const std::pair<std::string, Ptr*>> items, const char* kind_label) {
    std::vector<std::pair<std::string, Ptr*>> unique;
    unique.reserve(items.size());
    std::unordered_set<const Ptr*> seen_ptrs;
    seen_ptrs.reserve(items.size());
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(items.size());

    for (const auto& [name, ptr] : items) {
        if (ptr == nullptr) {
            throw std::logic_error(std::string("Module returned a null ") + kind_label +
                                   " pointer");
        }
        if (name.empty()) {
            throw std::logic_error(std::string("Module returned an empty ") + kind_label + " name");
        }
        if (seen_ptrs.contains(ptr)) {
            continue;
        }
        if (!seen_names.insert(name).second) {
            throw std::logic_error(std::string("Duplicate ") + kind_label + " name '" + name +
                                   "' refers to distinct pointers");
        }
        seen_ptrs.insert(ptr);
        unique.emplace_back(name, ptr);
    }
    return unique;
}

template <typename Ptr>
std::vector<std::pair<std::string, Ptr*>> make_indexed_named(std::vector<Ptr*> unique_ptrs) {
    std::vector<std::pair<std::string, Ptr*>> named;
    named.reserve(unique_ptrs.size());
    for (std::size_t i = 0; i < unique_ptrs.size(); ++i) {
        named.emplace_back(std::to_string(i), unique_ptrs[i]);
    }
    return named;
}

}  // namespace

std::vector<Parameter*> Module::parameters() {
    return {};
}

std::vector<Tensor*> Module::buffers() {
    return {};
}

std::vector<NamedParameter> Module::named_parameters() {
    return make_indexed_named(collect_unique_parameters(parameters()));
}

std::vector<NamedBuffer> Module::named_buffers() {
    return make_indexed_named(collect_unique_buffers(buffers()));
}

void Module::zero_grad() {
    for (Parameter* param : parameters()) {
        if (param == nullptr) {
            throw std::logic_error("Module::parameters() returned a null Parameter pointer");
        }
        param->zero_grad();
    }
}

void Module::set_training(bool training) {
    training_ = training;
}

bool Module::is_training() const noexcept {
    return training_;
}

std::vector<Parameter*> collect_unique_parameters(std::span<Parameter* const> params) {
    return collect_unique_ptrs(params, "Module::parameters() returned a null Parameter pointer");
}

std::vector<Tensor*> collect_unique_buffers(std::span<Tensor* const> buffers) {
    return collect_unique_ptrs(buffers, "Module::buffers() returned a null Tensor pointer");
}

std::vector<NamedParameter> collect_unique_named_parameters(
    std::span<const NamedParameter> params) {
    return collect_unique_named(params, "Parameter");
}

std::vector<NamedBuffer> collect_unique_named_buffers(std::span<const NamedBuffer> buffers) {
    return collect_unique_named(buffers, "buffer");
}

TrainingModeGuard::TrainingModeGuard(Module& model, bool target_training)
    : model_(model), prev_training_(model.is_training()) {
    model_.set_training(target_training);
}

TrainingModeGuard::~TrainingModeGuard() noexcept {
    try {
        model_.set_training(prev_training_);
    } catch (...) {
        // Destructor is noexcept: swallow any exception from set_training() during
        // stack unwinding so std::terminate is never invoked.
        return;
    }
}

bool is_grad_enabled() noexcept {
    return g_no_grad_depth == 0;
}

NoGradGuard::NoGradGuard() noexcept {
    ++g_no_grad_depth;
}

NoGradGuard::~NoGradGuard() noexcept {
    if (g_no_grad_depth > 0) {
        --g_no_grad_depth;
    }
}

}  // namespace ai
