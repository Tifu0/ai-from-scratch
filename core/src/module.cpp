#include "ai/module.hpp"

#include <cstddef>
#include <stdexcept>

namespace ai {

namespace {

thread_local std::size_t g_no_grad_depth = 0;

}  // namespace

std::vector<Parameter*> Module::parameters() {
    return {};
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
