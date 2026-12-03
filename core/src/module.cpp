#include "ai/module.hpp"

#include <stdexcept>

namespace ai {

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

}  // namespace ai
