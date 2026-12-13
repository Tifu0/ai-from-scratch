#include "ai/sequential.hpp"

#include <stdexcept>

namespace ai {

Sequential::Sequential(std::vector<std::unique_ptr<Module>> layers) {
    for (const auto& layer : layers) {
        if (layer == nullptr) {
            throw std::invalid_argument(
                "Sequential cannot be constructed with a null module pointer");
        }
    }

    const bool training = is_training();
    for (auto& layer : layers) {
        layer->set_training(training);
    }
    layers_ = std::move(layers);
}

void Sequential::add(std::unique_ptr<Module> module) {
    if (module == nullptr) {
        throw std::invalid_argument("Sequential::add received a null module pointer");
    }
    module->set_training(is_training());
    layers_.push_back(std::move(module));
}

std::size_t Sequential::size() const noexcept {
    return layers_.size();
}

bool Sequential::empty() const noexcept {
    return layers_.empty();
}

Module& Sequential::at(std::size_t index) {
    if (index >= layers_.size()) {
        throw std::out_of_range("Sequential::at index out of range");
    }
    return *layers_[index];
}

const Module& Sequential::at(std::size_t index) const {
    if (index >= layers_.size()) {
        throw std::out_of_range("Sequential::at index out of range");
    }
    return *layers_[index];
}

Module& Sequential::operator[](std::size_t index) {
    return *layers_[index];
}

const Module& Sequential::operator[](std::size_t index) const {
    return *layers_[index];
}

Eigen::MatrixXf Sequential::forward(const Eigen::MatrixXf& input) {
    if (layers_.empty()) {
        throw std::logic_error("Sequential::forward called on an empty container");
    }
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            "Sequential::forward requires non-empty input dimensions");
    }

    const bool grad_enabled = is_grad_enabled();
    if (grad_enabled) {
        last_output_rows_ = 0;
        last_output_cols_ = 0;
    }

    Eigen::MatrixXf current = layers_[0]->forward(input);
    for (std::size_t i = 1; i < layers_.size(); ++i) {
        current = layers_[i]->forward(current);
    }

    if (grad_enabled) {
        last_output_rows_ = current.rows();
        last_output_cols_ = current.cols();
    }
    return current;
}

Eigen::MatrixXf Sequential::backward(const Eigen::MatrixXf& grad_output) {
    if (layers_.empty()) {
        throw std::logic_error("Sequential::backward called on an empty container");
    }
    if (last_output_rows_ == 0 || last_output_cols_ == 0) {
        throw std::logic_error(
            "Sequential::backward called before a successful forward() call");
    }
    if (grad_output.rows() != last_output_rows_ ||
        grad_output.cols() != last_output_cols_) {
        throw std::invalid_argument(
            "Sequential::backward grad_output shape does not match last forward() output");
    }

    Eigen::MatrixXf current = layers_.back()->backward(grad_output);
    for (std::size_t i = layers_.size() - 1; i > 0; --i) {
        current = layers_[i - 1]->backward(current);
    }
    return current;
}

std::vector<Parameter*> Sequential::parameters() {
    std::vector<Parameter*> collected;
    for (const auto& layer : layers_) {
        std::vector<Parameter*> child_params = layer->parameters();
        for (const Parameter* param : child_params) {
            if (param == nullptr) {
                throw std::logic_error(
                    "Sequential child module returned a null Parameter pointer");
            }
        }
        collected.insert(collected.end(), child_params.begin(), child_params.end());
    }
    return collected;
}

void Sequential::set_training(bool training) {
    Module::set_training(training);
    for (const auto& layer : layers_) {
        layer->set_training(training);
    }
}

}  // namespace ai
