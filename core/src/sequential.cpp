#include "ai/sequential.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace ai {

namespace {

Tensor add_tensors_elementwise(const Tensor& a, const Tensor& b) {
    const Tensor ac = a.contiguous();
    const Tensor bc = b.contiguous();
    Tensor out(ac.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(ac.numel());
    const Eigen::Map<const Eigen::ArrayXf> a_arr(ac.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> b_arr(bc.data(), n);
    Eigen::Map<Eigen::ArrayXf> out_arr(out.data(), n);
    out_arr = a_arr + b_arr;
    return out;
}

template <typename Ptr>
void append_prefixed_entries(std::vector<std::pair<std::string, Ptr*>>& dst,
                             const std::string& prefix,
                             std::vector<std::pair<std::string, Ptr*>> child_entries,
                             const char* kind_label) {
    dst.reserve(dst.size() + child_entries.size());
    for (auto& [name, ptr] : child_entries) {
        if (ptr == nullptr) {
            throw std::logic_error(std::string("Child module returned a null ") + kind_label +
                                   " pointer");
        }
        if (name.empty()) {
            throw std::logic_error(std::string("Child module returned an empty ") + kind_label +
                                   " name");
        }
        std::string full_name;
        full_name.reserve(prefix.size() + 1U + name.size());
        full_name.append(prefix);
        full_name.push_back('.');
        full_name.append(name);
        dst.emplace_back(std::move(full_name), ptr);
    }
}

}  // namespace

ModuleList::ModuleList(std::vector<std::unique_ptr<Module>> modules) {
    for (const auto& mod : modules) {
        if (mod == nullptr) {
            throw std::invalid_argument(
                "ModuleList cannot be constructed with a null module pointer");
        }
    }
    for (auto& mod : modules) {
        mod->set_training(training_);
    }
    modules_ = std::move(modules);
}

void ModuleList::add(std::unique_ptr<Module> module) {
    if (module == nullptr) {
        throw std::invalid_argument("ModuleList::add received a null module pointer");
    }
    module->set_training(training_);
    modules_.push_back(std::move(module));
}

std::size_t ModuleList::size() const noexcept {
    return modules_.size();
}

bool ModuleList::empty() const noexcept {
    return modules_.empty();
}

Module& ModuleList::at(std::size_t index) {
    if (index >= modules_.size()) {
        throw std::out_of_range("ModuleList::at index out of range");
    }
    return *modules_[index];
}

const Module& ModuleList::at(std::size_t index) const {
    if (index >= modules_.size()) {
        throw std::out_of_range("ModuleList::at index out of range");
    }
    return *modules_[index];
}

Module& ModuleList::operator[](std::size_t index) {
    return *modules_[index];
}

const Module& ModuleList::operator[](std::size_t index) const {
    return *modules_[index];
}

ModuleList::iterator ModuleList::begin() noexcept {
    return modules_.begin();
}

ModuleList::iterator ModuleList::end() noexcept {
    return modules_.end();
}

ModuleList::const_iterator ModuleList::begin() const noexcept {
    return modules_.begin();
}

ModuleList::const_iterator ModuleList::end() const noexcept {
    return modules_.end();
}

ModuleList::const_iterator ModuleList::cbegin() const noexcept {
    return modules_.cbegin();
}

ModuleList::const_iterator ModuleList::cend() const noexcept {
    return modules_.cend();
}

std::vector<Parameter*> ModuleList::parameters() {
    std::vector<Parameter*> raw;
    for (const auto& mod : modules_) {
        std::vector<Parameter*> child_params = mod->parameters();
        for (const Parameter* param : child_params) {
            if (param == nullptr) {
                throw std::logic_error(
                    "ModuleList child module returned a null Parameter pointer");
            }
        }
        raw.insert(raw.end(), child_params.begin(), child_params.end());
    }
    return collect_unique_parameters(raw);
}

std::vector<Tensor*> ModuleList::buffers() {
    std::vector<Tensor*> raw;
    for (const auto& mod : modules_) {
        std::vector<Tensor*> child_buffers = mod->buffers();
        for (const Tensor* buffer : child_buffers) {
            if (buffer == nullptr) {
                throw std::logic_error("ModuleList child module returned a null Tensor pointer");
            }
        }
        raw.insert(raw.end(), child_buffers.begin(), child_buffers.end());
    }
    return collect_unique_buffers(raw);
}

std::vector<NamedParameter> ModuleList::named_parameters() {
    std::vector<NamedParameter> raw;
    for (std::size_t i = 0; i < modules_.size(); ++i) {
        append_prefixed_entries(
            raw, std::to_string(i), modules_[i]->named_parameters(), "Parameter");
    }
    return collect_unique_named_parameters(raw);
}

std::vector<NamedBuffer> ModuleList::named_buffers() {
    std::vector<NamedBuffer> raw;
    for (std::size_t i = 0; i < modules_.size(); ++i) {
        append_prefixed_entries(raw, std::to_string(i), modules_[i]->named_buffers(), "buffer");
    }
    return collect_unique_named_buffers(raw);
}

void ModuleList::zero_grad() {
    for (Parameter* param : parameters()) {
        param->zero_grad();
    }
}

void ModuleList::set_training(bool training) {
    training_ = training;
    for (const auto& mod : modules_) {
        mod->set_training(training);
    }
}

bool ModuleList::is_training() const noexcept {
    return training_;
}

Sequential::Sequential(std::vector<std::unique_ptr<Module>> layers)
    : modules_(std::move(layers)) {
    modules_.set_training(is_training());
}

void Sequential::add(std::unique_ptr<Module> module) {
    if (module == nullptr) {
        throw std::invalid_argument("Sequential::add received a null module pointer");
    }
    modules_.add(std::move(module));
}

std::size_t Sequential::size() const noexcept {
    return modules_.size();
}

bool Sequential::empty() const noexcept {
    return modules_.empty();
}

Module& Sequential::at(std::size_t index) {
    if (index >= modules_.size()) {
        throw std::out_of_range("Sequential::at index out of range");
    }
    return modules_[index];
}

const Module& Sequential::at(std::size_t index) const {
    if (index >= modules_.size()) {
        throw std::out_of_range("Sequential::at index out of range");
    }
    return modules_[index];
}

Module& Sequential::operator[](std::size_t index) {
    return modules_[index];
}

const Module& Sequential::operator[](std::size_t index) const {
    return modules_[index];
}

Tensor Sequential::forward(const Tensor& input) {
    if (modules_.empty()) {
        throw std::logic_error("Sequential::forward called on an empty container");
    }
    if (input.empty()) {
        throw std::invalid_argument("Sequential::forward requires non-empty input dimensions");
    }

    const bool grad_enabled = is_grad_enabled();
    if (grad_enabled) {
        last_output_shape_ = TensorShape{};
    }

    Tensor current = modules_[0].forward(input);
    for (std::size_t i = 1; i < modules_.size(); ++i) {
        current = modules_[i].forward(current);
    }

    if (grad_enabled) {
        last_output_shape_ = current.shape();
    }
    return current;
}

Tensor Sequential::backward(const Tensor& grad_output) {
    if (modules_.empty()) {
        throw std::logic_error("Sequential::backward called on an empty container");
    }
    if (last_output_shape_.empty()) {
        throw std::logic_error(
            "Sequential::backward called before a successful forward() call");
    }
    if (grad_output.shape() != last_output_shape_) {
        throw std::invalid_argument(
            "Sequential::backward grad_output shape does not match last forward() output");
    }

    Tensor current = modules_[modules_.size() - 1].backward(grad_output);
    for (std::size_t i = modules_.size() - 1; i > 0; --i) {
        current = modules_[i - 1].backward(current);
    }
    return current;
}

std::vector<Parameter*> Sequential::parameters() {
    return modules_.parameters();
}

std::vector<Tensor*> Sequential::buffers() {
    return modules_.buffers();
}

std::vector<NamedParameter> Sequential::named_parameters() {
    return modules_.named_parameters();
}

std::vector<NamedBuffer> Sequential::named_buffers() {
    return modules_.named_buffers();
}

void Sequential::set_training(bool training) {
    Module::set_training(training);
    modules_.set_training(training);
}

Residual::Residual(std::unique_ptr<Module> block)
    : block_(std::move(block)) {
    if (block_ == nullptr) {
        throw std::invalid_argument("Residual cannot be constructed with a null block pointer");
    }
    block_->set_training(is_training());
}

Module& Residual::block() noexcept {
    return *block_;
}

const Module& Residual::block() const noexcept {
    return *block_;
}

Tensor Residual::forward(const Tensor& input) {
    if (input.empty()) {
        throw std::invalid_argument("Residual::forward requires non-empty input Tensor");
    }

    const bool grad_enabled = is_grad_enabled();
    if (grad_enabled) {
        last_shape_ = TensorShape{};
    }

    const Tensor fx = block_->forward(input);
    if (fx.shape() != input.shape()) {
        throw std::invalid_argument(
            "Residual::forward block output shape must match input shape");
    }

    Tensor out = add_tensors_elementwise(input, fx);
    if (grad_enabled) {
        last_shape_ = input.shape();
    }
    return out;
}

Tensor Residual::backward(const Tensor& grad_output) {
    if (last_shape_.empty()) {
        throw std::logic_error("Residual::backward called before a successful forward() call");
    }
    if (grad_output.shape() != last_shape_) {
        throw std::invalid_argument(
            "Residual::backward grad_output shape does not match last forward() output");
    }

    const Tensor d_fx = block_->backward(grad_output);
    if (d_fx.shape() != last_shape_) {
        throw std::logic_error(
            "Residual::backward block input gradient shape does not match last forward() shape");
    }

    return add_tensors_elementwise(grad_output, d_fx);
}

std::vector<Parameter*> Residual::parameters() {
    return collect_unique_parameters(block_->parameters());
}

std::vector<Tensor*> Residual::buffers() {
    return collect_unique_buffers(block_->buffers());
}

std::vector<NamedParameter> Residual::named_parameters() {
    std::vector<NamedParameter> raw;
    append_prefixed_entries(raw, "block", block_->named_parameters(), "Parameter");
    return collect_unique_named_parameters(raw);
}

std::vector<NamedBuffer> Residual::named_buffers() {
    std::vector<NamedBuffer> raw;
    append_prefixed_entries(raw, "block", block_->named_buffers(), "buffer");
    return collect_unique_named_buffers(raw);
}

void Residual::set_training(bool training) {
    Module::set_training(training);
    block_->set_training(training);
}

}  // namespace ai
