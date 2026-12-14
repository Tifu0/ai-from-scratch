#include "ai/module.hpp"

#include <cstddef>
#include <stdexcept>
#include <unordered_set>

namespace ai {

namespace {

thread_local std::size_t g_no_grad_depth = 0;

Eigen::MatrixXf tensor_to_matrix_bridge(const Tensor& tensor, const char* caller) {
    if (tensor.empty() || tensor.rank() != 2) {
        throw std::invalid_argument(
            std::string(caller) + " transitional 2D bridge requires a non-empty rank-2 Tensor");
    }
    const Tensor contig = tensor.contiguous();
    const Eigen::Index rows = static_cast<Eigen::Index>(contig.dim(0));
    const Eigen::Index cols = static_cast<Eigen::Index>(contig.dim(1));
    return Eigen::MatrixXf(contig.as_row_major_matrix(rows, cols));
}

Tensor matrix_to_tensor_bridge(const Eigen::MatrixXf& mat) {
    if (mat.rows() == 0 || mat.cols() == 0) {
        return Tensor(TensorShape({static_cast<std::size_t>(mat.rows()),
                                   static_cast<std::size_t>(mat.cols())}));
    }
    Tensor out(TensorShape({static_cast<std::size_t>(mat.rows()),
                            static_cast<std::size_t>(mat.cols())}));
    out.as_row_major_matrix(mat.rows(), mat.cols()) = mat;
    return out;
}

}  // namespace

Module::~Module() = default;

Tensor Module::forward(const Tensor& input) {
    return matrix_to_tensor_bridge(
        forward(tensor_to_matrix_bridge(input, "Module::forward")));
}

Tensor Module::backward(const Tensor& grad_output) {
    return matrix_to_tensor_bridge(
        backward(tensor_to_matrix_bridge(grad_output, "Module::backward")));
}

Eigen::MatrixXf Module::forward(const Eigen::MatrixXf& input) {
    const Tensor t_out = forward(matrix_to_tensor_bridge(input));
    return tensor_to_matrix_bridge(t_out, "Module::forward");
}

Eigen::MatrixXf Module::backward(const Eigen::MatrixXf& grad_output) {
    const Tensor t_out = backward(matrix_to_tensor_bridge(grad_output));
    return tensor_to_matrix_bridge(t_out, "Module::backward");
}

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

std::vector<Parameter*> collect_unique_parameters(std::span<Parameter* const> params) {
    std::vector<Parameter*> unique;
    unique.reserve(params.size());
    std::unordered_set<const Parameter*> seen;
    seen.reserve(params.size());
    for (Parameter* param : params) {
        if (param == nullptr) {
            throw std::logic_error("Module::parameters() returned a null Parameter pointer");
        }
        if (seen.insert(param).second) {
            unique.push_back(param);
        }
    }
    return unique;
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
