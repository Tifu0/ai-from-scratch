#include "ai/activations.hpp"

#include <stdexcept>
#include <string>

namespace ai {

namespace {

void validate_forward_input(const Eigen::MatrixXf& input, const char* module_name) {
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            std::string(module_name) + "::forward input dimensions must be non-zero");
    }
}

void validate_backward_input(const Eigen::MatrixXf& grad_output,
                             Eigen::Index expected_rows,
                             Eigen::Index expected_cols,
                             const char* module_name) {
    if (expected_rows == 0 || expected_cols == 0) {
        throw std::logic_error(
            std::string(module_name) + "::backward called before forward");
    }
    if (grad_output.rows() != expected_rows || grad_output.cols() != expected_cols) {
        throw std::invalid_argument(
            std::string(module_name) +
            "::backward grad_output shape does not match forward output");
    }
}

}  // namespace

Eigen::MatrixXf ReLU::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "ReLU");
    cached_input_ = input;
    return input.cwiseMax(0.0f);
}

Eigen::MatrixXf ReLU::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        grad_output, cached_input_.rows(), cached_input_.cols(), "ReLU");
    return (cached_input_.array() > 0.0f)
        .select(grad_output.array(), 0.0f)
        .matrix();
}

Eigen::MatrixXf Sigmoid::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Sigmoid");
    const auto x = input.array();
    // Use exp(-|x|) <= 1 so neither branch overflows in scalar or SIMD lanes.
    const Eigen::ArrayXXf exp_neg_abs = (-x.abs()).exp();
    cached_output_ = (x >= 0.0f)
                         .select(1.0f / (1.0f + exp_neg_abs),
                                 exp_neg_abs / (1.0f + exp_neg_abs))
                         .matrix();
    return cached_output_;
}

Eigen::MatrixXf Sigmoid::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        grad_output, cached_output_.rows(), cached_output_.cols(), "Sigmoid");
    const auto y = cached_output_.array();
    return (grad_output.array() * y * (1.0f - y)).matrix();
}

Eigen::MatrixXf Tanh::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Tanh");
    cached_output_ = input.array().tanh().matrix();
    return cached_output_;
}

Eigen::MatrixXf Tanh::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        grad_output, cached_output_.rows(), cached_output_.cols(), "Tanh");
    const auto y = cached_output_.array();
    return (grad_output.array() * (1.0f - y.square())).matrix();
}

Eigen::MatrixXf Identity::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Identity");
    cached_rows_ = input.rows();
    cached_cols_ = input.cols();
    return input;
}

Eigen::MatrixXf Identity::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(grad_output, cached_rows_, cached_cols_, "Identity");
    return grad_output;
}

}  // namespace ai
