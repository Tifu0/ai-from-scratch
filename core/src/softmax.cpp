#include "ai/softmax.hpp"

#include <stdexcept>
#include <string>

namespace ai {

namespace {

void validate_forward_input(const Eigen::MatrixXf& input, const char* module_name) {
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            std::string(module_name) + "::forward input must have non-zero rows and columns");
    }
}

void validate_backward_input(const Eigen::MatrixXf& cached_output,
                             const Eigen::MatrixXf& grad_output,
                             const char* module_name) {
    if (cached_output.rows() == 0 || cached_output.cols() == 0) {
        throw std::logic_error(
            std::string(module_name) + "::backward called before forward");
    }
    if (grad_output.rows() != cached_output.rows() ||
        grad_output.cols() != cached_output.cols()) {
        throw std::invalid_argument(
            std::string(module_name) + "::backward grad_output shape does not match forward output");
    }
}

Eigen::ArrayXXf shift_by_row_max(const Eigen::MatrixXf& input) {
    const Eigen::VectorXf row_max = input.rowwise().maxCoeff();
    return (input.colwise() - row_max).array();
}

}  // namespace

Eigen::MatrixXf Softmax::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Softmax");
    const Eigen::ArrayXXf exp_vals = shift_by_row_max(input).exp();
    const Eigen::ArrayXf row_sum = exp_vals.rowwise().sum();
    cached_output_ = (exp_vals.colwise() / row_sum).matrix();
    return cached_output_;
}

Eigen::MatrixXf Softmax::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(cached_output_, grad_output, "Softmax");
    const Eigen::ArrayXXf p = cached_output_.array();
    const Eigen::ArrayXXf dy = grad_output.array();
    const Eigen::ArrayXf row_dot = (dy * p).rowwise().sum();
    return (p * (dy.colwise() - row_dot)).matrix();
}

Eigen::MatrixXf LogSoftmax::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "LogSoftmax");
    const Eigen::ArrayXXf shifted = shift_by_row_max(input);
    const Eigen::ArrayXf log_sum_exp = shifted.exp().rowwise().sum().log();
    cached_output_ = (shifted.colwise() - log_sum_exp).matrix();
    return cached_output_;
}

Eigen::MatrixXf LogSoftmax::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(cached_output_, grad_output, "LogSoftmax");
    const Eigen::ArrayXXf dy = grad_output.array();
    const Eigen::ArrayXf row_sum_dy = dy.rowwise().sum();
    const Eigen::ArrayXXf probs = cached_output_.array().exp();
    return (dy - (probs.colwise() * row_sum_dy)).matrix();
}

}  // namespace ai
