#include "ai/softmax.hpp"
#include "validation.hpp"

namespace ai {

namespace {

Eigen::ArrayXXf shift_by_row_max(const Eigen::MatrixXf& input) {
    const Eigen::VectorXf row_max = input.rowwise().maxCoeff();
    return (input.colwise() - row_max).array();
}

}  // namespace

Eigen::MatrixXf Softmax::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "Softmax");
    const Eigen::ArrayXXf exp_vals = shift_by_row_max(input).exp();
    const Eigen::ArrayXf row_sum = exp_vals.rowwise().sum();
    cached_output_ = (exp_vals.colwise() / row_sum).matrix();
    return cached_output_;
}

Eigen::MatrixXf Softmax::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_output_.rows(), cached_output_.cols(), grad_output, "Softmax");
    const Eigen::ArrayXXf p = cached_output_.array();
    const Eigen::ArrayXXf dy = grad_output.array();
    const Eigen::ArrayXf row_dot = (dy * p).rowwise().sum();
    return (p * (dy.colwise() - row_dot)).matrix();
}

Eigen::MatrixXf LogSoftmax::forward_unchecked(const Eigen::MatrixXf& input) {
    const Eigen::ArrayXXf shifted = shift_by_row_max(input);
    const Eigen::ArrayXf log_sum_exp = shifted.exp().rowwise().sum().log();
    cached_output_ = (shifted.colwise() - log_sum_exp).matrix();
    return cached_output_;
}

Eigen::MatrixXf LogSoftmax::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "LogSoftmax");
    return forward_unchecked(input);
}

Eigen::MatrixXf LogSoftmax::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_output_.rows(), cached_output_.cols(), grad_output, "LogSoftmax");
    const Eigen::ArrayXXf dy = grad_output.array();
    const Eigen::ArrayXf row_sum_dy = dy.rowwise().sum();
    const Eigen::ArrayXXf probs = cached_output_.array().exp();
    return (dy - (probs.colwise() * row_sum_dy)).matrix();
}

}  // namespace ai
