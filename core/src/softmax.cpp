#include "ai/softmax.hpp"
#include "validation.hpp"

#include <limits>

namespace ai {

namespace {

Eigen::VectorXf rowwise_max_propagating_nan(const Eigen::MatrixXf& input) {
    const Eigen::VectorXf row_max = input.rowwise().maxCoeff();
    const auto row_has_nan = input.array().isNaN().rowwise().any();
    return row_has_nan.select(std::numeric_limits<float>::quiet_NaN(), row_max);
}

}  // namespace

Eigen::MatrixXf Softmax::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "Softmax");
    const Eigen::VectorXf row_max = rowwise_max_propagating_nan(input);
    cached_output_.array() = (input.colwise() - row_max).array().exp();
    const Eigen::ArrayXf row_sum = cached_output_.array().rowwise().sum();
    cached_output_.array().colwise() /= row_sum;
    return cached_output_;
}

Eigen::MatrixXf Softmax::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_output_.rows(), cached_output_.cols(), grad_output, "Softmax");
    const auto p = cached_output_.array();
    const auto dy = grad_output.array();
    const Eigen::ArrayXf row_dot = (dy * p).rowwise().sum();
    return (p * (dy.colwise() - row_dot)).matrix();
}

Eigen::MatrixXf LogSoftmax::forward_unchecked(const Eigen::MatrixXf& input) {
    const Eigen::VectorXf row_max = rowwise_max_propagating_nan(input);
    cached_output_ = input.colwise() - row_max;
    const Eigen::ArrayXf log_sum_exp = cached_output_.array().exp().rowwise().sum().log();
    cached_output_.array().colwise() -= log_sum_exp;
    return cached_output_;
}

Eigen::MatrixXf LogSoftmax::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "LogSoftmax");
    return forward_unchecked(input);
}

Eigen::MatrixXf LogSoftmax::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_output_.rows(), cached_output_.cols(), grad_output, "LogSoftmax");
    const auto dy = grad_output.array();
    const Eigen::ArrayXf row_sum_dy = dy.rowwise().sum();
    return (dy - (cached_output_.array().exp().colwise() * row_sum_dy)).matrix();
}

}  // namespace ai
