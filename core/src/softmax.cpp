#include "ai/softmax.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <limits>

namespace ai {

namespace {

Eigen::VectorXf rowwise_max_propagating_nan(const Eigen::Map<const RowMajorMatrixXf>& input) {
    const Eigen::VectorXf row_max = input.rowwise().maxCoeff();
    const auto row_has_nan = input.array().isNaN().rowwise().any();
    return row_has_nan.select(std::numeric_limits<float>::quiet_NaN(), row_max);
}

void write_softmax(const Tensor& src, Tensor& out) {
    out.resize_in_place(src.shape());
    const auto in_mat = src.flatten_last_dim();
    auto out_mat = out.flatten_last_dim();
    const Eigen::VectorXf row_max = rowwise_max_propagating_nan(in_mat);
    out_mat.array() = (in_mat.colwise() - row_max).array().exp();
    const Eigen::ArrayXf row_sum = out_mat.array().rowwise().sum();
    out_mat.array().colwise() /= row_sum;
}

void write_log_softmax(const Tensor& src, Tensor& out) {
    out.resize_in_place(src.shape());
    const auto in_mat = src.flatten_last_dim();
    auto out_mat = out.flatten_last_dim();
    const Eigen::VectorXf row_max = rowwise_max_propagating_nan(in_mat);
    out_mat = in_mat.colwise() - row_max;
    const Eigen::ArrayXf log_sum_exp = out_mat.array().exp().rowwise().sum().log();
    out_mat.array().colwise() -= log_sum_exp;
}

}  // namespace

Tensor Softmax::forward(const Tensor& input) {
    detail::validate_forward_input(input, 2, "Softmax");
    const Tensor src = input.contiguous();
    if (!is_grad_enabled()) {
        Tensor output;
        write_softmax(src, output);
        return output;
    }
    write_softmax(src, cached_output_);
    return cached_output_.clone();
}

Tensor Softmax::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_.shape(), grad_output, "Softmax");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out(cached_output_.shape());
    const auto p = cached_output_.flatten_last_dim().array();
    const auto dy = dy_c.flatten_last_dim().array();
    const Eigen::ArrayXf row_dot = (dy * p).rowwise().sum();
    out.flatten_last_dim() = (p * (dy.colwise() - row_dot)).matrix();
    return out;
}

Tensor LogSoftmax::forward_unchecked(const Tensor& input) {
    const Tensor src = input.contiguous();
    if (!is_grad_enabled()) {
        Tensor output;
        write_log_softmax(src, output);
        return output;
    }
    write_log_softmax(src, cached_output_);
    return cached_output_.clone();
}

Tensor LogSoftmax::forward(const Tensor& input) {
    detail::validate_forward_input(input, 2, "LogSoftmax");
    return forward_unchecked(input);
}

Tensor LogSoftmax::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_.shape(), grad_output, "LogSoftmax");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out(cached_output_.shape());
    const auto y = cached_output_.flatten_last_dim().array();
    const auto dy = dy_c.flatten_last_dim().array();
    const Eigen::ArrayXf row_sum_dy = dy.rowwise().sum();
    out.flatten_last_dim() = (dy - (y.exp().colwise() * row_sum_dy)).matrix();
    return out;
}

}  // namespace ai
