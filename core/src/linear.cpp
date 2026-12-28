#include "ai/linear.hpp"
#include "validation.hpp"

#include <array>
#include <cmath>
#include <random>
#include <span>
#include <stdexcept>

namespace ai {

namespace {

float compute_init_stddev(InitStrategy strategy,
                          Eigen::Index in_features,
                          Eigen::Index out_features) {
    switch (strategy) {
        case InitStrategy::He:
            return static_cast<float>(
                std::sqrt(2.0 / static_cast<double>(in_features)));
        case InitStrategy::Xavier:
            return static_cast<float>(
                std::sqrt(2.0 / static_cast<double>(in_features + out_features)));
    }
    throw std::invalid_argument("Unsupported InitStrategy value");
}

TensorShape replace_last_dim(const TensorShape& shape, std::size_t new_last_dim) {
    std::array<std::size_t, kMaxTensorRank> dims{};
    for (std::size_t i = 0; i + 1 < shape.rank(); ++i) {
        dims[i] = shape[i];
    }
    dims[shape.rank() - 1] = new_last_dim;
    return TensorShape(std::span<const std::size_t>(dims.data(), shape.rank()));
}

}  // namespace

Linear::Linear(Eigen::Index in_features,
               Eigen::Index out_features,
               InitStrategy init_strategy,
               std::uint32_t seed,
               bool use_bias)
    : in_features_(detail::require_positive_dim(in_features, "Linear in_features must be positive")),
      out_features_(detail::require_positive_dim(out_features, "Linear out_features must be positive")),
      use_bias_(use_bias),
      weight_(TensorShape({static_cast<std::size_t>(out_features_),
                           static_cast<std::size_t>(in_features_)})),
      bias_(use_bias_ ? Parameter(TensorShape({static_cast<std::size_t>(out_features_)}))
                      : Parameter()) {
    const float stddev = compute_init_stddev(init_strategy, in_features_, out_features_);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);

    auto w_mat = weight_.data.as_row_major_matrix(out_features_, in_features_);
    for (Eigen::Index row = 0; row < out_features_; ++row) {
        for (Eigen::Index col = 0; col < in_features_; ++col) {
            w_mat(row, col) = dist(rng);
        }
    }
}

Tensor Linear::forward(const Tensor& input) {
    detail::validate_forward_input(input, 2, "Linear");
    const std::size_t in_dim = static_cast<std::size_t>(in_features_);
    if (input.dim(input.rank() - 1) != in_dim) {
        throw std::invalid_argument(
            "Linear::forward input trailing dimension must match in_features");
    }

    Tensor scratch;
    const Tensor* src = &input;
    if (is_grad_enabled()) {
        cached_input_.copy_from(input);
        src = &cached_input_;
    } else if (!input.is_contiguous()) {
        scratch = input.contiguous();
        src = &scratch;
    }

    const TensorShape out_shape = replace_last_dim(src->shape(), static_cast<std::size_t>(out_features_));
    Tensor output = Tensor::uninitialized(out_shape);

    const auto x_mat = src->flatten_last_dim();
    const auto w_mat = weight_.data.as_row_major_matrix(out_features_, in_features_);
    auto out_mat = output.flatten_last_dim();
    out_mat.noalias() = x_mat * w_mat.transpose();
    if (use_bias_) {
        const Eigen::Map<const Eigen::RowVectorXf> b_row(bias_.data.data(), out_features_);
        out_mat.rowwise() += b_row;
    }
    return output;
}

Tensor Linear::backward(const Tensor& grad_output) {
    if (cached_input_.empty()) {
        throw std::logic_error("Linear::backward called before Linear::forward");
    }
    const TensorShape expected_out_shape =
        replace_last_dim(cached_input_.shape(), static_cast<std::size_t>(out_features_));
    if (grad_output.shape() != expected_out_shape) {
        throw std::invalid_argument(
            "Linear::backward grad_output shape does not match forward output");
    }

    const TensorShape expected_w_shape(
        {static_cast<std::size_t>(out_features_), static_cast<std::size_t>(in_features_)});
    if (weight_.empty() || !weight_.shapes_match() || weight_.shape() != expected_w_shape) {
        throw std::logic_error("Linear::backward weight Parameter invariant violated");
    }
    const TensorShape expected_b_shape({static_cast<std::size_t>(out_features_)});
    if (use_bias_ && (bias_.empty() || !bias_.shapes_match() || bias_.shape() != expected_b_shape)) {
        throw std::logic_error("Linear::backward bias Parameter invariant violated");
    }

    const Tensor dy_c = grad_output.contiguous();
    const auto dy_mat = dy_c.flatten_last_dim();
    const auto x_mat = cached_input_.flatten_last_dim();
    const auto w_mat = weight_.data.as_row_major_matrix(out_features_, in_features_);

    weight_.accumulate_grad_noalias(dy_mat.transpose() * x_mat);
    if (use_bias_) {
        bias_.accumulate_grad_noalias(dy_mat.colwise().sum());
    }

    Tensor grad_input = Tensor::uninitialized(cached_input_.shape());
    grad_input.flatten_last_dim().noalias() = dy_mat * w_mat;
    return grad_input;
}

std::vector<Parameter*> Linear::parameters() {
    if (use_bias_) {
        return {&weight_, &bias_};
    }
    return {&weight_};
}

std::vector<NamedParameter> Linear::named_parameters() {
    if (use_bias_) {
        return {{"weight", &weight_}, {"bias", &bias_}};
    }
    return {{"weight", &weight_}};
}

Eigen::Index Linear::in_features() const noexcept {
    return in_features_;
}

Eigen::Index Linear::out_features() const noexcept {
    return out_features_;
}

bool Linear::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& Linear::weight() const noexcept {
    return weight_;
}

const Parameter& Linear::bias() const noexcept {
    return bias_;
}

}  // namespace ai
