#include "ai/linear.hpp"
#include "validation.hpp"

#include <cmath>
#include <random>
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

}  // namespace

Linear::Linear(Eigen::Index in_features,
               Eigen::Index out_features,
               InitStrategy init_strategy,
               std::uint32_t seed,
               bool use_bias)
    : in_features_(detail::require_positive_dim(in_features, "Linear in_features must be positive")),
      out_features_(detail::require_positive_dim(out_features, "Linear out_features must be positive")),
      use_bias_(use_bias),
      weight_(out_features_, in_features_),
      bias_(use_bias_ ? Parameter(1, out_features_) : Parameter()) {
    const float stddev = compute_init_stddev(init_strategy, in_features_, out_features_);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);

    for (Eigen::Index row = 0; row < out_features_; ++row) {
        for (Eigen::Index col = 0; col < in_features_; ++col) {
            weight_.data(row, col) = dist(rng);
        }
    }
}

Eigen::MatrixXf Linear::forward(const Eigen::MatrixXf& input) {
    if (input.rows() == 0) {
        throw std::invalid_argument("Linear::forward input batch must not be empty");
    }
    if (input.cols() != in_features_) {
        throw std::invalid_argument(
            "Linear::forward input columns must match in_features");
    }

    if (is_grad_enabled()) {
        cached_input_ = input;
    }
    Eigen::MatrixXf output = input * weight_.data.transpose();
    if (use_bias_) {
        output.rowwise() += bias_.data.row(0);
    }
    return output;
}

Eigen::MatrixXf Linear::backward(const Eigen::MatrixXf& grad_output) {
    if (cached_input_.size() == 0) {
        throw std::logic_error("Linear::backward called before Linear::forward");
    }
    if (grad_output.rows() != cached_input_.rows() ||
        grad_output.cols() != out_features_) {
        throw std::invalid_argument(
            "Linear::backward grad_output shape does not match forward output");
    }

    if (weight_.empty() || !weight_.shapes_match() ||
        weight_.rows() != out_features_ || weight_.cols() != in_features_) {
        throw std::logic_error("Linear::backward weight Parameter invariant violated");
    }
    if (use_bias_ && (bias_.empty() || !bias_.shapes_match() ||
                      bias_.rows() != 1 || bias_.cols() != out_features_)) {
        throw std::logic_error("Linear::backward bias Parameter invariant violated");
    }

    weight_.accumulate_grad_noalias(grad_output.transpose() * cached_input_);

    if (use_bias_) {
        bias_.accumulate_grad_noalias(grad_output.colwise().sum());
    }

    return grad_output * weight_.data;
}

std::vector<Parameter*> Linear::parameters() {
    if (use_bias_) {
        return {&weight_, &bias_};
    }
    return {&weight_};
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
