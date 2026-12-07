#include "ai/regularization.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ai {

namespace {

float validate_dropout_p(float p) {
    if (!std::isfinite(p) || p < 0.0f || p >= 1.0f) {
        throw std::invalid_argument("Dropout probability p must be finite and in [0.0f, 1.0f)");
    }
    return p;
}

}  // namespace

Dropout::Dropout(float p, std::uint32_t seed)
    : p_(validate_dropout_p(p)),
      rng_(seed) {}

float Dropout::p() const noexcept {
    return p_;
}

Eigen::MatrixXf Dropout::forward(const Eigen::MatrixXf& input) {
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument("Dropout::forward input must have non-zero rows and columns");
    }

    if (!is_training() || p_ == 0.0f) {
        last_rows_ = input.rows();
        last_cols_ = input.cols();
        last_forward_was_training_ = false;
        cached_mask_.resize(0, 0);
        return input;
    }

    const Eigen::Index rows = input.rows();
    const Eigen::Index cols = input.cols();
    const float scale = 1.0f / (1.0f - p_);
    std::bernoulli_distribution keep_dist(1.0 - static_cast<double>(p_));

    Eigen::MatrixXf mask(rows, cols);
    float* mask_data = mask.data();
    const Eigen::Index total = mask.size();
    for (Eigen::Index i = 0; i < total; ++i) {
        mask_data[i] = keep_dist(rng_) ? scale : 0.0f;
    }

    cached_mask_ = std::move(mask);
    last_rows_ = rows;
    last_cols_ = cols;
    last_forward_was_training_ = true;
    return (input.array() * cached_mask_.array()).matrix();
}

Eigen::MatrixXf Dropout::backward(const Eigen::MatrixXf& grad_output) {
    if (last_rows_ == 0 || last_cols_ == 0) {
        throw std::logic_error("Dropout::backward called before a successful forward() call");
    }
    if (grad_output.rows() != last_rows_ || grad_output.cols() != last_cols_) {
        throw std::invalid_argument(
            "Dropout::backward grad_output shape does not match last forward() output");
    }

    if (last_forward_was_training_ && p_ > 0.0f) {
        return (grad_output.array() * cached_mask_.array()).matrix();
    }
    return grad_output;
}

}  // namespace ai
