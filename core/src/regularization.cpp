#include "ai/regularization.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

namespace ai {

namespace {

constexpr std::uint64_t kPcgMultiplier = 6364136223846793005ULL;
constexpr double kTwoPow32 = 4294967296.0;

float validate_dropout_p(float p) {
    if (!std::isfinite(p) || p < 0.0f || p >= 1.0f) {
        throw std::invalid_argument("Dropout probability p must be finite and in [0.0f, 1.0f)");
    }
    return p;
}

std::uint32_t pcg32_next(std::uint64_t& state, std::uint64_t inc) noexcept {
    const std::uint64_t oldstate = state;
    state = oldstate * kPcgMultiplier + inc;
    const std::uint32_t xorshifted =
        static_cast<std::uint32_t>(((oldstate >> 18U) ^ oldstate) >> 27U);
    const std::uint32_t rot = static_cast<std::uint32_t>(oldstate >> 59U);
    return std::rotr(xorshifted, static_cast<int>(rot));
}

}  // namespace

Dropout::Dropout(float p, std::uint32_t seed)
    : p_(validate_dropout_p(p)),
      rng_state_(0ULL),
      rng_inc_((static_cast<std::uint64_t>(seed) << 1U) | 1ULL) {
    (void)pcg32_next(rng_state_, rng_inc_);
    rng_state_ += static_cast<std::uint64_t>(seed);
    (void)pcg32_next(rng_state_, rng_inc_);
}

float Dropout::p() const noexcept {
    return p_;
}

const Eigen::MatrixXf& Dropout::cached_mask() const noexcept {
    return cached_mask_;
}

Eigen::MatrixXf Dropout::forward(const Eigen::MatrixXf& input) {
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument("Dropout::forward input must have non-zero rows and columns");
    }

    if (!is_training() || p_ == 0.0f) {
        if (is_grad_enabled()) {
            last_rows_ = input.rows();
            last_cols_ = input.cols();
            last_forward_was_training_ = false;
        }
        return input;
    }

    const Eigen::Index rows = input.rows();
    const Eigen::Index cols = input.cols();
    const float scale = 1.0f / (1.0f - p_);
    const double keep_prob = 1.0 - static_cast<double>(p_);
    const auto threshold = static_cast<std::uint64_t>(std::llround(keep_prob * kTwoPow32));

    auto fill_mask = [&](float* mask_ptr, Eigen::Index total) {
        std::uint64_t state = rng_state_;
        const std::uint64_t inc = rng_inc_;
        for (Eigen::Index i = 0; i < total; ++i) {
            mask_ptr[i] =
                (static_cast<std::uint64_t>(pcg32_next(state, inc)) < threshold) ? scale : 0.0f;
        }
        rng_state_ = state;
    };

    if (!is_grad_enabled()) {
        Eigen::MatrixXf output(rows, cols);
        fill_mask(output.data(), output.size());
        output.array() *= input.array();
        return output;
    }

    cached_mask_.resize(rows, cols);
    fill_mask(cached_mask_.data(), cached_mask_.size());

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
