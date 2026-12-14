#include "ai/regularization.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <bit>
#include <cmath>
#include <cstddef>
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

const Tensor& Dropout::cached_mask() const noexcept {
    return cached_mask_;
}

Tensor Dropout::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "Dropout");

    if (!is_training() || p_ == 0.0f) {
        if (is_grad_enabled()) {
            last_shape_ = input.shape();
            last_forward_was_training_ = false;
        }
        return input.clone();
    }

    const Tensor src = input.contiguous();
    const std::size_t total = src.numel();
    const Eigen::Index n = static_cast<Eigen::Index>(total);
    const float scale = 1.0f / (1.0f - p_);
    const double keep_prob = 1.0 - static_cast<double>(p_);
    const auto threshold = static_cast<std::uint64_t>(std::llround(keep_prob * kTwoPow32));

    auto fill_mask = [&](float* mask_ptr) {
        std::uint64_t state = rng_state_;
        const std::uint64_t inc = rng_inc_;
        for (std::size_t i = 0; i < total; ++i) {
            mask_ptr[i] =
                (static_cast<std::uint64_t>(pcg32_next(state, inc)) < threshold) ? scale : 0.0f;
        }
        rng_state_ = state;
    };

    Tensor output(src.shape());
    const Eigen::Map<const Eigen::ArrayXf> in_arr(src.data(), n);
    Eigen::Map<Eigen::ArrayXf> out_arr(output.data(), n);

    if (!is_grad_enabled()) {
        fill_mask(output.data());
        out_arr *= in_arr;
        return output;
    }

    cached_mask_.resize_in_place(src.shape());
    fill_mask(cached_mask_.data());
    last_shape_ = src.shape();
    last_forward_was_training_ = true;

    const Eigen::Map<const Eigen::ArrayXf> mask_arr(cached_mask_.data(), n);
    out_arr = in_arr * mask_arr;
    return output;
}

Tensor Dropout::backward(const Tensor& grad_output) {
    detail::validate_backward_input(last_shape_, grad_output, "Dropout");

    if (last_forward_was_training_ && p_ > 0.0f) {
        const Tensor dy_c = grad_output.contiguous();
        Tensor out(last_shape_);
        const Eigen::Index n = static_cast<Eigen::Index>(last_shape_.numel());
        const Eigen::Map<const Eigen::ArrayXf> dy_arr(dy_c.data(), n);
        const Eigen::Map<const Eigen::ArrayXf> mask_arr(cached_mask_.data(), n);
        Eigen::Map<Eigen::ArrayXf>(out.data(), n) = dy_arr * mask_arr;
        return out;
    }
    return grad_output.clone();
}

}  // namespace ai
