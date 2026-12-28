#include "ai/activations.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <unsupported/Eigen/SpecialFunctions>

#include <cmath>
#include <stdexcept>

namespace ai {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
constexpr float kSqrt2OverPi = 0.79788456080286535588f;
constexpr float kGeluTanhCoeff = 0.044715f;

using ConstArrayMap = Eigen::Map<const Eigen::ArrayXf>;
using ArrayMap = Eigen::Map<Eigen::ArrayXf>;

const Tensor& prepare_contiguous_and_cache(const Tensor& input,
                                           Tensor& cache,
                                           Tensor& scratch) {
    if (is_grad_enabled()) {
        cache.copy_from(input);
        return cache;
    }
    if (input.is_contiguous()) {
        return input;
    }
    scratch = input.contiguous();
    return scratch;
}

void write_stable_sigmoid(const Tensor& src, Tensor& out) {
    // Using exp(-|x|) keeps exponentials <= 1 in both branches and prevents SIMD lane NaNs.
    out.resize_in_place(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    ArrayMap y(out.data(), n);
    y = (-x.abs()).exp();
    y = (x >= 0.0f).select(1.0f, y) / (1.0f + y);
}

float validate_leaky_slope(float negative_slope) {
    if (!std::isfinite(negative_slope) || negative_slope < 0.0f) {
        throw std::invalid_argument(
            "LeakyReLU negative_slope must be finite and >= 0.0f");
    }
    return negative_slope;
}

float validate_elu_alpha(float alpha) {
    if (!std::isfinite(alpha) || alpha <= 0.0f) {
        throw std::invalid_argument(
            "ELU alpha must be finite and > 0.0f");
    }
    return alpha;
}

GeluApproximation validate_gelu_approximation(GeluApproximation approximation) {
    switch (approximation) {
        case GeluApproximation::Exact:
        case GeluApproximation::Tanh:
            return approximation;
    }
    throw std::invalid_argument("Unsupported GeluApproximation value");
}

}  // namespace

Tensor ReLU::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "ReLU");
    Tensor scratch;
    const Tensor& src = prepare_contiguous_and_cache(input, cached_input_, scratch);
    Tensor out = Tensor::uninitialized(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    ArrayMap y(out.data(), n);
    // Use comparison mask so NaN propagates as NaN instead of being clamped to 0.
    y = (x <= 0.0f).select(0.0f, x);
    return out;
}

Tensor ReLU::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_input_.shape(), grad_output, "ReLU");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_input_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_input_.numel());
    const ConstArrayMap x(cached_input_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    dx = (x > 0.0f).select(dy, (x <= 0.0f).select(0.0f, x));
    return out;
}

Tensor Sigmoid::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "Sigmoid");
    const Tensor src = input.contiguous();
    if (!is_grad_enabled()) {
        Tensor out;
        write_stable_sigmoid(src, out);
        return out;
    }
    write_stable_sigmoid(src, cached_output_);
    return cached_output_.clone();
}

Tensor Sigmoid::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_.shape(), grad_output, "Sigmoid");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_output_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_output_.numel());
    const ConstArrayMap y(cached_output_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    dx = dy * y * (1.0f - y);
    return out;
}

Tensor Tanh::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "Tanh");
    const Tensor src = input.contiguous();
    Tensor out = Tensor::uninitialized(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    ArrayMap y(out.data(), n);
    y = x.tanh();
    if (is_grad_enabled()) {
        cached_output_.copy_from(out);
    }
    return out;
}

Tensor Tanh::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_.shape(), grad_output, "Tanh");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_output_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_output_.numel());
    const ConstArrayMap y(cached_output_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    dx = dy * (1.0f - y.square());
    return out;
}

Tensor Identity::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "Identity");
    if (is_grad_enabled()) {
        cached_shape_ = input.shape();
    }
    return input.clone();
}

Tensor Identity::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_shape_, grad_output, "Identity");
    return grad_output.clone();
}

LeakyReLU::LeakyReLU(float negative_slope)
    : negative_slope_(validate_leaky_slope(negative_slope)) {}

Tensor LeakyReLU::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "LeakyReLU");
    Tensor scratch;
    const Tensor& src = prepare_contiguous_and_cache(input, cached_input_, scratch);
    Tensor out = Tensor::uninitialized(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    ArrayMap y(out.data(), n);
    // Use (x <= 0) mask so NaN propagates as NaN even if negative_slope_ == 0.0f.
    y = (x <= 0.0f).select(negative_slope_ * x, x);
    return out;
}

Tensor LeakyReLU::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_input_.shape(), grad_output, "LeakyReLU");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_input_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_input_.numel());
    const ConstArrayMap x(cached_input_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    dx = (x > 0.0f).select(dy, (x <= 0.0f).select(negative_slope_ * dy, x));
    return out;
}

float LeakyReLU::negative_slope() const noexcept {
    return negative_slope_;
}

ELU::ELU(float alpha)
    : alpha_(validate_elu_alpha(alpha)) {}

Tensor ELU::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "ELU");
    const Tensor src = input.contiguous();
    Tensor out = Tensor::uninitialized(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    ArrayMap y(out.data(), n);
    // Clamping the exponent argument at 0 prevents transient exp(+x) overflow in SIMD lanes;
    // expm1 avoids cancellation near 0^-, and (x <= 0) mask preserves NaN propagation.
    y = (x <= 0.0f).select(alpha_ * x.min(0.0f).expm1(), x);
    if (is_grad_enabled()) {
        cached_output_.copy_from(out);
    }
    return out;
}

Tensor ELU::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_.shape(), grad_output, "ELU");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_output_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_output_.numel());
    const ConstArrayMap y(cached_output_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    // Since alpha > 0, x > 0 is strictly equivalent to y > 0.
    dx = (y > 0.0f).select(dy, dy * (y + alpha_));
    return out;
}

float ELU::alpha() const noexcept {
    return alpha_;
}

Tensor SiLU::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "SiLU");
    Tensor scratch_x;
    Tensor scratch_s;
    const bool grad_enabled = is_grad_enabled();
    const Tensor& src = prepare_contiguous_and_cache(input, cached_input_, scratch_x);
    Tensor& sig = grad_enabled ? cached_sigmoid_ : scratch_s;
    write_stable_sigmoid(src, sig);

    Tensor out = Tensor::uninitialized(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    const ConstArrayMap s(sig.data(), n);
    ArrayMap y(out.data(), n);
    y = x * s;
    return out;
}

Tensor SiLU::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_input_.shape(), grad_output, "SiLU");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_input_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_input_.numel());
    const ConstArrayMap x(cached_input_.data(), n);
    const ConstArrayMap s(cached_sigmoid_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    dx = dy * (s + x * s * (1.0f - s));
    return out;
}

GELU::GELU(GeluApproximation approximation)
    : approximation_(validate_gelu_approximation(approximation)) {}

Tensor GELU::forward(const Tensor& input) {
    detail::validate_forward_input(input, 1, "GELU");
    Tensor scratch;
    const Tensor& src = prepare_contiguous_and_cache(input, cached_input_, scratch);
    Tensor out = Tensor::uninitialized(src.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(src.numel());
    const ConstArrayMap x(src.data(), n);
    ArrayMap y(out.data(), n);
    if (approximation_ == GeluApproximation::Exact) {
        y = 0.5f * x * (1.0f + (x * kInvSqrt2).erf());
    } else {
        y = 0.5f * x * (1.0f + (kSqrt2OverPi * (x + kGeluTanhCoeff * x.cube())).tanh());
    }
    return out;
}

Tensor GELU::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_input_.shape(), grad_output, "GELU");
    const Tensor dy_c = grad_output.contiguous();
    Tensor out = Tensor::uninitialized(cached_input_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_input_.numel());
    const ConstArrayMap x(cached_input_.data(), n);
    const ConstArrayMap dy(dy_c.data(), n);
    ArrayMap dx(out.data(), n);
    if (approximation_ == GeluApproximation::Exact) {
        dx = dy * (0.5f * (1.0f + (x * kInvSqrt2).erf()) +
                   (kInvSqrt2Pi * x) * (-0.5f * x.square()).exp());
        return out;
    }
    const auto x_sq = x.square();
    const Eigen::ArrayXf t = (kSqrt2OverPi * (x + kGeluTanhCoeff * x * x_sq)).tanh();
    const auto sech_sq = 1.0f - t.square();
    const auto du_dx = kSqrt2OverPi * (1.0f + 3.0f * kGeluTanhCoeff * x_sq);
    // When tanh saturates (sech_sq == 0, e.g. |x| >= 1e20f), guard 0 * Inf -> 0 while preserving NaN.
    const auto tail = (sech_sq == 0.0f).select(0.0f, 0.5f * x * sech_sq * du_dx);
    dx = dy * (0.5f * (1.0f + t) + tail);
    return out;
}

GeluApproximation GELU::approximation() const noexcept {
    return approximation_;
}

}  // namespace ai
