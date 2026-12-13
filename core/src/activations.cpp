#include "ai/activations.hpp"
#include "validation.hpp"

#include <unsupported/Eigen/SpecialFunctions>

#include <cmath>
#include <stdexcept>

namespace ai {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
constexpr float kSqrt2OverPi = 0.79788456080286535588f;
constexpr float kGeluTanhCoeff = 0.044715f;

void write_stable_sigmoid(const Eigen::MatrixXf& input, Eigen::MatrixXf& out) {
    // Using exp(-|x|) keeps exponentials <= 1 in both branches and prevents SIMD lane NaNs.
    const auto x = input.array();
    out.resize(input.rows(), input.cols());
    out.array() = (-x.abs()).exp();
    out.array() = (x >= 0.0f).select(1.0f, out.array()) / (1.0f + out.array());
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

Eigen::MatrixXf ReLU::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "ReLU");
    if (is_grad_enabled()) {
        cached_input_ = input;
    }
    const auto x = input.array();
    // Use comparison mask so NaN propagates as NaN instead of being clamped to 0.
    return (x <= 0.0f).select(0.0f, x).matrix();
}

Eigen::MatrixXf ReLU::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(cached_input_.rows(), cached_input_.cols(), grad_output, "ReLU");
    const auto x = cached_input_.array();
    const auto dy = grad_output.array();
    return (x > 0.0f).select(dy, (x <= 0.0f).select(0.0f, x)).matrix();
}

Eigen::MatrixXf Sigmoid::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "Sigmoid");
    if (!is_grad_enabled()) {
        Eigen::MatrixXf output;
        write_stable_sigmoid(input, output);
        return output;
    }
    write_stable_sigmoid(input, cached_output_);
    return cached_output_;
}

Eigen::MatrixXf Sigmoid::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(cached_output_.rows(), cached_output_.cols(), grad_output, "Sigmoid");
    return (grad_output.array() * cached_output_.array() * (1.0f - cached_output_.array()))
        .matrix();
}

Eigen::MatrixXf Tanh::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "Tanh");
    if (!is_grad_enabled()) {
        return input.array().tanh().matrix();
    }
    cached_output_ = input.array().tanh().matrix();
    return cached_output_;
}

Eigen::MatrixXf Tanh::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(cached_output_.rows(), cached_output_.cols(), grad_output, "Tanh");
    return (grad_output.array() * (1.0f - cached_output_.array().square())).matrix();
}

Eigen::MatrixXf Identity::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "Identity");
    if (is_grad_enabled()) {
        cached_rows_ = input.rows();
        cached_cols_ = input.cols();
    }
    return input;
}

Eigen::MatrixXf Identity::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(cached_rows_, cached_cols_, grad_output, "Identity");
    return grad_output;
}

LeakyReLU::LeakyReLU(float negative_slope)
    : negative_slope_(validate_leaky_slope(negative_slope)) {}

Eigen::MatrixXf LeakyReLU::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "LeakyReLU");
    if (is_grad_enabled()) {
        cached_input_ = input;
    }
    const auto x = input.array();
    // Use (x <= 0) mask so NaN propagates as NaN even if negative_slope_ == 0.0f.
    return (x <= 0.0f).select(negative_slope_ * x, x).matrix();
}

Eigen::MatrixXf LeakyReLU::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_input_.rows(), cached_input_.cols(), grad_output, "LeakyReLU");
    const auto x = cached_input_.array();
    const auto dy = grad_output.array();
    return (x > 0.0f).select(dy, (x <= 0.0f).select(negative_slope_ * dy, x)).matrix();
}

float LeakyReLU::negative_slope() const noexcept {
    return negative_slope_;
}

ELU::ELU(float alpha)
    : alpha_(validate_elu_alpha(alpha)) {}

Eigen::MatrixXf ELU::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "ELU");
    const auto x = input.array();
    // Clamping the exponent argument at 0 prevents transient exp(+x) overflow in SIMD lanes;
    // expm1 avoids cancellation near 0^-, and (x <= 0) mask preserves NaN propagation.
    if (!is_grad_enabled()) {
        return (x <= 0.0f).select(alpha_ * x.min(0.0f).expm1(), x).matrix();
    }
    cached_output_ = (x <= 0.0f).select(alpha_ * x.min(0.0f).expm1(), x).matrix();
    return cached_output_;
}

Eigen::MatrixXf ELU::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_output_.rows(), cached_output_.cols(), grad_output, "ELU");
    const auto y = cached_output_.array();
    const auto dy = grad_output.array();
    // Since alpha > 0, x > 0 is strictly equivalent to y > 0.
    return (y > 0.0f).select(dy, dy * (y + alpha_)).matrix();
}

float ELU::alpha() const noexcept {
    return alpha_;
}

Eigen::MatrixXf SiLU::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "SiLU");
    if (!is_grad_enabled()) {
        Eigen::MatrixXf sigmoid_out;
        write_stable_sigmoid(input, sigmoid_out);
        return (input.array() * sigmoid_out.array()).matrix();
    }
    cached_input_ = input;
    write_stable_sigmoid(input, cached_sigmoid_);
    return (input.array() * cached_sigmoid_.array()).matrix();
}

Eigen::MatrixXf SiLU::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_input_.rows(), cached_input_.cols(), grad_output, "SiLU");
    const auto x = cached_input_.array();
    const auto s = cached_sigmoid_.array();
    return (grad_output.array() * (s + x * s * (1.0f - s))).matrix();
}

GELU::GELU(GeluApproximation approximation)
    : approximation_(validate_gelu_approximation(approximation)) {}

Eigen::MatrixXf GELU::forward(const Eigen::MatrixXf& input) {
    detail::validate_forward_input(input, "GELU");
    if (is_grad_enabled()) {
        cached_input_ = input;
    }
    const auto x = input.array();
    if (approximation_ == GeluApproximation::Exact) {
        return (0.5f * x * (1.0f + (x * kInvSqrt2).erf())).matrix();
    }
    return (0.5f * x * (1.0f + (kSqrt2OverPi * (x + kGeluTanhCoeff * x.cube())).tanh())).matrix();
}

Eigen::MatrixXf GELU::backward(const Eigen::MatrixXf& grad_output) {
    detail::validate_backward_input(
        cached_input_.rows(), cached_input_.cols(), grad_output, "GELU");
    const auto x = cached_input_.array();
    const auto dy = grad_output.array();
    if (approximation_ == GeluApproximation::Exact) {
        return (dy * (0.5f * (1.0f + (x * kInvSqrt2).erf()) +
                      (kInvSqrt2Pi * x) * (-0.5f * x.square()).exp()))
            .matrix();
    }
    const auto x_sq = x.square();
    const Eigen::ArrayXXf t = (kSqrt2OverPi * (x + kGeluTanhCoeff * x * x_sq)).tanh();
    const auto sech_sq = 1.0f - t.square();
    const auto du_dx = kSqrt2OverPi * (1.0f + 3.0f * kGeluTanhCoeff * x_sq);
    // When tanh saturates (sech_sq == 0, e.g. |x| >= 1e20f), guard 0 * Inf -> 0 while preserving NaN.
    const auto tail = (sech_sq == 0.0f).select(0.0f, 0.5f * x * sech_sq * du_dx);
    return (dy * (0.5f * (1.0f + t) + tail)).matrix();
}

GeluApproximation GELU::approximation() const noexcept {
    return approximation_;
}

}  // namespace ai
