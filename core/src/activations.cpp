#include "ai/activations.hpp"

#include <unsupported/Eigen/SpecialFunctions>

#include <cmath>
#include <stdexcept>
#include <string>

namespace ai {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
constexpr float kSqrt2OverPi = 0.79788456080286535588f;
constexpr float kGeluTanhCoeff = 0.044715f;

void validate_forward_input(const Eigen::MatrixXf& input, const char* module_name) {
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            std::string(module_name) + "::forward input must have non-zero rows and columns");
    }
}

void validate_backward_input(Eigen::Index cached_rows,
                             Eigen::Index cached_cols,
                             const Eigen::MatrixXf& grad_output,
                             const char* module_name) {
    if (cached_rows == 0 || cached_cols == 0) {
        throw std::logic_error(
            std::string(module_name) + "::backward called before forward");
    }
    if (grad_output.rows() != cached_rows || grad_output.cols() != cached_cols) {
        throw std::invalid_argument(
            std::string(module_name) + "::backward grad_output shape does not match forward output");
    }
}

Eigen::ArrayXXf stable_sigmoid_array(const Eigen::ArrayXXf& x) {
    // Using exp(-|x|) keeps exponentials <= 1 in both branches and prevents SIMD lane NaNs.
    const Eigen::ArrayXXf exp_neg_abs = (-x.abs()).exp();
    const Eigen::ArrayXXf pos = 1.0f / (1.0f + exp_neg_abs);
    const Eigen::ArrayXXf neg = exp_neg_abs / (1.0f + exp_neg_abs);
    return (x >= 0.0f).select(pos, neg);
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
    validate_forward_input(input, "ReLU");
    cached_input_ = input;
    return input.cwiseMax(0.0f);
}

Eigen::MatrixXf ReLU::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(cached_input_.rows(), cached_input_.cols(), grad_output, "ReLU");
    return (cached_input_.array() > 0.0f).select(grad_output.array(), 0.0f).matrix();
}

Eigen::MatrixXf Sigmoid::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Sigmoid");
    cached_output_ = stable_sigmoid_array(input.array()).matrix();
    return cached_output_;
}

Eigen::MatrixXf Sigmoid::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(cached_output_.rows(), cached_output_.cols(), grad_output, "Sigmoid");
    return (grad_output.array() * cached_output_.array() * (1.0f - cached_output_.array()))
        .matrix();
}

Eigen::MatrixXf Tanh::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Tanh");
    cached_output_ = input.array().tanh().matrix();
    return cached_output_;
}

Eigen::MatrixXf Tanh::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(cached_output_.rows(), cached_output_.cols(), grad_output, "Tanh");
    return (grad_output.array() * (1.0f - cached_output_.array().square())).matrix();
}

Eigen::MatrixXf Identity::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "Identity");
    cached_rows_ = input.rows();
    cached_cols_ = input.cols();
    return input;
}

Eigen::MatrixXf Identity::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(cached_rows_, cached_cols_, grad_output, "Identity");
    return grad_output;
}

LeakyReLU::LeakyReLU(float negative_slope)
    : negative_slope_(validate_leaky_slope(negative_slope)) {}

Eigen::MatrixXf LeakyReLU::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "LeakyReLU");
    cached_input_ = input;
    const Eigen::ArrayXXf x = input.array();
    return (x > 0.0f).select(x, negative_slope_ * x).matrix();
}

Eigen::MatrixXf LeakyReLU::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        cached_input_.rows(), cached_input_.cols(), grad_output, "LeakyReLU");
    const Eigen::ArrayXXf dy = grad_output.array();
    return (cached_input_.array() > 0.0f).select(dy, negative_slope_ * dy).matrix();
}

float LeakyReLU::negative_slope() const noexcept {
    return negative_slope_;
}

ELU::ELU(float alpha)
    : alpha_(validate_elu_alpha(alpha)) {}

Eigen::MatrixXf ELU::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "ELU");
    const Eigen::ArrayXXf x = input.array();
    // Clamping the exponent argument at 0 prevents transient exp(+x) overflow in SIMD lanes.
    const Eigen::ArrayXXf neg_branch = alpha_ * (x.min(0.0f).exp() - 1.0f);
    cached_output_ = (x > 0.0f).select(x, neg_branch).matrix();
    return cached_output_;
}

Eigen::MatrixXf ELU::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        cached_output_.rows(), cached_output_.cols(), grad_output, "ELU");
    const Eigen::ArrayXXf y = cached_output_.array();
    const Eigen::ArrayXXf dy = grad_output.array();
    // Since alpha > 0, x > 0 is strictly equivalent to y > 0.
    return (y > 0.0f).select(dy, dy * (y + alpha_)).matrix();
}

float ELU::alpha() const noexcept {
    return alpha_;
}

Eigen::MatrixXf SiLU::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "SiLU");
    const Eigen::ArrayXXf s = stable_sigmoid_array(input.array());
    cached_input_ = input;
    cached_sigmoid_ = s.matrix();
    return (input.array() * s).matrix();
}

Eigen::MatrixXf SiLU::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        cached_input_.rows(), cached_input_.cols(), grad_output, "SiLU");
    const Eigen::ArrayXXf x = cached_input_.array();
    const Eigen::ArrayXXf s = cached_sigmoid_.array();
    const Eigen::ArrayXXf deriv = s + x * s * (1.0f - s);
    return (grad_output.array() * deriv).matrix();
}

GELU::GELU(GeluApproximation approximation)
    : approximation_(validate_gelu_approximation(approximation)) {}

Eigen::MatrixXf GELU::forward(const Eigen::MatrixXf& input) {
    validate_forward_input(input, "GELU");
    cached_input_ = input;
    const Eigen::ArrayXXf x = input.array();
    if (approximation_ == GeluApproximation::Exact) {
        const Eigen::ArrayXXf cdf = 0.5f * (1.0f + (x * kInvSqrt2).erf());
        return (x * cdf).matrix();
    }
    const Eigen::ArrayXXf u = kSqrt2OverPi * (x + kGeluTanhCoeff * x.cube());
    const Eigen::ArrayXXf t = u.tanh();
    return (0.5f * x * (1.0f + t)).matrix();
}

Eigen::MatrixXf GELU::backward(const Eigen::MatrixXf& grad_output) {
    validate_backward_input(
        cached_input_.rows(), cached_input_.cols(), grad_output, "GELU");
    const Eigen::ArrayXXf x = cached_input_.array();
    const Eigen::ArrayXXf dy = grad_output.array();
    if (approximation_ == GeluApproximation::Exact) {
        const Eigen::ArrayXXf cdf = 0.5f * (1.0f + (x * kInvSqrt2).erf());
        const Eigen::ArrayXXf pdf = kInvSqrt2Pi * (-0.5f * x.square()).exp();
        return (dy * (cdf + x * pdf)).matrix();
    }
    const Eigen::ArrayXXf x_sq = x.square();
    const Eigen::ArrayXXf u = kSqrt2OverPi * (x + kGeluTanhCoeff * x * x_sq);
    const Eigen::ArrayXXf t = u.tanh();
    const Eigen::ArrayXXf du_dx = kSqrt2OverPi * (1.0f + 3.0f * kGeluTanhCoeff * x_sq);
    const Eigen::ArrayXXf deriv = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t.square()) * du_dx;
    return (dy * deriv).matrix();
}

GeluApproximation GELU::approximation() const noexcept {
    return approximation_;
}

}  // namespace ai
