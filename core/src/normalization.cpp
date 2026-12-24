#include "ai/normalization.hpp"
#include "validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ai {

namespace {

float validate_eps(float eps) {
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("BatchNorm2D eps must be finite and strictly positive");
    }
    return eps;
}

float validate_momentum(float momentum) {
    if (!std::isfinite(momentum) || momentum < 0.0f || momentum > 1.0f) {
        throw std::invalid_argument("BatchNorm2D momentum must be finite and in [0.0f, 1.0f]");
    }
    return momentum;
}

TensorShape make_feature_shape(Eigen::Index num_features) {
    return TensorShape({static_cast<std::size_t>(num_features)});
}

void validate_buffer_invariant(const Tensor& buffer,
                               const TensorShape& expected_shape,
                               const char* message) {
    if (buffer.empty() || buffer.shape() != expected_shape || !buffer.is_contiguous()) {
        throw std::logic_error(message);
    }
}

void validate_parameter_invariant(const Parameter& param,
                                  const TensorShape& expected_shape,
                                  const char* message) {
    if (param.empty() || !param.shapes_match() || param.shape() != expected_shape) {
        throw std::logic_error(message);
    }
}

constexpr Eigen::Index kStackChannelLimit = 64;

void write_normalized_channel(Eigen::Index batch,
                              Eigen::Index channels,
                              Eigen::Index channel,
                              Eigen::Index spatial,
                              const float* src_ptr,
                              float* out_ptr,
                              float* xhat_base,
                              double mean_d,
                              double inv_std_d,
                              double gamma_d,
                              double beta_d) {
    const double scale_d = gamma_d * inv_std_d;
    for (Eigen::Index b = 0; b < batch; ++b) {
        const Eigen::Index plane_offset = (b * channels + channel) * spatial;
        const Eigen::Map<const Eigen::ArrayXf> src_arr(src_ptr + plane_offset, spatial);
        Eigen::Map<Eigen::ArrayXf> out_arr(out_ptr + plane_offset, spatial);
        if (xhat_base != nullptr) {
            Eigen::Map<Eigen::ArrayXf> xhat_arr(xhat_base + plane_offset, spatial);
            xhat_arr = ((src_arr.cast<double>() - mean_d) * inv_std_d).cast<float>();
        }
        out_arr = ((src_arr.cast<double>() - mean_d) * scale_d + beta_d).cast<float>();
    }
}

void write_eval_folded_channel(Eigen::Index batch,
                               Eigen::Index channels,
                               Eigen::Index channel,
                               Eigen::Index spatial,
                               const float* src_ptr,
                               float* out_ptr,
                               double scale_d,
                               double shift_d) {
    for (Eigen::Index b = 0; b < batch; ++b) {
        const Eigen::Index plane_offset = (b * channels + channel) * spatial;
        const Eigen::Map<const Eigen::ArrayXf> src_arr(src_ptr + plane_offset, spatial);
        Eigen::Map<Eigen::ArrayXf> out_arr(out_ptr + plane_offset, spatial);
        out_arr = (src_arr.cast<double>() * scale_d + shift_d).cast<float>();
    }
}

}  // namespace

BatchNorm2D::BatchNorm2D(Eigen::Index num_features, float eps, float momentum)
    : num_features_(
          detail::require_positive_dim(num_features, "BatchNorm2D num_features must be positive")),
      eps_(validate_eps(eps)),
      momentum_(validate_momentum(momentum)),
      gamma_(Tensor(make_feature_shape(num_features_), 1.0f)),
      beta_(Tensor(make_feature_shape(num_features_), 0.0f)),
      running_mean_(make_feature_shape(num_features_), 0.0f),
      running_var_(make_feature_shape(num_features_), 1.0f) {}

Tensor BatchNorm2D::forward(const Tensor& input) {
    if (input.empty()) {
        throw std::invalid_argument("BatchNorm2D::forward input tensor must be non-empty");
    }
    if (input.rank() != 4) {
        throw std::invalid_argument("BatchNorm2D::forward input must be a rank-4 NCHW tensor");
    }

    const std::size_t expected_channels = static_cast<std::size_t>(num_features_);
    if (input.dim(1) != expected_channels) {
        throw std::invalid_argument(
            "BatchNorm2D::forward input channel dimension must match num_features");
    }

    const bool training = is_training();
    const std::size_t batch_u = input.dim(0);
    const std::size_t height_u = input.dim(2);
    const std::size_t width_u = input.dim(3);
    const std::size_t m_u = batch_u * height_u * width_u;
    if (training && m_u <= 1) {
        throw std::invalid_argument("BatchNorm2D::forward requires B * H * W > 1 in training mode");
    }

    const TensorShape feature_shape = make_feature_shape(num_features_);
    validate_buffer_invariant(
        gamma_.data, feature_shape, "BatchNorm2D::forward gamma Parameter invariant violated");
    validate_buffer_invariant(
        beta_.data, feature_shape, "BatchNorm2D::forward beta Parameter invariant violated");
    validate_buffer_invariant(running_mean_,
                              feature_shape,
                              "BatchNorm2D::forward running_mean buffer invariant violated");
    validate_buffer_invariant(
        running_var_, feature_shape, "BatchNorm2D::forward running_var buffer invariant violated");

    const Eigen::Index batch = static_cast<Eigen::Index>(batch_u);
    const Eigen::Index channels = num_features_;
    const Eigen::Index spatial = static_cast<Eigen::Index>(height_u * width_u);
    const double m_d = static_cast<double>(m_u);
    const double eps_d = static_cast<double>(eps_);

    std::array<double, static_cast<std::size_t>(kStackChannelLimit)> stack_inv_std{};
    double* inv_std_ptr = nullptr;
    if (channels <= kStackChannelLimit) {
        inv_std_ptr = stack_inv_std.data();
    } else {
        if (inv_std_scratch_.size() != expected_channels) {
            inv_std_scratch_.resize(expected_channels);
        }
        inv_std_ptr = inv_std_scratch_.data();
    }
    const float* rm_read_ptr = running_mean_.data();
    const float* rv_read_ptr = running_var_.data();
    if (!training) {
        for (Eigen::Index c = 0; c < channels; ++c) {
            const double mean_d = static_cast<double>(rm_read_ptr[c]);
            const double var_d = static_cast<double>(rv_read_ptr[c]);
            if (!std::isfinite(mean_d) || !std::isfinite(var_d)) {
                throw std::logic_error(
                    "BatchNorm2D::forward running statistics must be finite in eval mode");
            }
            const double denom = var_d + eps_d;
            if (denom <= 0.0) {
                throw std::logic_error(
                    "BatchNorm2D::forward requires running_var[c] + eps > 0 in eval mode");
            }
            inv_std_ptr[c] = 1.0 / std::sqrt(denom);
        }
    }

    const Tensor src = input.contiguous();
    Tensor output(src.shape());
    const bool grad_enabled = is_grad_enabled();
    float* xhat_base = nullptr;
    if (grad_enabled) {
        cached_x_hat_.resize_in_place(src.shape());
        xhat_base = cached_x_hat_.data();
    }

    const float* src_ptr = src.data();
    float* out_ptr = output.data();
    const float* gamma_ptr = gamma_.data.data();
    const float* beta_ptr = beta_.data.data();

    if (training) {
        float* rm_ptr = running_mean_.data();
        float* rv_ptr = running_var_.data();
        const double momentum_d = static_cast<double>(momentum_);
        const double one_minus_momentum_d = 1.0 - momentum_d;
        const double unbiased_denom = static_cast<double>(m_u - 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Eigen::Index c = 0; c < channels; ++c) {
            double sum = 0.0;
            for (Eigen::Index b = 0; b < batch; ++b) {
                const float* src_plane = src_ptr + (b * channels + c) * spatial;
                const Eigen::Map<const Eigen::ArrayXf> plane(src_plane, spatial);
                sum += plane.cast<double>().sum();
            }
            const double mean_d = sum / m_d;

            double sum_sq = 0.0;
            for (Eigen::Index b = 0; b < batch; ++b) {
                const float* src_plane = src_ptr + (b * channels + c) * spatial;
                const Eigen::Map<const Eigen::ArrayXf> plane(src_plane, spatial);
                sum_sq += (plane.cast<double>() - mean_d).square().sum();
            }
            const double var_biased = sum_sq / m_d;
            const double var_unbiased = sum_sq / unbiased_denom;
            const double inv_std_d = 1.0 / std::sqrt(var_biased + eps_d);
            inv_std_ptr[c] = inv_std_d;

            if (momentum_d == 1.0) {
                rm_ptr[c] = static_cast<float>(mean_d);
                rv_ptr[c] = static_cast<float>(var_unbiased);
            } else if (momentum_d > 0.0) {
                rm_ptr[c] = static_cast<float>(
                    one_minus_momentum_d * static_cast<double>(rm_ptr[c]) + momentum_d * mean_d);
                rv_ptr[c] =
                    static_cast<float>(one_minus_momentum_d * static_cast<double>(rv_ptr[c]) +
                                       momentum_d * var_unbiased);
            }

            const double gamma_d = static_cast<double>(gamma_ptr[c]);
            const double beta_d = static_cast<double>(beta_ptr[c]);
            write_normalized_channel(batch,
                                     channels,
                                     c,
                                     spatial,
                                     src_ptr,
                                     out_ptr,
                                     xhat_base,
                                     mean_d,
                                     inv_std_d,
                                     gamma_d,
                                     beta_d);
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Eigen::Index c = 0; c < channels; ++c) {
            const double mean_d = static_cast<double>(rm_read_ptr[c]);
            const double inv_std_d = inv_std_ptr[c];
            const double gamma_d = static_cast<double>(gamma_ptr[c]);
            const double beta_d = static_cast<double>(beta_ptr[c]);
            if (xhat_base != nullptr) {
                write_normalized_channel(batch,
                                         channels,
                                         c,
                                         spatial,
                                         src_ptr,
                                         out_ptr,
                                         xhat_base,
                                         mean_d,
                                         inv_std_d,
                                         gamma_d,
                                         beta_d);
            } else {
                const double scale_d = gamma_d * inv_std_d;
                const double shift_d = beta_d - mean_d * scale_d;
                write_eval_folded_channel(
                    batch, channels, c, spatial, src_ptr, out_ptr, scale_d, shift_d);
            }
        }
    }

    if (grad_enabled) {
        if (cached_inv_std_.size() != expected_channels) {
            cached_inv_std_.resize(expected_channels);
        }
        std::copy_n(inv_std_ptr, expected_channels, cached_inv_std_.data());
        cached_shape_ = src.shape();
        last_forward_was_training_ = training;
    }

    return output;
}

Tensor BatchNorm2D::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_shape_, grad_output, "BatchNorm2D");

    const std::size_t expected_channels = static_cast<std::size_t>(num_features_);
    if (cached_shape_.rank() != 4 || cached_shape_[1] != expected_channels ||
        cached_x_hat_.shape() != cached_shape_ || !cached_x_hat_.is_contiguous() ||
        cached_inv_std_.size() != expected_channels) {
        throw std::logic_error("BatchNorm2D::backward cached state invariant violated");
    }

    const TensorShape feature_shape = make_feature_shape(num_features_);
    validate_parameter_invariant(
        gamma_, feature_shape, "BatchNorm2D::backward gamma Parameter invariant violated");
    validate_parameter_invariant(
        beta_, feature_shape, "BatchNorm2D::backward beta Parameter invariant violated");

    const Tensor dy_c = grad_output.contiguous();
    Tensor grad_input(cached_shape_);

    const Eigen::Index batch = static_cast<Eigen::Index>(cached_shape_[0]);
    const Eigen::Index channels = num_features_;
    const Eigen::Index spatial = static_cast<Eigen::Index>(cached_shape_[2] * cached_shape_[3]);
    const double m_d = static_cast<double>(cached_shape_[0] * cached_shape_[2] * cached_shape_[3]);

    const float* dy_ptr = dy_c.data();
    const float* xhat_ptr = cached_x_hat_.data();
    const double* inv_std_ptr = cached_inv_std_.data();
    const float* gamma_ptr = gamma_.data.data();
    float* dgamma_ptr = gamma_.grad.data();
    float* dbeta_ptr = beta_.grad.data();
    float* dx_ptr = grad_input.data();
    const bool use_train_backward = last_forward_was_training_;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Eigen::Index c = 0; c < channels; ++c) {
        double sum_dy = 0.0;
        double sum_dy_xhat = 0.0;
        for (Eigen::Index b = 0; b < batch; ++b) {
            const Eigen::Index plane_offset = (b * channels + c) * spatial;
            const float* dy_plane = dy_ptr + plane_offset;
            const float* xhat_plane = xhat_ptr + plane_offset;
            for (Eigen::Index i = 0; i < spatial; ++i) {
                const double dy_d = static_cast<double>(dy_plane[i]);
                const double xhat_d = static_cast<double>(xhat_plane[i]);
                sum_dy += dy_d;
                sum_dy_xhat += dy_d * xhat_d;
            }
        }

        dgamma_ptr[c] = static_cast<float>(static_cast<double>(dgamma_ptr[c]) + sum_dy_xhat);
        dbeta_ptr[c] = static_cast<float>(static_cast<double>(dbeta_ptr[c]) + sum_dy);

        const double gamma_d = static_cast<double>(gamma_ptr[c]);
        const double inv_std_d = inv_std_ptr[c];
        if (use_train_backward) {
            const double coeff = (gamma_d * inv_std_d) / m_d;
            for (Eigen::Index b = 0; b < batch; ++b) {
                const Eigen::Index plane_offset = (b * channels + c) * spatial;
                const float* dy_plane = dy_ptr + plane_offset;
                const float* xhat_plane = xhat_ptr + plane_offset;
                float* dx_plane = dx_ptr + plane_offset;
                for (Eigen::Index i = 0; i < spatial; ++i) {
                    const double dy_d = static_cast<double>(dy_plane[i]);
                    const double xhat_d = static_cast<double>(xhat_plane[i]);
                    dx_plane[i] =
                        static_cast<float>(coeff * (m_d * dy_d - sum_dy - xhat_d * sum_dy_xhat));
                }
            }
        } else {
            const double scale = gamma_d * inv_std_d;
            for (Eigen::Index b = 0; b < batch; ++b) {
                const Eigen::Index plane_offset = (b * channels + c) * spatial;
                const float* dy_plane = dy_ptr + plane_offset;
                float* dx_plane = dx_ptr + plane_offset;
                for (Eigen::Index i = 0; i < spatial; ++i) {
                    dx_plane[i] = static_cast<float>(scale * static_cast<double>(dy_plane[i]));
                }
            }
        }
    }

    return grad_input;
}

std::vector<Parameter*> BatchNorm2D::parameters() {
    return {&gamma_, &beta_};
}

std::vector<Tensor*> BatchNorm2D::buffers() {
    return {&running_mean_, &running_var_};
}

std::vector<NamedParameter> BatchNorm2D::named_parameters() {
    return {{"gamma", &gamma_}, {"beta", &beta_}};
}

std::vector<NamedBuffer> BatchNorm2D::named_buffers() {
    return {{"running_mean", &running_mean_}, {"running_var", &running_var_}};
}

Eigen::Index BatchNorm2D::num_features() const noexcept {
    return num_features_;
}

float BatchNorm2D::eps() const noexcept {
    return eps_;
}

float BatchNorm2D::momentum() const noexcept {
    return momentum_;
}

const Parameter& BatchNorm2D::gamma() const noexcept {
    return gamma_;
}

const Parameter& BatchNorm2D::beta() const noexcept {
    return beta_;
}

const Tensor& BatchNorm2D::running_mean() const noexcept {
    return running_mean_;
}

const Tensor& BatchNorm2D::running_var() const noexcept {
    return running_var_;
}

}  // namespace ai
