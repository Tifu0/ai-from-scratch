#include "ai/normalization.hpp"
#include "transformer_common.hpp"
#include "validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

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

namespace {

constexpr std::size_t kStackNormDimLimit = 256;

struct DoubleScratch {
    std::array<double, kStackNormDimLimit> stack{};
    std::vector<double> heap;

    double* get(std::size_t count) {
        if (count <= kStackNormDimLimit) {
            return stack.data();
        }
        if (heap.size() != count) {
            heap.resize(count);
        }
        return heap.data();
    }
};

#ifdef _OPENMP
constexpr std::size_t kMinNormOmpRows = 64;
constexpr std::size_t kMinNormOmpElems = 16384;

int compute_norm_parallel_threads(std::size_t num_rows, std::size_t dim_u) noexcept {
    if (num_rows < kMinNormOmpRows || dim_u == 0) {
        return 1;
    }
    const std::size_t min_rows_for_elems = (kMinNormOmpElems + dim_u - 1) / dim_u;
    if (num_rows < min_rows_for_elems) {
        return 1;
    }
    const int max_threads = omp_get_max_threads();
    const std::size_t capped = static_cast<std::size_t>(max_threads > 0 ? max_threads : 1);
    return static_cast<int>(std::min(num_rows, capped));
}

int norm_thread_index() noexcept {
    return omp_get_thread_num();
}
#else
int compute_norm_parallel_threads(std::size_t num_rows, std::size_t dim_u) noexcept {
    static_cast<void>(num_rows);
    static_cast<void>(dim_u);
    return 1;
}

int norm_thread_index() noexcept {
    return 0;
}
#endif

std::size_t padded_double_stride(std::size_t dim_u) noexcept {
    // Round up to a multiple of 8 doubles (64 bytes) to eliminate false sharing across threads.
    return ((dim_u + 7) / 8) * 8;
}

void validate_last_axis_input(const Tensor& input,
                              Eigen::Index normalized_dim,
                              const char* caller) {
    if (input.empty() || input.rank() < 1) {
        throw std::invalid_argument(std::string(caller) +
                                    " input tensor must be non-empty with rank >= 1");
    }
    if (input.dim(input.rank() - 1) != static_cast<std::size_t>(normalized_dim)) {
        throw std::invalid_argument(std::string(caller) +
                                    " input trailing dimension must match normalized_dim");
    }
}

void validate_last_axis_cached_state(const TensorShape& cached_shape,
                                     const Tensor& cached_x_hat,
                                     const std::vector<double>& cached_inv,
                                     std::size_t dim_u,
                                     const char* message) {
    if (cached_shape.rank() < 1 || cached_shape[cached_shape.rank() - 1] != dim_u ||
        cached_x_hat.shape() != cached_shape || !cached_x_hat.is_contiguous()) {
        throw std::logic_error(message);
    }
    const std::size_t num_rows = cached_x_hat.numel() / dim_u;
    if (cached_inv.size() != num_rows) {
        throw std::logic_error(message);
    }
}

}  // namespace

LayerNorm::LayerNorm(Eigen::Index normalized_dim, float eps, bool use_affine)
    : normalized_dim_(detail::require_positive_dim(normalized_dim,
                                                   "LayerNorm normalized_dim must be positive")),
      eps_(detail::validate_positive_eps(eps, "LayerNorm")),
      use_affine_(use_affine) {
    if (use_affine_) {
        const TensorShape feature_shape = make_feature_shape(normalized_dim_);
        gamma_ = Parameter(Tensor(feature_shape, 1.0f));
        beta_ = Parameter(Tensor(feature_shape, 0.0f));
    }
}

Tensor LayerNorm::forward(const Tensor& input) {
    validate_last_axis_input(input, normalized_dim_, "LayerNorm::forward");

    if (use_affine_) {
        const TensorShape feature_shape = make_feature_shape(normalized_dim_);
        validate_buffer_invariant(
            gamma_.data, feature_shape, "LayerNorm::forward gamma Parameter invariant violated");
        validate_buffer_invariant(
            beta_.data, feature_shape, "LayerNorm::forward beta Parameter invariant violated");
    }

    const Tensor src = input.contiguous();
    Tensor output = Tensor::uninitialized(src.shape());

    const Eigen::Index dim = normalized_dim_;
    const std::size_t dim_u = static_cast<std::size_t>(dim);
    const std::size_t num_rows = src.numel() / dim_u;
    const double dim_d = static_cast<double>(dim_u);
    const double eps_d = static_cast<double>(eps_);

    const bool grad_enabled = is_grad_enabled();
    float* xhat_base = nullptr;
    double* inv_std_ptr = nullptr;
    if (grad_enabled) {
        cached_x_hat_.resize_in_place(src.shape());
        xhat_base = cached_x_hat_.data();
        if (cached_inv_std_.size() != num_rows) {
            cached_inv_std_.resize(num_rows);
        }
        inv_std_ptr = cached_inv_std_.data();
    }

    DoubleScratch gamma_buf;
    DoubleScratch beta_buf;
    const double* gamma_d_ptr = nullptr;
    const double* beta_d_ptr = nullptr;
    if (use_affine_) {
        double* gd = gamma_buf.get(dim_u);
        double* bd = beta_buf.get(dim_u);
        Eigen::Map<Eigen::ArrayXd>(gd, dim) =
            Eigen::Map<const Eigen::ArrayXf>(gamma_.data.data(), dim).cast<double>();
        Eigen::Map<Eigen::ArrayXd>(bd, dim) =
            Eigen::Map<const Eigen::ArrayXf>(beta_.data.data(), dim).cast<double>();
        gamma_d_ptr = gd;
        beta_d_ptr = bd;
    }

    const float* src_ptr = src.data();
    float* out_ptr = output.data();
    [[maybe_unused]] const int num_threads = compute_norm_parallel_threads(num_rows, dim_u);
    const Eigen::Index rows_i = static_cast<Eigen::Index>(num_rows);

#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
    {
        DoubleScratch row_buf;
        double* row_d_ptr = row_buf.get(dim_u);
        Eigen::Map<Eigen::ArrayXd> row_d(row_d_ptr, dim);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Eigen::Index r = 0; r < rows_i; ++r) {
            const Eigen::Index row_offset = r * dim;
            const Eigen::Map<const Eigen::ArrayXf> row(src_ptr + row_offset, dim);
            Eigen::Map<Eigen::ArrayXf> out_row(out_ptr + row_offset, dim);

            row_d = row.cast<double>();
            const double mean_d = row_d.sum() / dim_d;
            row_d -= mean_d;
            const double var_d = row_d.square().sum() / dim_d;
            const double inv_std_d = 1.0 / std::sqrt(var_d + eps_d);
            if (inv_std_ptr != nullptr) {
                inv_std_ptr[static_cast<std::size_t>(r)] = inv_std_d;
            }
            row_d *= inv_std_d;
            if (xhat_base != nullptr) {
                Eigen::Map<Eigen::ArrayXf> xhat_row(xhat_base + row_offset, dim);
                xhat_row = row_d.cast<float>();
            }
            if (use_affine_) {
                const Eigen::Map<const Eigen::ArrayXd> gamma_d(gamma_d_ptr, dim);
                const Eigen::Map<const Eigen::ArrayXd> beta_d(beta_d_ptr, dim);
                out_row = (row_d * gamma_d + beta_d).cast<float>();
            } else {
                out_row = row_d.cast<float>();
            }
        }
    }

    if (grad_enabled) {
        cached_shape_ = src.shape();
    }

    return output;
}

Tensor LayerNorm::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_shape_, grad_output, "LayerNorm");

    const Eigen::Index dim = normalized_dim_;
    const std::size_t dim_u = static_cast<std::size_t>(dim);
    validate_last_axis_cached_state(cached_shape_,
                                    cached_x_hat_,
                                    cached_inv_std_,
                                    dim_u,
                                    "LayerNorm::backward cached state invariant violated");

    if (use_affine_) {
        const TensorShape feature_shape = make_feature_shape(dim);
        validate_parameter_invariant(
            gamma_, feature_shape, "LayerNorm::backward gamma Parameter invariant violated");
        validate_parameter_invariant(
            beta_, feature_shape, "LayerNorm::backward beta Parameter invariant violated");
    }

    const Tensor dy_c = grad_output.contiguous();
    Tensor grad_input = Tensor::uninitialized(cached_shape_);

    const std::size_t num_rows = cached_x_hat_.numel() / dim_u;
    const Eigen::Index rows_i = static_cast<Eigen::Index>(num_rows);
    const double dim_d = static_cast<double>(dim_u);
    const float* dy_ptr = dy_c.data();
    const float* xhat_ptr = cached_x_hat_.data();
    const double* inv_std_ptr = cached_inv_std_.data();
    float* dx_ptr = grad_input.data();
    [[maybe_unused]] const int num_threads = compute_norm_parallel_threads(num_rows, dim_u);

    if (use_affine_) {
        const std::size_t threads_u = static_cast<std::size_t>(num_threads);
        const std::size_t acc_stride = padded_double_stride(dim_u);
        const std::size_t needed_scratch = threads_u * acc_stride;
        if (dgamma_scratch_.size() < needed_scratch) {
            dgamma_scratch_.resize(needed_scratch);
        }
        if (dbeta_scratch_.size() < needed_scratch) {
            dbeta_scratch_.resize(needed_scratch);
        }
        std::fill_n(dgamma_scratch_.begin(), needed_scratch, 0.0);
        std::fill_n(dbeta_scratch_.begin(), needed_scratch, 0.0);

        DoubleScratch gamma_buf;
        double* gamma_d_ptr = gamma_buf.get(dim_u);
        Eigen::Map<Eigen::ArrayXd>(gamma_d_ptr, dim) =
            Eigen::Map<const Eigen::ArrayXf>(gamma_.data.data(), dim).cast<double>();

#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
        {
            const std::size_t tid = static_cast<std::size_t>(norm_thread_index());
            Eigen::Map<Eigen::ArrayXd> dgamma_acc(dgamma_scratch_.data() + tid * acc_stride, dim);
            Eigen::Map<Eigen::ArrayXd> dbeta_acc(dbeta_scratch_.data() + tid * acc_stride, dim);
            const Eigen::Map<const Eigen::ArrayXd> gamma_d(gamma_d_ptr, dim);

            DoubleScratch dy_buf;
            DoubleScratch xhat_buf;
            Eigen::Map<Eigen::ArrayXd> dy_d(dy_buf.get(dim_u), dim);
            Eigen::Map<Eigen::ArrayXd> xhat_d(xhat_buf.get(dim_u), dim);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index r = 0; r < rows_i; ++r) {
                const Eigen::Index row_offset = r * dim;
                const Eigen::Map<const Eigen::ArrayXf> dy_row(dy_ptr + row_offset, dim);
                const Eigen::Map<const Eigen::ArrayXf> xhat_row(xhat_ptr + row_offset, dim);
                Eigen::Map<Eigen::ArrayXf> dx_row(dx_ptr + row_offset, dim);

                dy_d = dy_row.cast<double>();
                xhat_d = xhat_row.cast<double>();
                const double coeff = inv_std_ptr[static_cast<std::size_t>(r)] / dim_d;
                dgamma_acc += dy_d * xhat_d;
                dbeta_acc += dy_d;
                dy_d *= gamma_d;

                const double s1 = dy_d.sum();
                const double s2 = (dy_d * xhat_d).sum();
                dx_row = (coeff * (dim_d * dy_d - s1 - xhat_d * s2)).cast<float>();
            }
        }

        Eigen::Map<Eigen::ArrayXd> dgamma_total(dgamma_scratch_.data(), dim);
        Eigen::Map<Eigen::ArrayXd> dbeta_total(dbeta_scratch_.data(), dim);
        for (std::size_t tid = 1; tid < threads_u; ++tid) {
            dgamma_total +=
                Eigen::Map<const Eigen::ArrayXd>(dgamma_scratch_.data() + tid * acc_stride, dim);
            dbeta_total +=
                Eigen::Map<const Eigen::ArrayXd>(dbeta_scratch_.data() + tid * acc_stride, dim);
        }

        Eigen::Map<Eigen::ArrayXf> dgamma_out(gamma_.grad.data(), dim);
        Eigen::Map<Eigen::ArrayXf> dbeta_out(beta_.grad.data(), dim);
        dgamma_out = (dgamma_out.cast<double>() + dgamma_total).cast<float>();
        dbeta_out = (dbeta_out.cast<double>() + dbeta_total).cast<float>();
    } else {
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
        {
            DoubleScratch dy_buf;
            DoubleScratch xhat_buf;
            Eigen::Map<Eigen::ArrayXd> dy_d(dy_buf.get(dim_u), dim);
            Eigen::Map<Eigen::ArrayXd> xhat_d(xhat_buf.get(dim_u), dim);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index r = 0; r < rows_i; ++r) {
                const Eigen::Index row_offset = r * dim;
                const Eigen::Map<const Eigen::ArrayXf> dy_row(dy_ptr + row_offset, dim);
                const Eigen::Map<const Eigen::ArrayXf> xhat_row(xhat_ptr + row_offset, dim);
                Eigen::Map<Eigen::ArrayXf> dx_row(dx_ptr + row_offset, dim);

                dy_d = dy_row.cast<double>();
                xhat_d = xhat_row.cast<double>();
                const double coeff = inv_std_ptr[static_cast<std::size_t>(r)] / dim_d;
                const double s1 = dy_d.sum();
                const double s2 = (dy_d * xhat_d).sum();
                dx_row = (coeff * (dim_d * dy_d - s1 - xhat_d * s2)).cast<float>();
            }
        }
    }

    return grad_input;
}

std::vector<Parameter*> LayerNorm::parameters() {
    if (use_affine_) {
        return {&gamma_, &beta_};
    }
    return {};
}

std::vector<NamedParameter> LayerNorm::named_parameters() {
    if (use_affine_) {
        return {{"gamma", &gamma_}, {"beta", &beta_}};
    }
    return {};
}

Eigen::Index LayerNorm::normalized_dim() const noexcept {
    return normalized_dim_;
}

float LayerNorm::eps() const noexcept {
    return eps_;
}

bool LayerNorm::has_affine() const noexcept {
    return use_affine_;
}

const Parameter& LayerNorm::gamma() const noexcept {
    return gamma_;
}

const Parameter& LayerNorm::beta() const noexcept {
    return beta_;
}

RMSNorm::RMSNorm(Eigen::Index normalized_dim, float eps, bool use_affine)
    : normalized_dim_(
          detail::require_positive_dim(normalized_dim, "RMSNorm normalized_dim must be positive")),
      eps_(detail::validate_positive_eps(eps, "RMSNorm")),
      use_affine_(use_affine) {
    if (use_affine_) {
        gamma_ = Parameter(Tensor(make_feature_shape(normalized_dim_), 1.0f));
    }
}

Tensor RMSNorm::forward(const Tensor& input) {
    validate_last_axis_input(input, normalized_dim_, "RMSNorm::forward");

    if (use_affine_) {
        const TensorShape feature_shape = make_feature_shape(normalized_dim_);
        validate_buffer_invariant(
            gamma_.data, feature_shape, "RMSNorm::forward gamma Parameter invariant violated");
    }

    const Tensor src = input.contiguous();
    Tensor output = Tensor::uninitialized(src.shape());

    const Eigen::Index dim = normalized_dim_;
    const std::size_t dim_u = static_cast<std::size_t>(dim);
    const std::size_t num_rows = src.numel() / dim_u;
    const double dim_d = static_cast<double>(dim_u);
    const double eps_d = static_cast<double>(eps_);

    const bool grad_enabled = is_grad_enabled();
    float* xhat_base = nullptr;
    double* inv_rms_ptr = nullptr;
    if (grad_enabled) {
        cached_x_hat_.resize_in_place(src.shape());
        xhat_base = cached_x_hat_.data();
        if (cached_inv_rms_.size() != num_rows) {
            cached_inv_rms_.resize(num_rows);
        }
        inv_rms_ptr = cached_inv_rms_.data();
    }

    DoubleScratch gamma_buf;
    const double* gamma_d_ptr = nullptr;
    if (use_affine_) {
        double* gd = gamma_buf.get(dim_u);
        Eigen::Map<Eigen::ArrayXd>(gd, dim) =
            Eigen::Map<const Eigen::ArrayXf>(gamma_.data.data(), dim).cast<double>();
        gamma_d_ptr = gd;
    }

    const float* src_ptr = src.data();
    float* out_ptr = output.data();
    [[maybe_unused]] const int num_threads = compute_norm_parallel_threads(num_rows, dim_u);
    const Eigen::Index rows_i = static_cast<Eigen::Index>(num_rows);

#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
    {
        DoubleScratch row_buf;
        Eigen::Map<Eigen::ArrayXd> row_d(row_buf.get(dim_u), dim);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Eigen::Index r = 0; r < rows_i; ++r) {
            const Eigen::Index row_offset = r * dim;
            const Eigen::Map<const Eigen::ArrayXf> row(src_ptr + row_offset, dim);
            Eigen::Map<Eigen::ArrayXf> out_row(out_ptr + row_offset, dim);

            row_d = row.cast<double>();
            const double ms_d = row_d.square().sum() / dim_d;
            const double inv_rms_d = 1.0 / std::sqrt(ms_d + eps_d);
            if (inv_rms_ptr != nullptr) {
                inv_rms_ptr[static_cast<std::size_t>(r)] = inv_rms_d;
            }
            row_d *= inv_rms_d;
            if (xhat_base != nullptr) {
                Eigen::Map<Eigen::ArrayXf> xhat_row(xhat_base + row_offset, dim);
                xhat_row = row_d.cast<float>();
            }
            if (use_affine_) {
                const Eigen::Map<const Eigen::ArrayXd> gamma_d(gamma_d_ptr, dim);
                out_row = (row_d * gamma_d).cast<float>();
            } else {
                out_row = row_d.cast<float>();
            }
        }
    }

    if (grad_enabled) {
        cached_shape_ = src.shape();
    }

    return output;
}

Tensor RMSNorm::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_shape_, grad_output, "RMSNorm");

    const Eigen::Index dim = normalized_dim_;
    const std::size_t dim_u = static_cast<std::size_t>(dim);
    validate_last_axis_cached_state(cached_shape_,
                                    cached_x_hat_,
                                    cached_inv_rms_,
                                    dim_u,
                                    "RMSNorm::backward cached state invariant violated");

    if (use_affine_) {
        const TensorShape feature_shape = make_feature_shape(dim);
        validate_parameter_invariant(
            gamma_, feature_shape, "RMSNorm::backward gamma Parameter invariant violated");
    }

    const Tensor dy_c = grad_output.contiguous();
    Tensor grad_input = Tensor::uninitialized(cached_shape_);

    const std::size_t num_rows = cached_x_hat_.numel() / dim_u;
    const Eigen::Index rows_i = static_cast<Eigen::Index>(num_rows);
    const double dim_d = static_cast<double>(dim_u);
    const float* dy_ptr = dy_c.data();
    const float* xhat_ptr = cached_x_hat_.data();
    const double* inv_rms_ptr = cached_inv_rms_.data();
    float* dx_ptr = grad_input.data();
    [[maybe_unused]] const int num_threads = compute_norm_parallel_threads(num_rows, dim_u);

    if (use_affine_) {
        const std::size_t threads_u = static_cast<std::size_t>(num_threads);
        const std::size_t acc_stride = padded_double_stride(dim_u);
        const std::size_t needed_scratch = threads_u * acc_stride;
        if (dgamma_scratch_.size() < needed_scratch) {
            dgamma_scratch_.resize(needed_scratch);
        }
        std::fill_n(dgamma_scratch_.begin(), needed_scratch, 0.0);

        DoubleScratch gamma_buf;
        double* gamma_d_ptr = gamma_buf.get(dim_u);
        Eigen::Map<Eigen::ArrayXd>(gamma_d_ptr, dim) =
            Eigen::Map<const Eigen::ArrayXf>(gamma_.data.data(), dim).cast<double>();

#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
        {
            const std::size_t tid = static_cast<std::size_t>(norm_thread_index());
            Eigen::Map<Eigen::ArrayXd> dgamma_acc(dgamma_scratch_.data() + tid * acc_stride, dim);
            const Eigen::Map<const Eigen::ArrayXd> gamma_d(gamma_d_ptr, dim);

            DoubleScratch dy_buf;
            DoubleScratch xhat_buf;
            Eigen::Map<Eigen::ArrayXd> dy_d(dy_buf.get(dim_u), dim);
            Eigen::Map<Eigen::ArrayXd> xhat_d(xhat_buf.get(dim_u), dim);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index r = 0; r < rows_i; ++r) {
                const Eigen::Index row_offset = r * dim;
                const Eigen::Map<const Eigen::ArrayXf> dy_row(dy_ptr + row_offset, dim);
                const Eigen::Map<const Eigen::ArrayXf> xhat_row(xhat_ptr + row_offset, dim);
                Eigen::Map<Eigen::ArrayXf> dx_row(dx_ptr + row_offset, dim);

                dy_d = dy_row.cast<double>();
                xhat_d = xhat_row.cast<double>();
                dgamma_acc += dy_d * xhat_d;
                dy_d *= gamma_d;
                const double c = (dy_d * xhat_d).sum() / dim_d;
                dx_row =
                    (inv_rms_ptr[static_cast<std::size_t>(r)] * (dy_d - xhat_d * c)).cast<float>();
            }
        }

        Eigen::Map<Eigen::ArrayXd> dgamma_total(dgamma_scratch_.data(), dim);
        for (std::size_t tid = 1; tid < threads_u; ++tid) {
            dgamma_total +=
                Eigen::Map<const Eigen::ArrayXd>(dgamma_scratch_.data() + tid * acc_stride, dim);
        }

        Eigen::Map<Eigen::ArrayXf> dgamma_out(gamma_.grad.data(), dim);
        dgamma_out = (dgamma_out.cast<double>() + dgamma_total).cast<float>();
    } else {
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
        {
            DoubleScratch dy_buf;
            DoubleScratch xhat_buf;
            Eigen::Map<Eigen::ArrayXd> dy_d(dy_buf.get(dim_u), dim);
            Eigen::Map<Eigen::ArrayXd> xhat_d(xhat_buf.get(dim_u), dim);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index r = 0; r < rows_i; ++r) {
                const Eigen::Index row_offset = r * dim;
                const Eigen::Map<const Eigen::ArrayXf> dy_row(dy_ptr + row_offset, dim);
                const Eigen::Map<const Eigen::ArrayXf> xhat_row(xhat_ptr + row_offset, dim);
                Eigen::Map<Eigen::ArrayXf> dx_row(dx_ptr + row_offset, dim);

                dy_d = dy_row.cast<double>();
                xhat_d = xhat_row.cast<double>();
                const double c = (dy_d * xhat_d).sum() / dim_d;
                dx_row =
                    (inv_rms_ptr[static_cast<std::size_t>(r)] * (dy_d - xhat_d * c)).cast<float>();
            }
        }
    }

    return grad_input;
}

std::vector<Parameter*> RMSNorm::parameters() {
    if (use_affine_) {
        return {&gamma_};
    }
    return {};
}

std::vector<NamedParameter> RMSNorm::named_parameters() {
    if (use_affine_) {
        return {{"gamma", &gamma_}};
    }
    return {};
}

Eigen::Index RMSNorm::normalized_dim() const noexcept {
    return normalized_dim_;
}

float RMSNorm::eps() const noexcept {
    return eps_;
}

bool RMSNorm::has_affine() const noexcept {
    return use_affine_;
}

const Parameter& RMSNorm::gamma() const noexcept {
    return gamma_;
}

}  // namespace ai
