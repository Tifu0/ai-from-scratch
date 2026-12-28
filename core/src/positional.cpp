#include "ai/positional.hpp"

#include "transformer_common.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai {

namespace {

using PairMatrixRowMajor = Eigen::Matrix<float, Eigen::Dynamic, 2, Eigen::RowMajor>;

Eigen::Index require_even_positive_dim(Eigen::Index value,
                                       const char* positive_msg,
                                       const char* even_msg) {
    detail::require_positive_dim(value, positive_msg);
    if (value % 2 != 0) {
        throw std::invalid_argument(even_msg);
    }
    return value;
}

}  // namespace

SinusoidalPositionalEncoding::SinusoidalPositionalEncoding(Eigen::Index d_model,
                                                           Eigen::Index max_len,
                                                           float base)
    : d_model_(detail::require_positive_dim(d_model,
                                            "SinusoidalPositionalEncoding d_model must be > 0")),
      max_len_(detail::require_positive_dim(max_len,
                                            "SinusoidalPositionalEncoding max_len must be > 0")),
      base_(detail::validate_positional_base(base, "SinusoidalPositionalEncoding")) {
    const std::size_t max_len_u = static_cast<std::size_t>(max_len_);
    const std::size_t d_model_u = static_cast<std::size_t>(d_model_);
    table_ = Tensor::uninitialized(TensorShape({max_len_u, d_model_u}));

    const std::size_t num_pairs = (d_model_u + 1) / 2;
    const double log_base = std::log(static_cast<double>(base_));
    const double d_model_d = static_cast<double>(d_model_);

    std::vector<double> omegas(num_pairs);
    for (std::size_t k = 0; k < num_pairs; ++k) {
        omegas[k] = std::exp(-static_cast<double>(2 * k) * log_base / d_model_d);
    }

    float* table_ptr = table_.data();
    for (std::size_t pos = 0; pos < max_len_u; ++pos) {
        const double pos_d = static_cast<double>(pos);
        float* row = table_ptr + pos * d_model_u;
        for (std::size_t k = 0; k < num_pairs; ++k) {
            const double angle = pos_d * omegas[k];
            const std::size_t even_idx = 2 * k;
            row[even_idx] = static_cast<float>(std::sin(angle));
            if (even_idx + 1 < d_model_u) {
                row[even_idx + 1] = static_cast<float>(std::cos(angle));
            }
        }
    }
}

Tensor SinusoidalPositionalEncoding::forward(const Tensor& input) {
    return forward(input, 0);
}

Tensor SinusoidalPositionalEncoding::forward(const Tensor& input, std::size_t position_offset) {
    if (input.empty() || input.rank() != 3) {
        throw std::invalid_argument(
            "SinusoidalPositionalEncoding::forward input must be a non-empty rank-3 tensor");
    }
    const std::size_t batch = input.dim(0);
    const std::size_t seq_len = input.dim(1);
    const std::size_t d_model_u = static_cast<std::size_t>(d_model_);
    if (input.dim(2) != d_model_u) {
        throw std::invalid_argument(
            "SinusoidalPositionalEncoding::forward input dim(2) must match d_model");
    }
    detail::validate_seq_offset_bounds(position_offset,
                                       seq_len,
                                       static_cast<std::size_t>(max_len_),
                                       "SinusoidalPositionalEncoding::forward");

    const Tensor input_c = input.contiguous();
    Tensor out = Tensor::uninitialized(input_c.shape());

    const Eigen::Index seq_i = static_cast<Eigen::Index>(seq_len);
    const Eigen::Index d_i = d_model_;
    const std::size_t slice_elems = seq_len * d_model_u;
    const float* in_ptr = input_c.data();
    const float* table_slice_ptr = table_.data() + position_offset * d_model_u;
    float* out_ptr = out.data();

    const Eigen::Map<const RowMajorMatrixXf> table_slice(table_slice_ptr, seq_i, d_i);
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t offset = b * slice_elems;
        const Eigen::Map<const RowMajorMatrixXf> in_b(in_ptr + offset, seq_i, d_i);
        Eigen::Map<RowMajorMatrixXf> out_b(out_ptr + offset, seq_i, d_i);
        out_b.noalias() = in_b + table_slice;
    }

    if (is_grad_enabled()) {
        cached_shape_ = input_c.shape();
    }
    return out;
}

Tensor SinusoidalPositionalEncoding::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_shape_, grad_output, "SinusoidalPositionalEncoding");
    return grad_output.clone();
}

Eigen::Index SinusoidalPositionalEncoding::d_model() const noexcept {
    return d_model_;
}

Eigen::Index SinusoidalPositionalEncoding::max_len() const noexcept {
    return max_len_;
}

float SinusoidalPositionalEncoding::base() const noexcept {
    return base_;
}

const Tensor& SinusoidalPositionalEncoding::table() const noexcept {
    return table_;
}

RotaryPositionalEmbedding::RotaryPositionalEmbedding(Eigen::Index head_dim,
                                                     Eigen::Index max_seq_len,
                                                     float base)
    : head_dim_(require_even_positive_dim(head_dim,
                                          "RotaryPositionalEmbedding head_dim must be > 0",
                                          "RotaryPositionalEmbedding head_dim must be even")),
      max_seq_len_(detail::require_positive_dim(
          max_seq_len, "RotaryPositionalEmbedding max_seq_len must be > 0")),
      base_(detail::validate_positional_base(base, "RotaryPositionalEmbedding")) {
    const std::size_t max_seq_u = static_cast<std::size_t>(max_seq_len_);
    const std::size_t half_u = static_cast<std::size_t>(head_dim_ / 2);
    const TensorShape table_shape({max_seq_u, half_u});
    cos_table_ = Tensor::uninitialized(table_shape);
    sin_table_ = Tensor::uninitialized(table_shape);

    const double base_d = static_cast<double>(base_);
    const double head_dim_d = static_cast<double>(head_dim_);
    std::vector<double> inv_freq(half_u);
    for (std::size_t i = 0; i < half_u; ++i) {
        inv_freq[i] = std::pow(base_d, -2.0 * static_cast<double>(i) / head_dim_d);
    }

    float* cos_ptr = cos_table_.data();
    float* sin_ptr = sin_table_.data();
    for (std::size_t pos = 0; pos < max_seq_u; ++pos) {
        const double pos_d = static_cast<double>(pos);
        float* cos_row = cos_ptr + pos * half_u;
        float* sin_row = sin_ptr + pos * half_u;
        for (std::size_t i = 0; i < half_u; ++i) {
            const double theta = pos_d * inv_freq[i];
            cos_row[i] = static_cast<float>(std::cos(theta));
            sin_row[i] = static_cast<float>(std::sin(theta));
        }
    }
}

Tensor RotaryPositionalEmbedding::forward(const Tensor& x, std::size_t position_offset) const {
    return apply_rotation(x, position_offset, false);
}

Tensor RotaryPositionalEmbedding::backward(const Tensor& grad_output,
                                           std::size_t position_offset) const {
    return apply_rotation(grad_output, position_offset, true);
}

Tensor RotaryPositionalEmbedding::apply_rotation(const Tensor& src,
                                                 std::size_t position_offset,
                                                 bool inverse) const {
    const char* caller =
        inverse ? "RotaryPositionalEmbedding::backward" : "RotaryPositionalEmbedding::forward";
    if (src.empty() || src.rank() != 4) {
        throw std::invalid_argument(std::string(caller) +
                                    " input must be a non-empty rank-4 tensor");
    }
    const std::size_t batch = src.dim(0);
    const std::size_t heads = src.dim(1);
    const std::size_t seq_len = src.dim(2);
    const std::size_t head_dim_u = static_cast<std::size_t>(head_dim_);
    if (src.dim(3) != head_dim_u) {
        throw std::invalid_argument(std::string(caller) + " input dim(3) must match head_dim");
    }
    detail::validate_seq_offset_bounds(
        position_offset, seq_len, static_cast<std::size_t>(max_seq_len_), caller);

    const Tensor src_c = src.contiguous();
    Tensor out = Tensor::uninitialized(src_c.shape());

    const Eigen::Index total_bh = static_cast<Eigen::Index>(batch * heads);
    const Eigen::Index half_i = head_dim_ / 2;
    const std::size_t half_u = static_cast<std::size_t>(half_i);
    const std::size_t seq_stride = seq_len * head_dim_u;

    const float* src_ptr = src_c.data();
    const float* cos_base = cos_table_.data() + position_offset * half_u;
    const float* sin_base = sin_table_.data() + position_offset * half_u;
    float* out_ptr = out.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_bh > 1)
#endif
    for (Eigen::Index bh = 0; bh < total_bh; ++bh) {
        const std::size_t bh_offset = static_cast<std::size_t>(bh) * seq_stride;
        for (std::size_t t = 0; t < seq_len; ++t) {
            const std::size_t row_offset = bh_offset + t * head_dim_u;
            const std::size_t table_offset = t * half_u;
            const Eigen::Map<const PairMatrixRowMajor> in_pairs(
                src_ptr + row_offset, half_i, Eigen::Index{2});
            Eigen::Map<PairMatrixRowMajor> out_pairs(out_ptr + row_offset, half_i, Eigen::Index{2});
            const Eigen::Map<const Eigen::ArrayXf> c(cos_base + table_offset, half_i);
            const Eigen::Map<const Eigen::ArrayXf> s(sin_base + table_offset, half_i);
            if (inverse) {
                out_pairs.col(0).array() =
                    in_pairs.col(0).array() * c + in_pairs.col(1).array() * s;
                out_pairs.col(1).array() =
                    -in_pairs.col(0).array() * s + in_pairs.col(1).array() * c;
            } else {
                out_pairs.col(0).array() =
                    in_pairs.col(0).array() * c - in_pairs.col(1).array() * s;
                out_pairs.col(1).array() =
                    in_pairs.col(0).array() * s + in_pairs.col(1).array() * c;
            }
        }
    }

    return out;
}

Eigen::Index RotaryPositionalEmbedding::head_dim() const noexcept {
    return head_dim_;
}

Eigen::Index RotaryPositionalEmbedding::max_seq_len() const noexcept {
    return max_seq_len_;
}

float RotaryPositionalEmbedding::base() const noexcept {
    return base_;
}

const Tensor& RotaryPositionalEmbedding::cos_table() const noexcept {
    return cos_table_;
}

const Tensor& RotaryPositionalEmbedding::sin_table() const noexcept {
    return sin_table_;
}

}  // namespace ai
