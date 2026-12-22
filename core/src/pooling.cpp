#include "ai/pooling.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai {

namespace {

struct WindowBounds {
    std::size_t start;
    std::size_t end;
};

struct MulDivRem {
    std::size_t quot;
    bool has_rem;
};

void validate_nchw_input(const Tensor& input, const char* module_name) {
    detail::validate_forward_input(input, 4, module_name);
    if (input.rank() != 4) {
        throw std::invalid_argument(std::string(module_name) +
                                    "::forward input tensor must be rank 4 (NCHW)");
    }
}

void validate_pool_config(Size2D kernel_size,
                          Size2D stride,
                          Size2D padding,
                          const char* module_name) {
    const std::string prefix(module_name);
    if (kernel_size.h <= 0 || kernel_size.w <= 0) {
        throw std::invalid_argument(prefix + " kernel_size dimensions must be positive");
    }
    if (stride.h <= 0 || stride.w <= 0) {
        throw std::invalid_argument(prefix + " stride dimensions must be positive");
    }
    if (padding.h < 0 || padding.w < 0) {
        throw std::invalid_argument(prefix + " padding dimensions must be non-negative");
    }
    if (padding.h > kernel_size.h / 2 || padding.w > kernel_size.w / 2) {
        throw std::invalid_argument(prefix +
                                    " padding must not exceed kernel_size / 2 on either axis");
    }
}

std::size_t compute_pool_output_dim(std::size_t in_dim,
                                    std::size_t kernel,
                                    std::size_t stride,
                                    std::size_t pad,
                                    const char* module_name) {
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    if (pad > kMaxSize / 2) {
        throw std::invalid_argument(std::string(module_name) +
                                    "::forward padding overflowed spatial calculation");
    }
    const std::size_t two_pad = 2 * pad;
    if (in_dim > kMaxSize - two_pad) {
        throw std::invalid_argument(std::string(module_name) +
                                    "::forward padded spatial extent overflow");
    }
    const std::size_t padded = in_dim + two_pad;
    if (padded < kernel) {
        throw std::invalid_argument(std::string(module_name) +
                                    "::forward padded spatial extent must be at least kernel_size");
    }
    return (padded - kernel) / stride + 1;
}

WindowBounds compute_pool_window(std::size_t out_idx,
                                 std::size_t in_dim,
                                 std::size_t kernel,
                                 std::size_t stride,
                                 std::size_t pad) noexcept {
    // Caller validated out_idx <= (in_dim + 2 * pad - kernel) / stride without overflow.
    const std::size_t raw_start = out_idx * stride;
    const std::size_t raw_end = raw_start + kernel;
    const std::size_t start = (raw_start > pad) ? (raw_start - pad) : 0;
    const std::size_t end = (raw_end > pad) ? std::min(in_dim, raw_end - pad) : 0;
    return {start, end};
}

// Computes exact floor(k * in_size / out_size) and whether (k * in_size) % out_size != 0
// without intermediate overflow for any 0 <= k <= out_size, in_size >= 1, out_size >= 1.
MulDivRem mul_div_has_rem(std::size_t k, std::size_t in_size, std::size_t out_size) noexcept {
    const std::size_t q_base = in_size / out_size;
    const std::size_t r_base = in_size % out_size;
    const std::size_t quot = k * q_base;

    if (k == 0 || r_base == 0) {
        return {quot, false};
    }
    if (k <= std::numeric_limits<std::size_t>::max() / r_base) {
        const std::size_t num = k * r_base;
        return {quot + num / out_size, (num % out_size) != 0};
    }

    // Portable overflow-free binary shift-add reduction modulo out_size (r_base < out_size).
    std::size_t q_rem = 0;
    std::size_t rem = 0;
    std::size_t add_q = 0;
    std::size_t add_r = r_base;
    std::size_t mult = k;
    while (mult > 0) {
        if ((mult & 1U) != 0U) {
            if (rem >= out_size - add_r) {
                rem -= (out_size - add_r);
                ++q_rem;
            } else {
                rem += add_r;
            }
            q_rem += add_q;
        }
        mult >>= 1U;
        if (mult > 0) {
            add_q <<= 1U;
            if (add_r >= out_size - add_r) {
                add_r -= (out_size - add_r);
                ++add_q;
            } else {
                add_r += add_r;
            }
        }
    }
    return {quot + q_rem, rem != 0};
}

std::vector<WindowBounds> build_adaptive_bounds(std::size_t in_size, std::size_t out_size) {
    std::vector<WindowBounds> bounds(out_size);
    for (std::size_t o = 0; o < out_size; ++o) {
        const MulDivRem start_res = mul_div_has_rem(o, in_size, out_size);
        const MulDivRem end_res = mul_div_has_rem(o + 1, in_size, out_size);
        bounds[o] = {start_res.quot, end_res.quot + (end_res.has_rem ? 1U : 0U)};
    }
    return bounds;
}

}  // namespace

MaxPool2D::MaxPool2D(Size2D kernel_size, std::optional<Size2D> stride, Size2D padding)
    : kernel_size_(kernel_size), stride_(stride.value_or(kernel_size)), padding_(padding) {
    validate_pool_config(kernel_size_, stride_, padding_, "MaxPool2D");
}

Tensor MaxPool2D::forward(const Tensor& input) {
    validate_nchw_input(input, "MaxPool2D");

    const std::size_t batch = input.dim(0);
    const std::size_t channels = input.dim(1);
    const std::size_t h = input.dim(2);
    const std::size_t w = input.dim(3);

    const std::size_t k_h = static_cast<std::size_t>(kernel_size_.h);
    const std::size_t k_w = static_cast<std::size_t>(kernel_size_.w);
    const std::size_t s_h = static_cast<std::size_t>(stride_.h);
    const std::size_t s_w = static_cast<std::size_t>(stride_.w);
    const std::size_t p_h = static_cast<std::size_t>(padding_.h);
    const std::size_t p_w = static_cast<std::size_t>(padding_.w);

    const std::size_t out_h = compute_pool_output_dim(h, k_h, s_h, p_h, "MaxPool2D");
    const std::size_t out_w = compute_pool_output_dim(w, k_w, s_w, p_w, "MaxPool2D");
    const TensorShape out_shape({batch, channels, out_h, out_w});

    const std::size_t planes = batch * channels;
    const std::size_t hw = h * w;
    const std::size_t out_hw = out_h * out_w;

    const bool grad_enabled = is_grad_enabled();
    if (grad_enabled && hw > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("MaxPool2D::forward spatial plane H * W exceeds INT32_MAX");
    }

    const Tensor input_c = input.contiguous();
    Tensor output(out_shape);
    std::int32_t* idx_ptr = nullptr;
    if (grad_enabled) {
        argmax_indices_.resize_in_place(out_shape);
        idx_ptr = argmax_indices_.data();
    }

    const float* in_ptr = input_c.data();
    float* out_ptr = output.data();
    const std::ptrdiff_t num_planes = static_cast<std::ptrdiff_t>(planes);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
        const std::size_t p = static_cast<std::size_t>(plane);
        const float* in_plane = in_ptr + p * hw;
        float* out_plane = out_ptr + p * out_hw;
        std::int32_t* idx_plane = (idx_ptr != nullptr) ? (idx_ptr + p * out_hw) : nullptr;

        for (std::size_t oh = 0; oh < out_h; ++oh) {
            const WindowBounds hb = compute_pool_window(oh, h, k_h, s_h, p_h);
            const std::size_t out_row = oh * out_w;
            for (std::size_t ow = 0; ow < out_w; ++ow) {
                const WindowBounds wb = compute_pool_window(ow, w, k_w, s_w, p_w);
                std::size_t best_idx = hb.start * w + wb.start;
                float best_val = in_plane[best_idx];

                for (std::size_t ih = hb.start; ih < hb.end; ++ih) {
                    const std::size_t row_offset = ih * w;
                    const std::size_t iw_begin = (ih == hb.start) ? (wb.start + 1) : wb.start;
                    for (std::size_t iw = iw_begin; iw < wb.end; ++iw) {
                        const float val = in_plane[row_offset + iw];
                        if (val > best_val) {
                            best_val = val;
                            best_idx = row_offset + iw;
                        }
                    }
                }

                const std::size_t out_idx = out_row + ow;
                out_plane[out_idx] = best_val;
                if (idx_plane != nullptr) {
                    idx_plane[out_idx] = static_cast<std::int32_t>(best_idx);
                }
            }
        }
    }

    if (grad_enabled) {
        cached_input_shape_ = input_c.shape();
        cached_output_shape_ = out_shape;
    }
    return output;
}

Tensor MaxPool2D::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_shape_, grad_output, "MaxPool2D");
    if (cached_input_shape_.empty() || argmax_indices_.shape() != cached_output_shape_) {
        throw std::logic_error("MaxPool2D::backward cache invariant violated");
    }

    const Tensor dy_c = grad_output.contiguous();
    Tensor grad_input(cached_input_shape_);

    const std::size_t planes = cached_input_shape_[0] * cached_input_shape_[1];
    const std::size_t hw = cached_input_shape_[2] * cached_input_shape_[3];
    const std::size_t out_hw = cached_output_shape_[2] * cached_output_shape_[3];

    const float* dy_ptr = dy_c.data();
    const std::int32_t* idx_ptr = argmax_indices_.data();
    float* dx_ptr = grad_input.data();
    const std::ptrdiff_t num_planes = static_cast<std::ptrdiff_t>(planes);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
        const std::size_t p = static_cast<std::size_t>(plane);
        const float* dy_plane = dy_ptr + p * out_hw;
        const std::int32_t* idx_plane = idx_ptr + p * out_hw;
        float* dx_plane = dx_ptr + p * hw;

        for (std::size_t i = 0; i < out_hw; ++i) {
            dx_plane[static_cast<std::size_t>(idx_plane[i])] += dy_plane[i];
        }
    }

    return grad_input;
}

Size2D MaxPool2D::kernel_size() const noexcept {
    return kernel_size_;
}

Size2D MaxPool2D::stride() const noexcept {
    return stride_;
}

Size2D MaxPool2D::padding() const noexcept {
    return padding_;
}

AvgPool2D::AvgPool2D(Size2D kernel_size,
                     std::optional<Size2D> stride,
                     Size2D padding,
                     bool count_include_pad)
    : kernel_size_(kernel_size),
      stride_(stride.value_or(kernel_size)),
      padding_(padding),
      count_include_pad_(count_include_pad) {
    validate_pool_config(kernel_size_, stride_, padding_, "AvgPool2D");
}

Tensor AvgPool2D::forward(const Tensor& input) {
    validate_nchw_input(input, "AvgPool2D");

    const std::size_t batch = input.dim(0);
    const std::size_t channels = input.dim(1);
    const std::size_t h = input.dim(2);
    const std::size_t w = input.dim(3);

    const std::size_t k_h = static_cast<std::size_t>(kernel_size_.h);
    const std::size_t k_w = static_cast<std::size_t>(kernel_size_.w);
    const std::size_t s_h = static_cast<std::size_t>(stride_.h);
    const std::size_t s_w = static_cast<std::size_t>(stride_.w);
    const std::size_t p_h = static_cast<std::size_t>(padding_.h);
    const std::size_t p_w = static_cast<std::size_t>(padding_.w);

    const std::size_t out_h = compute_pool_output_dim(h, k_h, s_h, p_h, "AvgPool2D");
    const std::size_t out_w = compute_pool_output_dim(w, k_w, s_w, p_w, "AvgPool2D");
    const TensorShape out_shape({batch, channels, out_h, out_w});

    const Tensor input_c = input.contiguous();
    Tensor output(out_shape);

    const std::size_t planes = batch * channels;
    const std::size_t hw = h * w;
    const std::size_t out_hw = out_h * out_w;
    const double fixed_divisor = static_cast<double>(k_h) * static_cast<double>(k_w);

    const float* in_ptr = input_c.data();
    float* out_ptr = output.data();
    const std::ptrdiff_t num_planes = static_cast<std::ptrdiff_t>(planes);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
        const std::size_t p = static_cast<std::size_t>(plane);
        const float* in_plane = in_ptr + p * hw;
        float* out_plane = out_ptr + p * out_hw;

        for (std::size_t oh = 0; oh < out_h; ++oh) {
            const WindowBounds hb = compute_pool_window(oh, h, k_h, s_h, p_h);
            const std::size_t out_row = oh * out_w;
            for (std::size_t ow = 0; ow < out_w; ++ow) {
                const WindowBounds wb = compute_pool_window(ow, w, k_w, s_w, p_w);
                double sum = 0.0;
                for (std::size_t ih = hb.start; ih < hb.end; ++ih) {
                    const std::size_t row_offset = ih * w;
                    for (std::size_t iw = wb.start; iw < wb.end; ++iw) {
                        sum += static_cast<double>(in_plane[row_offset + iw]);
                    }
                }
                const double divisor =
                    count_include_pad_
                        ? fixed_divisor
                        : static_cast<double>((hb.end - hb.start) * (wb.end - wb.start));
                out_plane[out_row + ow] = static_cast<float>(sum / divisor);
            }
        }
    }

    if (is_grad_enabled()) {
        cached_input_shape_ = input_c.shape();
        cached_output_shape_ = out_shape;
    }
    return output;
}

Tensor AvgPool2D::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_shape_, grad_output, "AvgPool2D");
    if (cached_input_shape_.empty()) {
        throw std::logic_error("AvgPool2D::backward cache invariant violated");
    }

    const Tensor dy_c = grad_output.contiguous();
    Tensor grad_input(cached_input_shape_);

    const std::size_t planes = cached_input_shape_[0] * cached_input_shape_[1];
    const std::size_t h = cached_input_shape_[2];
    const std::size_t w = cached_input_shape_[3];
    const std::size_t out_h = cached_output_shape_[2];
    const std::size_t out_w = cached_output_shape_[3];
    const std::size_t hw = h * w;
    const std::size_t out_hw = out_h * out_w;

    const std::size_t k_h = static_cast<std::size_t>(kernel_size_.h);
    const std::size_t k_w = static_cast<std::size_t>(kernel_size_.w);
    const std::size_t s_h = static_cast<std::size_t>(stride_.h);
    const std::size_t s_w = static_cast<std::size_t>(stride_.w);
    const std::size_t p_h = static_cast<std::size_t>(padding_.h);
    const std::size_t p_w = static_cast<std::size_t>(padding_.w);
    const double fixed_divisor = static_cast<double>(k_h) * static_cast<double>(k_w);

    const float* dy_ptr = dy_c.data();
    float* dx_ptr = grad_input.data();
    const std::ptrdiff_t num_planes = static_cast<std::ptrdiff_t>(planes);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
        const std::size_t p = static_cast<std::size_t>(plane);
        const float* dy_plane = dy_ptr + p * out_hw;
        float* dx_plane = dx_ptr + p * hw;

        for (std::size_t oh = 0; oh < out_h; ++oh) {
            const WindowBounds hb = compute_pool_window(oh, h, k_h, s_h, p_h);
            const std::size_t out_row = oh * out_w;
            for (std::size_t ow = 0; ow < out_w; ++ow) {
                const WindowBounds wb = compute_pool_window(ow, w, k_w, s_w, p_w);
                const double divisor =
                    count_include_pad_
                        ? fixed_divisor
                        : static_cast<double>((hb.end - hb.start) * (wb.end - wb.start));
                const float scaled =
                    static_cast<float>(static_cast<double>(dy_plane[out_row + ow]) / divisor);

                for (std::size_t ih = hb.start; ih < hb.end; ++ih) {
                    const std::size_t row_offset = ih * w;
                    for (std::size_t iw = wb.start; iw < wb.end; ++iw) {
                        dx_plane[row_offset + iw] += scaled;
                    }
                }
            }
        }
    }

    return grad_input;
}

Size2D AvgPool2D::kernel_size() const noexcept {
    return kernel_size_;
}

Size2D AvgPool2D::stride() const noexcept {
    return stride_;
}

Size2D AvgPool2D::padding() const noexcept {
    return padding_;
}

bool AvgPool2D::count_include_pad() const noexcept {
    return count_include_pad_;
}

AdaptiveAvgPool2D::AdaptiveAvgPool2D(Size2D output_size) : output_size_(output_size) {
    detail::validate_positive_dims(output_size_.h,
                                   output_size_.w,
                                   "AdaptiveAvgPool2D output_size dimensions must be positive");
}

Tensor AdaptiveAvgPool2D::forward(const Tensor& input) {
    validate_nchw_input(input, "AdaptiveAvgPool2D");

    const std::size_t batch = input.dim(0);
    const std::size_t channels = input.dim(1);
    const std::size_t h = input.dim(2);
    const std::size_t w = input.dim(3);
    const std::size_t out_h = static_cast<std::size_t>(output_size_.h);
    const std::size_t out_w = static_cast<std::size_t>(output_size_.w);
    const TensorShape out_shape({batch, channels, out_h, out_w});

    const Tensor input_c = input.contiguous();
    Tensor output(out_shape);

    const std::size_t planes = batch * channels;
    const std::size_t hw = h * w;
    const std::size_t out_hw = out_h * out_w;

    const float* in_ptr = input_c.data();
    float* out_ptr = output.data();
    const std::ptrdiff_t num_planes = static_cast<std::ptrdiff_t>(planes);

    if (out_h == 1 && out_w == 1) {
        const Eigen::Index plane_elems = static_cast<Eigen::Index>(hw);
        const double denom = static_cast<double>(hw);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
            const std::size_t p = static_cast<std::size_t>(plane);
            const Eigen::Map<const Eigen::ArrayXf> plane_arr(in_ptr + p * hw, plane_elems);
            out_ptr[p] = static_cast<float>(plane_arr.cast<double>().sum() / denom);
        }
    } else {
        const std::vector<WindowBounds> h_bounds = build_adaptive_bounds(h, out_h);
        const std::vector<WindowBounds> w_bounds = build_adaptive_bounds(w, out_w);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
            const std::size_t p = static_cast<std::size_t>(plane);
            const float* in_plane = in_ptr + p * hw;
            float* out_plane = out_ptr + p * out_hw;

            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const WindowBounds hb = h_bounds[oh];
                const std::size_t out_row = oh * out_w;
                const double bin_h = static_cast<double>(hb.end - hb.start);
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const WindowBounds wb = w_bounds[ow];
                    double sum = 0.0;
                    for (std::size_t ih = hb.start; ih < hb.end; ++ih) {
                        const std::size_t row_offset = ih * w;
                        for (std::size_t iw = wb.start; iw < wb.end; ++iw) {
                            sum += static_cast<double>(in_plane[row_offset + iw]);
                        }
                    }
                    const double divisor = bin_h * static_cast<double>(wb.end - wb.start);
                    out_plane[out_row + ow] = static_cast<float>(sum / divisor);
                }
            }
        }
    }

    if (is_grad_enabled()) {
        cached_input_shape_ = input_c.shape();
        cached_output_shape_ = out_shape;
    }
    return output;
}

Tensor AdaptiveAvgPool2D::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_shape_, grad_output, "AdaptiveAvgPool2D");
    if (cached_input_shape_.empty()) {
        throw std::logic_error("AdaptiveAvgPool2D::backward cache invariant violated");
    }

    const Tensor dy_c = grad_output.contiguous();
    Tensor grad_input(cached_input_shape_);

    const std::size_t planes = cached_input_shape_[0] * cached_input_shape_[1];
    const std::size_t h = cached_input_shape_[2];
    const std::size_t w = cached_input_shape_[3];
    const std::size_t out_h = cached_output_shape_[2];
    const std::size_t out_w = cached_output_shape_[3];
    const std::size_t hw = h * w;
    const std::size_t out_hw = out_h * out_w;

    const float* dy_ptr = dy_c.data();
    float* dx_ptr = grad_input.data();
    const std::ptrdiff_t num_planes = static_cast<std::ptrdiff_t>(planes);

    if (out_h == 1 && out_w == 1) {
        const double denom = static_cast<double>(hw);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
            const std::size_t p = static_cast<std::size_t>(plane);
            const float val = static_cast<float>(static_cast<double>(dy_ptr[p]) / denom);
            std::fill_n(dx_ptr + p * hw, hw, val);
        }
    } else {
        const std::vector<WindowBounds> h_bounds = build_adaptive_bounds(h, out_h);
        const std::vector<WindowBounds> w_bounds = build_adaptive_bounds(w, out_w);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t plane = 0; plane < num_planes; ++plane) {
            const std::size_t p = static_cast<std::size_t>(plane);
            const float* dy_plane = dy_ptr + p * out_hw;
            float* dx_plane = dx_ptr + p * hw;

            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const WindowBounds hb = h_bounds[oh];
                const std::size_t out_row = oh * out_w;
                const double bin_h = static_cast<double>(hb.end - hb.start);
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const WindowBounds wb = w_bounds[ow];
                    const double divisor = bin_h * static_cast<double>(wb.end - wb.start);
                    const float scaled =
                        static_cast<float>(static_cast<double>(dy_plane[out_row + ow]) / divisor);

                    for (std::size_t ih = hb.start; ih < hb.end; ++ih) {
                        const std::size_t row_offset = ih * w;
                        for (std::size_t iw = wb.start; iw < wb.end; ++iw) {
                            dx_plane[row_offset + iw] += scaled;
                        }
                    }
                }
            }
        }
    }

    return grad_input;
}

Size2D AdaptiveAvgPool2D::output_size() const noexcept {
    return output_size_;
}

Tensor Flatten::forward(const Tensor& input) {
    detail::validate_forward_input(input, 2, "Flatten");

    const std::size_t batch = input.dim(0);
    std::size_t flat_dim = 1;
    for (std::size_t axis = 1; axis < input.rank(); ++axis) {
        flat_dim *= input.dim(axis);
    }
    const TensorShape out_shape({batch, flat_dim});
    Tensor output = input.reshape(out_shape);

    if (is_grad_enabled()) {
        cached_input_shape_ = input.shape();
        cached_output_shape_ = out_shape;
    }
    return output;
}

Tensor Flatten::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_shape_, grad_output, "Flatten");
    if (cached_input_shape_.empty()) {
        throw std::logic_error("Flatten::backward cache invariant violated");
    }
    return grad_output.reshape(cached_input_shape_);
}

}  // namespace ai
