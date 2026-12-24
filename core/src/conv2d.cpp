#include "ai/conv2d.hpp"
#include "validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ai {

namespace {

struct Conv2DGeometry {
    Eigen::Index batch{0};
    Eigen::Index in_c{0};
    Eigen::Index out_c{0};
    Eigen::Index h_in{0};
    Eigen::Index w_in{0};
    Eigen::Index k_h{0};
    Eigen::Index k_w{0};
    Eigen::Index h_out{0};
    Eigen::Index w_out{0};
    Eigen::Index k_dim{0};
    Eigen::Index s_in{0};
    Eigen::Index s_out{0};
    std::size_t in_sample_size{0};
    std::size_t out_sample_size{0};
    std::size_t col_plane_size{0};
};

Eigen::Index checked_mul_index(Eigen::Index a, Eigen::Index b, const char* msg) {
    if (a <= 0 || b <= 0) {
        throw std::invalid_argument(msg);
    }
    constexpr Eigen::Index kMaxIndex = std::numeric_limits<Eigen::Index>::max();
    if (a > kMaxIndex / b) {
        throw std::invalid_argument(msg);
    }
    return a * b;
}

Eigen::Index checked_add_nonneg(Eigen::Index a, Eigen::Index b, const char* msg) {
    constexpr Eigen::Index kMaxIndex = std::numeric_limits<Eigen::Index>::max();
    if (a < 0 || b < 0 || a > kMaxIndex - b) {
        throw std::invalid_argument(msg);
    }
    return a + b;
}

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* msg) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::invalid_argument(msg);
    }
    return a * b;
}

Eigen::Index to_index(std::size_t value, const char* msg) {
    if (value > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())) {
        throw std::invalid_argument(msg);
    }
    return static_cast<Eigen::Index>(value);
}

Size2D require_positive_size2d(Size2D size, const char* msg) {
    if (size.h <= 0 || size.w <= 0) {
        throw std::invalid_argument(msg);
    }
    return size;
}

Size2D require_nonneg_size2d(Size2D size, const char* msg) {
    if (size.h < 0 || size.w < 0) {
        throw std::invalid_argument(msg);
    }
    return size;
}

void validate_conv_hyperparams(Size2D stride, Size2D padding, Size2D dilation, const char* caller) {
    if (stride.h <= 0 || stride.w <= 0) {
        throw std::invalid_argument(std::string(caller) + " stride dimensions must be positive");
    }
    if (padding.h < 0 || padding.w < 0) {
        throw std::invalid_argument(std::string(caller) +
                                    " padding dimensions must be non-negative");
    }
    if (dilation.h <= 0 || dilation.w <= 0) {
        throw std::invalid_argument(std::string(caller) + " dilation dimensions must be positive");
    }
}

Eigen::Index compute_effective_kernel(Eigen::Index kernel, Eigen::Index dilation, const char* msg) {
    if (kernel <= 0 || dilation <= 0) {
        throw std::invalid_argument(msg);
    }
    if (kernel == 1) {
        return 1;
    }
    const Eigen::Index span = checked_mul_index(dilation, kernel - 1, msg);
    return checked_add_nonneg(span, 1, msg);
}

Eigen::Index compute_output_extent(Eigen::Index in_dim,
                                   Eigen::Index kernel,
                                   Eigen::Index stride,
                                   Eigen::Index padding,
                                   Eigen::Index dilation,
                                   const char* caller) {
    const std::string prefix(caller);
    const char* overflow_msg = "Conv2D spatial dimension calculation overflow";
    const Eigen::Index k_eff = compute_effective_kernel(kernel, dilation, overflow_msg);
    const Eigen::Index two_pad = checked_add_nonneg(padding, padding, overflow_msg);
    const Eigen::Index padded = checked_add_nonneg(in_dim, two_pad, overflow_msg);
    if (padded < k_eff) {
        throw std::invalid_argument(prefix +
                                    " padded input extent is smaller than effective kernel");
    }
    const Eigen::Index quot = (padded - k_eff) / stride;
    return checked_add_nonneg(quot, 1, overflow_msg);
}

TensorShape make_weight_shape(Eigen::Index out_channels,
                              Eigen::Index in_channels,
                              Size2D kernel_size) {
    const Eigen::Index kernel_area =
        checked_mul_index(kernel_size.h, kernel_size.w, "Conv2D kernel area overflow");
    const Eigen::Index fan_in =
        checked_mul_index(in_channels, kernel_area, "Conv2D fan_in overflow");
    static_cast<void>(checked_mul_index(out_channels, kernel_area, "Conv2D fan_out overflow"));
    static_cast<void>(checked_mul_index(out_channels, fan_in, "Conv2D weight size overflow"));
    return TensorShape({static_cast<std::size_t>(out_channels),
                        static_cast<std::size_t>(in_channels),
                        static_cast<std::size_t>(kernel_size.h),
                        static_cast<std::size_t>(kernel_size.w)});
}

float compute_init_stddev(InitStrategy strategy, Eigen::Index fan_in, Eigen::Index fan_out) {
    switch (strategy) {
        case InitStrategy::He:
            return static_cast<float>(std::sqrt(2.0 / static_cast<double>(fan_in)));
        case InitStrategy::Xavier: {
            const Eigen::Index fan_sum =
                checked_add_nonneg(fan_in, fan_out, "Conv2D Xavier fan_in + fan_out overflow");
            return static_cast<float>(std::sqrt(2.0 / static_cast<double>(fan_sum)));
        }
    }
    throw std::invalid_argument("Unsupported InitStrategy value");
}

Conv2DGeometry compute_geometry_from_shapes(const TensorShape& input_shape,
                                            const TensorShape& weight_shape,
                                            Size2D stride,
                                            Size2D padding,
                                            Size2D dilation,
                                            const char* caller) {
    if (input_shape.empty() || input_shape.rank() != 4) {
        throw std::invalid_argument(std::string(caller) +
                                    " input must be a non-empty rank-4 tensor");
    }
    if (weight_shape.empty() || weight_shape.rank() != 4) {
        throw std::invalid_argument(std::string(caller) +
                                    " weight must be a non-empty rank-4 tensor");
    }
    validate_conv_hyperparams(stride, padding, dilation, caller);

    const char* idx_msg = "Conv2D tensor dimension exceeds Eigen::Index range";
    Conv2DGeometry g;
    g.batch = to_index(input_shape[0], idx_msg);
    g.in_c = to_index(input_shape[1], idx_msg);
    g.h_in = to_index(input_shape[2], idx_msg);
    g.w_in = to_index(input_shape[3], idx_msg);
    g.out_c = to_index(weight_shape[0], idx_msg);
    const Eigen::Index weight_in_c = to_index(weight_shape[1], idx_msg);
    g.k_h = to_index(weight_shape[2], idx_msg);
    g.k_w = to_index(weight_shape[3], idx_msg);

    if (g.in_c != weight_in_c) {
        throw std::invalid_argument(std::string(caller) +
                                    " input channel dimension must match weight in_channels");
    }

    g.h_out = compute_output_extent(g.h_in, g.k_h, stride.h, padding.h, dilation.h, caller);
    g.w_out = compute_output_extent(g.w_in, g.k_w, stride.w, padding.w, dilation.w, caller);

    const Eigen::Index kernel_area = checked_mul_index(g.k_h, g.k_w, "Conv2D kernel area overflow");
    g.k_dim = checked_mul_index(g.in_c, kernel_area, "Conv2D im2col K dimension overflow");
    g.s_in = checked_mul_index(g.h_in, g.w_in, "Conv2D input spatial size overflow");
    g.s_out = checked_mul_index(g.h_out, g.w_out, "Conv2D output spatial size overflow");

    g.in_sample_size = checked_mul_size(static_cast<std::size_t>(g.in_c),
                                        static_cast<std::size_t>(g.s_in),
                                        "Conv2D input sample size overflow");
    g.out_sample_size = checked_mul_size(static_cast<std::size_t>(g.out_c),
                                         static_cast<std::size_t>(g.s_out),
                                         "Conv2D output sample size overflow");
    g.col_plane_size = checked_mul_size(static_cast<std::size_t>(g.k_dim),
                                        static_cast<std::size_t>(g.s_out),
                                        "Conv2D im2col workspace size overflow");

    // Verify full tensor element counts fit cleanly in std::size_t.
    static_cast<void>(checked_mul_size(
        static_cast<std::size_t>(g.batch), g.in_sample_size, "Conv2D input tensor size overflow"));
    static_cast<void>(checked_mul_size(static_cast<std::size_t>(g.batch),
                                       g.out_sample_size,
                                       "Conv2D output tensor size overflow"));
    static_cast<void>(checked_mul_index(g.out_c, g.k_dim, "Conv2D weight matrix size overflow"));
    return g;
}

TensorShape make_output_shape(const Conv2DGeometry& g) {
    return TensorShape({static_cast<std::size_t>(g.batch),
                        static_cast<std::size_t>(g.out_c),
                        static_cast<std::size_t>(g.h_out),
                        static_cast<std::size_t>(g.w_out)});
}

void validate_bias_tensor(const Tensor* bias, Eigen::Index out_c, const char* caller) {
    if (bias == nullptr) {
        return;
    }
    if (bias->empty() || bias->rank() != 1 || bias->dim(0) != static_cast<std::size_t>(out_c)) {
        throw std::invalid_argument(std::string(caller) +
                                    " bias tensor must be non-empty 1D with length out_channels");
    }
}

int compute_num_threads(Eigen::Index batch) noexcept {
#ifdef _OPENMP
    if (batch > 1) {
        const int max_threads = omp_get_max_threads();
        const Eigen::Index capped = static_cast<Eigen::Index>(max_threads > 0 ? max_threads : 1);
        return static_cast<int>(std::min<Eigen::Index>(batch, capped));
    }
#else
    static_cast<void>(batch);
#endif
    return 1;
}

int current_thread_id() noexcept {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

template <typename T>
std::size_t align_to_cache_line(std::size_t count) {
    constexpr std::size_t kElemsPerLine = kTensorAlignment / sizeof(T);
    const std::size_t rem = count % kElemsPerLine;
    if (rem == 0) {
        return count;
    }
    const std::size_t pad = kElemsPerLine - rem;
    if (count > std::numeric_limits<std::size_t>::max() - pad) {
        throw std::invalid_argument("Conv2D workspace size overflow");
    }
    return count + pad;
}

void ensure_workspace_capacity(Tensor& workspace, std::size_t needed) {
    if (!workspace.is_contiguous() || workspace.storage_offset() != 0 ||
        workspace.numel() < needed) {
        workspace.resize_in_place(TensorShape({needed}));
    }
}

struct PreparedGradBuffers {
    float* dw_base{nullptr};
    std::size_t dw_stride{0};
    double* db_base{nullptr};
    std::size_t db_stride{0};
};

PreparedGradBuffers prepare_backward_grad_workspace(detail::Conv2DBackwardWorkspace& grad_ws,
                                                    int num_threads,
                                                    Eigen::Index out_c,
                                                    Eigen::Index k_dim,
                                                    bool has_bias_grad) {
    const std::size_t threads_u = static_cast<std::size_t>(num_threads);
    const std::size_t out_c_u = static_cast<std::size_t>(out_c);
    PreparedGradBuffers bufs;

    if (num_threads > 1) {
        const std::size_t dw_plane =
            checked_mul_size(out_c_u, static_cast<std::size_t>(k_dim), "Conv2D dW size overflow");
        bufs.dw_stride = align_to_cache_line<float>(dw_plane);
        const std::size_t total_dw =
            checked_mul_size(threads_u, bufs.dw_stride, "Conv2D dW workspace size overflow");
        ensure_workspace_capacity(grad_ws.dw_scratch, total_dw);
        bufs.dw_base = grad_ws.dw_scratch.data();
        std::fill_n(bufs.dw_base, total_dw, 0.0f);
    }

    if (has_bias_grad) {
        bufs.db_stride = (num_threads > 1) ? align_to_cache_line<double>(out_c_u) : out_c_u;
        const std::size_t total_db =
            checked_mul_size(threads_u, bufs.db_stride, "Conv2D db workspace size overflow");
        if (grad_ws.db_scratch.size() < total_db) {
            grad_ws.db_scratch.resize(total_db);
        }
        bufs.db_base = grad_ws.db_scratch.data();
        std::fill_n(bufs.db_base, total_db, 0.0);
    }

    return bufs;
}

void im2col_sample(const float* x_sample,
                   const Conv2DGeometry& g,
                   Size2D stride,
                   Size2D padding,
                   Size2D dilation,
                   float* col_out) noexcept {
    const std::size_t s_in_u = static_cast<std::size_t>(g.s_in);
    const std::size_t s_out_u = static_cast<std::size_t>(g.s_out);

    float* col_row = col_out;
    for (Eigen::Index c = 0; c < g.in_c; ++c) {
        const float* x_channel = x_sample + static_cast<std::size_t>(c) * s_in_u;
        for (Eigen::Index kh = 0; kh < g.k_h; ++kh) {
            const Eigen::Index ih_base = kh * dilation.h - padding.h;
            for (Eigen::Index kw = 0; kw < g.k_w; ++kw) {
                const Eigen::Index iw_base = kw * dilation.w - padding.w;
                for (Eigen::Index oh = 0; oh < g.h_out; ++oh) {
                    const Eigen::Index ih = oh * stride.h + ih_base;
                    float* dst_row = col_row + static_cast<std::size_t>(oh * g.w_out);
                    if (ih < 0 || ih >= g.h_in) {
                        std::fill_n(dst_row, static_cast<std::size_t>(g.w_out), 0.0f);
                        continue;
                    }
                    const float* src_row = x_channel + static_cast<std::size_t>(ih * g.w_in);
                    if (stride.w == 1) {
                        const Eigen::Index ow_start =
                            std::clamp<Eigen::Index>(-iw_base, 0, g.w_out);
                        const Eigen::Index ow_end =
                            std::clamp<Eigen::Index>(g.w_in - iw_base, 0, g.w_out);
                        if (ow_start >= ow_end) {
                            std::fill_n(dst_row, static_cast<std::size_t>(g.w_out), 0.0f);
                            continue;
                        }
                        if (ow_start > 0) {
                            std::fill_n(dst_row, static_cast<std::size_t>(ow_start), 0.0f);
                        }
                        const std::size_t copy_len = static_cast<std::size_t>(ow_end - ow_start);
                        std::memcpy(dst_row + static_cast<std::size_t>(ow_start),
                                    src_row + static_cast<std::size_t>(ow_start + iw_base),
                                    copy_len * sizeof(float));
                        if (ow_end < g.w_out) {
                            std::fill_n(dst_row + static_cast<std::size_t>(ow_end),
                                        static_cast<std::size_t>(g.w_out - ow_end),
                                        0.0f);
                        }
                    } else {
                        for (Eigen::Index ow = 0; ow < g.w_out; ++ow) {
                            const Eigen::Index iw = ow * stride.w + iw_base;
                            dst_row[ow] = (iw >= 0 && iw < g.w_in) ? src_row[iw] : 0.0f;
                        }
                    }
                }
                col_row += s_out_u;
            }
        }
    }
}

void col2im_sample(const float* col_in,
                   const Conv2DGeometry& g,
                   Size2D stride,
                   Size2D padding,
                   Size2D dilation,
                   float* dx_sample) noexcept {
    const std::size_t s_in_u = static_cast<std::size_t>(g.s_in);
    const std::size_t s_out_u = static_cast<std::size_t>(g.s_out);

    const float* col_row = col_in;
    for (Eigen::Index c = 0; c < g.in_c; ++c) {
        float* dx_channel = dx_sample + static_cast<std::size_t>(c) * s_in_u;
        for (Eigen::Index kh = 0; kh < g.k_h; ++kh) {
            const Eigen::Index ih_base = kh * dilation.h - padding.h;
            for (Eigen::Index kw = 0; kw < g.k_w; ++kw) {
                const Eigen::Index iw_base = kw * dilation.w - padding.w;
                for (Eigen::Index oh = 0; oh < g.h_out; ++oh) {
                    const Eigen::Index ih = oh * stride.h + ih_base;
                    if (ih < 0 || ih >= g.h_in) {
                        continue;
                    }
                    float* dst_row = dx_channel + static_cast<std::size_t>(ih * g.w_in);
                    const float* src_row = col_row + static_cast<std::size_t>(oh * g.w_out);
                    if (stride.w == 1) {
                        const Eigen::Index ow_start =
                            std::clamp<Eigen::Index>(-iw_base, 0, g.w_out);
                        const Eigen::Index ow_end =
                            std::clamp<Eigen::Index>(g.w_in - iw_base, 0, g.w_out);
                        if (ow_start < ow_end) {
                            const Eigen::Index len = ow_end - ow_start;
                            Eigen::Map<Eigen::RowVectorXf> dst_vec(
                                dst_row + static_cast<std::size_t>(ow_start + iw_base), len);
                            const Eigen::Map<const Eigen::RowVectorXf> src_vec(
                                src_row + static_cast<std::size_t>(ow_start), len);
                            dst_vec += src_vec;
                        }
                    } else {
                        for (Eigen::Index ow = 0; ow < g.w_out; ++ow) {
                            const Eigen::Index iw = ow * stride.w + iw_base;
                            if (iw >= 0 && iw < g.w_in) {
                                dst_row[iw] += src_row[ow];
                            }
                        }
                    }
                }
                col_row += s_out_u;
            }
        }
    }
}

void reduce_thread_grads(int num_threads,
                         Eigen::Index out_c,
                         Eigen::Index k_dim,
                         const PreparedGradBuffers& grad_bufs,
                         Tensor& weight_grad,
                         Tensor* bias_grad) {
    if (num_threads > 1) {
        Eigen::Map<RowMajorMatrixXf> dw_total(weight_grad.data(), out_c, k_dim);
        for (int t = 0; t < num_threads; ++t) {
            const Eigen::Map<const RowMajorMatrixXf> dw_part(
                grad_bufs.dw_base + static_cast<std::size_t>(t) * grad_bufs.dw_stride,
                out_c,
                k_dim);
            dw_total.noalias() += dw_part;
        }
    }
    if (bias_grad != nullptr) {
        float* db_out = bias_grad->data();
        const std::size_t out_c_u = static_cast<std::size_t>(out_c);
        for (std::size_t c = 0; c < out_c_u; ++c) {
            double total = 0.0;
            for (int t = 0; t < num_threads; ++t) {
                total += grad_bufs.db_base[static_cast<std::size_t>(t) * grad_bufs.db_stride + c];
            }
            db_out[c] += static_cast<float>(total);
        }
    }
}

Tensor conv2d_forward_1x1(const Tensor& input,
                          const Tensor& weight,
                          const Tensor* bias,
                          const Conv2DGeometry& g) {
    const Tensor x_c = input.contiguous();
    const Tensor w_c = weight.contiguous();
    const Tensor b_c = (bias != nullptr) ? bias->contiguous() : Tensor{};
    const float* b_ptr = (bias != nullptr) ? b_c.data() : nullptr;

    // Eigen's .noalias() GEMM overwrites the entire output slice before reading.
    Tensor output = Tensor::uninitialized(make_output_shape(g));
    const Eigen::Map<const RowMajorMatrixXf> w_mat(w_c.data(), g.out_c, g.in_c);

#ifdef _OPENMP
    const int num_threads = compute_num_threads(g.batch);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b = 0; b < g.batch; ++b) {
        const Eigen::Map<const RowMajorMatrixXf> x_mat(
            x_c.data() + static_cast<std::size_t>(b) * g.in_sample_size, g.in_c, g.s_in);
        Eigen::Map<RowMajorMatrixXf> out_mat(
            output.data() + static_cast<std::size_t>(b) * g.out_sample_size, g.out_c, g.s_out);
        out_mat.noalias() = w_mat * x_mat;
        if (b_ptr != nullptr) {
            const Eigen::Map<const Eigen::VectorXf> b_vec(b_ptr, g.out_c);
            out_mat.colwise() += b_vec;
        }
    }
    return output;
}

Tensor conv2d_backward_1x1(const Tensor& grad_output,
                           const Tensor& input,
                           const Tensor& weight,
                           Tensor& weight_grad,
                           Tensor* bias_grad,
                           const Conv2DGeometry& g,
                           detail::Conv2DBackwardWorkspace& grad_workspace) {
    const Tensor dy_c = grad_output.contiguous();
    const Tensor x_c = input.contiguous();
    const Tensor w_c = weight.contiguous();

    // Eigen's .noalias() GEMM overwrites the entire grad_input slice before reading.
    Tensor grad_input = Tensor::uninitialized(x_c.shape());
    const Eigen::Map<const RowMajorMatrixXf> w_mat(w_c.data(), g.out_c, g.in_c);
    const int num_threads = compute_num_threads(g.batch);
    const PreparedGradBuffers grad_bufs = prepare_backward_grad_workspace(
        grad_workspace, num_threads, g.out_c, g.in_c, bias_grad != nullptr);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b = 0; b < g.batch; ++b) {
        const std::size_t tid_u = static_cast<std::size_t>(current_thread_id());
        const Eigen::Map<const RowMajorMatrixXf> dy_mat(
            dy_c.data() + static_cast<std::size_t>(b) * g.out_sample_size, g.out_c, g.s_out);
        const Eigen::Map<const RowMajorMatrixXf> x_mat(
            x_c.data() + static_cast<std::size_t>(b) * g.in_sample_size, g.in_c, g.s_in);
        Eigen::Map<RowMajorMatrixXf> dx_mat(
            grad_input.data() + static_cast<std::size_t>(b) * g.in_sample_size, g.in_c, g.s_in);

        float* dw_ptr = (num_threads == 1) ? weight_grad.data()
                                           : (grad_bufs.dw_base + tid_u * grad_bufs.dw_stride);
        Eigen::Map<RowMajorMatrixXf> dw_mat(dw_ptr, g.out_c, g.in_c);
        dw_mat.noalias() += dy_mat * x_mat.transpose();

        if (bias_grad != nullptr) {
            double* db_ptr = grad_bufs.db_base + tid_u * grad_bufs.db_stride;
            for (Eigen::Index c = 0; c < g.out_c; ++c) {
                db_ptr[static_cast<std::size_t>(c)] += dy_mat.row(c).cast<double>().sum();
            }
        }

        dx_mat.noalias() = w_mat.transpose() * dy_mat;
    }

    reduce_thread_grads(num_threads, g.out_c, g.in_c, grad_bufs, weight_grad, bias_grad);
    return grad_input;
}

}  // namespace

namespace detail {

Tensor conv2d_forward_im2col(const Tensor& input,
                             const Tensor& weight,
                             const Tensor* bias,
                             Size2D stride,
                             Size2D padding,
                             Size2D dilation,
                             Tensor& workspace) {
    constexpr const char* kCaller = "conv2d_forward_im2col";
    const Conv2DGeometry g = compute_geometry_from_shapes(
        input.shape(), weight.shape(), stride, padding, dilation, kCaller);
    validate_bias_tensor(bias, g.out_c, kCaller);

    const int num_threads = compute_num_threads(g.batch);
    const std::size_t ws_stride =
        (num_threads > 1) ? align_to_cache_line<float>(g.col_plane_size) : g.col_plane_size;
    const std::size_t total_ws = checked_mul_size(
        static_cast<std::size_t>(num_threads), ws_stride, "Conv2D workspace size overflow");

    const Tensor x_c = input.contiguous();
    const Tensor w_c = weight.contiguous();
    const Tensor b_c = (bias != nullptr) ? bias->contiguous() : Tensor{};
    const float* b_ptr = (bias != nullptr) ? b_c.data() : nullptr;

    // Eigen's .noalias() GEMM overwrites the entire output slice before reading.
    Tensor output = Tensor::uninitialized(make_output_shape(g));
    ensure_workspace_capacity(workspace, total_ws);

    const Eigen::Map<const RowMajorMatrixXf> w_mat(w_c.data(), g.out_c, g.k_dim);
    float* ws_base = workspace.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b = 0; b < g.batch; ++b) {
        const std::size_t tid_u = static_cast<std::size_t>(current_thread_id());
        float* col_ptr = ws_base + tid_u * ws_stride;
        const float* x_b = x_c.data() + static_cast<std::size_t>(b) * g.in_sample_size;
        float* out_b = output.data() + static_cast<std::size_t>(b) * g.out_sample_size;

        im2col_sample(x_b, g, stride, padding, dilation, col_ptr);

        const Eigen::Map<const RowMajorMatrixXf> col_mat(col_ptr, g.k_dim, g.s_out);
        Eigen::Map<RowMajorMatrixXf> out_mat(out_b, g.out_c, g.s_out);
        out_mat.noalias() = w_mat * col_mat;
        if (b_ptr != nullptr) {
            const Eigen::Map<const Eigen::VectorXf> b_vec(b_ptr, g.out_c);
            out_mat.colwise() += b_vec;
        }
    }

    return output;
}

Tensor conv2d_backward_im2col(const Tensor& grad_output,
                              const Tensor& input,
                              const Tensor& weight,
                              Tensor& weight_grad,
                              Tensor* bias_grad,
                              Size2D stride,
                              Size2D padding,
                              Size2D dilation,
                              Tensor& workspace,
                              Conv2DBackwardWorkspace* grad_workspace) {
    constexpr const char* kCaller = "conv2d_backward_im2col";
    const Conv2DGeometry g = compute_geometry_from_shapes(
        input.shape(), weight.shape(), stride, padding, dilation, kCaller);

    const TensorShape expected_out_shape = make_output_shape(g);
    if (grad_output.empty() || grad_output.shape() != expected_out_shape) {
        throw std::invalid_argument(std::string(kCaller) +
                                    " grad_output shape does not match convolution output");
    }
    if (weight_grad.empty() || !weight_grad.is_contiguous() ||
        weight_grad.shape() != weight.shape()) {
        throw std::invalid_argument(std::string(kCaller) +
                                    " weight_grad must be contiguous and match weight shape");
    }
    if (bias_grad != nullptr) {
        validate_bias_tensor(bias_grad, g.out_c, kCaller);
        if (!bias_grad->is_contiguous()) {
            throw std::invalid_argument(std::string(kCaller) + " bias_grad must be contiguous");
        }
    }

    const int num_threads = compute_num_threads(g.batch);
    const std::size_t threads_u = static_cast<std::size_t>(num_threads);
    const std::size_t ws_stride =
        (num_threads > 1) ? align_to_cache_line<float>(g.col_plane_size) : g.col_plane_size;
    const std::size_t total_ws =
        checked_mul_size(threads_u, ws_stride, "Conv2D workspace size overflow");

    const Tensor dy_c = grad_output.contiguous();
    const Tensor x_c = input.contiguous();
    const Tensor w_c = weight.contiguous();

    // Must remain zero-initialized because col2im_sample accumulates via +=.
    Tensor grad_input(x_c.shape());
    Conv2DBackwardWorkspace local_grad_ws;
    Conv2DBackwardWorkspace& active_grad_ws =
        (grad_workspace != nullptr) ? *grad_workspace : local_grad_ws;
    const PreparedGradBuffers grad_bufs = prepare_backward_grad_workspace(
        active_grad_ws, num_threads, g.out_c, g.k_dim, bias_grad != nullptr);

    ensure_workspace_capacity(workspace, total_ws);

    const Eigen::Map<const RowMajorMatrixXf> w_mat(w_c.data(), g.out_c, g.k_dim);
    float* ws_base = workspace.data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b = 0; b < g.batch; ++b) {
        const std::size_t tid_u = static_cast<std::size_t>(current_thread_id());
        float* col_ptr = ws_base + tid_u * ws_stride;
        const float* x_b = x_c.data() + static_cast<std::size_t>(b) * g.in_sample_size;
        const float* dy_b = dy_c.data() + static_cast<std::size_t>(b) * g.out_sample_size;
        float* dx_b = grad_input.data() + static_cast<std::size_t>(b) * g.in_sample_size;

        im2col_sample(x_b, g, stride, padding, dilation, col_ptr);

        Eigen::Map<RowMajorMatrixXf> col_mat(col_ptr, g.k_dim, g.s_out);
        const Eigen::Map<const RowMajorMatrixXf> dy_mat(dy_b, g.out_c, g.s_out);

        float* dw_ptr = (num_threads == 1) ? weight_grad.data()
                                           : (grad_bufs.dw_base + tid_u * grad_bufs.dw_stride);
        Eigen::Map<RowMajorMatrixXf> dw_mat(dw_ptr, g.out_c, g.k_dim);
        dw_mat.noalias() += dy_mat * col_mat.transpose();

        if (bias_grad != nullptr) {
            double* db_ptr = grad_bufs.db_base + tid_u * grad_bufs.db_stride;
            for (Eigen::Index c = 0; c < g.out_c; ++c) {
                db_ptr[static_cast<std::size_t>(c)] += dy_mat.row(c).cast<double>().sum();
            }
        }

        col_mat.noalias() = w_mat.transpose() * dy_mat;
        col2im_sample(col_ptr, g, stride, padding, dilation, dx_b);
    }

    reduce_thread_grads(num_threads, g.out_c, g.k_dim, grad_bufs, weight_grad, bias_grad);
    return grad_input;
}

}  // namespace detail

Conv2D::Conv2D(Eigen::Index in_channels,
               Eigen::Index out_channels,
               Size2D kernel_size,
               InitStrategy init_strategy,
               std::uint32_t seed,
               const Conv2DOptions& options)
    : in_channels_(
          detail::require_positive_dim(in_channels, "Conv2D in_channels must be positive")),
      out_channels_(
          detail::require_positive_dim(out_channels, "Conv2D out_channels must be positive")),
      kernel_size_(require_positive_size2d(kernel_size, "Conv2D kernel_size must be positive")),
      stride_(require_positive_size2d(options.stride, "Conv2D stride must be positive")),
      padding_(require_nonneg_size2d(options.padding, "Conv2D padding must be non-negative")),
      dilation_(require_positive_size2d(options.dilation, "Conv2D dilation must be positive")),
      use_bias_(options.use_bias),
      is_1x1_fast_path_(kernel_size_ == Size2D{1, 1} && stride_ == Size2D{1, 1} &&
                        padding_ == Size2D{0, 0} && dilation_ == Size2D{1, 1}),
      weight_(make_weight_shape(out_channels_, in_channels_, kernel_size_)),
      bias_(use_bias_ ? Parameter(TensorShape({static_cast<std::size_t>(out_channels_)}))
                      : Parameter()) {
    const Eigen::Index kernel_area = kernel_size_.h * kernel_size_.w;
    const Eigen::Index fan_in = in_channels_ * kernel_area;
    const Eigen::Index fan_out = out_channels_ * kernel_area;
    const float stddev = compute_init_stddev(init_strategy, fan_in, fan_out);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    auto w_mat = weight_.data.as_row_major_matrix(out_channels_, fan_in);
    for (Eigen::Index row = 0; row < out_channels_; ++row) {
        for (Eigen::Index col = 0; col < fan_in; ++col) {
            w_mat(row, col) = dist(rng);
        }
    }
}

Tensor Conv2D::forward(const Tensor& input) {
    detail::validate_forward_input(input, 4, "Conv2D");
    if (input.rank() != 4) {
        throw std::invalid_argument("Conv2D::forward input rank must be 4 (NCHW)");
    }
    if (input.dim(1) != static_cast<std::size_t>(in_channels_)) {
        throw std::invalid_argument(
            "Conv2D::forward input channel dimension must match in_channels");
    }

    const TensorShape expected_w_shape({static_cast<std::size_t>(out_channels_),
                                        static_cast<std::size_t>(in_channels_),
                                        static_cast<std::size_t>(kernel_size_.h),
                                        static_cast<std::size_t>(kernel_size_.w)});
    if (weight_.data.empty() || weight_.data.shape() != expected_w_shape) {
        throw std::logic_error("Conv2D::forward weight Parameter invariant violated");
    }
    const TensorShape expected_b_shape({static_cast<std::size_t>(out_channels_)});
    if (use_bias_ && (bias_.data.empty() || bias_.data.shape() != expected_b_shape)) {
        throw std::logic_error("Conv2D::forward bias Parameter invariant violated");
    }

    const Conv2DGeometry geom = compute_geometry_from_shapes(
        input.shape(), expected_w_shape, stride_, padding_, dilation_, "Conv2D::forward");

    Tensor scratch;
    const Tensor* src = &input;
    if (is_grad_enabled()) {
        cached_input_.copy_from(input);
        src = &cached_input_;
    } else if (!input.is_contiguous()) {
        scratch = input.contiguous();
        src = &scratch;
    }

    if (is_1x1_fast_path_) {
        return conv2d_forward_1x1(*src, weight_.data, use_bias_ ? &bias_.data : nullptr, geom);
    }

    Tensor transient_workspace;
    Tensor& workspace =
        (!is_grad_enabled() && col_workspace_.empty()) ? transient_workspace : col_workspace_;
    return detail::conv2d_forward_im2col(*src,
                                         weight_.data,
                                         use_bias_ ? &bias_.data : nullptr,
                                         stride_,
                                         padding_,
                                         dilation_,
                                         workspace);
}

Tensor Conv2D::backward(const Tensor& grad_output) {
    if (cached_input_.empty()) {
        throw std::logic_error("Conv2D::backward called before Conv2D::forward");
    }

    const TensorShape expected_w_shape({static_cast<std::size_t>(out_channels_),
                                        static_cast<std::size_t>(in_channels_),
                                        static_cast<std::size_t>(kernel_size_.h),
                                        static_cast<std::size_t>(kernel_size_.w)});
    const Conv2DGeometry geom = compute_geometry_from_shapes(
        cached_input_.shape(), expected_w_shape, stride_, padding_, dilation_, "Conv2D::backward");
    const TensorShape expected_out_shape = make_output_shape(geom);
    if (grad_output.shape() != expected_out_shape) {
        throw std::invalid_argument(
            "Conv2D::backward grad_output shape does not match forward output");
    }

    if (weight_.empty() || !weight_.shapes_match() || weight_.shape() != expected_w_shape) {
        throw std::logic_error("Conv2D::backward weight Parameter invariant violated");
    }
    const TensorShape expected_b_shape({static_cast<std::size_t>(out_channels_)});
    if (use_bias_ &&
        (bias_.empty() || !bias_.shapes_match() || bias_.shape() != expected_b_shape)) {
        throw std::logic_error("Conv2D::backward bias Parameter invariant violated");
    }

    if (is_1x1_fast_path_) {
        return conv2d_backward_1x1(grad_output,
                                   cached_input_,
                                   weight_.data,
                                   weight_.grad,
                                   use_bias_ ? &bias_.grad : nullptr,
                                   geom,
                                   grad_workspace_);
    }

    return detail::conv2d_backward_im2col(grad_output,
                                          cached_input_,
                                          weight_.data,
                                          weight_.grad,
                                          use_bias_ ? &bias_.grad : nullptr,
                                          stride_,
                                          padding_,
                                          dilation_,
                                          col_workspace_,
                                          &grad_workspace_);
}

std::vector<Parameter*> Conv2D::parameters() {
    if (use_bias_) {
        return {&weight_, &bias_};
    }
    return {&weight_};
}

std::vector<NamedParameter> Conv2D::named_parameters() {
    if (use_bias_) {
        return {{"weight", &weight_}, {"bias", &bias_}};
    }
    return {{"weight", &weight_}};
}

Eigen::Index Conv2D::in_channels() const noexcept {
    return in_channels_;
}

Eigen::Index Conv2D::out_channels() const noexcept {
    return out_channels_;
}

Size2D Conv2D::kernel_size() const noexcept {
    return kernel_size_;
}

Size2D Conv2D::stride() const noexcept {
    return stride_;
}

Size2D Conv2D::padding() const noexcept {
    return padding_;
}

Size2D Conv2D::dilation() const noexcept {
    return dilation_;
}

bool Conv2D::has_bias() const noexcept {
    return use_bias_;
}

bool Conv2D::is_1x1_fast_path() const noexcept {
    return is_1x1_fast_path_;
}

const Parameter& Conv2D::weight() const noexcept {
    return weight_;
}

const Parameter& Conv2D::bias() const noexcept {
    return bias_;
}

}  // namespace ai
