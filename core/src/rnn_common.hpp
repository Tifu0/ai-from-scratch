#pragma once

#include "ai/parameter.hpp"
#include "ai/tensor.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace ai::detail {

inline Eigen::Index checked_mul_index(Eigen::Index a, Eigen::Index b, const char* context) {
    if (a < 0 || b < 0) {
        throw std::invalid_argument(std::string(context) + ": negative dimension");
    }
    if (a == 0 || b == 0) {
        return 0;
    }
    constexpr Eigen::Index kMaxIndex = std::numeric_limits<Eigen::Index>::max();
    if (a > kMaxIndex / b) {
        throw std::invalid_argument(std::string(context) + ": dimension product overflows");
    }
    return a * b;
}

inline std::array<std::uint32_t, 2> derive_two_seeds(std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::uint32_t first = static_cast<std::uint32_t>(rng());
    std::uint32_t second = static_cast<std::uint32_t>(rng());
    if (second == first) {
        second ^= 0x9E3779B9U;
    }
    return {first, second};
}

inline void fill_normal_matrix(
    Tensor& tensor, Eigen::Index rows, Eigen::Index cols, float stddev, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, stddev);
    auto mat = tensor.as_row_major_matrix(rows, cols);
    for (Eigen::Index r = 0; r < rows; ++r) {
        for (Eigen::Index c = 0; c < cols; ++c) {
            mat(r, c) = dist(rng);
        }
    }
}

inline void init_recurrent_weights(Parameter& weight_ih,
                                   Parameter& weight_hh,
                                   Eigen::Index input_size,
                                   Eigen::Index hidden_size,
                                   Eigen::Index gate_multiplier,
                                   std::uint32_t seed) {
    std::mt19937 rng(seed);
    const float ih_std =
        static_cast<float>(std::sqrt(2.0 / static_cast<double>(input_size + hidden_size)));
    const float hh_std = static_cast<float>(std::sqrt(1.0 / static_cast<double>(hidden_size)));
    const Eigen::Index gate_rows = checked_mul_index(
        gate_multiplier, hidden_size, "init_recurrent_weights gate_multiplier * hidden_size");
    fill_normal_matrix(weight_ih.data, gate_rows, input_size, ih_std, rng);
    fill_normal_matrix(weight_hh.data, gate_rows, hidden_size, hh_std, rng);
}

inline float sigmoid_stable(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline void validate_param_shape(const Parameter& param,
                                 const TensorShape& expected,
                                 const char* caller,
                                 const char* param_name) {
    if (param.empty() || !param.shapes_match() || param.shape() != expected) {
        throw std::logic_error(std::string(caller) + " " + param_name +
                               " Parameter invariant violated");
    }
}

inline void validate_recurrent_params(const Parameter& weight_ih,
                                      const Parameter& weight_hh,
                                      const Parameter& bias_ih,
                                      const Parameter& bias_hh,
                                      Eigen::Index input_size,
                                      Eigen::Index hidden_size,
                                      Eigen::Index gate_multiplier,
                                      bool use_bias,
                                      const char* caller) {
    const std::size_t gh =
        static_cast<std::size_t>(checked_mul_index(gate_multiplier, hidden_size, caller));
    const std::size_t in_dim = static_cast<std::size_t>(input_size);
    const std::size_t h_dim = static_cast<std::size_t>(hidden_size);
    validate_param_shape(weight_ih, TensorShape({gh, in_dim}), caller, "weight_ih");
    validate_param_shape(weight_hh, TensorShape({gh, h_dim}), caller, "weight_hh");
    if (use_bias) {
        const TensorShape b_shape({gh});
        validate_param_shape(bias_ih, b_shape, caller, "bias_ih");
        validate_param_shape(bias_hh, b_shape, caller, "bias_hh");
    }
}

inline void validate_2d_input(const Tensor& input, Eigen::Index expected_cols, const char* caller) {
    if (input.empty() || input.rank() != 2) {
        throw std::invalid_argument(std::string(caller) + " input must be a non-empty 2D tensor");
    }
    if (input.dim(1) != static_cast<std::size_t>(expected_cols)) {
        throw std::invalid_argument(std::string(caller) + " input feature dimension mismatch");
    }
}

inline void validate_3d_input(const Tensor& input, Eigen::Index expected_cols, const char* caller) {
    if (input.empty() || input.rank() != 3) {
        throw std::invalid_argument(std::string(caller) +
                                    " input must be a non-empty 3D tensor (B, T, D_in)");
    }
    if (input.dim(2) != static_cast<std::size_t>(expected_cols)) {
        throw std::invalid_argument(std::string(caller) + " input feature dimension mismatch");
    }
}

inline void validate_state_tensor(const Tensor& state,
                                  std::size_t batch,
                                  std::size_t hidden,
                                  const char* caller,
                                  const char* state_name) {
    if (state.empty() || state.rank() != 2 || state.dim(0) != batch || state.dim(1) != hidden) {
        throw std::invalid_argument(std::string(caller) + " " + state_name +
                                    " shape must match (B, H)");
    }
}

inline void transpose_btd_to_tbd(const Tensor& src_btd, Tensor& dst_tbd) {
    const std::size_t B = src_btd.dim(0);
    const std::size_t T = src_btd.dim(1);
    const std::size_t D = src_btd.dim(2);
    dst_tbd.resize_in_place(TensorShape({T, B, D}));
    const float* src = src_btd.data();
    float* dst = dst_tbd.data();
    if (B == 1 || T == 1) {
        std::memcpy(dst, src, B * T * D * sizeof(float));
        return;
    }
    const std::size_t bytes = D * sizeof(float);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t < T; ++t) {
            std::memcpy(dst + ((t * B + b) * D), src + ((b * T + t) * D), bytes);
        }
    }
}

inline Tensor transpose_tbd_to_btd(const Tensor& src_tbd) {
    const std::size_t T = src_tbd.dim(0);
    const std::size_t B = src_tbd.dim(1);
    const std::size_t D = src_tbd.dim(2);
    Tensor dst_btd(TensorShape({B, T, D}));
    const float* src = src_tbd.data();
    float* dst = dst_btd.data();
    if (B == 1 || T == 1) {
        std::memcpy(dst, src, B * T * D * sizeof(float));
        return dst_btd;
    }
    const std::size_t bytes = D * sizeof(float);
    for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t b = 0; b < B; ++b) {
            std::memcpy(dst + ((b * T + t) * D), src + ((t * B + b) * D), bytes);
        }
    }
    return dst_btd;
}

inline Tensor reverse_time_btd(const Tensor& src_btd) {
    const std::size_t B = src_btd.dim(0);
    const std::size_t T = src_btd.dim(1);
    const std::size_t D = src_btd.dim(2);
    if (T == 1) {
        return src_btd.clone();
    }
    Tensor dst_btd(TensorShape({B, T, D}));
    const float* src = src_btd.data();
    float* dst = dst_btd.data();
    const std::size_t bytes = D * sizeof(float);
    for (std::size_t b = 0; b < B; ++b) {
        const std::size_t base = b * T;
        for (std::size_t t = 0; t < T; ++t) {
            std::memcpy(dst + ((base + t) * D), src + ((base + (T - 1 - t)) * D), bytes);
        }
    }
    return dst_btd;
}

inline Tensor concat_last_dim_2d(const Tensor& left, const Tensor& right) {
    const std::size_t rows = left.dim(0);
    const std::size_t dl = left.dim(1);
    const std::size_t dr = right.dim(1);
    Tensor out(TensorShape({rows, dl + dr}));
    const float* lp = left.data();
    const float* rp = right.data();
    float* op = out.data();
    for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(op + r * (dl + dr), lp + r * dl, dl * sizeof(float));
        std::memcpy(op + r * (dl + dr) + dl, rp + r * dr, dr * sizeof(float));
    }
    return out;
}

inline void split_last_dim_2d(const Tensor& src, Tensor& left, Tensor& right) {
    const std::size_t rows = src.dim(0);
    const std::size_t half = src.dim(1) / 2;
    left.resize_in_place(TensorShape({rows, half}));
    right.resize_in_place(TensorShape({rows, half}));
    const float* sp = src.data();
    float* lp = left.data();
    float* rp = right.data();
    const std::size_t bytes = half * sizeof(float);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * (2 * half);
        std::memcpy(lp + r * half, sp + base, bytes);
        std::memcpy(rp + r * half, sp + base + half, bytes);
    }
}

inline Tensor concat_bidir_btd(const Tensor& fwd_btd, const Tensor& bwd_rev_btd) {
    const std::size_t B = fwd_btd.dim(0);
    const std::size_t T = fwd_btd.dim(1);
    const std::size_t H = fwd_btd.dim(2);
    Tensor out(TensorShape({B, T, 2 * H}));
    const float* fp = fwd_btd.data();
    const float* bp = bwd_rev_btd.data();
    float* op = out.data();
    const std::size_t bytes = H * sizeof(float);
    for (std::size_t b = 0; b < B; ++b) {
        const std::size_t bt_base = b * T;
        for (std::size_t t = 0; t < T; ++t) {
            const std::size_t dst_idx = (bt_base + t) * (2 * H);
            std::memcpy(op + dst_idx, fp + ((bt_base + t) * H), bytes);
            std::memcpy(op + dst_idx + H, bp + ((bt_base + (T - 1 - t)) * H), bytes);
        }
    }
    return out;
}

inline void split_bidir_btd(const Tensor& grad_btd,
                            Tensor& grad_fwd_btd,
                            Tensor& grad_bwd_rev_btd) {
    const std::size_t B = grad_btd.dim(0);
    const std::size_t T = grad_btd.dim(1);
    const std::size_t H = grad_btd.dim(2) / 2;
    grad_fwd_btd.resize_in_place(TensorShape({B, T, H}));
    grad_bwd_rev_btd.resize_in_place(TensorShape({B, T, H}));
    const float* gp = grad_btd.data();
    float* fp = grad_fwd_btd.data();
    float* bp = grad_bwd_rev_btd.data();
    const std::size_t bytes = H * sizeof(float);
    for (std::size_t b = 0; b < B; ++b) {
        const std::size_t bt_base = b * T;
        for (std::size_t t = 0; t < T; ++t) {
            const std::size_t src_idx = (bt_base + t) * (2 * H);
            std::memcpy(fp + ((bt_base + t) * H), gp + src_idx, bytes);
            std::memcpy(bp + ((bt_base + (T - 1 - t)) * H), gp + src_idx + H, bytes);
        }
    }
}

}  // namespace ai::detail
