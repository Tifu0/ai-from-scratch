#pragma once

#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ai::detail {

template <std::size_t N>
[[nodiscard]] std::array<std::uint32_t, N> derive_distinct_seeds(std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::array<std::uint32_t, N> seeds{};
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        std::uint32_t candidate = static_cast<std::uint32_t>(rng());
        while (!seen.insert(candidate).second) {
            candidate += 0x9E3779B9U;
        }
        seeds[i] = candidate;
    }
    return seeds;
}

inline void append_prefixed_params(std::vector<NamedParameter>& dst,
                                   const std::vector<NamedParameter>& src,
                                   const std::string& prefix) {
    for (const auto& [name, ptr] : src) {
        dst.emplace_back(prefix + name, ptr);
    }
}

inline void add_tensor_in_place(Tensor& dst, const Tensor& src) {
    const Eigen::Index n = static_cast<Eigen::Index>(dst.numel());
    Eigen::Map<Eigen::ArrayXf> dst_arr(dst.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> src_arr(src.data(), n);
    dst_arr += src_arr;
}

[[nodiscard]] inline bool has_contiguous_inner_2d(const Tensor& t) noexcept {
    if (t.is_contiguous()) {
        return true;
    }
    const auto s = t.strides();
    const std::size_t seq = t.dim(2);
    const std::size_t dim = t.dim(3);
    return (dim <= 1 || s[3] == 1) && (seq <= 1 || s[2] == dim);
}

inline float validate_dropout_prob(float p, const char* caller) {
    if (!std::isfinite(p) || p < 0.0f || p >= 1.0f) {
        throw std::invalid_argument(std::string(caller) +
                                    " dropout probability must be finite and in [0.0f, 1.0f)");
    }
    return p;
}

inline float validate_positive_eps(float eps, const char* caller) {
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument(std::string(caller) +
                                    " eps must be finite and strictly positive");
    }
    return eps;
}

inline float validate_positional_base(float base, const char* caller) {
    if (!std::isfinite(base) || base <= 1.0f) {
        throw std::invalid_argument(std::string(caller) + " base must be finite and > 1.0f");
    }
    return base;
}

inline void validate_seq_offset_bounds(std::size_t position_offset,
                                       std::size_t seq_len,
                                       std::size_t max_len,
                                       const char* caller) {
    if (position_offset > max_len || seq_len > max_len - position_offset) {
        throw std::out_of_range(std::string(caller) +
                                " position_offset + seq_len exceeds max sequence length");
    }
}

inline void validate_padding_mask_values(const IntTensor& mask,
                                         std::size_t batch,
                                         std::size_t seq_k,
                                         const char* caller) {
    if (mask.empty() || mask.rank() != 2 || mask.dim(0) != batch || mask.dim(1) != seq_k) {
        throw std::invalid_argument(std::string(caller) +
                                    " key_padding_mask shape must match (B, T_k)");
    }
    const IntTensor mask_c = mask.contiguous();
    const std::int32_t* ptr = mask_c.data();
    const std::size_t n = mask_c.numel();
    for (std::size_t i = 0; i < n; ++i) {
        if (ptr[i] != 0 && ptr[i] != 1) {
            throw std::invalid_argument(std::string(caller) +
                                        " key_padding_mask entries must be strictly 0 or 1");
        }
    }
}

}  // namespace ai::detail
