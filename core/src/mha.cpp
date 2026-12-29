#include "ai/mha.hpp"
#include "ai/kv_cache.hpp"
#include "transformer_common.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ai {

namespace {

using AlignedFloatVec = std::vector<float, detail::AlignedAllocator<float, kTensorAlignment>>;

#ifdef _OPENMP
// Minimum total work units to amortize OpenMP fork-join overhead on small tensors.
constexpr std::size_t kMinOmpCopyElements = 16384;
constexpr std::size_t kMinOmpAttentionOps = 32768;

std::size_t saturating_add(std::size_t a, std::size_t b) noexcept {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

std::size_t saturating_mul(std::size_t a, std::size_t b) noexcept {
    if (a == 0 || b == 0) {
        return 0;
    }
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    return (a > kMax / b) ? kMax : (a * b);
}

std::size_t saturating_mul3(std::size_t a, std::size_t b, std::size_t c) noexcept {
    return saturating_mul(saturating_mul(a, b), c);
}

int compute_parallel_threads(Eigen::Index work_items,
                             std::size_t work_per_item,
                             std::size_t min_total_work) noexcept {
    if (work_items <= 1 || work_per_item == 0) {
        return 1;
    }
    const std::size_t items = static_cast<std::size_t>(work_items);
    if (saturating_mul(items, work_per_item) < min_total_work) {
        return 1;
    }
    const int max_threads = omp_get_max_threads();
    const Eigen::Index capped = static_cast<Eigen::Index>(max_threads > 0 ? max_threads : 1);
    return static_cast<int>(std::min<Eigen::Index>(work_items, capped));
}

int current_thread_index() noexcept {
    return omp_get_thread_num();
}
#else
int current_thread_index() noexcept {
    return 0;
}
#endif

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(kTensorAlignment) ThreadScratch {
    std::vector<std::size_t> valid_idx;
    std::vector<std::size_t> active_q_idx;
    std::vector<double> exp_d;
    AlignedFloatVec scores_mat;
    AlignedFloatVec scores_row;
    AlignedFloatVec probs_row;
    AlignedFloatVec k_valid;
    AlignedFloatVec v_valid;
    AlignedFloatVec w_valid;
    AlignedFloatVec w_row;
    AlignedFloatVec dp_valid;
    AlignedFloatVec dp_row;
    AlignedFloatVec ds_mat;
    AlignedFloatVec ds_row;
    AlignedFloatVec q_active;
    AlignedFloatVec do_active;
    AlignedFloatVec dq_active;
    AlignedFloatVec dv_valid;
    AlignedFloatVec dk_valid;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

Eigen::Map<RowMajorMatrixXf> reserve_matrix_view(AlignedFloatVec& buf,
                                                 Eigen::Index rows,
                                                 Eigen::Index cols) {
    const std::size_t needed = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (buf.size() < needed) {
        buf.resize(needed);
    }
    return Eigen::Map<RowMajorMatrixXf>(buf.data(), rows, cols);
}

Eigen::Map<Eigen::RowVectorXf> reserve_row_view(AlignedFloatVec& buf, Eigen::Index len) {
    const std::size_t needed = static_cast<std::size_t>(len);
    if (buf.size() < needed) {
        buf.resize(needed);
    }
    return Eigen::Map<Eigen::RowVectorXf>(buf.data(), len);
}

void ensure_double_size(std::vector<double>& buf, std::size_t len) {
    if (buf.size() < len) {
        buf.resize(len);
    }
}

template <typename RowExpr>
bool is_row_all_zero(const RowExpr& row) noexcept {
    return (row.array() == 0.0f).all();
}

void collect_valid_indices(const std::int32_t* mask_row,
                           std::size_t seq_k,
                           std::vector<std::size_t>& valid_idx) {
    valid_idx.clear();
    for (std::size_t j = 0; j < seq_k; ++j) {
        if (mask_row[j] == 0) {
            valid_idx.push_back(j);
        }
    }
}

void collect_active_query_rows(const Eigen::Map<const RowMajorMatrixXf>& do_mat,
                               std::size_t seq_q,
                               std::vector<std::size_t>& active_q_idx) {
    active_q_idx.clear();
    for (std::size_t i = 0; i < seq_q; ++i) {
        if (!is_row_all_zero(do_mat.row(static_cast<Eigen::Index>(i)))) {
            active_q_idx.push_back(i);
        }
    }
}

void gather_rows(const Eigen::Map<const RowMajorMatrixXf>& src,
                 const std::vector<std::size_t>& indices,
                 Eigen::Map<RowMajorMatrixXf>& dst) {
    const std::size_t cols = static_cast<std::size_t>(src.cols());
    const std::size_t bytes = cols * sizeof(float);
    for (std::size_t u = 0; u < indices.size(); ++u) {
        std::memcpy(dst.data() + u * cols, src.data() + indices[u] * cols, bytes);
    }
}

void scatter_rows_memcpy(const Eigen::Map<RowMajorMatrixXf>& src,
                         const std::vector<std::size_t>& indices,
                         Eigen::Map<RowMajorMatrixXf>& dst) {
    const std::size_t cols = static_cast<std::size_t>(dst.cols());
    const std::size_t bytes = cols * sizeof(float);
    for (std::size_t u = 0; u < indices.size(); ++u) {
        std::memcpy(dst.data() + indices[u] * cols, src.data() + u * cols, bytes);
    }
}

double softmax_scores_to_double(const float* scores,
                                std::size_t len,
                                double scale_d,
                                std::vector<double>& exp_d) noexcept {
    double max_s = static_cast<double>(scores[0]) * scale_d;
    for (std::size_t j = 1; j < len; ++j) {
        const double s = static_cast<double>(scores[j]) * scale_d;
        if (s > max_s) {
            max_s = s;
        }
    }
    double sum_exp = 0.0;
    for (std::size_t j = 0; j < len; ++j) {
        const double s = static_cast<double>(scores[j]) * scale_d;
        const double e = std::exp(s - max_s);
        exp_d[j] = e;
        sum_exp += e;
    }
    return 1.0 / sum_exp;
}

IntTensor validate_padding_mask_contiguous(const IntTensor& mask,
                                           std::size_t batch,
                                           std::size_t seq_k,
                                           const char* caller) {
    if (mask.empty() || mask.rank() != 2 || mask.dim(0) != batch || mask.dim(1) != seq_k) {
        throw std::invalid_argument(std::string(caller) +
                                    " key_padding_mask shape must match (B, T_k)");
    }
    IntTensor mask_c = mask.contiguous();
    const std::int32_t* ptr = mask_c.data();
    const std::size_t n = mask_c.numel();
    for (std::size_t i = 0; i < n; ++i) {
        if (ptr[i] != 0 && ptr[i] != 1) {
            throw std::invalid_argument(std::string(caller) +
                                        " key_padding_mask entries must be strictly 0 or 1");
        }
    }
    return mask_c;
}

void validate_rank4_tensor(const Tensor& t, const char* name, const char* caller) {
    if (t.empty() || t.rank() != 4) {
        throw std::invalid_argument(std::string(caller) + " " + name +
                                    " must be a non-empty rank-4 tensor");
    }
}

void validate_rank3_tensor(const Tensor& t,
                           Eigen::Index expected_dim,
                           const char* name,
                           const char* caller) {
    if (t.empty() || t.rank() != 3 || t.dim(2) != static_cast<std::size_t>(expected_dim)) {
        throw std::invalid_argument(
            std::string(caller) + " " + name +
            " must be a non-empty rank-3 tensor with last dim == " + std::to_string(expected_dim));
    }
}

void validate_sdpa_shapes(const Tensor& query,
                          const Tensor& key,
                          const Tensor& value,
                          bool is_causal,
                          std::size_t query_position_offset,
                          const char* caller) {
    validate_rank4_tensor(query, "query", caller);
    validate_rank4_tensor(key, "key", caller);
    validate_rank4_tensor(value, "value", caller);

    const std::size_t batch = query.dim(0);
    const std::size_t n_heads = query.dim(1);
    const std::size_t seq_q = query.dim(2);
    const std::size_t d_k = query.dim(3);
    const std::size_t n_kv_heads = key.dim(1);
    const std::size_t seq_k = key.dim(2);

    if (key.dim(0) != batch || value.dim(0) != batch) {
        throw std::invalid_argument(std::string(caller) + " batch dimensions must match");
    }
    if (key.dim(3) != d_k) {
        throw std::invalid_argument(std::string(caller) + " query and key head dims must match");
    }
    if (value.dim(1) != n_kv_heads || value.dim(2) != seq_k) {
        throw std::invalid_argument(std::string(caller) + " key and value (H_kv, T_k) must match");
    }
    if (n_heads % n_kv_heads != 0) {
        throw std::invalid_argument(std::string(caller) + " H must be divisible by H_kv");
    }
    if (is_causal && (query_position_offset > seq_k || seq_q > seq_k - query_position_offset)) {
        throw std::invalid_argument(std::string(caller) +
                                    " causal query_position_offset + T_q exceeds T_k");
    }
}

Eigen::Index validate_mha_config(const MultiHeadAttentionConfig& config) {
    if (config.embed_dim <= 0) {
        throw std::invalid_argument("MultiHeadAttention embed_dim must be > 0");
    }
    if (config.n_heads <= 0) {
        throw std::invalid_argument("MultiHeadAttention n_heads must be > 0");
    }
    if (config.embed_dim % config.n_heads != 0) {
        throw std::invalid_argument("MultiHeadAttention embed_dim must be divisible by n_heads");
    }
    if (config.n_kv_heads < 0) {
        throw std::invalid_argument("MultiHeadAttention n_kv_heads must be >= 0");
    }
    const Eigen::Index resolved_kv = config.n_kv_heads == 0 ? config.n_heads : config.n_kv_heads;
    if (config.n_heads % resolved_kv != 0) {
        throw std::invalid_argument("MultiHeadAttention n_heads must be divisible by n_kv_heads");
    }
    if (config.embed_dim > std::numeric_limits<Eigen::Index>::max() / 3) {
        throw std::invalid_argument("MultiHeadAttention embed_dim overflows fused QKV projection");
    }
    static_cast<void>(detail::validate_dropout_prob(config.attn_dropout, "MultiHeadAttention"));

    const Eigen::Index head_dim = config.embed_dim / config.n_heads;
    if (config.use_rope) {
        if (config.is_cross_attention) {
            throw std::invalid_argument(
                "MultiHeadAttention use_rope is not supported for cross-attention");
        }
        if (head_dim % 2 != 0) {
            throw std::invalid_argument("MultiHeadAttention head_dim must be even for RoPE");
        }
        if (config.rope_max_seq_len <= 0) {
            throw std::invalid_argument("MultiHeadAttention rope_max_seq_len must be > 0 for RoPE");
        }
        static_cast<void>(detail::validate_positional_base(config.rope_base, "MultiHeadAttention"));
    }
    return config.embed_dim;
}

std::uint32_t pick_mha_seed(std::uint32_t base_seed, std::size_t index) {
    return detail::derive_distinct_seeds<5>(base_seed)[index];
}

struct SplitQKV {
    Tensor q;
    Tensor k;
    Tensor v;
};

SplitQKV split_qkv_heads(const Tensor& qkv,
                         std::size_t batch,
                         std::size_t seq_len,
                         std::size_t n_heads,
                         std::size_t n_kv_heads,
                         std::size_t head_dim) {
    const Tensor qkv_c = qkv.contiguous();
    SplitQKV out{
        Tensor::uninitialized(TensorShape({batch, n_heads, seq_len, head_dim})),
        Tensor::uninitialized(TensorShape({batch, n_kv_heads, seq_len, head_dim})),
        Tensor::uninitialized(TensorShape({batch, n_kv_heads, seq_len, head_dim})),
    };

    const std::size_t qkv_width = (n_heads + 2 * n_kv_heads) * head_dim;
    const std::size_t chunk_bytes = head_dim * sizeof(float);
    const float* src_ptr = qkv_c.data();
    float* q_ptr = out.q.data();
    float* k_ptr = out.k.data();
    float* v_ptr = out.v.data();
    const Eigen::Index batch_i = static_cast<Eigen::Index>(batch);

#ifdef _OPENMP
    const int num_threads =
        compute_parallel_threads(batch_i, saturating_mul(seq_len, qkv_width), kMinOmpCopyElements);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b_i = 0; b_i < batch_i; ++b_i) {
        const std::size_t b = static_cast<std::size_t>(b_i);
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float* tok = src_ptr + (b * seq_len + t) * qkv_width;
            for (std::size_t h = 0; h < n_heads; ++h) {
                std::memcpy(q_ptr + ((b * n_heads + h) * seq_len + t) * head_dim,
                            tok + h * head_dim,
                            chunk_bytes);
            }
            for (std::size_t kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
                const std::size_t dst_off = ((b * n_kv_heads + kv_h) * seq_len + t) * head_dim;
                std::memcpy(k_ptr + dst_off, tok + (n_heads + kv_h) * head_dim, chunk_bytes);
                std::memcpy(
                    v_ptr + dst_off, tok + (n_heads + n_kv_heads + kv_h) * head_dim, chunk_bytes);
            }
        }
    }
    return out;
}

Tensor merge_qkv_heads_grad(const Tensor& dq,
                            const Tensor& dk,
                            const Tensor& dv,
                            std::size_t batch,
                            std::size_t seq_len,
                            std::size_t n_heads,
                            std::size_t n_kv_heads,
                            std::size_t head_dim) {
    const Tensor dq_c = dq.contiguous();
    const Tensor dk_c = dk.contiguous();
    const Tensor dv_c = dv.contiguous();
    const std::size_t qkv_width = (n_heads + 2 * n_kv_heads) * head_dim;
    Tensor dqkv = Tensor::uninitialized(TensorShape({batch, seq_len, qkv_width}));

    const std::size_t chunk_bytes = head_dim * sizeof(float);
    const float* dq_ptr = dq_c.data();
    const float* dk_ptr = dk_c.data();
    const float* dv_ptr = dv_c.data();
    float* dst_ptr = dqkv.data();
    const Eigen::Index batch_i = static_cast<Eigen::Index>(batch);

#ifdef _OPENMP
    const int num_threads =
        compute_parallel_threads(batch_i, saturating_mul(seq_len, qkv_width), kMinOmpCopyElements);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b_i = 0; b_i < batch_i; ++b_i) {
        const std::size_t b = static_cast<std::size_t>(b_i);
        for (std::size_t t = 0; t < seq_len; ++t) {
            float* tok = dst_ptr + (b * seq_len + t) * qkv_width;
            for (std::size_t h = 0; h < n_heads; ++h) {
                std::memcpy(tok + h * head_dim,
                            dq_ptr + ((b * n_heads + h) * seq_len + t) * head_dim,
                            chunk_bytes);
            }
            for (std::size_t kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
                const std::size_t src_off = ((b * n_kv_heads + kv_h) * seq_len + t) * head_dim;
                std::memcpy(tok + (n_heads + kv_h) * head_dim, dk_ptr + src_off, chunk_bytes);
                std::memcpy(
                    tok + (n_heads + n_kv_heads + kv_h) * head_dim, dv_ptr + src_off, chunk_bytes);
            }
        }
    }
    return dqkv;
}

Tensor split_heads(const Tensor& src,
                   std::size_t batch,
                   std::size_t seq_len,
                   std::size_t num_heads,
                   std::size_t head_dim) {
    const Tensor src_c = src.contiguous();
    Tensor dst = Tensor::uninitialized(TensorShape({batch, num_heads, seq_len, head_dim}));
    const std::size_t chunk_bytes = head_dim * sizeof(float);
    const float* src_ptr = src_c.data();
    float* dst_ptr = dst.data();
    const Eigen::Index batch_i = static_cast<Eigen::Index>(batch);

#ifdef _OPENMP
    const int num_threads = compute_parallel_threads(
        batch_i, saturating_mul3(seq_len, num_heads, head_dim), kMinOmpCopyElements);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b_i = 0; b_i < batch_i; ++b_i) {
        const std::size_t b = static_cast<std::size_t>(b_i);
        for (std::size_t t = 0; t < seq_len; ++t) {
            const std::size_t tok_base = (b * seq_len + t) * num_heads;
            for (std::size_t h = 0; h < num_heads; ++h) {
                std::memcpy(dst_ptr + ((b * num_heads + h) * seq_len + t) * head_dim,
                            src_ptr + (tok_base + h) * head_dim,
                            chunk_bytes);
            }
        }
    }
    return dst;
}

Tensor merge_heads(const Tensor& src,
                   std::size_t batch,
                   std::size_t num_heads,
                   std::size_t seq_len,
                   std::size_t head_dim) {
    const Tensor src_c = src.contiguous();
    Tensor dst = Tensor::uninitialized(TensorShape({batch, seq_len, num_heads * head_dim}));
    const std::size_t chunk_bytes = head_dim * sizeof(float);
    const float* src_ptr = src_c.data();
    float* dst_ptr = dst.data();
    const Eigen::Index batch_i = static_cast<Eigen::Index>(batch);

#ifdef _OPENMP
    const int num_threads = compute_parallel_threads(
        batch_i, saturating_mul3(seq_len, num_heads, head_dim), kMinOmpCopyElements);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index b_i = 0; b_i < batch_i; ++b_i) {
        const std::size_t b = static_cast<std::size_t>(b_i);
        for (std::size_t t = 0; t < seq_len; ++t) {
            const std::size_t tok_base = (b * seq_len + t) * num_heads;
            for (std::size_t h = 0; h < num_heads; ++h) {
                std::memcpy(dst_ptr + (tok_base + h) * head_dim,
                            src_ptr + ((b * num_heads + h) * seq_len + t) * head_dim,
                            chunk_bytes);
            }
        }
    }
    return dst;
}

}  // namespace

struct ScaledDotProductAttention::ScratchState {
    std::vector<ThreadScratch> threads;

    void ensure_threads(int num_threads) {
        const std::size_t needed = static_cast<std::size_t>(num_threads > 0 ? num_threads : 1);
        if (threads.size() < needed) {
            threads.resize(needed);
        }
    }
};

ScaledDotProductAttention::ScaledDotProductAttention(float attn_dropout, std::uint32_t seed)
    : attn_dropout_p_(detail::validate_dropout_prob(attn_dropout, "ScaledDotProductAttention")),
      attn_dropout_(attn_dropout_p_, seed) {}

ScaledDotProductAttention::~ScaledDotProductAttention() = default;

SDPAOutput ScaledDotProductAttention::forward(const Tensor& query,
                                              const Tensor& key,
                                              const Tensor& value,
                                              bool is_causal,
                                              const std::optional<IntTensor>& key_padding_mask,
                                              std::size_t query_position_offset,
                                              bool need_weights) {
    constexpr const char* kCaller = "ScaledDotProductAttention::forward";
    validate_sdpa_shapes(query, key, value, is_causal, query_position_offset, kCaller);

    std::optional<IntTensor> validated_mask;
    if (key_padding_mask.has_value()) {
        validated_mask =
            validate_padding_mask_contiguous(*key_padding_mask, query.dim(0), key.dim(2), kCaller);
    }
    const IntTensor* mask_ptr = validated_mask.has_value() ? &(*validated_mask) : nullptr;
    return forward_impl(
        query, key, value, is_causal, mask_ptr, query_position_offset, need_weights);
}

SDPAOutput ScaledDotProductAttention::forward_validated(const Tensor& query,
                                                        const Tensor& key,
                                                        const Tensor& value,
                                                        bool is_causal,
                                                        const IntTensor* validated_mask,
                                                        std::size_t query_position_offset,
                                                        bool need_weights) {
    constexpr const char* kCaller = "ScaledDotProductAttention::forward";
    validate_sdpa_shapes(query, key, value, is_causal, query_position_offset, kCaller);
    return forward_impl(
        query, key, value, is_causal, validated_mask, query_position_offset, need_weights);
}

SDPAOutput ScaledDotProductAttention::forward_impl(const Tensor& query,
                                                   const Tensor& key,
                                                   const Tensor& value,
                                                   bool is_causal,
                                                   const IntTensor* validated_mask,
                                                   std::size_t query_position_offset,
                                                   bool need_weights) {
    const std::size_t batch = query.dim(0);
    const std::size_t n_heads = query.dim(1);
    const std::size_t seq_q = query.dim(2);
    const std::size_t d_k = query.dim(3);
    const std::size_t n_kv_heads = key.dim(1);
    const std::size_t seq_k = key.dim(2);
    const std::size_t d_v = value.dim(3);
    const bool has_mask = (validated_mask != nullptr);

    // Zero-copy views for rank-4 tensors whose inner (T, d) planes are contiguous (e.g. KVCache slices).
    const Tensor q_view = detail::has_contiguous_inner_2d(query) ? query : query.contiguous();
    const Tensor k_view = detail::has_contiguous_inner_2d(key) ? key : key.contiguous();
    const Tensor v_view = detail::has_contiguous_inner_2d(value) ? value : value.contiguous();

    const std::size_t q_batch_stride = q_view.strides()[0];
    const std::size_t q_head_stride = q_view.strides()[1];
    const std::size_t k_batch_stride = k_view.strides()[0];
    const std::size_t k_head_stride = k_view.strides()[1];
    const std::size_t v_batch_stride = v_view.strides()[0];
    const std::size_t v_head_stride = v_view.strides()[1];

    const TensorShape output_shape({batch, n_heads, seq_q, d_v});
    Tensor output = Tensor::uninitialized(output_shape);

    const std::size_t group_size = n_heads / n_kv_heads;
    const double scale_d = 1.0 / std::sqrt(static_cast<double>(d_k));
    const Eigen::Index t_q_i = static_cast<Eigen::Index>(seq_q);
    const Eigen::Index t_k_i = static_cast<Eigen::Index>(seq_k);
    const Eigen::Index d_k_i = static_cast<Eigen::Index>(d_k);
    const Eigen::Index d_v_i = static_cast<Eigen::Index>(d_v);
    const std::size_t p_stride = seq_q * seq_k;
    const std::size_t o_stride = seq_q * d_v;
    const Eigen::Index total_bh = static_cast<Eigen::Index>(batch * n_heads);
    const Eigen::Index total_bkv = static_cast<Eigen::Index>(batch * n_kv_heads);

    const float* q_ptr = q_view.data();
    const float* k_ptr = k_view.data();
    const float* v_ptr = v_view.data();
    const std::int32_t* mask_ptr = has_mask ? validated_mask->data() : nullptr;
    float* o_ptr = output.data();

    const bool grad_enabled = is_grad_enabled();
    const bool active_dropout = is_training() && attn_dropout_p_ > 0.0f;
    const bool fused_online = !grad_enabled && !need_weights && !active_dropout;

    if (!scratch_) {
        scratch_ = std::make_unique<ScratchState>();
    }

    // Fused no-grad, no-weights, no-dropout path avoids materializing (B, H, T_q, T_k).
    if (fused_online) {
        if (!has_mask) {
#ifdef _OPENMP
            const int num_threads =
                compute_parallel_threads(total_bh,
                                         saturating_mul3(seq_q, seq_k, saturating_add(d_k, d_v)),
                                         kMinOmpAttentionOps);
#else
            const int num_threads = 1;
#endif
            scratch_->ensure_threads(num_threads);
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
            {
                ThreadScratch& ws =
                    scratch_->threads[static_cast<std::size_t>(current_thread_index())];
                ensure_double_size(ws.exp_d, seq_k);
                auto scores_row = reserve_row_view(ws.scores_row, t_k_i);
                auto probs_row = reserve_row_view(ws.probs_row, t_k_i);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Eigen::Index bh_i = 0; bh_i < total_bh; ++bh_i) {
                    const std::size_t bh = static_cast<std::size_t>(bh_i);
                    const std::size_t b = bh / n_heads;
                    const std::size_t h = bh % n_heads;
                    const std::size_t kv_h = h / group_size;

                    const Eigen::Map<const RowMajorMatrixXf> q_mat(
                        q_ptr + b * q_batch_stride + h * q_head_stride, t_q_i, d_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> k_mat(
                        k_ptr + b * k_batch_stride + kv_h * k_head_stride, t_k_i, d_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> v_mat(
                        v_ptr + b * v_batch_stride + kv_h * v_head_stride, t_k_i, d_v_i);
                    Eigen::Map<RowMajorMatrixXf> o_mat(o_ptr + bh * o_stride, t_q_i, d_v_i);

                    for (std::size_t i = 0; i < seq_q; ++i) {
                        const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                        const std::size_t valid_len =
                            is_causal ? std::min(seq_k, query_position_offset + i + 1) : seq_k;
                        const Eigen::Index valid_len_i = static_cast<Eigen::Index>(valid_len);
                        scores_row.head(valid_len_i).noalias() =
                            q_mat.row(i_idx) * k_mat.topRows(valid_len_i).transpose();
                        const double inv_sum = softmax_scores_to_double(
                            scores_row.data(), valid_len, scale_d, ws.exp_d);
                        for (std::size_t j = 0; j < valid_len; ++j) {
                            probs_row(static_cast<Eigen::Index>(j)) =
                                static_cast<float>(ws.exp_d[j] * inv_sum);
                        }
                        o_mat.row(i_idx).noalias() =
                            probs_row.head(valid_len_i) * v_mat.topRows(valid_len_i);
                    }
                }
            }
        } else {
#ifdef _OPENMP
            const int num_threads = compute_parallel_threads(
                total_bkv,
                saturating_mul3(group_size, seq_q, saturating_mul(seq_k, saturating_add(d_k, d_v))),
                kMinOmpAttentionOps);
#else
            const int num_threads = 1;
#endif
            scratch_->ensure_threads(num_threads);
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
            {
                ThreadScratch& ws =
                    scratch_->threads[static_cast<std::size_t>(current_thread_index())];
                ensure_double_size(ws.exp_d, seq_k);
                ws.valid_idx.reserve(seq_k);
                auto scores_row = reserve_row_view(ws.scores_row, t_k_i);
                auto probs_row = reserve_row_view(ws.probs_row, t_k_i);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Eigen::Index bkv_i = 0; bkv_i < total_bkv; ++bkv_i) {
                    const std::size_t bkv = static_cast<std::size_t>(bkv_i);
                    const std::size_t b = bkv / n_kv_heads;
                    const std::size_t kv_h = bkv % n_kv_heads;
                    collect_valid_indices(mask_ptr + b * seq_k, seq_k, ws.valid_idx);
                    const std::size_t n_valid = ws.valid_idx.size();
                    if (n_valid == 0) {
                        for (std::size_t g = 0; g < group_size; ++g) {
                            const std::size_t h = kv_h * group_size + g;
                            const std::size_t bh = b * n_heads + h;
                            Eigen::Map<RowMajorMatrixXf>(o_ptr + bh * o_stride, t_q_i, d_v_i)
                                .setZero();
                        }
                        continue;
                    }

                    const Eigen::Index n_valid_i = static_cast<Eigen::Index>(n_valid);
                    const Eigen::Map<const RowMajorMatrixXf> k_mat(
                        k_ptr + b * k_batch_stride + kv_h * k_head_stride, t_k_i, d_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> v_mat(
                        v_ptr + b * v_batch_stride + kv_h * v_head_stride, t_k_i, d_v_i);
                    auto k_valid = reserve_matrix_view(ws.k_valid, n_valid_i, d_k_i);
                    auto v_valid = reserve_matrix_view(ws.v_valid, n_valid_i, d_v_i);
                    gather_rows(k_mat, ws.valid_idx, k_valid);
                    gather_rows(v_mat, ws.valid_idx, v_valid);

                    for (std::size_t g = 0; g < group_size; ++g) {
                        const std::size_t h = kv_h * group_size + g;
                        const std::size_t bh = b * n_heads + h;
                        const Eigen::Map<const RowMajorMatrixXf> q_mat(
                            q_ptr + b * q_batch_stride + h * q_head_stride, t_q_i, d_k_i);
                        Eigen::Map<RowMajorMatrixXf> o_mat(o_ptr + bh * o_stride, t_q_i, d_v_i);

                        std::size_t valid_prefix = is_causal ? 0 : n_valid;
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            if (is_causal) {
                                const std::size_t key_limit =
                                    std::min(seq_k, query_position_offset + i + 1);
                                while (valid_prefix < n_valid &&
                                       ws.valid_idx[valid_prefix] < key_limit) {
                                    ++valid_prefix;
                                }
                            }
                            if (valid_prefix == 0) {
                                o_mat.row(i_idx).setZero();
                                continue;
                            }
                            const Eigen::Index vp_i = static_cast<Eigen::Index>(valid_prefix);
                            scores_row.head(vp_i).noalias() =
                                q_mat.row(i_idx) * k_valid.topRows(vp_i).transpose();
                            const double inv_sum = softmax_scores_to_double(
                                scores_row.data(), valid_prefix, scale_d, ws.exp_d);
                            for (std::size_t u = 0; u < valid_prefix; ++u) {
                                probs_row(static_cast<Eigen::Index>(u)) =
                                    static_cast<float>(ws.exp_d[u] * inv_sum);
                            }
                            o_mat.row(i_idx).noalias() =
                                probs_row.head(vp_i) * v_valid.topRows(vp_i);
                        }
                    }
                }
            }
        }
        return SDPAOutput{std::move(output), Tensor{}};
    }

    const TensorShape weights_shape({batch, n_heads, seq_q, seq_k});
    Tensor probs = Tensor::uninitialized(weights_shape);
    float* p_ptr = probs.data();

    // Step 1: Compute pre-dropout probabilities.
    if (!has_mask) {
#ifdef _OPENMP
        const int num_threads_p = compute_parallel_threads(
            total_bh, saturating_mul3(seq_q, seq_k, d_k), kMinOmpAttentionOps);
#else
        const int num_threads_p = 1;
#endif
        scratch_->ensure_threads(num_threads_p);
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads_p) if (num_threads_p > 1)
#endif
        {
            ThreadScratch& ws = scratch_->threads[static_cast<std::size_t>(current_thread_index())];
            ensure_double_size(ws.exp_d, seq_k);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index bh_i = 0; bh_i < total_bh; ++bh_i) {
                const std::size_t bh = static_cast<std::size_t>(bh_i);
                const std::size_t b = bh / n_heads;
                const std::size_t h = bh % n_heads;
                const std::size_t kv_h = h / group_size;

                const Eigen::Map<const RowMajorMatrixXf> q_mat(
                    q_ptr + b * q_batch_stride + h * q_head_stride, t_q_i, d_k_i);
                const Eigen::Map<const RowMajorMatrixXf> k_mat(
                    k_ptr + b * k_batch_stride + kv_h * k_head_stride, t_k_i, d_k_i);
                Eigen::Map<RowMajorMatrixXf> p_mat(p_ptr + bh * p_stride, t_q_i, t_k_i);

                if (!is_causal) {
                    auto scores_mat = reserve_matrix_view(ws.scores_mat, t_q_i, t_k_i);
                    scores_mat.noalias() = q_mat * k_mat.transpose();
                    for (std::size_t i = 0; i < seq_q; ++i) {
                        const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                        const double inv_sum = softmax_scores_to_double(
                            scores_mat.data() + i * seq_k, seq_k, scale_d, ws.exp_d);
                        for (std::size_t j = 0; j < seq_k; ++j) {
                            p_mat(i_idx, static_cast<Eigen::Index>(j)) =
                                static_cast<float>(ws.exp_d[j] * inv_sum);
                        }
                    }
                } else {
                    auto scores_row = reserve_row_view(ws.scores_row, t_k_i);
                    for (std::size_t i = 0; i < seq_q; ++i) {
                        const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                        const std::size_t valid_len =
                            std::min(seq_k, query_position_offset + i + 1);
                        const Eigen::Index valid_len_i = static_cast<Eigen::Index>(valid_len);
                        scores_row.head(valid_len_i).noalias() =
                            q_mat.row(i_idx) * k_mat.topRows(valid_len_i).transpose();
                        const double inv_sum = softmax_scores_to_double(
                            scores_row.data(), valid_len, scale_d, ws.exp_d);
                        for (std::size_t j = 0; j < valid_len; ++j) {
                            p_mat(i_idx, static_cast<Eigen::Index>(j)) =
                                static_cast<float>(ws.exp_d[j] * inv_sum);
                        }
                        if (valid_len < seq_k) {
                            p_mat.row(i_idx).tail(t_k_i - valid_len_i).setZero();
                        }
                    }
                }
            }
        }
    } else {
#ifdef _OPENMP
        const int num_threads_p =
            compute_parallel_threads(total_bkv,
                                     saturating_mul3(group_size, seq_q, saturating_mul(seq_k, d_k)),
                                     kMinOmpAttentionOps);
#else
        const int num_threads_p = 1;
#endif
        scratch_->ensure_threads(num_threads_p);
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads_p) if (num_threads_p > 1)
#endif
        {
            ThreadScratch& ws = scratch_->threads[static_cast<std::size_t>(current_thread_index())];
            ensure_double_size(ws.exp_d, seq_k);
            ws.valid_idx.reserve(seq_k);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index bkv_i = 0; bkv_i < total_bkv; ++bkv_i) {
                const std::size_t bkv = static_cast<std::size_t>(bkv_i);
                const std::size_t b = bkv / n_kv_heads;
                const std::size_t kv_h = bkv % n_kv_heads;
                collect_valid_indices(mask_ptr + b * seq_k, seq_k, ws.valid_idx);
                const std::size_t n_valid = ws.valid_idx.size();
                if (n_valid == 0) {
                    for (std::size_t g = 0; g < group_size; ++g) {
                        const std::size_t h = kv_h * group_size + g;
                        const std::size_t bh = b * n_heads + h;
                        Eigen::Map<RowMajorMatrixXf>(p_ptr + bh * p_stride, t_q_i, t_k_i).setZero();
                    }
                    continue;
                }

                const Eigen::Index n_valid_i = static_cast<Eigen::Index>(n_valid);
                const Eigen::Map<const RowMajorMatrixXf> k_mat(
                    k_ptr + b * k_batch_stride + kv_h * k_head_stride, t_k_i, d_k_i);
                auto k_valid = reserve_matrix_view(ws.k_valid, n_valid_i, d_k_i);
                gather_rows(k_mat, ws.valid_idx, k_valid);

                for (std::size_t g = 0; g < group_size; ++g) {
                    const std::size_t h = kv_h * group_size + g;
                    const std::size_t bh = b * n_heads + h;
                    const Eigen::Map<const RowMajorMatrixXf> q_mat(
                        q_ptr + b * q_batch_stride + h * q_head_stride, t_q_i, d_k_i);
                    Eigen::Map<RowMajorMatrixXf> p_mat(p_ptr + bh * p_stride, t_q_i, t_k_i);

                    if (!is_causal) {
                        auto scores_mat = reserve_matrix_view(ws.scores_mat, t_q_i, n_valid_i);
                        scores_mat.noalias() = q_mat * k_valid.transpose();
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            p_mat.row(i_idx).setZero();
                            const double inv_sum = softmax_scores_to_double(
                                scores_mat.data() + i * n_valid, n_valid, scale_d, ws.exp_d);
                            for (std::size_t u = 0; u < n_valid; ++u) {
                                p_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u])) =
                                    static_cast<float>(ws.exp_d[u] * inv_sum);
                            }
                        }
                    } else {
                        auto scores_row = reserve_row_view(ws.scores_row, n_valid_i);
                        std::size_t valid_prefix = 0;
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            const std::size_t key_limit =
                                std::min(seq_k, query_position_offset + i + 1);
                            while (valid_prefix < n_valid &&
                                   ws.valid_idx[valid_prefix] < key_limit) {
                                ++valid_prefix;
                            }
                            p_mat.row(i_idx).setZero();
                            if (valid_prefix == 0) {
                                continue;
                            }
                            const Eigen::Index vp_i = static_cast<Eigen::Index>(valid_prefix);
                            scores_row.head(vp_i).noalias() =
                                q_mat.row(i_idx) * k_valid.topRows(vp_i).transpose();
                            const double inv_sum = softmax_scores_to_double(
                                scores_row.data(), valid_prefix, scale_d, ws.exp_d);
                            for (std::size_t u = 0; u < valid_prefix; ++u) {
                                p_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u])) =
                                    static_cast<float>(ws.exp_d[u] * inv_sum);
                            }
                        }
                    }
                }
            }
        }
    }

    // Step 2: Run attention dropout serially outside OpenMP for thread-invariant determinism.
    // Avoid cloning probs/weights when the caller sets need_weights == false.
    Tensor weights;
    const float* w_ptr = nullptr;
    if (active_dropout) {
        weights = attn_dropout_.forward(probs);
        w_ptr = weights.data();
    } else if (need_weights && grad_enabled) {
        weights = probs.clone();
        w_ptr = weights.data();
    } else {
        w_ptr = probs.data();
    }

    // Step 3: Compute context output.
    if (!has_mask) {
#ifdef _OPENMP
        const int num_threads_o = compute_parallel_threads(
            total_bh, saturating_mul3(seq_q, seq_k, d_v), kMinOmpAttentionOps);
#pragma omp parallel for schedule(static) num_threads(num_threads_o) if (num_threads_o > 1)
#endif
        for (Eigen::Index bh_i = 0; bh_i < total_bh; ++bh_i) {
            const std::size_t bh = static_cast<std::size_t>(bh_i);
            const std::size_t b = bh / n_heads;
            const std::size_t h = bh % n_heads;
            const std::size_t kv_h = h / group_size;

            const Eigen::Map<const RowMajorMatrixXf> w_mat(w_ptr + bh * p_stride, t_q_i, t_k_i);
            const Eigen::Map<const RowMajorMatrixXf> v_mat(
                v_ptr + b * v_batch_stride + kv_h * v_head_stride, t_k_i, d_v_i);
            Eigen::Map<RowMajorMatrixXf> o_mat(o_ptr + bh * o_stride, t_q_i, d_v_i);

            if (!is_causal) {
                o_mat.noalias() = w_mat * v_mat;
            } else {
                for (std::size_t i = 0; i < seq_q; ++i) {
                    const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                    const Eigen::Index valid_len_i =
                        static_cast<Eigen::Index>(std::min(seq_k, query_position_offset + i + 1));
                    o_mat.row(i_idx).noalias() =
                        w_mat.row(i_idx).head(valid_len_i) * v_mat.topRows(valid_len_i);
                }
            }
        }
    } else {
#ifdef _OPENMP
        const int num_threads_o =
            compute_parallel_threads(total_bkv,
                                     saturating_mul3(group_size, seq_q, saturating_mul(seq_k, d_v)),
                                     kMinOmpAttentionOps);
#else
        const int num_threads_o = 1;
#endif
        scratch_->ensure_threads(num_threads_o);
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads_o) if (num_threads_o > 1)
#endif
        {
            ThreadScratch& ws = scratch_->threads[static_cast<std::size_t>(current_thread_index())];
            ws.valid_idx.reserve(seq_k);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index bkv_i = 0; bkv_i < total_bkv; ++bkv_i) {
                const std::size_t bkv = static_cast<std::size_t>(bkv_i);
                const std::size_t b = bkv / n_kv_heads;
                const std::size_t kv_h = bkv % n_kv_heads;
                collect_valid_indices(mask_ptr + b * seq_k, seq_k, ws.valid_idx);
                const std::size_t n_valid = ws.valid_idx.size();
                if (n_valid == 0) {
                    for (std::size_t g = 0; g < group_size; ++g) {
                        const std::size_t h = kv_h * group_size + g;
                        const std::size_t bh = b * n_heads + h;
                        Eigen::Map<RowMajorMatrixXf>(o_ptr + bh * o_stride, t_q_i, d_v_i).setZero();
                    }
                    continue;
                }

                const Eigen::Index n_valid_i = static_cast<Eigen::Index>(n_valid);
                const Eigen::Map<const RowMajorMatrixXf> v_mat(
                    v_ptr + b * v_batch_stride + kv_h * v_head_stride, t_k_i, d_v_i);
                auto v_valid = reserve_matrix_view(ws.v_valid, n_valid_i, d_v_i);
                gather_rows(v_mat, ws.valid_idx, v_valid);

                for (std::size_t g = 0; g < group_size; ++g) {
                    const std::size_t h = kv_h * group_size + g;
                    const std::size_t bh = b * n_heads + h;
                    const Eigen::Map<const RowMajorMatrixXf> w_mat(
                        w_ptr + bh * p_stride, t_q_i, t_k_i);
                    Eigen::Map<RowMajorMatrixXf> o_mat(o_ptr + bh * o_stride, t_q_i, d_v_i);

                    if (!is_causal) {
                        auto w_valid = reserve_matrix_view(ws.w_valid, t_q_i, n_valid_i);
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            for (std::size_t u = 0; u < n_valid; ++u) {
                                w_valid(i_idx, static_cast<Eigen::Index>(u)) =
                                    w_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u]));
                            }
                        }
                        o_mat.noalias() = w_valid * v_valid;
                    } else {
                        auto w_row = reserve_row_view(ws.w_row, n_valid_i);
                        std::size_t valid_prefix = 0;
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            const std::size_t key_limit =
                                std::min(seq_k, query_position_offset + i + 1);
                            while (valid_prefix < n_valid &&
                                   ws.valid_idx[valid_prefix] < key_limit) {
                                ++valid_prefix;
                            }
                            if (valid_prefix == 0) {
                                o_mat.row(i_idx).setZero();
                                continue;
                            }
                            const Eigen::Index vp_i = static_cast<Eigen::Index>(valid_prefix);
                            for (std::size_t u = 0; u < valid_prefix; ++u) {
                                w_row(static_cast<Eigen::Index>(u)) =
                                    w_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u]));
                            }
                            o_mat.row(i_idx).noalias() = w_row.head(vp_i) * v_valid.topRows(vp_i);
                        }
                    }
                }
            }
        }
    }

    if (grad_enabled) {
        cached_q_.copy_from(q_view);
        cached_k_.copy_from(k_view);
        cached_v_.copy_from(v_view);
        cached_probs_ = std::move(probs);
        if (has_mask) {
            cached_mask_.copy_from(*validated_mask);
        } else {
            cached_mask_ = IntTensor{};
        }
        has_cached_mask_ = has_mask;
        cached_is_causal_ = is_causal;
        cached_had_active_dropout_ = active_dropout;
        cached_query_position_offset_ = query_position_offset;
        cached_output_shape_ = output_shape;

        if (!need_weights) {
            cached_weights_ = active_dropout ? std::move(weights) : cached_probs_;
            return SDPAOutput{std::move(output), Tensor{}};
        }
        // Isolate cached weights from caller mutations when returning weights.
        cached_weights_ = active_dropout ? weights.clone() : cached_probs_;
        return SDPAOutput{std::move(output), std::move(weights)};
    }

    if (!need_weights) {
        return SDPAOutput{std::move(output), Tensor{}};
    }
    return SDPAOutput{std::move(output), active_dropout ? std::move(weights) : std::move(probs)};
}

SDPABackward ScaledDotProductAttention::backward(const Tensor& grad_output) {
    detail::validate_backward_input(cached_output_shape_, grad_output, "ScaledDotProductAttention");

    const Tensor dy_c = grad_output.contiguous();
    const std::size_t batch = cached_q_.dim(0);
    const std::size_t n_heads = cached_q_.dim(1);
    const std::size_t seq_q = cached_q_.dim(2);
    const std::size_t d_k = cached_q_.dim(3);
    const std::size_t n_kv_heads = cached_k_.dim(1);
    const std::size_t seq_k = cached_k_.dim(2);
    const std::size_t d_v = cached_v_.dim(3);
    const std::size_t group_size = n_heads / n_kv_heads;
    const double scale_d = 1.0 / std::sqrt(static_cast<double>(d_k));

    Tensor grad_q(cached_q_.shape());
    Tensor grad_k(cached_k_.shape());
    Tensor grad_v(cached_v_.shape());
    Tensor d_p_drop(cached_probs_.shape());

    const Eigen::Index t_q_i = static_cast<Eigen::Index>(seq_q);
    const Eigen::Index t_k_i = static_cast<Eigen::Index>(seq_k);
    const Eigen::Index d_k_i = static_cast<Eigen::Index>(d_k);
    const Eigen::Index d_v_i = static_cast<Eigen::Index>(d_v);
    const std::size_t q_stride = seq_q * d_k;
    const std::size_t k_stride = seq_k * d_k;
    const std::size_t v_stride = seq_k * d_v;
    const std::size_t p_stride = seq_q * seq_k;
    const std::size_t o_stride = seq_q * d_v;
    const Eigen::Index total_bkv = static_cast<Eigen::Index>(batch * n_kv_heads);

    const float* q_ptr = cached_q_.data();
    const float* k_ptr = cached_k_.data();
    const float* v_ptr = cached_v_.data();
    const float* p_ptr = cached_probs_.data();
    const float* w_ptr = cached_weights_.data();
    const float* do_ptr = dy_c.data();
    const std::int32_t* mask_ptr = has_cached_mask_ ? cached_mask_.data() : nullptr;

    float* dq_ptr = grad_q.data();
    float* dk_ptr = grad_k.data();
    float* dv_ptr = grad_v.data();
    float* dp_drop_ptr = d_p_drop.data();

    if (!scratch_) {
        scratch_ = std::make_unique<ScratchState>();
    }

#ifdef _OPENMP
    const int num_threads_dv =
        compute_parallel_threads(total_bkv,
                                 saturating_mul3(group_size, seq_q, saturating_mul(seq_k, d_v)),
                                 kMinOmpAttentionOps);
    const int num_threads_dk =
        compute_parallel_threads(total_bkv,
                                 saturating_mul3(group_size, seq_q, saturating_mul(seq_k, d_k)),
                                 kMinOmpAttentionOps);
#else
    const int num_threads_dv = 1;
    const int num_threads_dk = 1;
#endif
    scratch_->ensure_threads(std::max(num_threads_dv, num_threads_dk));

    // Step 1: Compute dP_drop and dV in parallel over (b, kv_h) with zero atomics.
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads_dv) if (num_threads_dv > 1)
#endif
    {
        ThreadScratch& ws = scratch_->threads[static_cast<std::size_t>(current_thread_index())];
        if (has_cached_mask_) {
            ws.valid_idx.reserve(seq_k);
            ws.active_q_idx.reserve(seq_q);
        }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Eigen::Index bkv_i = 0; bkv_i < total_bkv; ++bkv_i) {
            const std::size_t bkv = static_cast<std::size_t>(bkv_i);
            const std::size_t b = bkv / n_kv_heads;
            const std::size_t kv_h = bkv % n_kv_heads;

            const Eigen::Map<const RowMajorMatrixXf> v_mat(v_ptr + bkv * v_stride, t_k_i, d_v_i);
            Eigen::Map<RowMajorMatrixXf> dv_mat(dv_ptr + bkv * v_stride, t_k_i, d_v_i);

            if (!has_cached_mask_) {
                for (std::size_t g = 0; g < group_size; ++g) {
                    const std::size_t h = kv_h * group_size + g;
                    const std::size_t bh = b * n_heads + h;

                    const Eigen::Map<const RowMajorMatrixXf> do_mat(
                        do_ptr + bh * o_stride, t_q_i, d_v_i);
                    const Eigen::Map<const RowMajorMatrixXf> w_mat(
                        w_ptr + bh * p_stride, t_q_i, t_k_i);
                    Eigen::Map<RowMajorMatrixXf> dp_drop_mat(
                        dp_drop_ptr + bh * p_stride, t_q_i, t_k_i);

                    if (!cached_is_causal_) {
                        dp_drop_mat.noalias() = do_mat * v_mat.transpose();
                        dv_mat.noalias() += w_mat.transpose() * do_mat;
                    } else {
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            // Skip zero-gradient rows so 0.0f * NaN/Inf in future tokens cannot leak.
                            if (is_row_all_zero(do_mat.row(i_idx))) {
                                continue;
                            }
                            const Eigen::Index valid_len_i = static_cast<Eigen::Index>(
                                std::min(seq_k, cached_query_position_offset_ + i + 1));
                            dp_drop_mat.row(i_idx).head(valid_len_i).noalias() =
                                do_mat.row(i_idx) * v_mat.topRows(valid_len_i).transpose();
                            dv_mat.topRows(valid_len_i).noalias() +=
                                w_mat.row(i_idx).head(valid_len_i).transpose() * do_mat.row(i_idx);
                        }
                    }
                }
            } else {
                collect_valid_indices(mask_ptr + b * seq_k, seq_k, ws.valid_idx);
                const std::size_t n_valid = ws.valid_idx.size();
                if (n_valid == 0) {
                    continue;
                }
                const Eigen::Index n_valid_i = static_cast<Eigen::Index>(n_valid);
                auto v_valid = reserve_matrix_view(ws.v_valid, n_valid_i, d_v_i);
                auto dv_valid = reserve_matrix_view(ws.dv_valid, n_valid_i, d_v_i);
                gather_rows(v_mat, ws.valid_idx, v_valid);
                dv_valid.setZero();

                for (std::size_t g = 0; g < group_size; ++g) {
                    const std::size_t h = kv_h * group_size + g;
                    const std::size_t bh = b * n_heads + h;

                    const Eigen::Map<const RowMajorMatrixXf> do_mat(
                        do_ptr + bh * o_stride, t_q_i, d_v_i);
                    const Eigen::Map<const RowMajorMatrixXf> w_mat(
                        w_ptr + bh * p_stride, t_q_i, t_k_i);
                    Eigen::Map<RowMajorMatrixXf> dp_drop_mat(
                        dp_drop_ptr + bh * p_stride, t_q_i, t_k_i);

                    if (!cached_is_causal_) {
                        collect_active_query_rows(do_mat, seq_q, ws.active_q_idx);
                        const std::size_t n_active = ws.active_q_idx.size();
                        if (n_active == 0) {
                            continue;
                        }
                        const Eigen::Index n_active_i = static_cast<Eigen::Index>(n_active);
                        auto dp_valid = reserve_matrix_view(ws.dp_valid, n_active_i, n_valid_i);
                        auto w_valid = reserve_matrix_view(ws.w_valid, n_active_i, n_valid_i);
                        if (n_active == seq_q) {
                            dp_valid.noalias() = do_mat * v_valid.transpose();
                            for (std::size_t i = 0; i < seq_q; ++i) {
                                const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                                for (std::size_t u = 0; u < n_valid; ++u) {
                                    w_valid(i_idx, static_cast<Eigen::Index>(u)) =
                                        w_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u]));
                                }
                            }
                            dv_valid.noalias() += w_valid.transpose() * do_mat;
                            for (std::size_t i = 0; i < seq_q; ++i) {
                                const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                                for (std::size_t u = 0; u < n_valid; ++u) {
                                    dp_drop_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u])) =
                                        dp_valid(i_idx, static_cast<Eigen::Index>(u));
                                }
                            }
                        } else {
                            auto do_active = reserve_matrix_view(ws.do_active, n_active_i, d_v_i);
                            gather_rows(do_mat, ws.active_q_idx, do_active);
                            dp_valid.noalias() = do_active * v_valid.transpose();
                            for (std::size_t r = 0; r < n_active; ++r) {
                                const Eigen::Index r_idx = static_cast<Eigen::Index>(r);
                                const Eigen::Index q_idx =
                                    static_cast<Eigen::Index>(ws.active_q_idx[r]);
                                for (std::size_t u = 0; u < n_valid; ++u) {
                                    w_valid(r_idx, static_cast<Eigen::Index>(u)) =
                                        w_mat(q_idx, static_cast<Eigen::Index>(ws.valid_idx[u]));
                                }
                            }
                            dv_valid.noalias() += w_valid.transpose() * do_active;
                            for (std::size_t r = 0; r < n_active; ++r) {
                                const Eigen::Index r_idx = static_cast<Eigen::Index>(r);
                                const Eigen::Index q_idx =
                                    static_cast<Eigen::Index>(ws.active_q_idx[r]);
                                for (std::size_t u = 0; u < n_valid; ++u) {
                                    dp_drop_mat(q_idx, static_cast<Eigen::Index>(ws.valid_idx[u])) =
                                        dp_valid(r_idx, static_cast<Eigen::Index>(u));
                                }
                            }
                        }
                    } else {
                        auto dp_row = reserve_row_view(ws.dp_row, n_valid_i);
                        auto w_row = reserve_row_view(ws.w_row, n_valid_i);
                        std::size_t valid_prefix = 0;
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            const std::size_t key_limit =
                                std::min(seq_k, cached_query_position_offset_ + i + 1);
                            while (valid_prefix < n_valid &&
                                   ws.valid_idx[valid_prefix] < key_limit) {
                                ++valid_prefix;
                            }
                            if (valid_prefix == 0 || is_row_all_zero(do_mat.row(i_idx))) {
                                continue;
                            }
                            const Eigen::Index vp_i = static_cast<Eigen::Index>(valid_prefix);
                            dp_row.head(vp_i).noalias() =
                                do_mat.row(i_idx) * v_valid.topRows(vp_i).transpose();
                            for (std::size_t u = 0; u < valid_prefix; ++u) {
                                w_row(static_cast<Eigen::Index>(u)) =
                                    w_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u]));
                                dp_drop_mat(i_idx, static_cast<Eigen::Index>(ws.valid_idx[u])) =
                                    dp_row(static_cast<Eigen::Index>(u));
                            }
                            dv_valid.topRows(vp_i).noalias() +=
                                w_row.head(vp_i).transpose() * do_mat.row(i_idx);
                        }
                    }
                }
                scatter_rows_memcpy(dv_valid, ws.valid_idx, dv_mat);
            }
        }
    }

    // Step 2: Run attention dropout backward serially outside OpenMP.
    const Tensor d_p = cached_had_active_dropout_ ? attn_dropout_.backward(d_p_drop) : d_p_drop;
    const float* dp_ptr = d_p.data();

    // Step 3: Compute softmax Jacobian, dQ, and dK in parallel over (b, kv_h) with zero atomics.
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads_dk) if (num_threads_dk > 1)
#endif
    {
        ThreadScratch& ws = scratch_->threads[static_cast<std::size_t>(current_thread_index())];
        if (has_cached_mask_) {
            ws.valid_idx.reserve(seq_k);
            ws.active_q_idx.reserve(seq_q);
        }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Eigen::Index bkv_i = 0; bkv_i < total_bkv; ++bkv_i) {
            const std::size_t bkv = static_cast<std::size_t>(bkv_i);
            const std::size_t b = bkv / n_kv_heads;
            const std::size_t kv_h = bkv % n_kv_heads;

            const Eigen::Map<const RowMajorMatrixXf> k_mat(k_ptr + bkv * k_stride, t_k_i, d_k_i);
            Eigen::Map<RowMajorMatrixXf> dk_mat(dk_ptr + bkv * k_stride, t_k_i, d_k_i);

            if (!has_cached_mask_) {
                for (std::size_t g = 0; g < group_size; ++g) {
                    const std::size_t h = kv_h * group_size + g;
                    const std::size_t bh = b * n_heads + h;

                    const Eigen::Map<const RowMajorMatrixXf> q_mat(
                        q_ptr + bh * q_stride, t_q_i, d_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> p_mat(
                        p_ptr + bh * p_stride, t_q_i, t_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> dp_mat(
                        dp_ptr + bh * p_stride, t_q_i, t_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> do_mat(
                        do_ptr + bh * o_stride, t_q_i, d_v_i);
                    Eigen::Map<RowMajorMatrixXf> dq_mat(dq_ptr + bh * q_stride, t_q_i, d_k_i);

                    if (!cached_is_causal_) {
                        auto ds_mat = reserve_matrix_view(ws.ds_mat, t_q_i, t_k_i);
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            double dot_i = 0.0;
                            for (std::size_t j = 0; j < seq_k; ++j) {
                                const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                                dot_i += static_cast<double>(p_mat(i_idx, j_idx)) *
                                         static_cast<double>(dp_mat(i_idx, j_idx));
                            }
                            for (std::size_t j = 0; j < seq_k; ++j) {
                                const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                                const double p_val = static_cast<double>(p_mat(i_idx, j_idx));
                                const double dp_val = static_cast<double>(dp_mat(i_idx, j_idx));
                                ds_mat(i_idx, j_idx) =
                                    static_cast<float>(scale_d * p_val * (dp_val - dot_i));
                            }
                        }
                        dq_mat.noalias() = ds_mat * k_mat;
                        dk_mat.noalias() += ds_mat.transpose() * q_mat;
                    } else {
                        auto ds_row = reserve_row_view(ws.ds_row, t_k_i);
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            // Skip zero-gradient rows so 0.0f * NaN/Inf in future tokens cannot leak.
                            if (is_row_all_zero(do_mat.row(i_idx))) {
                                continue;
                            }
                            const std::size_t valid_len =
                                std::min(seq_k, cached_query_position_offset_ + i + 1);
                            const Eigen::Index valid_len_i = static_cast<Eigen::Index>(valid_len);
                            double dot_i = 0.0;
                            for (std::size_t j = 0; j < valid_len; ++j) {
                                const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                                dot_i += static_cast<double>(p_mat(i_idx, j_idx)) *
                                         static_cast<double>(dp_mat(i_idx, j_idx));
                            }
                            for (std::size_t j = 0; j < valid_len; ++j) {
                                const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                                const double p_val = static_cast<double>(p_mat(i_idx, j_idx));
                                const double dp_val = static_cast<double>(dp_mat(i_idx, j_idx));
                                ds_row(j_idx) =
                                    static_cast<float>(scale_d * p_val * (dp_val - dot_i));
                            }
                            dq_mat.row(i_idx).noalias() =
                                ds_row.head(valid_len_i) * k_mat.topRows(valid_len_i);
                            dk_mat.topRows(valid_len_i).noalias() +=
                                ds_row.head(valid_len_i).transpose() * q_mat.row(i_idx);
                        }
                    }
                }
            } else {
                collect_valid_indices(mask_ptr + b * seq_k, seq_k, ws.valid_idx);
                const std::size_t n_valid = ws.valid_idx.size();
                if (n_valid == 0) {
                    continue;
                }
                const Eigen::Index n_valid_i = static_cast<Eigen::Index>(n_valid);
                auto k_valid = reserve_matrix_view(ws.k_valid, n_valid_i, d_k_i);
                auto dk_valid = reserve_matrix_view(ws.dk_valid, n_valid_i, d_k_i);
                gather_rows(k_mat, ws.valid_idx, k_valid);
                dk_valid.setZero();

                for (std::size_t g = 0; g < group_size; ++g) {
                    const std::size_t h = kv_h * group_size + g;
                    const std::size_t bh = b * n_heads + h;

                    const Eigen::Map<const RowMajorMatrixXf> q_mat(
                        q_ptr + bh * q_stride, t_q_i, d_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> p_mat(
                        p_ptr + bh * p_stride, t_q_i, t_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> dp_mat(
                        dp_ptr + bh * p_stride, t_q_i, t_k_i);
                    const Eigen::Map<const RowMajorMatrixXf> do_mat(
                        do_ptr + bh * o_stride, t_q_i, d_v_i);
                    Eigen::Map<RowMajorMatrixXf> dq_mat(dq_ptr + bh * q_stride, t_q_i, d_k_i);

                    if (!cached_is_causal_) {
                        collect_active_query_rows(do_mat, seq_q, ws.active_q_idx);
                        const std::size_t n_active = ws.active_q_idx.size();
                        if (n_active == 0) {
                            continue;
                        }
                        const Eigen::Index n_active_i = static_cast<Eigen::Index>(n_active);
                        auto ds_valid = reserve_matrix_view(ws.ds_mat, n_active_i, n_valid_i);
                        for (std::size_t r = 0; r < n_active; ++r) {
                            const Eigen::Index r_idx = static_cast<Eigen::Index>(r);
                            const Eigen::Index i_idx =
                                static_cast<Eigen::Index>(ws.active_q_idx[r]);
                            double dot_i = 0.0;
                            for (std::size_t u = 0; u < n_valid; ++u) {
                                const Eigen::Index j_idx =
                                    static_cast<Eigen::Index>(ws.valid_idx[u]);
                                dot_i += static_cast<double>(p_mat(i_idx, j_idx)) *
                                         static_cast<double>(dp_mat(i_idx, j_idx));
                            }
                            for (std::size_t u = 0; u < n_valid; ++u) {
                                const Eigen::Index j_idx =
                                    static_cast<Eigen::Index>(ws.valid_idx[u]);
                                const double p_val = static_cast<double>(p_mat(i_idx, j_idx));
                                const double dp_val = static_cast<double>(dp_mat(i_idx, j_idx));
                                ds_valid(r_idx, static_cast<Eigen::Index>(u)) =
                                    static_cast<float>(scale_d * p_val * (dp_val - dot_i));
                            }
                        }
                        if (n_active == seq_q) {
                            dq_mat.noalias() = ds_valid * k_valid;
                            dk_valid.noalias() += ds_valid.transpose() * q_mat;
                        } else {
                            auto q_active = reserve_matrix_view(ws.q_active, n_active_i, d_k_i);
                            auto dq_active = reserve_matrix_view(ws.dq_active, n_active_i, d_k_i);
                            gather_rows(q_mat, ws.active_q_idx, q_active);
                            dq_active.noalias() = ds_valid * k_valid;
                            dk_valid.noalias() += ds_valid.transpose() * q_active;
                            scatter_rows_memcpy(dq_active, ws.active_q_idx, dq_mat);
                        }
                    } else {
                        auto ds_row = reserve_row_view(ws.ds_row, n_valid_i);
                        std::size_t valid_prefix = 0;
                        for (std::size_t i = 0; i < seq_q; ++i) {
                            const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                            const std::size_t key_limit =
                                std::min(seq_k, cached_query_position_offset_ + i + 1);
                            while (valid_prefix < n_valid &&
                                   ws.valid_idx[valid_prefix] < key_limit) {
                                ++valid_prefix;
                            }
                            if (valid_prefix == 0 || is_row_all_zero(do_mat.row(i_idx))) {
                                continue;
                            }
                            const Eigen::Index vp_i = static_cast<Eigen::Index>(valid_prefix);
                            double dot_i = 0.0;
                            for (std::size_t u = 0; u < valid_prefix; ++u) {
                                const Eigen::Index j_idx =
                                    static_cast<Eigen::Index>(ws.valid_idx[u]);
                                dot_i += static_cast<double>(p_mat(i_idx, j_idx)) *
                                         static_cast<double>(dp_mat(i_idx, j_idx));
                            }
                            for (std::size_t u = 0; u < valid_prefix; ++u) {
                                const Eigen::Index j_idx =
                                    static_cast<Eigen::Index>(ws.valid_idx[u]);
                                const double p_val = static_cast<double>(p_mat(i_idx, j_idx));
                                const double dp_val = static_cast<double>(dp_mat(i_idx, j_idx));
                                ds_row(static_cast<Eigen::Index>(u)) =
                                    static_cast<float>(scale_d * p_val * (dp_val - dot_i));
                            }
                            dq_mat.row(i_idx).noalias() = ds_row.head(vp_i) * k_valid.topRows(vp_i);
                            dk_valid.topRows(vp_i).noalias() +=
                                ds_row.head(vp_i).transpose() * q_mat.row(i_idx);
                        }
                    }
                }
                scatter_rows_memcpy(dk_valid, ws.valid_idx, dk_mat);
            }
        }
    }

    return SDPABackward{std::move(grad_q), std::move(grad_k), std::move(grad_v)};
}

void ScaledDotProductAttention::clear_cache() noexcept {
    cached_q_ = Tensor{};
    cached_k_ = Tensor{};
    cached_v_ = Tensor{};
    cached_probs_ = Tensor{};
    cached_weights_ = Tensor{};
    cached_mask_ = IntTensor{};
    cached_output_shape_ = TensorShape{};
    has_cached_mask_ = false;
    cached_is_causal_ = false;
    cached_had_active_dropout_ = false;
    cached_query_position_offset_ = 0;
    scratch_.reset();
}

void ScaledDotProductAttention::set_training(bool training) {
    training_ = training;
    attn_dropout_.set_training(training);
}

bool ScaledDotProductAttention::is_training() const noexcept {
    return training_;
}

float ScaledDotProductAttention::attn_dropout() const noexcept {
    return attn_dropout_p_;
}

MultiHeadAttention::MultiHeadAttention(const MultiHeadAttentionConfig& config)
    : embed_dim_(validate_mha_config(config)),
      n_heads_(config.n_heads),
      n_kv_heads_(config.n_kv_heads == 0 ? config.n_heads : config.n_kv_heads),
      head_dim_(embed_dim_ / n_heads_),
      is_cross_attention_(config.is_cross_attention),
      is_causal_(config.is_causal),
      use_bias_(config.use_bias),
      o_proj_(embed_dim_,
              embed_dim_,
              InitStrategy::Xavier,
              pick_mha_seed(config.seed, is_cross_attention_ ? 3U : 1U),
              use_bias_),
      sdpa_(config.attn_dropout, pick_mha_seed(config.seed, is_cross_attention_ ? 4U : 2U)) {
    const auto seeds = detail::derive_distinct_seeds<5>(config.seed);
    if (is_cross_attention_) {
        const Eigen::Index q_dim = n_heads_ * head_dim_;
        const Eigen::Index kv_dim = n_kv_heads_ * head_dim_;
        q_proj_ =
            std::make_unique<Linear>(embed_dim_, q_dim, InitStrategy::Xavier, seeds[0], use_bias_);
        k_proj_ =
            std::make_unique<Linear>(embed_dim_, kv_dim, InitStrategy::Xavier, seeds[1], use_bias_);
        v_proj_ =
            std::make_unique<Linear>(embed_dim_, kv_dim, InitStrategy::Xavier, seeds[2], use_bias_);
    } else {
        const Eigen::Index qkv_dim = (n_heads_ + 2 * n_kv_heads_) * head_dim_;
        qkv_proj_ = std::make_unique<Linear>(
            embed_dim_, qkv_dim, InitStrategy::Xavier, seeds[0], use_bias_);
    }
    if (config.use_rope) {
        rope_ = std::make_unique<RotaryPositionalEmbedding>(
            head_dim_, config.rope_max_seq_len, config.rope_base);
    }
}

Tensor MultiHeadAttention::forward(const Tensor& input,
                                   const std::optional<IntTensor>& key_padding_mask,
                                   std::size_t position_offset) {
    if (is_cross_attention_) {
        throw std::logic_error(
            "MultiHeadAttention::forward cannot be called in cross-attention mode");
    }
    constexpr const char* kCaller = "MultiHeadAttention::forward";
    validate_rank3_tensor(input, embed_dim_, "input", kCaller);

    const std::size_t batch = input.dim(0);
    const std::size_t seq_len = input.dim(1);
    const std::size_t n_heads = static_cast<std::size_t>(n_heads_);
    const std::size_t n_kv_heads = static_cast<std::size_t>(n_kv_heads_);
    const std::size_t head_dim = static_cast<std::size_t>(head_dim_);
    // In Phase 4 (no KVCache), T_k == T_q; with a KVCache in Stage 5, validate against cache_len + T_q.
    const std::size_t seq_k = seq_len;

    std::optional<IntTensor> validated_mask;
    if (key_padding_mask.has_value()) {
        validated_mask = validate_padding_mask_contiguous(*key_padding_mask, batch, seq_k, kCaller);
    }
    if (rope_ != nullptr) {
        detail::validate_seq_offset_bounds(
            position_offset, seq_len, static_cast<std::size_t>(rope_->max_seq_len()), kCaller);
    }

    const Tensor qkv = qkv_proj_->forward(input);
    auto [q, k, v] = split_qkv_heads(qkv, batch, seq_len, n_heads, n_kv_heads, head_dim);

    if (rope_ != nullptr) {
        q = rope_->forward(q, position_offset);
        k = rope_->forward(k, position_offset);
    }

    // Phase 5 KVCache insertion seam: append k/v and pass cache_len as query_position_offset.
    const IntTensor* mask_ptr = validated_mask.has_value() ? &(*validated_mask) : nullptr;
    auto sdpa_out = sdpa_.forward_validated(q, k, v, is_causal_, mask_ptr, 0, false);
    const Tensor merged = merge_heads(sdpa_out.output, batch, n_heads, seq_len, head_dim);
    Tensor output = o_proj_.forward(merged);

    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::Self;
        cached_output_shape_ = output.shape();
        cached_batch_ = batch;
        cached_seq_q_ = seq_len;
        cached_seq_k_ = seq_k;
        cached_position_offset_ = position_offset;
    }

    return output;
}

Tensor MultiHeadAttention::forward_cross(const Tensor& query,
                                         const Tensor& key,
                                         const Tensor& value,
                                         const std::optional<IntTensor>& key_padding_mask) {
    if (!is_cross_attention_) {
        throw std::logic_error(
            "MultiHeadAttention::forward_cross cannot be called in self-attention mode");
    }
    constexpr const char* kCaller = "MultiHeadAttention::forward_cross";
    validate_rank3_tensor(query, embed_dim_, "query", kCaller);
    validate_rank3_tensor(key, embed_dim_, "key", kCaller);
    validate_rank3_tensor(value, embed_dim_, "value", kCaller);

    const std::size_t batch = query.dim(0);
    const std::size_t seq_q = query.dim(1);
    const std::size_t seq_k = key.dim(1);
    if (key.dim(0) != batch || value.dim(0) != batch) {
        throw std::invalid_argument(
            "MultiHeadAttention::forward_cross batch dimensions must match");
    }
    if (value.dim(1) != seq_k) {
        throw std::invalid_argument(
            "MultiHeadAttention::forward_cross key and value sequence lengths must match");
    }
    std::optional<IntTensor> validated_mask;
    if (key_padding_mask.has_value()) {
        validated_mask = validate_padding_mask_contiguous(*key_padding_mask, batch, seq_k, kCaller);
    }

    const std::size_t n_heads = static_cast<std::size_t>(n_heads_);
    const std::size_t n_kv_heads = static_cast<std::size_t>(n_kv_heads_);
    const std::size_t head_dim = static_cast<std::size_t>(head_dim_);

    const Tensor q_lin = q_proj_->forward(query);
    const Tensor k_lin = k_proj_->forward(key);
    const Tensor v_lin = v_proj_->forward(value);

    const Tensor q = split_heads(q_lin, batch, seq_q, n_heads, head_dim);
    const Tensor k = split_heads(k_lin, batch, seq_k, n_kv_heads, head_dim);
    const Tensor v = split_heads(v_lin, batch, seq_k, n_kv_heads, head_dim);

    const IntTensor* mask_ptr = validated_mask.has_value() ? &(*validated_mask) : nullptr;
    auto sdpa_out = sdpa_.forward_validated(q, k, v, is_causal_, mask_ptr, 0, false);
    const Tensor merged = merge_heads(sdpa_out.output, batch, n_heads, seq_q, head_dim);
    Tensor output = o_proj_.forward(merged);

    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::Cross;
        cached_output_shape_ = output.shape();
        cached_batch_ = batch;
        cached_seq_q_ = seq_q;
        cached_seq_k_ = seq_k;
        cached_position_offset_ = 0;
    }

    return output;
}

Tensor MultiHeadAttention::forward_cached(const Tensor& input,
                                          KVCache& kv_cache,
                                          std::size_t layer_idx,
                                          const std::optional<IntTensor>& key_padding_mask) {
    if (is_grad_enabled()) {
        throw std::logic_error("MultiHeadAttention::forward_cached requires an active NoGradGuard");
    }
    if (is_cross_attention_) {
        throw std::logic_error(
            "MultiHeadAttention::forward_cached cannot be called in cross-attention mode");
    }
    if (is_training()) {
        throw std::logic_error(
            "MultiHeadAttention::forward_cached requires evaluation mode (set_training(false))");
    }
    if (!is_causal_) {
        throw std::logic_error(
            "MultiHeadAttention::forward_cached requires causal self-attention (is_causal == "
            "true)");
    }
    constexpr const char* kCaller = "MultiHeadAttention::forward_cached";
    validate_rank3_tensor(input, embed_dim_, "input", kCaller);

    const std::size_t batch = input.dim(0);
    const std::size_t seq_len = input.dim(1);
    const std::size_t n_heads = static_cast<std::size_t>(n_heads_);
    const std::size_t n_kv_heads = static_cast<std::size_t>(n_kv_heads_);
    const std::size_t head_dim = static_cast<std::size_t>(head_dim_);

    // Bounds-check layer_idx before reading or mutating cache state.
    const std::size_t pos_offset = kv_cache.seq_len(layer_idx);
    if (batch != kv_cache.batch_size()) {
        throw std::invalid_argument(std::string(kCaller) +
                                    " input batch_size does not match KVCache");
    }
    if (n_kv_heads != kv_cache.n_kv_heads()) {
        throw std::invalid_argument(std::string(kCaller) + " n_kv_heads does not match KVCache");
    }
    if (head_dim != kv_cache.head_dim()) {
        throw std::invalid_argument(std::string(kCaller) + " head_dim does not match KVCache");
    }
    if (pos_offset > kv_cache.max_seq_len() || seq_len > kv_cache.max_seq_len() - pos_offset) {
        throw std::invalid_argument(std::string(kCaller) +
                                    " pos_offset + T exceeds KVCache max_seq_len");
    }
    if (rope_ != nullptr) {
        detail::validate_seq_offset_bounds(
            pos_offset, seq_len, static_cast<std::size_t>(rope_->max_seq_len()), kCaller);
    }

    const std::size_t total_kv_len = pos_offset + seq_len;
    std::optional<IntTensor> validated_mask;
    if (key_padding_mask.has_value()) {
        validated_mask =
            validate_padding_mask_contiguous(*key_padding_mask, batch, total_kv_len, kCaller);
    }

    const Tensor qkv = qkv_proj_->forward(input);
    auto [q, k, v] = split_qkv_heads(qkv, batch, seq_len, n_heads, n_kv_heads, head_dim);

    if (rope_ != nullptr) {
        q = rope_->forward(q, pos_offset);
        k = rope_->forward(k, pos_offset);
    }

    kv_cache.append(layer_idx, k, v);
    const Tensor k_cached = kv_cache.keys(layer_idx);
    const Tensor v_cached = kv_cache.values(layer_idx);

    const IntTensor* mask_ptr = validated_mask.has_value() ? &(*validated_mask) : nullptr;
    auto sdpa_out =
        sdpa_.forward_validated(q, k_cached, v_cached, is_causal_, mask_ptr, pos_offset, false);
    const Tensor merged = merge_heads(sdpa_out.output, batch, n_heads, seq_len, head_dim);
    return o_proj_.forward(merged);
}

Tensor MultiHeadAttention::backward(const Tensor& grad_output) {
    if (is_cross_attention_ || cached_mode_ != CachedMode::Self) {
        throw std::logic_error("MultiHeadAttention::backward called before self-attention forward");
    }
    detail::validate_backward_input(cached_output_shape_, grad_output, "MultiHeadAttention");

    const std::size_t n_heads = static_cast<std::size_t>(n_heads_);
    const std::size_t n_kv_heads = static_cast<std::size_t>(n_kv_heads_);
    const std::size_t head_dim = static_cast<std::size_t>(head_dim_);

    const Tensor d_merged = o_proj_.backward(grad_output);
    const Tensor d_sdpa_out =
        split_heads(d_merged, cached_batch_, cached_seq_q_, n_heads, head_dim);
    auto sdpa_grads = sdpa_.backward(d_sdpa_out);

    if (rope_ != nullptr) {
        sdpa_grads.grad_query = rope_->backward(sdpa_grads.grad_query, cached_position_offset_);
        sdpa_grads.grad_key = rope_->backward(sdpa_grads.grad_key, cached_position_offset_);
    }

    const Tensor d_qkv = merge_qkv_heads_grad(sdpa_grads.grad_query,
                                              sdpa_grads.grad_key,
                                              sdpa_grads.grad_value,
                                              cached_batch_,
                                              cached_seq_q_,
                                              n_heads,
                                              n_kv_heads,
                                              head_dim);
    return qkv_proj_->backward(d_qkv);
}

MHACrossBackward MultiHeadAttention::backward_cross(const Tensor& grad_output) {
    if (!is_cross_attention_ || cached_mode_ != CachedMode::Cross) {
        throw std::logic_error("MultiHeadAttention::backward_cross called before forward_cross");
    }
    if (grad_output.shape() != cached_output_shape_) {
        throw std::invalid_argument(
            "MultiHeadAttention::backward_cross grad_output shape does not match forward output");
    }

    const std::size_t n_heads = static_cast<std::size_t>(n_heads_);
    const std::size_t n_kv_heads = static_cast<std::size_t>(n_kv_heads_);
    const std::size_t head_dim = static_cast<std::size_t>(head_dim_);

    const Tensor d_merged = o_proj_.backward(grad_output);
    const Tensor d_sdpa_out =
        split_heads(d_merged, cached_batch_, cached_seq_q_, n_heads, head_dim);
    const auto sdpa_grads = sdpa_.backward(d_sdpa_out);

    const Tensor d_q_lin =
        merge_heads(sdpa_grads.grad_query, cached_batch_, n_heads, cached_seq_q_, head_dim);
    const Tensor d_k_lin =
        merge_heads(sdpa_grads.grad_key, cached_batch_, n_kv_heads, cached_seq_k_, head_dim);
    const Tensor d_v_lin =
        merge_heads(sdpa_grads.grad_value, cached_batch_, n_kv_heads, cached_seq_k_, head_dim);

    return MHACrossBackward{
        q_proj_->backward(d_q_lin),
        k_proj_->backward(d_k_lin),
        v_proj_->backward(d_v_lin),
    };
}

std::vector<Parameter*> MultiHeadAttention::parameters() {
    std::vector<Parameter*> out;
    auto append = [&out](const std::vector<Parameter*>& src) {
        out.insert(out.end(), src.begin(), src.end());
    };
    if (is_cross_attention_) {
        append(q_proj_->parameters());
        append(k_proj_->parameters());
        append(v_proj_->parameters());
    } else {
        append(qkv_proj_->parameters());
    }
    append(o_proj_.parameters());
    return out;
}

std::vector<NamedParameter> MultiHeadAttention::named_parameters() {
    std::vector<NamedParameter> out;
    if (is_cross_attention_) {
        detail::append_prefixed_params(out, q_proj_->named_parameters(), "q_proj.");
        detail::append_prefixed_params(out, k_proj_->named_parameters(), "k_proj.");
        detail::append_prefixed_params(out, v_proj_->named_parameters(), "v_proj.");
    } else {
        detail::append_prefixed_params(out, qkv_proj_->named_parameters(), "qkv_proj.");
    }
    detail::append_prefixed_params(out, o_proj_.named_parameters(), "o_proj.");
    return out;
}

void MultiHeadAttention::zero_grad() {
    if (is_cross_attention_) {
        q_proj_->zero_grad();
        k_proj_->zero_grad();
        v_proj_->zero_grad();
    } else {
        qkv_proj_->zero_grad();
    }
    o_proj_.zero_grad();
}

void MultiHeadAttention::clear_cache() noexcept {
    sdpa_.clear_cache();
    cached_mode_ = CachedMode::None;
    cached_output_shape_ = TensorShape{};
    cached_batch_ = 0;
    cached_seq_q_ = 0;
    cached_seq_k_ = 0;
    cached_position_offset_ = 0;
}

void MultiHeadAttention::set_training(bool training) {
    sdpa_.set_training(training);
}

bool MultiHeadAttention::is_training() const noexcept {
    return sdpa_.is_training();
}

Eigen::Index MultiHeadAttention::embed_dim() const noexcept {
    return embed_dim_;
}

Eigen::Index MultiHeadAttention::n_heads() const noexcept {
    return n_heads_;
}

Eigen::Index MultiHeadAttention::n_kv_heads() const noexcept {
    return n_kv_heads_;
}

Eigen::Index MultiHeadAttention::head_dim() const noexcept {
    return head_dim_;
}

bool MultiHeadAttention::is_cross_attention() const noexcept {
    return is_cross_attention_;
}

bool MultiHeadAttention::is_causal() const noexcept {
    return is_causal_;
}

bool MultiHeadAttention::has_bias() const noexcept {
    return use_bias_;
}

bool MultiHeadAttention::has_rope() const noexcept {
    return rope_ != nullptr;
}

float MultiHeadAttention::attn_dropout() const noexcept {
    return sdpa_.attn_dropout();
}

}  // namespace ai
