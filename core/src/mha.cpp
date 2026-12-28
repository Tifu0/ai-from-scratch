#include "ai/mha.hpp"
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
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ai {

namespace {

#ifdef _OPENMP
int compute_parallel_threads(Eigen::Index work_items) noexcept {
    if (work_items > 1) {
        const int max_threads = omp_get_max_threads();
        const Eigen::Index capped = static_cast<Eigen::Index>(max_threads > 0 ? max_threads : 1);
        return static_cast<int>(std::min<Eigen::Index>(work_items, capped));
    }
    return 1;
}
#endif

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
    const int num_threads = compute_parallel_threads(batch_i);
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
    const int num_threads = compute_parallel_threads(batch_i);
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
    const int num_threads = compute_parallel_threads(batch_i);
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
    const int num_threads = compute_parallel_threads(batch_i);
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

ScaledDotProductAttention::ScaledDotProductAttention(float attn_dropout, std::uint32_t seed)
    : attn_dropout_p_(detail::validate_dropout_prob(attn_dropout, "ScaledDotProductAttention")),
      attn_dropout_(attn_dropout_p_, seed) {}

SDPAOutput ScaledDotProductAttention::forward(const Tensor& query,
                                              const Tensor& key,
                                              const Tensor& value,
                                              bool is_causal,
                                              const std::optional<IntTensor>& key_padding_mask,
                                              std::size_t query_position_offset) {
    constexpr const char* kCaller = "ScaledDotProductAttention::forward";
    validate_rank4_tensor(query, "query", kCaller);
    validate_rank4_tensor(key, "key", kCaller);
    validate_rank4_tensor(value, "value", kCaller);

    const std::size_t batch = query.dim(0);
    const std::size_t n_heads = query.dim(1);
    const std::size_t seq_q = query.dim(2);
    const std::size_t d_k = query.dim(3);
    const std::size_t n_kv_heads = key.dim(1);
    const std::size_t seq_k = key.dim(2);
    const std::size_t d_v = value.dim(3);

    if (key.dim(0) != batch || value.dim(0) != batch) {
        throw std::invalid_argument(
            "ScaledDotProductAttention::forward batch dimensions must match");
    }
    if (key.dim(3) != d_k) {
        throw std::invalid_argument(
            "ScaledDotProductAttention::forward query and key head dims must match");
    }
    if (value.dim(1) != n_kv_heads || value.dim(2) != seq_k) {
        throw std::invalid_argument(
            "ScaledDotProductAttention::forward key and value (H_kv, T_k) must match");
    }
    if (n_heads % n_kv_heads != 0) {
        throw std::invalid_argument(
            "ScaledDotProductAttention::forward H must be divisible by H_kv");
    }
    if (is_causal && (query_position_offset > seq_k || seq_q > seq_k - query_position_offset)) {
        throw std::invalid_argument(
            "ScaledDotProductAttention::forward causal query_position_offset + T_q exceeds T_k");
    }

    const bool has_mask = key_padding_mask.has_value();
    IntTensor mask_c;
    if (has_mask) {
        detail::validate_padding_mask_values(*key_padding_mask, batch, seq_k, kCaller);
        mask_c = key_padding_mask->contiguous();
    }

    const Tensor q_c = query.contiguous();
    const Tensor k_c = key.contiguous();
    const Tensor v_c = value.contiguous();

    const TensorShape weights_shape({batch, n_heads, seq_q, seq_k});
    const TensorShape output_shape({batch, n_heads, seq_q, d_v});
    Tensor probs = Tensor::uninitialized(weights_shape);
    Tensor output = Tensor::uninitialized(output_shape);

    const std::size_t group_size = n_heads / n_kv_heads;
    const double scale_d = 1.0 / std::sqrt(static_cast<double>(d_k));
    const Eigen::Index t_q_i = static_cast<Eigen::Index>(seq_q);
    const Eigen::Index t_k_i = static_cast<Eigen::Index>(seq_k);
    const Eigen::Index d_k_i = static_cast<Eigen::Index>(d_k);
    const Eigen::Index d_v_i = static_cast<Eigen::Index>(d_v);
    const std::size_t q_stride = seq_q * d_k;
    const std::size_t k_stride = seq_k * d_k;
    const std::size_t v_stride = seq_k * d_v;
    const std::size_t p_stride = seq_q * seq_k;
    const std::size_t o_stride = seq_q * d_v;
    const Eigen::Index total_bh = static_cast<Eigen::Index>(batch * n_heads);

    const float* q_ptr = q_c.data();
    const float* k_ptr = k_c.data();
    const float* v_ptr = v_c.data();
    const std::int32_t* mask_ptr = has_mask ? mask_c.data() : nullptr;
    float* p_ptr = probs.data();

    // Step 1: Compute pre-dropout probabilities in parallel over (b, h).
#ifdef _OPENMP
    const int num_threads = compute_parallel_threads(total_bh);
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
    {
        std::vector<std::size_t> valid_idx;
        std::vector<double> scores_d;
        std::vector<double> exp_d;
        exp_d.resize(seq_k);
        if (has_mask) {
            valid_idx.reserve(seq_k);
            scores_d.resize(seq_k);
        }
        RowMajorMatrixXf scores_mat;
        Eigen::RowVectorXf scores_row;
        if (!has_mask && !is_causal) {
            scores_mat.resize(t_q_i, t_k_i);
        } else if (!has_mask && is_causal) {
            scores_row.resize(t_k_i);
        }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Eigen::Index bh_i = 0; bh_i < total_bh; ++bh_i) {
            const std::size_t bh = static_cast<std::size_t>(bh_i);
            const std::size_t b = bh / n_heads;
            const std::size_t h = bh % n_heads;
            const std::size_t kv_h = h / group_size;
            const std::size_t bkv = b * n_kv_heads + kv_h;

            const Eigen::Map<const RowMajorMatrixXf> q_mat(q_ptr + bh * q_stride, t_q_i, d_k_i);
            const Eigen::Map<const RowMajorMatrixXf> k_mat(k_ptr + bkv * k_stride, t_k_i, d_k_i);
            Eigen::Map<RowMajorMatrixXf> p_mat(p_ptr + bh * p_stride, t_q_i, t_k_i);

            if (!has_mask && !is_causal) {
                scores_mat.noalias() = q_mat * k_mat.transpose();
                for (std::size_t i = 0; i < seq_q; ++i) {
                    const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                    double max_s = static_cast<double>(scores_mat(i_idx, 0)) * scale_d;
                    for (std::size_t j = 1; j < seq_k; ++j) {
                        const double s =
                            static_cast<double>(scores_mat(i_idx, static_cast<Eigen::Index>(j))) *
                            scale_d;
                        if (s > max_s) {
                            max_s = s;
                        }
                    }
                    double sum_exp = 0.0;
                    for (std::size_t j = 0; j < seq_k; ++j) {
                        const double s =
                            static_cast<double>(scores_mat(i_idx, static_cast<Eigen::Index>(j))) *
                            scale_d;
                        const double e = std::exp(s - max_s);
                        exp_d[j] = e;
                        sum_exp += e;
                    }
                    const double inv_sum = 1.0 / sum_exp;
                    for (std::size_t j = 0; j < seq_k; ++j) {
                        p_mat(i_idx, static_cast<Eigen::Index>(j)) =
                            static_cast<float>(exp_d[j] * inv_sum);
                    }
                }
            } else if (!has_mask && is_causal) {
                for (std::size_t i = 0; i < seq_q; ++i) {
                    const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                    const std::size_t valid_len = std::min(seq_k, query_position_offset + i + 1);
                    const Eigen::Index valid_len_i = static_cast<Eigen::Index>(valid_len);
                    scores_row.head(valid_len_i).noalias() =
                        q_mat.row(i_idx) * k_mat.topRows(valid_len_i).transpose();

                    double max_s = static_cast<double>(scores_row(0)) * scale_d;
                    for (std::size_t j = 1; j < valid_len; ++j) {
                        const double s =
                            static_cast<double>(scores_row(static_cast<Eigen::Index>(j))) * scale_d;
                        if (s > max_s) {
                            max_s = s;
                        }
                    }
                    double sum_exp = 0.0;
                    for (std::size_t j = 0; j < valid_len; ++j) {
                        const double s =
                            static_cast<double>(scores_row(static_cast<Eigen::Index>(j))) * scale_d;
                        const double e = std::exp(s - max_s);
                        exp_d[j] = e;
                        sum_exp += e;
                    }
                    const double inv_sum = 1.0 / sum_exp;
                    for (std::size_t j = 0; j < valid_len; ++j) {
                        p_mat(i_idx, static_cast<Eigen::Index>(j)) =
                            static_cast<float>(exp_d[j] * inv_sum);
                    }
                    if (valid_len < seq_k) {
                        p_mat.row(i_idx).tail(t_k_i - valid_len_i).setZero();
                    }
                }
            } else {
                const std::int32_t* mask_row = mask_ptr + b * seq_k;
                for (std::size_t i = 0; i < seq_q; ++i) {
                    const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                    const std::size_t key_limit =
                        is_causal ? std::min(seq_k, query_position_offset + i + 1) : seq_k;
                    valid_idx.clear();
                    for (std::size_t j = 0; j < key_limit; ++j) {
                        if (mask_row[j] == 0) {
                            valid_idx.push_back(j);
                        }
                    }
                    p_mat.row(i_idx).setZero();
                    if (valid_idx.empty()) {
                        continue;
                    }
                    const std::size_t valid_count = valid_idx.size();
                    double max_s = -std::numeric_limits<double>::infinity();
                    for (std::size_t u = 0; u < valid_count; ++u) {
                        const Eigen::Index j_idx = static_cast<Eigen::Index>(valid_idx[u]);
                        const double s =
                            static_cast<double>(q_mat.row(i_idx).dot(k_mat.row(j_idx))) * scale_d;
                        scores_d[u] = s;
                        if (s > max_s) {
                            max_s = s;
                        }
                    }
                    double sum_exp = 0.0;
                    for (std::size_t u = 0; u < valid_count; ++u) {
                        const double e = std::exp(scores_d[u] - max_s);
                        exp_d[u] = e;
                        sum_exp += e;
                    }
                    const double inv_sum = 1.0 / sum_exp;
                    for (std::size_t u = 0; u < valid_count; ++u) {
                        p_mat(i_idx, static_cast<Eigen::Index>(valid_idx[u])) =
                            static_cast<float>(exp_d[u] * inv_sum);
                    }
                }
            }
        }
    }

    // Step 2: Run attention dropout serially outside OpenMP for thread-invariant determinism.
    const bool grad_enabled = is_grad_enabled();
    const bool active_dropout = is_training() && attn_dropout_p_ > 0.0f;
    Tensor weights;
    if (active_dropout) {
        weights = attn_dropout_.forward(probs);
    } else if (grad_enabled) {
        weights = probs.clone();
    } else {
        weights = std::move(probs);
    }

    const float* w_ptr = weights.data();
    float* o_ptr = output.data();

    // Step 3: Compute context output in parallel over (b, h).
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index bh_i = 0; bh_i < total_bh; ++bh_i) {
        const std::size_t bh = static_cast<std::size_t>(bh_i);
        const std::size_t b = bh / n_heads;
        const std::size_t h = bh % n_heads;
        const std::size_t kv_h = h / group_size;
        const std::size_t bkv = b * n_kv_heads + kv_h;

        const Eigen::Map<const RowMajorMatrixXf> w_mat(w_ptr + bh * p_stride, t_q_i, t_k_i);
        const Eigen::Map<const RowMajorMatrixXf> v_mat(v_ptr + bkv * v_stride, t_k_i, d_v_i);
        Eigen::Map<RowMajorMatrixXf> o_mat(o_ptr + bh * o_stride, t_q_i, d_v_i);

        if (!has_mask && !is_causal) {
            o_mat.noalias() = w_mat * v_mat;
        } else if (!has_mask && is_causal) {
            for (std::size_t i = 0; i < seq_q; ++i) {
                const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                const Eigen::Index valid_len_i =
                    static_cast<Eigen::Index>(std::min(seq_k, query_position_offset + i + 1));
                o_mat.row(i_idx).noalias() =
                    w_mat.row(i_idx).head(valid_len_i) * v_mat.topRows(valid_len_i);
            }
        } else {
            const std::int32_t* mask_row = mask_ptr + b * seq_k;
            for (std::size_t i = 0; i < seq_q; ++i) {
                const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                const std::size_t key_limit =
                    is_causal ? std::min(seq_k, query_position_offset + i + 1) : seq_k;
                o_mat.row(i_idx).setZero();
                for (std::size_t j = 0; j < key_limit; ++j) {
                    if (mask_row[j] == 0) {
                        const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                        o_mat.row(i_idx).noalias() += w_mat(i_idx, j_idx) * v_mat.row(j_idx);
                    }
                }
            }
        }
    }

    if (grad_enabled) {
        cached_q_.copy_from(q_c);
        cached_k_.copy_from(k_c);
        cached_v_.copy_from(v_c);
        // Keep caches isolated from returned weights so caller mutations cannot corrupt backward.
        cached_probs_ = std::move(probs);
        cached_weights_ = active_dropout ? weights.clone() : cached_probs_;
        if (has_mask) {
            cached_mask_.copy_from(mask_c);
        } else {
            cached_mask_ = IntTensor{};
        }
        has_cached_mask_ = has_mask;
        cached_is_causal_ = is_causal;
        cached_had_active_dropout_ = active_dropout;
        cached_query_position_offset_ = query_position_offset;
        cached_output_shape_ = output_shape;
    }

    return SDPAOutput{std::move(output), std::move(weights)};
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

    // Step 1: Compute dP_drop and dV in parallel over (b, kv_h) with zero atomics.
#ifdef _OPENMP
    const int num_threads = compute_parallel_threads(total_bkv);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index bkv_i = 0; bkv_i < total_bkv; ++bkv_i) {
        const std::size_t bkv = static_cast<std::size_t>(bkv_i);
        const std::size_t b = bkv / n_kv_heads;
        const std::size_t kv_h = bkv % n_kv_heads;

        const Eigen::Map<const RowMajorMatrixXf> v_mat(v_ptr + bkv * v_stride, t_k_i, d_v_i);
        Eigen::Map<RowMajorMatrixXf> dv_mat(dv_ptr + bkv * v_stride, t_k_i, d_v_i);

        for (std::size_t g = 0; g < group_size; ++g) {
            const std::size_t h = kv_h * group_size + g;
            const std::size_t bh = b * n_heads + h;

            const Eigen::Map<const RowMajorMatrixXf> do_mat(do_ptr + bh * o_stride, t_q_i, d_v_i);
            const Eigen::Map<const RowMajorMatrixXf> w_mat(w_ptr + bh * p_stride, t_q_i, t_k_i);
            Eigen::Map<RowMajorMatrixXf> dp_drop_mat(dp_drop_ptr + bh * p_stride, t_q_i, t_k_i);

            if (!has_cached_mask_ && !cached_is_causal_) {
                dp_drop_mat.noalias() = do_mat * v_mat.transpose();
                dv_mat.noalias() += w_mat.transpose() * do_mat;
            } else if (!has_cached_mask_ && cached_is_causal_) {
                for (std::size_t i = 0; i < seq_q; ++i) {
                    const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                    const Eigen::Index valid_len_i = static_cast<Eigen::Index>(
                        std::min(seq_k, cached_query_position_offset_ + i + 1));
                    dp_drop_mat.row(i_idx).head(valid_len_i).noalias() =
                        do_mat.row(i_idx) * v_mat.topRows(valid_len_i).transpose();
                    dv_mat.topRows(valid_len_i).noalias() +=
                        w_mat.row(i_idx).head(valid_len_i).transpose() * do_mat.row(i_idx);
                }
            } else {
                const std::int32_t* mask_row = mask_ptr + b * seq_k;
                for (std::size_t i = 0; i < seq_q; ++i) {
                    const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                    const std::size_t key_limit =
                        cached_is_causal_ ? std::min(seq_k, cached_query_position_offset_ + i + 1)
                                          : seq_k;
                    for (std::size_t j = 0; j < key_limit; ++j) {
                        if (mask_row[j] == 0) {
                            const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                            dp_drop_mat(i_idx, j_idx) = do_mat.row(i_idx).dot(v_mat.row(j_idx));
                            dv_mat.row(j_idx).noalias() += w_mat(i_idx, j_idx) * do_mat.row(i_idx);
                        }
                    }
                }
            }
        }
    }

    // Step 2: Run attention dropout backward serially outside OpenMP.
    const Tensor d_p = cached_had_active_dropout_ ? attn_dropout_.backward(d_p_drop) : d_p_drop;
    const float* dp_ptr = d_p.data();

    // Step 3: Compute softmax Jacobian, dQ, and dK in parallel over (b, kv_h) with zero atomics.
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads) if (num_threads > 1)
#endif
    {
        RowMajorMatrixXf ds_mat;
        Eigen::RowVectorXf ds_row;
        if (!has_cached_mask_ && !cached_is_causal_) {
            ds_mat.resize(t_q_i, t_k_i);
        } else if (!has_cached_mask_ && cached_is_causal_) {
            ds_row.resize(t_k_i);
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

            for (std::size_t g = 0; g < group_size; ++g) {
                const std::size_t h = kv_h * group_size + g;
                const std::size_t bh = b * n_heads + h;

                const Eigen::Map<const RowMajorMatrixXf> q_mat(q_ptr + bh * q_stride, t_q_i, d_k_i);
                const Eigen::Map<const RowMajorMatrixXf> p_mat(p_ptr + bh * p_stride, t_q_i, t_k_i);
                const Eigen::Map<const RowMajorMatrixXf> dp_mat(
                    dp_ptr + bh * p_stride, t_q_i, t_k_i);
                Eigen::Map<RowMajorMatrixXf> dq_mat(dq_ptr + bh * q_stride, t_q_i, d_k_i);

                if (!has_cached_mask_ && !cached_is_causal_) {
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
                } else if (!has_cached_mask_ && cached_is_causal_) {
                    for (std::size_t i = 0; i < seq_q; ++i) {
                        const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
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
                            ds_row(j_idx) = static_cast<float>(scale_d * p_val * (dp_val - dot_i));
                        }
                        dq_mat.row(i_idx).noalias() =
                            ds_row.head(valid_len_i) * k_mat.topRows(valid_len_i);
                        dk_mat.topRows(valid_len_i).noalias() +=
                            ds_row.head(valid_len_i).transpose() * q_mat.row(i_idx);
                    }
                } else {
                    const std::int32_t* mask_row = mask_ptr + b * seq_k;
                    for (std::size_t i = 0; i < seq_q; ++i) {
                        const Eigen::Index i_idx = static_cast<Eigen::Index>(i);
                        const std::size_t key_limit =
                            cached_is_causal_
                                ? std::min(seq_k, cached_query_position_offset_ + i + 1)
                                : seq_k;
                        double dot_i = 0.0;
                        bool any_valid = false;
                        for (std::size_t j = 0; j < key_limit; ++j) {
                            if (mask_row[j] == 0) {
                                const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                                dot_i += static_cast<double>(p_mat(i_idx, j_idx)) *
                                         static_cast<double>(dp_mat(i_idx, j_idx));
                                any_valid = true;
                            }
                        }
                        if (!any_valid) {
                            continue;
                        }
                        for (std::size_t j = 0; j < key_limit; ++j) {
                            if (mask_row[j] == 0) {
                                const Eigen::Index j_idx = static_cast<Eigen::Index>(j);
                                const double p_val = static_cast<double>(p_mat(i_idx, j_idx));
                                const double dp_val = static_cast<double>(dp_mat(i_idx, j_idx));
                                const float ds_val =
                                    static_cast<float>(scale_d * p_val * (dp_val - dot_i));
                                dq_mat.row(i_idx).noalias() += ds_val * k_mat.row(j_idx);
                                dk_mat.row(j_idx).noalias() += ds_val * q_mat.row(i_idx);
                            }
                        }
                    }
                }
            }
        }
    }

    return SDPABackward{std::move(grad_q), std::move(grad_k), std::move(grad_v)};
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

    if (key_padding_mask.has_value()) {
        detail::validate_padding_mask_values(*key_padding_mask, batch, seq_len, kCaller);
    }

    const Tensor qkv = qkv_proj_->forward(input);
    auto [q, k, v] = split_qkv_heads(qkv, batch, seq_len, n_heads, n_kv_heads, head_dim);

    if (rope_ != nullptr) {
        q = rope_->forward(q, position_offset);
        k = rope_->forward(k, position_offset);
    }

    // Phase 5 KVCache insertion seam: append k/v and pass cache_len as query_position_offset.
    auto sdpa_out = sdpa_.forward(q, k, v, is_causal_, key_padding_mask, 0);
    const Tensor merged = merge_heads(sdpa_out.output, batch, n_heads, seq_len, head_dim);
    Tensor output = o_proj_.forward(merged);

    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::Self;
        cached_output_shape_ = output.shape();
        cached_batch_ = batch;
        cached_seq_q_ = seq_len;
        cached_seq_k_ = seq_len;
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
    if (key_padding_mask.has_value()) {
        detail::validate_padding_mask_values(*key_padding_mask, batch, seq_k, kCaller);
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

    auto sdpa_out = sdpa_.forward(q, k, v, is_causal_, key_padding_mask, 0);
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
