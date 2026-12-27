#include "ai/attention.hpp"

#include "validation.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace {

struct ValidatedInputs {
    Tensor query_c;
    Tensor keys_c;
    Tensor values_c;
    IntTensor mask_c;
    bool has_mask{false};
    std::size_t batch{0};
    std::size_t src_len{0};
    std::size_t value_dim{0};
};

struct ValidatedBackwardArgs {
    Tensor grad_context_c;
    Tensor grad_weights_c;
    bool has_grad_weights{false};
    std::size_t batch{0};
    std::size_t src_len{0};
    std::size_t value_dim{0};
};

void fill_xavier_normal(Parameter& param, double fan_sum, std::mt19937& rng) {
    const float stddev = static_cast<float>(std::sqrt(2.0 / fan_sum));
    std::normal_distribution<float> dist(0.0f, stddev);
    float* ptr = param.data.data();
    const std::size_t count = param.numel();
    for (std::size_t i = 0; i < count; ++i) {
        ptr[i] = dist(rng);
    }
}

void validate_param_shape(const Parameter& param,
                          const TensorShape& expected,
                          const char* caller,
                          const char* param_name) {
    if (param.empty() || !param.shapes_match() || param.shape() != expected) {
        throw std::logic_error(std::string(caller) + " " + param_name +
                               " Parameter invariant violated");
    }
}

ValidatedInputs validate_attention_inputs(const Tensor& query,
                                          const Tensor& keys,
                                          const Tensor& values,
                                          const std::optional<IntTensor>& padding_mask,
                                          Eigen::Index expected_dq,
                                          Eigen::Index expected_dk,
                                          const char* caller) {
    if (query.empty() || query.rank() != 2 ||
        query.dim(1) != static_cast<std::size_t>(expected_dq)) {
        throw std::invalid_argument(std::string(caller) +
                                    " query must be non-empty with shape (B, query_dim)");
    }

    const std::size_t batch = query.dim(0);
    if (keys.empty() || keys.rank() != 3 || keys.dim(0) != batch ||
        keys.dim(2) != static_cast<std::size_t>(expected_dk)) {
        throw std::invalid_argument(std::string(caller) +
                                    " keys must be non-empty with shape (B, T_src, key_dim)");
    }

    const std::size_t src_len = keys.dim(1);
    if (values.empty() || values.rank() != 3 || values.dim(0) != batch ||
        values.dim(1) != src_len) {
        throw std::invalid_argument(std::string(caller) +
                                    " values must be non-empty with shape (B, T_src, D_v)");
    }

    ValidatedInputs out;
    out.batch = batch;
    out.src_len = src_len;
    out.value_dim = values.dim(2);

    if (padding_mask.has_value()) {
        const TensorShape expected_mask({batch, src_len});
        if (padding_mask->empty() || padding_mask->shape() != expected_mask) {
            throw std::invalid_argument(std::string(caller) +
                                        " padding_mask must have shape (B, T_src)");
        }
        out.mask_c = padding_mask->contiguous();
        const std::int32_t* mask_ptr = out.mask_c.data();
        const std::size_t mask_count = out.mask_c.numel();
        for (std::size_t i = 0; i < mask_count; ++i) {
            const std::int32_t flag = mask_ptr[i];
            if (flag != 0 && flag != 1) {
                throw std::invalid_argument(std::string(caller) +
                                            " padding_mask values must be strictly 0 or 1");
            }
        }
        out.has_mask = true;
    }

    out.query_c = query.contiguous();
    out.keys_c = keys.contiguous();
    out.values_c = values.contiguous();
    return out;
}

ValidatedBackwardArgs validate_backward_args(const Tensor& cached_weights,
                                             const Tensor& cached_values,
                                             const Tensor& grad_context,
                                             const std::optional<Tensor>& grad_weights,
                                             const char* caller) {
    if (cached_weights.empty()) {
        throw std::logic_error(std::string(caller) + " called before grad-enabled forward");
    }

    ValidatedBackwardArgs args;
    args.batch = cached_values.dim(0);
    args.src_len = cached_values.dim(1);
    args.value_dim = cached_values.dim(2);

    const TensorShape expected_gc({args.batch, args.value_dim});
    if (grad_context.empty() || grad_context.shape() != expected_gc) {
        throw std::invalid_argument(std::string(caller) + " grad_context must have shape (B, D_v)");
    }

    if (grad_weights.has_value()) {
        const TensorShape expected_gw({args.batch, args.src_len});
        if (grad_weights->empty() || grad_weights->shape() != expected_gw) {
            throw std::invalid_argument(std::string(caller) +
                                        " grad_weights must have shape (B, T_src)");
        }
        args.grad_weights_c = grad_weights->contiguous();
        args.has_grad_weights = true;
    }

    args.grad_context_c = grad_context.contiguous();
    return args;
}

std::size_t count_valid_positions(const std::int32_t* mask_ptr, std::size_t total) noexcept {
    if (mask_ptr == nullptr) {
        return total;
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < total; ++i) {
        if (mask_ptr[i] == 0) {
            ++count;
        }
    }
    return count;
}

AttentionOutput masked_softmax_and_context(const Tensor& scores,
                                           const Tensor& values_c,
                                           const std::int32_t* mask_ptr,
                                           std::size_t batch,
                                           std::size_t src_len,
                                           std::size_t value_dim,
                                           std::vector<double>& exp_buf) {
    // Zero-initialized so <pad> weights and all-padded rows remain strictly 0.0f.
    Tensor weights(TensorShape({batch, src_len}));
    Tensor context(TensorShape({batch, value_dim}));
    if (exp_buf.size() < src_len) {
        exp_buf.resize(src_len);
    }

    const float* scores_ptr = scores.data();
    const float* values_ptr = values_c.data();
    float* weights_ptr = weights.data();
    float* context_ptr = context.data();
    const Eigen::Index dv_idx = static_cast<Eigen::Index>(value_dim);

    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t row_base = b * src_len;
        const std::int32_t* m_row = mask_ptr != nullptr ? (mask_ptr + row_base) : nullptr;
        const float* s_row = scores_ptr + row_base;
        float* w_row = weights_ptr + row_base;

        bool has_valid = false;
        float max_score = 0.0f;
        for (std::size_t t = 0; t < src_len; ++t) {
            if (m_row != nullptr && m_row[t] != 0) {
                continue;
            }
            const float s = s_row[t];
            if (!has_valid || s > max_score) {
                max_score = s;
                has_valid = true;
            }
        }
        if (!has_valid) {
            continue;
        }

        const double max_d = static_cast<double>(max_score);
        double sum_exp = 0.0;
        for (std::size_t t = 0; t < src_len; ++t) {
            if (m_row != nullptr && m_row[t] != 0) {
                continue;
            }
            const double e = std::exp(static_cast<double>(s_row[t]) - max_d);
            exp_buf[t] = e;
            sum_exp += e;
        }

        Eigen::Map<Eigen::RowVectorXf> ctx_vec(context_ptr + b * value_dim, dv_idx);
        for (std::size_t t = 0; t < src_len; ++t) {
            if (m_row != nullptr && m_row[t] != 0) {
                w_row[t] = 0.0f;
                continue;
            }
            const float w = static_cast<float>(exp_buf[t] / sum_exp);
            w_row[t] = w;
            const Eigen::Map<const Eigen::RowVectorXf> val_vec(
                values_ptr + (row_base + t) * value_dim, dv_idx);
            ctx_vec.noalias() += w * val_vec;
        }
    }

    return AttentionOutput{std::move(context), std::move(weights)};
}

void masked_context_softmax_backward(const Tensor& weights_c,
                                     const Tensor& values_c,
                                     const Tensor& grad_context_c,
                                     const float* grad_weights_ptr,
                                     const std::int32_t* mask_ptr,
                                     std::size_t batch,
                                     std::size_t src_len,
                                     std::size_t value_dim,
                                     std::vector<float>& dw_buf,
                                     Tensor& grad_values,
                                     Tensor& d_score) {
    // Zero-initialized so <pad> gradients and all-padded rows remain strictly 0.0f.
    grad_values = Tensor(TensorShape({batch, src_len, value_dim}));
    d_score = Tensor(TensorShape({batch, src_len}));
    if (dw_buf.size() < src_len) {
        dw_buf.resize(src_len);
    }

    const float* weights_ptr = weights_c.data();
    const float* values_ptr = values_c.data();
    const float* gc_base_ptr = grad_context_c.data();
    float* gv_base_ptr = grad_values.data();
    float* ds_base_ptr = d_score.data();
    const Eigen::Index dv_idx = static_cast<Eigen::Index>(value_dim);

    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t row_base = b * src_len;
        const std::int32_t* m_row = mask_ptr != nullptr ? (mask_ptr + row_base) : nullptr;
        const float* w_row = weights_ptr + row_base;
        const float* gw_row = grad_weights_ptr != nullptr ? (grad_weights_ptr + row_base) : nullptr;
        float* ds_row = ds_base_ptr + row_base;
        const Eigen::Map<const Eigen::RowVectorXf> gc_vec(gc_base_ptr + b * value_dim, dv_idx);

        bool has_valid = false;
        double dot_b = 0.0;
        for (std::size_t t = 0; t < src_len; ++t) {
            if (m_row != nullptr && m_row[t] != 0) {
                continue;
            }
            has_valid = true;
            const std::size_t val_offset = (row_base + t) * value_dim;
            const Eigen::Map<const Eigen::RowVectorXf> val_vec(values_ptr + val_offset, dv_idx);
            Eigen::Map<Eigen::RowVectorXf> gv_vec(gv_base_ptr + val_offset, dv_idx);

            const float w = w_row[t];
            float dw = gc_vec.dot(val_vec);
            if (gw_row != nullptr) {
                dw += gw_row[t];
            }
            dw_buf[t] = dw;
            gv_vec.noalias() = w * gc_vec;
            dot_b += static_cast<double>(w) * static_cast<double>(dw);
        }
        if (!has_valid) {
            continue;
        }

        for (std::size_t t = 0; t < src_len; ++t) {
            if (m_row != nullptr && m_row[t] != 0) {
                continue;
            }
            const double w_d = static_cast<double>(w_row[t]);
            const double dw_d = static_cast<double>(dw_buf[t]);
            ds_row[t] = static_cast<float>(w_d * (dw_d - dot_b));
        }
    }
}

}  // namespace

BahdanauAttention::BahdanauAttention(Eigen::Index query_dim,
                                     Eigen::Index key_dim,
                                     Eigen::Index attn_dim,
                                     std::uint32_t seed)
    : query_dim_(
          detail::require_positive_dim(query_dim, "BahdanauAttention query_dim must be > 0")),
      key_dim_(detail::require_positive_dim(key_dim, "BahdanauAttention key_dim must be > 0")),
      attn_dim_(detail::require_positive_dim(attn_dim, "BahdanauAttention attn_dim must be > 0")),
      w_q_(
          TensorShape({static_cast<std::size_t>(attn_dim_), static_cast<std::size_t>(query_dim_)})),
      w_k_(TensorShape({static_cast<std::size_t>(attn_dim_), static_cast<std::size_t>(key_dim_)})),
      v_(TensorShape({static_cast<std::size_t>(attn_dim_)})),
      e_scratch_(attn_dim_),
      d_v_scratch_(attn_dim_) {
    std::mt19937 rng(seed);
    fill_xavier_normal(w_q_, static_cast<double>(query_dim_) + static_cast<double>(attn_dim_), rng);
    fill_xavier_normal(w_k_, static_cast<double>(key_dim_) + static_cast<double>(attn_dim_), rng);
    fill_xavier_normal(v_, static_cast<double>(attn_dim_) + 1.0, rng);
}

AttentionOutput BahdanauAttention::forward(const Tensor& query,
                                           const Tensor& keys,
                                           const Tensor& values,
                                           const std::optional<IntTensor>& padding_mask) {
    constexpr const char* kCaller = "BahdanauAttention::forward";
    const ValidatedInputs inputs =
        validate_attention_inputs(query, keys, values, padding_mask, query_dim_, key_dim_, kCaller);

    const std::size_t u_dq = static_cast<std::size_t>(query_dim_);
    const std::size_t u_dk = static_cast<std::size_t>(key_dim_);
    const std::size_t u_attn = static_cast<std::size_t>(attn_dim_);
    validate_param_shape(w_q_, TensorShape({u_attn, u_dq}), kCaller, "w_q");
    validate_param_shape(w_k_, TensorShape({u_attn, u_dk}), kCaller, "w_k");
    validate_param_shape(v_, TensorShape({u_attn}), kCaller, "v");

    const std::size_t batch = inputs.batch;
    const std::size_t src_len = inputs.src_len;
    const std::size_t total_steps = batch * src_len;
    const std::int32_t* mask_ptr = inputs.has_mask ? inputs.mask_c.data() : nullptr;
    const bool save_grad = is_grad_enabled();

    const Eigen::Index b_idx = static_cast<Eigen::Index>(batch);
    const Eigen::Index dq_idx = query_dim_;
    const Eigen::Index dk_idx = key_dim_;
    const Eigen::Index a_idx = attn_dim_;

    Tensor scores(TensorShape({batch, src_len}));
    Tensor energies;
    if (save_grad) {
        energies = Tensor(TensorShape({batch, src_len, u_attn}));
    }

    const std::size_t num_valid = count_valid_positions(mask_ptr, total_steps);
    if (num_valid > 0) {
        Tensor proj_q = Tensor::uninitialized(TensorShape({batch, u_attn}));
        const auto q_mat = inputs.query_c.as_row_major_matrix(b_idx, dq_idx);
        const auto wq_mat = w_q_.data.as_row_major_matrix(a_idx, dq_idx);
        proj_q.as_row_major_matrix(b_idx, a_idx).noalias() = q_mat * wq_mat.transpose();

        const auto wk_mat = w_k_.data.as_row_major_matrix(a_idx, dk_idx);
        Tensor proj_k;
        if (inputs.has_mask) {
            // Pack only valid key rows via memcpy so non-finite <pad> keys never enter FP ops.
            Tensor valid_keys = Tensor::uninitialized(TensorShape({num_valid, u_dk}));
            const float* k_src = inputs.keys_c.data();
            float* k_dst = valid_keys.data();
            const std::size_t dk_bytes = u_dk * sizeof(float);
            std::size_t cursor = 0;
            for (std::size_t i = 0; i < total_steps; ++i) {
                if (mask_ptr[i] != 0) {
                    continue;
                }
                std::memcpy(k_dst + cursor * u_dk, k_src + i * u_dk, dk_bytes);
                ++cursor;
            }
            const Eigen::Index nv_idx = static_cast<Eigen::Index>(num_valid);
            proj_k = Tensor::uninitialized(TensorShape({num_valid, u_attn}));
            proj_k.as_row_major_matrix(nv_idx, a_idx).noalias() =
                valid_keys.as_row_major_matrix(nv_idx, dk_idx) * wk_mat.transpose();
        } else {
            const Eigen::Index bt_idx = static_cast<Eigen::Index>(total_steps);
            proj_k = Tensor::uninitialized(TensorShape({total_steps, u_attn}));
            proj_k.as_row_major_matrix(bt_idx, a_idx).noalias() =
                inputs.keys_c.as_row_major_matrix(bt_idx, dk_idx) * wk_mat.transpose();
        }

        const float* pq_ptr = proj_q.data();
        const float* pk_ptr = proj_k.data();
        float* scores_ptr = scores.data();
        float* energies_ptr = save_grad ? energies.data() : nullptr;
        const auto v_vec = v_.data.as_vector();

        std::size_t cursor = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            const Eigen::Map<const Eigen::VectorXf> pq_vec(pq_ptr + b * u_attn, a_idx);
            const std::size_t row_base = b * src_len;
            for (std::size_t t = 0; t < src_len; ++t) {
                const std::size_t step_idx = row_base + t;
                if (mask_ptr != nullptr && mask_ptr[step_idx] != 0) {
                    continue;
                }
                const Eigen::Map<const Eigen::VectorXf> pk_vec(pk_ptr + cursor * u_attn, a_idx);
                if (save_grad) {
                    Eigen::Map<Eigen::VectorXf> e_vec(energies_ptr + step_idx * u_attn, a_idx);
                    e_vec.array() = (pq_vec.array() + pk_vec.array()).tanh();
                    scores_ptr[step_idx] = e_vec.dot(v_vec);
                } else {
                    e_scratch_.array() = (pq_vec.array() + pk_vec.array()).tanh();
                    scores_ptr[step_idx] = e_scratch_.dot(v_vec);
                }
                ++cursor;
            }
        }
    }

    AttentionOutput output = masked_softmax_and_context(
        scores, inputs.values_c, mask_ptr, batch, src_len, inputs.value_dim, exp_buf_);

    if (save_grad) {
        cached_query_.copy_from(inputs.query_c);
        cached_keys_.copy_from(inputs.keys_c);
        cached_values_.copy_from(inputs.values_c);
        cached_energies_ = std::move(energies);
        cached_weights_.copy_from(output.weights);
        if (inputs.has_mask) {
            cached_mask_.copy_from(inputs.mask_c);
            has_cached_mask_ = true;
        } else {
            cached_mask_ = IntTensor{};
            has_cached_mask_ = false;
        }
    }

    return output;
}

AttentionBackward BahdanauAttention::backward(const Tensor& grad_context,
                                              const std::optional<Tensor>& grad_weights) {
    constexpr const char* kCaller = "BahdanauAttention::backward";
    const ValidatedBackwardArgs args = validate_backward_args(
        cached_weights_, cached_values_, grad_context, grad_weights, kCaller);

    const std::size_t u_dq = static_cast<std::size_t>(query_dim_);
    const std::size_t u_dk = static_cast<std::size_t>(key_dim_);
    const std::size_t u_attn = static_cast<std::size_t>(attn_dim_);
    // Validate all parameters atomically before mutating any gradient.
    validate_param_shape(w_q_, TensorShape({u_attn, u_dq}), kCaller, "w_q");
    validate_param_shape(w_k_, TensorShape({u_attn, u_dk}), kCaller, "w_k");
    validate_param_shape(v_, TensorShape({u_attn}), kCaller, "v");

    const std::size_t batch = args.batch;
    const std::size_t src_len = args.src_len;
    const std::size_t total_steps = batch * src_len;
    const std::int32_t* mask_ptr = has_cached_mask_ ? cached_mask_.data() : nullptr;
    const float* grad_weights_ptr = args.has_grad_weights ? args.grad_weights_c.data() : nullptr;

    Tensor grad_values;
    Tensor d_score;
    masked_context_softmax_backward(cached_weights_,
                                    cached_values_,
                                    args.grad_context_c,
                                    grad_weights_ptr,
                                    mask_ptr,
                                    batch,
                                    src_len,
                                    args.value_dim,
                                    dw_buf_,
                                    grad_values,
                                    d_score);

    Tensor grad_query(TensorShape({batch, u_dq}));
    Tensor grad_keys(TensorShape({batch, src_len, u_dk}));

    const std::size_t num_valid = count_valid_positions(mask_ptr, total_steps);
    if (num_valid == 0) {
        return AttentionBackward{
            std::move(grad_query), std::move(grad_keys), std::move(grad_values)};
    }

    const Eigen::Index b_idx = static_cast<Eigen::Index>(batch);
    const Eigen::Index dq_idx = query_dim_;
    const Eigen::Index dk_idx = key_dim_;
    const Eigen::Index a_idx = attn_dim_;
    const Eigen::Index nv_idx = static_cast<Eigen::Index>(num_valid);

    Tensor d_proj_q(TensorShape({batch, u_attn}));
    Tensor d_pre = Tensor::uninitialized(TensorShape({num_valid, u_attn}));
    Tensor valid_keys;
    if (has_cached_mask_) {
        valid_keys = Tensor::uninitialized(TensorShape({num_valid, u_dk}));
    }

    const float* energies_ptr = cached_energies_.data();
    const float* ds_ptr = d_score.data();
    const float* keys_src = cached_keys_.data();
    float* d_pq_ptr = d_proj_q.data();
    float* d_pre_ptr = d_pre.data();
    float* vk_dst = has_cached_mask_ ? valid_keys.data() : nullptr;
    const std::size_t dk_bytes = u_dk * sizeof(float);

    const auto v_vec = v_.data.as_vector();
    d_v_scratch_.setZero();

    std::size_t cursor = 0;
    for (std::size_t b = 0; b < batch; ++b) {
        Eigen::Map<Eigen::VectorXf> d_pq_vec(d_pq_ptr + b * u_attn, a_idx);
        const std::size_t row_base = b * src_len;
        for (std::size_t t = 0; t < src_len; ++t) {
            const std::size_t step_idx = row_base + t;
            if (mask_ptr != nullptr && mask_ptr[step_idx] != 0) {
                continue;
            }
            const float ds = ds_ptr[step_idx];
            const Eigen::Map<const Eigen::VectorXf> e_vec(energies_ptr + step_idx * u_attn, a_idx);
            Eigen::Map<Eigen::VectorXf> d_pre_vec(d_pre_ptr + cursor * u_attn, a_idx);

            d_v_scratch_.noalias() += ds * e_vec;
            d_pre_vec.array() = (ds * v_vec.array()) * (1.0f - e_vec.array().square());
            d_pq_vec.noalias() += d_pre_vec;
            if (has_cached_mask_) {
                std::memcpy(vk_dst + cursor * u_dk, keys_src + step_idx * u_dk, dk_bytes);
            }
            ++cursor;
        }
    }

    v_.grad.as_vector().noalias() += d_v_scratch_;

    const auto d_pre_mat = d_pre.as_row_major_matrix(nv_idx, a_idx);
    const auto wk_mat = w_k_.data.as_row_major_matrix(a_idx, dk_idx);
    auto dwk_mat = w_k_.grad.as_row_major_matrix(a_idx, dk_idx);

    if (has_cached_mask_) {
        dwk_mat.noalias() += d_pre_mat.transpose() * valid_keys.as_row_major_matrix(nv_idx, dk_idx);
        Tensor valid_gk = Tensor::uninitialized(TensorShape({num_valid, u_dk}));
        valid_gk.as_row_major_matrix(nv_idx, dk_idx).noalias() = d_pre_mat * wk_mat;

        const float* vgk_src = valid_gk.data();
        float* gk_dst = grad_keys.data();
        std::size_t write_cursor = 0;
        for (std::size_t i = 0; i < total_steps; ++i) {
            if (mask_ptr[i] != 0) {
                continue;
            }
            std::memcpy(gk_dst + i * u_dk, vgk_src + write_cursor * u_dk, dk_bytes);
            ++write_cursor;
        }
    } else {
        dwk_mat.noalias() +=
            d_pre_mat.transpose() * cached_keys_.as_row_major_matrix(nv_idx, dk_idx);
        grad_keys.as_row_major_matrix(nv_idx, dk_idx).noalias() = d_pre_mat * wk_mat;
    }

    const auto d_pq_mat = d_proj_q.as_row_major_matrix(b_idx, a_idx);
    const auto q_mat = cached_query_.as_row_major_matrix(b_idx, dq_idx);
    const auto wq_mat = w_q_.data.as_row_major_matrix(a_idx, dq_idx);
    w_q_.grad.as_row_major_matrix(a_idx, dq_idx).noalias() += d_pq_mat.transpose() * q_mat;
    grad_query.as_row_major_matrix(b_idx, dq_idx).noalias() = d_pq_mat * wq_mat;

    return AttentionBackward{std::move(grad_query), std::move(grad_keys), std::move(grad_values)};
}

std::vector<Parameter*> BahdanauAttention::parameters() {
    return {&w_q_, &w_k_, &v_};
}

std::vector<NamedParameter> BahdanauAttention::named_parameters() {
    return {{"w_q", &w_q_}, {"w_k", &w_k_}, {"v", &v_}};
}

void BahdanauAttention::zero_grad() {
    for (Parameter* p : parameters()) {
        p->zero_grad();
    }
}

Eigen::Index BahdanauAttention::query_dim() const noexcept {
    return query_dim_;
}

Eigen::Index BahdanauAttention::key_dim() const noexcept {
    return key_dim_;
}

Eigen::Index BahdanauAttention::attn_dim() const noexcept {
    return attn_dim_;
}

const Parameter& BahdanauAttention::w_q() const noexcept {
    return w_q_;
}

const Parameter& BahdanauAttention::w_k() const noexcept {
    return w_k_;
}

const Parameter& BahdanauAttention::v() const noexcept {
    return v_;
}

LuongAttention::LuongAttention(Eigen::Index query_dim,
                               Eigen::Index key_dim,
                               LuongScore score,
                               std::uint32_t seed)
    : query_dim_(detail::require_positive_dim(query_dim, "LuongAttention query_dim must be > 0")),
      key_dim_(detail::require_positive_dim(key_dim, "LuongAttention key_dim must be > 0")),
      score_(score) {
    if (score_ != LuongScore::Dot && score_ != LuongScore::General) {
        throw std::invalid_argument("LuongAttention score must be Dot or General");
    }
    if (score_ == LuongScore::Dot && query_dim_ != key_dim_) {
        throw std::invalid_argument("LuongAttention Dot mode requires query_dim == key_dim");
    }
    if (score_ == LuongScore::General) {
        w_a_ = Parameter(TensorShape(
            {static_cast<std::size_t>(query_dim_), static_cast<std::size_t>(key_dim_)}));
        std::mt19937 rng(seed);
        fill_xavier_normal(
            w_a_, static_cast<double>(query_dim_) + static_cast<double>(key_dim_), rng);
    }
}

AttentionOutput LuongAttention::forward(const Tensor& query,
                                        const Tensor& keys,
                                        const Tensor& values,
                                        const std::optional<IntTensor>& padding_mask) {
    constexpr const char* kCaller = "LuongAttention::forward";
    const ValidatedInputs inputs =
        validate_attention_inputs(query, keys, values, padding_mask, query_dim_, key_dim_, kCaller);

    const std::size_t u_dq = static_cast<std::size_t>(query_dim_);
    const std::size_t u_dk = static_cast<std::size_t>(key_dim_);
    if (score_ == LuongScore::General) {
        validate_param_shape(w_a_, TensorShape({u_dq, u_dk}), kCaller, "w_a");
    }

    const std::size_t batch = inputs.batch;
    const std::size_t src_len = inputs.src_len;
    const Eigen::Index b_idx = static_cast<Eigen::Index>(batch);
    const Eigen::Index dq_idx = query_dim_;
    const Eigen::Index dk_idx = key_dim_;
    const std::int32_t* mask_ptr = inputs.has_mask ? inputs.mask_c.data() : nullptr;

    Tensor q_proj;
    if (score_ == LuongScore::General) {
        q_proj = Tensor::uninitialized(TensorShape({batch, u_dk}));
        q_proj.as_row_major_matrix(b_idx, dk_idx).noalias() =
            inputs.query_c.as_row_major_matrix(b_idx, dq_idx) *
            w_a_.data.as_row_major_matrix(dq_idx, dk_idx);
    }
    const Tensor& q_eff = score_ == LuongScore::General ? q_proj : inputs.query_c;

    Tensor scores;
    if (inputs.has_mask) {
        scores = Tensor(TensorShape({batch, src_len}));
        const float* q_ptr = q_eff.data();
        const float* k_ptr = inputs.keys_c.data();
        float* scores_ptr = scores.data();
        for (std::size_t b = 0; b < batch; ++b) {
            const Eigen::Map<const Eigen::RowVectorXf> q_vec(q_ptr + b * u_dk, dk_idx);
            const std::size_t row_base = b * src_len;
            for (std::size_t t = 0; t < src_len; ++t) {
                const std::size_t step_idx = row_base + t;
                if (mask_ptr[step_idx] != 0) {
                    continue;
                }
                const Eigen::Map<const Eigen::RowVectorXf> k_vec(k_ptr + step_idx * u_dk, dk_idx);
                scores_ptr[step_idx] = q_vec.dot(k_vec);
            }
        }
    } else {
        const Tensor q_3d = q_eff.view(TensorShape({batch, 1, u_dk}));
        const Tensor k_t = inputs.keys_c.permute({0, 2, 1});
        scores = batched_matmul(q_3d, k_t).view(TensorShape({batch, src_len}));
    }

    AttentionOutput output = masked_softmax_and_context(
        scores, inputs.values_c, mask_ptr, batch, src_len, inputs.value_dim, exp_buf_);

    if (is_grad_enabled()) {
        cached_query_.copy_from(inputs.query_c);
        if (score_ == LuongScore::General) {
            cached_q_proj_ = std::move(q_proj);
        } else {
            cached_q_proj_ = Tensor{};
        }
        cached_keys_.copy_from(inputs.keys_c);
        cached_values_.copy_from(inputs.values_c);
        cached_weights_.copy_from(output.weights);
        if (inputs.has_mask) {
            cached_mask_.copy_from(inputs.mask_c);
            has_cached_mask_ = true;
        } else {
            cached_mask_ = IntTensor{};
            has_cached_mask_ = false;
        }
    }

    return output;
}

AttentionBackward LuongAttention::backward(const Tensor& grad_context,
                                           const std::optional<Tensor>& grad_weights) {
    constexpr const char* kCaller = "LuongAttention::backward";
    const ValidatedBackwardArgs args = validate_backward_args(
        cached_weights_, cached_values_, grad_context, grad_weights, kCaller);

    const std::size_t u_dq = static_cast<std::size_t>(query_dim_);
    const std::size_t u_dk = static_cast<std::size_t>(key_dim_);
    if (score_ == LuongScore::General) {
        validate_param_shape(w_a_, TensorShape({u_dq, u_dk}), kCaller, "w_a");
    }

    const std::size_t batch = args.batch;
    const std::size_t src_len = args.src_len;
    const std::int32_t* mask_ptr = has_cached_mask_ ? cached_mask_.data() : nullptr;
    const float* grad_weights_ptr = args.has_grad_weights ? args.grad_weights_c.data() : nullptr;

    Tensor grad_values;
    Tensor d_score;
    masked_context_softmax_backward(cached_weights_,
                                    cached_values_,
                                    args.grad_context_c,
                                    grad_weights_ptr,
                                    mask_ptr,
                                    batch,
                                    src_len,
                                    args.value_dim,
                                    dw_buf_,
                                    grad_values,
                                    d_score);

    Tensor d_q_eff(TensorShape({batch, u_dk}));
    Tensor grad_keys(TensorShape({batch, src_len, u_dk}));

    const Tensor& q_eff = score_ == LuongScore::General ? cached_q_proj_ : cached_query_;
    const float* q_ptr = q_eff.data();
    const float* k_ptr = cached_keys_.data();
    const float* ds_ptr = d_score.data();
    float* dq_ptr = d_q_eff.data();
    float* gk_ptr = grad_keys.data();
    const Eigen::Index dk_idx = key_dim_;

    for (std::size_t b = 0; b < batch; ++b) {
        const Eigen::Map<const Eigen::RowVectorXf> q_vec(q_ptr + b * u_dk, dk_idx);
        Eigen::Map<Eigen::RowVectorXf> dq_vec(dq_ptr + b * u_dk, dk_idx);
        const std::size_t row_base = b * src_len;
        for (std::size_t t = 0; t < src_len; ++t) {
            const std::size_t step_idx = row_base + t;
            if (mask_ptr != nullptr && mask_ptr[step_idx] != 0) {
                continue;
            }
            const float ds = ds_ptr[step_idx];
            const Eigen::Map<const Eigen::RowVectorXf> k_vec(k_ptr + step_idx * u_dk, dk_idx);
            Eigen::Map<Eigen::RowVectorXf> gk_vec(gk_ptr + step_idx * u_dk, dk_idx);
            dq_vec.noalias() += ds * k_vec;
            gk_vec.noalias() = ds * q_vec;
        }
    }

    if (score_ == LuongScore::General) {
        const Eigen::Index b_idx = static_cast<Eigen::Index>(batch);
        const Eigen::Index dq_idx = query_dim_;
        const auto q_mat = cached_query_.as_row_major_matrix(b_idx, dq_idx);
        const auto dq_eff_mat = d_q_eff.as_row_major_matrix(b_idx, dk_idx);
        const auto wa_mat = w_a_.data.as_row_major_matrix(dq_idx, dk_idx);
        w_a_.grad.as_row_major_matrix(dq_idx, dk_idx).noalias() += q_mat.transpose() * dq_eff_mat;

        Tensor grad_query = Tensor::uninitialized(TensorShape({batch, u_dq}));
        grad_query.as_row_major_matrix(b_idx, dq_idx).noalias() = dq_eff_mat * wa_mat.transpose();
        return AttentionBackward{
            std::move(grad_query), std::move(grad_keys), std::move(grad_values)};
    }

    return AttentionBackward{std::move(d_q_eff), std::move(grad_keys), std::move(grad_values)};
}

std::vector<Parameter*> LuongAttention::parameters() {
    if (score_ == LuongScore::General) {
        return {&w_a_};
    }
    return {};
}

std::vector<NamedParameter> LuongAttention::named_parameters() {
    if (score_ == LuongScore::General) {
        return {{"w_a", &w_a_}};
    }
    return {};
}

void LuongAttention::zero_grad() {
    for (Parameter* p : parameters()) {
        p->zero_grad();
    }
}

Eigen::Index LuongAttention::query_dim() const noexcept {
    return query_dim_;
}

Eigen::Index LuongAttention::key_dim() const noexcept {
    return key_dim_;
}

LuongScore LuongAttention::score() const noexcept {
    return score_;
}

const Parameter& LuongAttention::w_a() const noexcept {
    return w_a_;
}

}  // namespace ai
