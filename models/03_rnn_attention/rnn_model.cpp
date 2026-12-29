/**
 * @file rnn_model.cpp
 * @brief Implementation of Stage 3 SequenceClassifier and attention-enabled Seq2Seq models.
 */

#include "rnn_model.hpp"

#include "ai/attention.hpp"
#include "ai/embedding.hpp"
#include "ai/init.hpp"
#include "ai/linear.hpp"
#include "ai/rnn.hpp"
#include "seed_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ai::rnn {

namespace {

using EncoderVariant = std::variant<std::unique_ptr<ai::RNN>,
                                    std::unique_ptr<ai::GRU>,
                                    std::unique_ptr<ai::LSTM>,
                                    std::unique_ptr<ai::Bidirectional<ai::RNN>>,
                                    std::unique_ptr<ai::Bidirectional<ai::GRU>>,
                                    std::unique_ptr<ai::Bidirectional<ai::LSTM>>>;

using DecoderCellVariant = std::variant<std::unique_ptr<ai::RNNCell>,
                                        std::unique_ptr<ai::GRUCell>,
                                        std::unique_ptr<ai::LSTMCell>>;

using AttentionVariant = std::variant<std::monostate,
                                      std::unique_ptr<ai::BahdanauAttention>,
                                      std::unique_ptr<ai::LuongAttention>>;

struct ValidLengths {
    std::vector<std::size_t> last_valid;
    std::vector<std::uint8_t> all_padded;
};

struct EncForwardResult {
    ai::Tensor output;
    std::optional<ai::Tensor> c_n;
};

struct DecoderState {
    ai::Tensor h;
    std::optional<ai::Tensor> c;
};

struct CellBackwardResult {
    ai::Tensor grad_input;
    ai::Tensor grad_h;
    std::optional<ai::Tensor> grad_c;
};

struct StepCache {
    ai::IntTensor chosen_t;
    ai::Tensor h_prev;
    std::optional<ai::Tensor> c_prev;
};

struct Seq2SeqCache {
    ai::Tensor enc_outputs;
    ai::IntTensor mask;
    bool has_mask{false};
    std::vector<std::size_t> last_valid;
    std::vector<std::uint8_t> all_padded;
    ai::Tensor dec_h0;
    std::size_t batch{0};
    std::size_t src_len{0};
    std::size_t tgt_len{0};
    std::vector<StepCache> steps;
};

[[nodiscard]] bool is_valid_cell(CellType cell) noexcept {
    return cell == CellType::RNN || cell == CellType::GRU || cell == CellType::LSTM;
}

[[nodiscard]] bool is_valid_attention(AttentionType attention) noexcept {
    return attention == AttentionType::None || attention == AttentionType::Bahdanau ||
           attention == AttentionType::Luong;
}

[[nodiscard]] Eigen::Index to_eigen_index(std::size_t value, std::string_view context) {
    if (value > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())) {
        throw std::invalid_argument(std::string(context) + ": dimension exceeds Eigen::Index");
    }
    return static_cast<Eigen::Index>(value);
}

[[nodiscard]] Eigen::Index checked_mul_2(Eigen::Index value, std::string_view context) {
    if (value > std::numeric_limits<Eigen::Index>::max() / 2) {
        throw std::invalid_argument(std::string(context) + ": 2 * hidden_size overflows");
    }
    return value * 2;
}

[[nodiscard]] Eigen::Index checked_add(Eigen::Index lhs,
                                       Eigen::Index rhs,
                                       std::string_view context) {
    if (lhs > std::numeric_limits<Eigen::Index>::max() - rhs) {
        throw std::invalid_argument(std::string(context) + ": dimension sum overflows");
    }
    return lhs + rhs;
}

[[nodiscard]] EncoderVariant make_encoder(CellType cell,
                                          bool bidirectional,
                                          Eigen::Index input_size,
                                          Eigen::Index hidden_size,
                                          std::uint32_t seed) {
    if (bidirectional) {
        switch (cell) {
            case CellType::RNN:
                return std::make_unique<ai::Bidirectional<ai::RNN>>(
                    input_size, hidden_size, seed, true);
            case CellType::GRU:
                return std::make_unique<ai::Bidirectional<ai::GRU>>(
                    input_size, hidden_size, seed, true);
            case CellType::LSTM:
                return std::make_unique<ai::Bidirectional<ai::LSTM>>(
                    input_size, hidden_size, seed, true);
        }
    } else {
        switch (cell) {
            case CellType::RNN:
                return std::make_unique<ai::RNN>(input_size, hidden_size, seed, true);
            case CellType::GRU:
                return std::make_unique<ai::GRU>(input_size, hidden_size, seed, true);
            case CellType::LSTM:
                return std::make_unique<ai::LSTM>(input_size, hidden_size, seed, true);
        }
    }
    throw std::invalid_argument("Invalid CellType enumerator");
}

[[nodiscard]] DecoderCellVariant make_decoder_cell(CellType cell,
                                                   Eigen::Index input_size,
                                                   Eigen::Index hidden_size,
                                                   std::uint32_t seed) {
    switch (cell) {
        case CellType::RNN:
            return std::make_unique<ai::RNNCell>(input_size, hidden_size, seed);
        case CellType::GRU:
            return std::make_unique<ai::GRUCell>(input_size, hidden_size, seed);
        case CellType::LSTM:
            return std::make_unique<ai::LSTMCell>(input_size, hidden_size, seed);
    }
    throw std::invalid_argument("Invalid CellType enumerator");
}

[[nodiscard]] AttentionVariant make_attention(AttentionType attention,
                                              Eigen::Index query_dim,
                                              Eigen::Index key_dim,
                                              std::uint32_t seed) {
    switch (attention) {
        case AttentionType::None:
            return std::monostate{};
        case AttentionType::Bahdanau:
            return std::make_unique<ai::BahdanauAttention>(query_dim, key_dim, query_dim, seed);
        case AttentionType::Luong:
            return std::make_unique<ai::LuongAttention>(
                query_dim, key_dim, ai::LuongScore::General, seed);
    }
    throw std::invalid_argument("Invalid AttentionType enumerator");
}

void append_params(std::vector<ai::Parameter*>& dst, const std::vector<ai::Parameter*>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

void append_named_params(std::vector<ai::NamedParameter>& dst,
                         std::string_view prefix,
                         const std::vector<ai::NamedParameter>& src) {
    dst.reserve(dst.size() + src.size());
    for (const auto& [name, ptr] : src) {
        std::string full_name;
        full_name.reserve(prefix.size() + name.size());
        full_name.append(prefix);
        full_name.append(name);
        dst.emplace_back(std::move(full_name), ptr);
    }
}

[[nodiscard]] ai::IntTensor validate_2d_token_tensor(const ai::IntTensor& tokens,
                                                     Eigen::Index vocab_size,
                                                     std::string_view context) {
    if (tokens.empty() || tokens.rank() != 2 || tokens.dim(0) == 0 || tokens.dim(1) == 0) {
        throw std::invalid_argument(std::string(context) +
                                    ": token tensor must be a non-empty rank-2 IntTensor");
    }
    const ai::IntTensor contig = tokens.contiguous();
    const std::size_t total = contig.numel();
    const std::int32_t* data = contig.data();
    const auto vocab_limit = static_cast<std::int64_t>(vocab_size);
    for (std::size_t idx = 0; idx < total; ++idx) {
        const auto id = static_cast<std::int64_t>(data[idx]);
        if (id < 0 || id >= vocab_limit) {
            throw std::invalid_argument(std::string(context) +
                                        ": token ID out of vocabulary range");
        }
    }
    return contig;
}

[[nodiscard]] ai::IntTensor validate_padding_mask(const std::optional<ai::IntTensor>& mask,
                                                  std::size_t batch,
                                                  std::size_t seq_len,
                                                  std::string_view context) {
    if (!mask.has_value()) {
        return {};
    }
    if (mask->empty() || mask->rank() != 2 || mask->dim(0) != batch || mask->dim(1) != seq_len) {
        throw std::invalid_argument(std::string(context) +
                                    ": src_padding_mask must have shape (B, T_src)");
    }
    const ai::IntTensor snapshot = mask->clone();
    const std::size_t total = snapshot.numel();
    const std::int32_t* data = snapshot.data();
    for (std::size_t idx = 0; idx < total; ++idx) {
        if (data[idx] != 0 && data[idx] != 1) {
            throw std::invalid_argument(std::string(context) +
                                        ": src_padding_mask entries must be strictly in {0, 1}");
        }
    }
    return snapshot;
}

[[nodiscard]] ValidLengths compute_last_valid(const ai::IntTensor* mask,
                                              std::size_t batch,
                                              std::size_t seq_len) {
    ValidLengths result;
    result.last_valid.assign(batch, seq_len - 1U);
    result.all_padded.assign(batch, 0U);
    if (mask == nullptr) {
        return result;
    }
    const std::int32_t* mask_data = mask->data();
    for (std::size_t b = 0; b < batch; ++b) {
        const std::int32_t* row = mask_data + b * seq_len;
        bool found = false;
        for (std::size_t rev = seq_len; rev > 0; --rev) {
            const std::size_t t = rev - 1U;
            if (row[t] == 0) {
                result.last_valid[b] = t;
                found = true;
                break;
            }
        }
        if (!found) {
            result.last_valid[b] = 0U;
            result.all_padded[b] = 1U;
        }
    }
    return result;
}

[[nodiscard]] ai::Tensor gather_hidden_init(const ai::Tensor& enc_out,
                                            std::size_t batch,
                                            std::size_t seq_len,
                                            std::size_t hidden_size,
                                            bool bidirectional,
                                            const std::vector<std::size_t>& last_valid,
                                            const std::vector<std::uint8_t>& all_padded) {
    const std::size_t enc_out_dim = bidirectional ? (2U * hidden_size) : hidden_size;
    ai::Tensor gathered(ai::TensorShape({batch, enc_out_dim}), 0.0f);
    const float* enc_data = enc_out.data();
    float* dst_data = gathered.data();
    for (std::size_t b = 0; b < batch; ++b) {
        if (!all_padded.empty() && all_padded[b] != 0U) {
            continue;
        }
        float* dst_row = dst_data + b * enc_out_dim;
        const float* src_fwd = enc_data + (b * seq_len + last_valid[b]) * enc_out_dim;
        std::copy_n(src_fwd, hidden_size, dst_row);
        if (bidirectional) {
            const float* src_bwd = enc_data + (b * seq_len) * enc_out_dim + hidden_size;
            std::copy_n(src_bwd, hidden_size, dst_row + hidden_size);
        }
    }
    return gathered;
}

void scatter_hidden_grad(ai::Tensor& d_enc_out,
                         const ai::Tensor& d_gathered,
                         std::size_t batch,
                         std::size_t seq_len,
                         std::size_t hidden_size,
                         bool bidirectional,
                         const std::vector<std::size_t>& last_valid,
                         const std::vector<std::uint8_t>& all_padded) {
    const std::size_t enc_out_dim = bidirectional ? (2U * hidden_size) : hidden_size;
    const auto h_ei = to_eigen_index(hidden_size, "scatter_hidden_grad");
    float* d_enc_data = d_enc_out.data();
    const float* d_g_data = d_gathered.data();
    for (std::size_t b = 0; b < batch; ++b) {
        if (!all_padded.empty() && all_padded[b] != 0U) {
            continue;
        }
        float* dst_fwd = d_enc_data + (b * seq_len + last_valid[b]) * enc_out_dim;
        const float* src_fwd = d_g_data + b * enc_out_dim;
        Eigen::Map<Eigen::ArrayXf>(dst_fwd, h_ei) +=
            Eigen::Map<const Eigen::ArrayXf>(src_fwd, h_ei);
        if (bidirectional) {
            float* dst_bwd = d_enc_data + (b * seq_len) * enc_out_dim + hidden_size;
            const float* src_bwd = d_g_data + b * enc_out_dim + hidden_size;
            Eigen::Map<Eigen::ArrayXf>(dst_bwd, h_ei) +=
                Eigen::Map<const Eigen::ArrayXf>(src_bwd, h_ei);
        }
    }
}

[[nodiscard]] ai::Tensor tanh_tensor(const ai::Tensor& input) {
    const ai::Tensor contig = input.contiguous();
    ai::Tensor out = ai::Tensor::uninitialized(contig.shape());
    const auto n = to_eigen_index(contig.numel(), "tanh_tensor");
    Eigen::Map<Eigen::ArrayXf>(out.data(), n) =
        Eigen::Map<const Eigen::ArrayXf>(contig.data(), n).tanh();
    return out;
}

[[nodiscard]] ai::Tensor tanh_backward(const ai::Tensor& grad_out, const ai::Tensor& tanh_val) {
    const ai::Tensor grad_c = grad_out.contiguous();
    const ai::Tensor tanh_c = tanh_val.contiguous();
    ai::Tensor grad_in = ai::Tensor::uninitialized(grad_c.shape());
    const auto n = to_eigen_index(grad_c.numel(), "tanh_backward");
    const Eigen::Map<const Eigen::ArrayXf> g_arr(grad_c.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> y_arr(tanh_c.data(), n);
    Eigen::Map<Eigen::ArrayXf>(grad_in.data(), n) = g_arr * (1.0f - y_arr.square());
    return grad_in;
}

void add_in_place(ai::Tensor& dst, const ai::Tensor& rhs) {
    const ai::Tensor rhs_c = rhs.contiguous();
    const auto n = to_eigen_index(dst.numel(), "add_in_place");
    Eigen::Map<Eigen::ArrayXf>(dst.data(), n) += Eigen::Map<const Eigen::ArrayXf>(rhs_c.data(), n);
}

[[nodiscard]] ai::Tensor concat_last_dim_2d(const ai::Tensor& lhs, const ai::Tensor& rhs) {
    const ai::Tensor lhs_c = lhs.contiguous();
    const ai::Tensor rhs_c = rhs.contiguous();
    const std::size_t batch = lhs_c.dim(0);
    const std::size_t da = lhs_c.dim(1);
    const std::size_t db = rhs_c.dim(1);
    const auto b_ei = to_eigen_index(batch, "concat_last_dim_2d");
    const auto da_ei = to_eigen_index(da, "concat_last_dim_2d");
    const auto db_ei = to_eigen_index(db, "concat_last_dim_2d");
    ai::Tensor out = ai::Tensor::uninitialized(ai::TensorShape({batch, da + db}));
    auto out_mat = out.as_row_major_matrix(b_ei, checked_add(da_ei, db_ei, "concat_last_dim_2d"));
    out_mat.leftCols(da_ei) = lhs_c.as_row_major_matrix(b_ei, da_ei);
    out_mat.rightCols(db_ei) = rhs_c.as_row_major_matrix(b_ei, db_ei);
    return out;
}

[[nodiscard]] std::pair<ai::Tensor, ai::Tensor> split_last_dim_2d(const ai::Tensor& combined,
                                                                  std::size_t da,
                                                                  std::size_t db) {
    const ai::Tensor comb_c = combined.contiguous();
    const std::size_t batch = comb_c.dim(0);
    const auto b_ei = to_eigen_index(batch, "split_last_dim_2d");
    const auto da_ei = to_eigen_index(da, "split_last_dim_2d");
    const auto db_ei = to_eigen_index(db, "split_last_dim_2d");
    ai::Tensor first = ai::Tensor::uninitialized(ai::TensorShape({batch, da}));
    ai::Tensor second = ai::Tensor::uninitialized(ai::TensorShape({batch, db}));
    const auto c_mat =
        comb_c.as_row_major_matrix(b_ei, checked_add(da_ei, db_ei, "split_last_dim_2d"));
    first.as_row_major_matrix(b_ei, da_ei) = c_mat.leftCols(da_ei);
    second.as_row_major_matrix(b_ei, db_ei) = c_mat.rightCols(db_ei);
    return {std::move(first), std::move(second)};
}

[[nodiscard]] ai::IntTensor slice_step_2d(const ai::IntTensor& seq, std::size_t t) {
    const std::size_t batch = seq.dim(0);
    const std::size_t seq_len = seq.dim(1);
    const auto b_ei = to_eigen_index(batch, "slice_step_2d");
    const auto t_len_ei = to_eigen_index(seq_len, "slice_step_2d");
    const auto t_ei = to_eigen_index(t, "slice_step_2d");
    ai::IntTensor step_tokens = ai::IntTensor::uninitialized(ai::TensorShape({batch}));
    step_tokens.as_vector() = seq.as_row_major_matrix(b_ei, t_len_ei).col(t_ei);
    return step_tokens;
}

void write_step_slice(ai::Tensor& all_steps,
                      const ai::Tensor& step_val,
                      std::size_t batch,
                      std::size_t t_len,
                      std::size_t width,
                      std::size_t t) {
    const ai::Tensor step_c = step_val.contiguous();
    const auto b_ei = to_eigen_index(batch, "write_step_slice");
    const auto w_ei = to_eigen_index(width, "write_step_slice");
    const auto outer_stride = to_eigen_index(t_len * width, "write_step_slice");
    Eigen::Map<ai::RowMajorMatrixXf, 0, Eigen::OuterStride<>> dst(
        all_steps.data() + t * width, b_ei, w_ei, Eigen::OuterStride<>(outer_stride));
    dst = step_c.as_row_major_matrix(b_ei, w_ei);
}

[[nodiscard]] ai::Tensor read_step_slice(const ai::Tensor& all_steps,
                                         std::size_t batch,
                                         std::size_t t_len,
                                         std::size_t width,
                                         std::size_t t) {
    const auto b_ei = to_eigen_index(batch, "read_step_slice");
    const auto w_ei = to_eigen_index(width, "read_step_slice");
    const auto outer_stride = to_eigen_index(t_len * width, "read_step_slice");
    ai::Tensor step_val = ai::Tensor::uninitialized(ai::TensorShape({batch, width}));
    const Eigen::Map<const ai::RowMajorMatrixXf, 0, Eigen::OuterStride<>> src(
        all_steps.data() + t * width, b_ei, w_ei, Eigen::OuterStride<>(outer_stride));
    step_val.as_row_major_matrix(b_ei, w_ei) = src;
    return step_val;
}

[[nodiscard]] ai::IntTensor argmax_rows(const ai::Tensor& logits,
                                        std::size_t batch,
                                        std::size_t vocab_size) {
    const ai::Tensor logits_c = logits.contiguous();
    ai::IntTensor indices = ai::IntTensor::uninitialized(ai::TensorShape({batch}));
    const float* data = logits_c.data();
    std::int32_t* out = indices.data();
    for (std::size_t b = 0; b < batch; ++b) {
        const float* row = data + b * vocab_size;
        std::int32_t best_idx = 0;
        float best_val = row[0];
        for (std::size_t v = 1; v < vocab_size; ++v) {
            if (row[v] > best_val) {
                best_val = row[v];
                best_idx = static_cast<std::int32_t>(v);
            }
        }
        out[b] = best_idx;
    }
    return indices;
}

[[nodiscard]] EncForwardResult run_encoder_forward(EncoderVariant& encoder,
                                                   const ai::Tensor& input) {
    return std::visit(
        [&input](auto& enc_ptr) -> EncForwardResult {
            using LayerT = std::decay_t<decltype(*enc_ptr)>;
            if constexpr (std::is_same_v<LayerT, ai::LSTM> ||
                          std::is_same_v<LayerT, ai::Bidirectional<ai::LSTM>>) {
                ai::LSTMOutput out = enc_ptr->forward_seq(input, std::nullopt);
                return EncForwardResult{std::move(out.output), std::move(out.state.c)};
            } else {
                ai::RNNOutput out = enc_ptr->forward_seq(input, std::nullopt);
                return EncForwardResult{std::move(out.output), std::nullopt};
            }
        },
        encoder);
}

[[nodiscard]] ai::Tensor run_encoder_backward(EncoderVariant& encoder,
                                              const ai::Tensor& grad_output,
                                              const std::optional<ai::Tensor>& grad_c_n,
                                              std::size_t batch,
                                              std::size_t enc_out_dim) {
    return std::visit(
        [&grad_output, &grad_c_n, batch, enc_out_dim](auto& enc_ptr) -> ai::Tensor {
            using LayerT = std::decay_t<decltype(*enc_ptr)>;
            if constexpr (std::is_same_v<LayerT, ai::LSTM> ||
                          std::is_same_v<LayerT, ai::Bidirectional<ai::LSTM>>) {
                if (grad_c_n.has_value()) {
                    ai::LSTMState grad_final{
                        ai::Tensor(ai::TensorShape({batch, enc_out_dim}), 0.0f),
                        grad_c_n->contiguous()};
                    return enc_ptr->backward_seq(grad_output, grad_final).grad_input;
                }
                return enc_ptr->backward_seq(grad_output, std::nullopt).grad_input;
            } else {
                return enc_ptr->backward_seq(grad_output, std::nullopt).grad_input;
            }
        },
        encoder);
}

[[nodiscard]] DecoderState run_cell_forward(DecoderCellVariant& cell,
                                            const ai::Tensor& x_emb,
                                            const ai::Tensor& h_prev,
                                            const std::optional<ai::Tensor>& c_prev) {
    return std::visit(
        [&x_emb, &h_prev, &c_prev](auto& cell_ptr) -> DecoderState {
            using CellT = std::decay_t<decltype(*cell_ptr)>;
            if constexpr (std::is_same_v<CellT, ai::LSTMCell>) {
                if (!c_prev.has_value()) {
                    throw std::logic_error("Seq2Seq: missing LSTM decoder cell state");
                }
                ai::LSTMState next = cell_ptr->forward(x_emb, ai::LSTMState{h_prev, *c_prev});
                return DecoderState{next.h.contiguous(), next.c.contiguous()};
            } else {
                ai::Tensor h_next = cell_ptr->forward(x_emb, h_prev);
                return DecoderState{h_next.contiguous(), std::nullopt};
            }
        },
        cell);
}

[[nodiscard]] CellBackwardResult run_cell_backward(DecoderCellVariant& cell,
                                                   const ai::Tensor& grad_h_total,
                                                   const std::optional<ai::Tensor>& grad_c_next) {
    return std::visit(
        [&grad_h_total, &grad_c_next](auto& cell_ptr) -> CellBackwardResult {
            using CellT = std::decay_t<decltype(*cell_ptr)>;
            if constexpr (std::is_same_v<CellT, ai::LSTMCell>) {
                if (!grad_c_next.has_value()) {
                    throw std::logic_error("Seq2Seq: missing LSTM decoder cell gradient");
                }
                ai::LSTMCellBackward bw =
                    cell_ptr->backward(ai::LSTMState{grad_h_total, *grad_c_next});
                return CellBackwardResult{std::move(bw.grad_input),
                                          bw.grad_state.h.contiguous(),
                                          bw.grad_state.c.contiguous()};
            } else {
                ai::RNNCellBackward bw = cell_ptr->backward(grad_h_total);
                return CellBackwardResult{
                    std::move(bw.grad_input), bw.grad_h.contiguous(), std::nullopt};
            }
        },
        cell);
}

[[nodiscard]] ai::AttentionOutput run_attention_forward(
    AttentionVariant& attention,
    const ai::Tensor& query,
    const ai::Tensor& enc_outputs,
    const std::optional<ai::IntTensor>& padding_mask) {
    return std::visit(
        [&query, &enc_outputs, &padding_mask](auto& attn_ptr) -> ai::AttentionOutput {
            using AttnT = std::decay_t<decltype(attn_ptr)>;
            if constexpr (std::is_same_v<AttnT, std::monostate>) {
                throw std::logic_error("Seq2Seq: attention requested while disabled");
            } else {
                return attn_ptr->forward(query, enc_outputs, enc_outputs, padding_mask);
            }
        },
        attention);
}

[[nodiscard]] ai::AttentionBackward run_attention_backward(AttentionVariant& attention,
                                                           const ai::Tensor& grad_context) {
    return std::visit(
        [&grad_context](auto& attn_ptr) -> ai::AttentionBackward {
            using AttnT = std::decay_t<decltype(attn_ptr)>;
            if constexpr (std::is_same_v<AttnT, std::monostate>) {
                throw std::logic_error("Seq2Seq: attention backward requested while disabled");
            } else {
                return attn_ptr->backward(grad_context, std::nullopt);
            }
        },
        attention);
}

[[nodiscard]] std::vector<ai::Parameter*> encoder_parameters(EncoderVariant& encoder) {
    return std::visit([](auto& enc_ptr) { return enc_ptr->parameters(); }, encoder);
}

[[nodiscard]] std::vector<ai::NamedParameter> encoder_named_parameters(EncoderVariant& encoder) {
    return std::visit([](auto& enc_ptr) { return enc_ptr->named_parameters(); }, encoder);
}

void encoder_set_training(EncoderVariant& encoder, bool training) {
    std::visit([training](auto& enc_ptr) { enc_ptr->set_training(training); }, encoder);
}

[[nodiscard]] std::vector<ai::Parameter*> cell_parameters(DecoderCellVariant& cell) {
    return std::visit([](auto& cell_ptr) { return cell_ptr->parameters(); }, cell);
}

[[nodiscard]] std::vector<ai::NamedParameter> cell_named_parameters(DecoderCellVariant& cell) {
    return std::visit([](auto& cell_ptr) { return cell_ptr->named_parameters(); }, cell);
}

[[nodiscard]] std::vector<ai::Parameter*> attention_parameters(AttentionVariant& attention) {
    return std::visit(
        [](auto& attn_ptr) -> std::vector<ai::Parameter*> {
            using AttnT = std::decay_t<decltype(attn_ptr)>;
            if constexpr (std::is_same_v<AttnT, std::monostate>) {
                return {};
            } else {
                return attn_ptr->parameters();
            }
        },
        attention);
}

[[nodiscard]] std::vector<ai::NamedParameter> attention_named_parameters(
    AttentionVariant& attention) {
    return std::visit(
        [](auto& attn_ptr) -> std::vector<ai::NamedParameter> {
            using AttnT = std::decay_t<decltype(attn_ptr)>;
            if constexpr (std::is_same_v<AttnT, std::monostate>) {
                return {};
            } else {
                return attn_ptr->named_parameters();
            }
        },
        attention);
}

}  // namespace

std::string_view to_string(CellType cell) noexcept {
    switch (cell) {
        case CellType::RNN:
            return "rnn";
        case CellType::GRU:
            return "gru";
        case CellType::LSTM:
            return "lstm";
    }
    return "unknown";
}

std::string_view to_string(AttentionType attention) noexcept {
    switch (attention) {
        case AttentionType::None:
            return "none";
        case AttentionType::Bahdanau:
            return "bahdanau";
        case AttentionType::Luong:
            return "luong";
    }
    return "unknown";
}

struct SequenceClassifier::Impl {
    ClassifierConfig config;
    Eigen::Index enc_out_dim;
    ai::Embedding embedding;
    EncoderVariant encoder;
    ai::Linear head;

    bool has_cache{false};
    std::size_t cached_batch{0};
    std::size_t cached_seq_len{0};
    std::vector<std::size_t> cached_last_valid;

    explicit Impl(const ClassifierConfig& cfg, Eigen::Index out_dim)
        : config(cfg),
          enc_out_dim(out_dim),
          embedding(cfg.vocab_size,
                    cfg.embed_dim,
                    ai::models::derive_seed(cfg.seed, 0U),
                    ai::kPadTokenId),
          encoder(make_encoder(cfg.cell,
                               cfg.bidirectional,
                               cfg.embed_dim,
                               cfg.hidden_size,
                               ai::models::derive_seed(cfg.seed, 1U))),
          head(out_dim,
               cfg.num_classes,
               ai::InitStrategy::Xavier,
               ai::models::derive_seed(cfg.seed, 2U)) {}
};

SequenceClassifier::SequenceClassifier(const ClassifierConfig& config) {
    if (config.vocab_size <= 0 || config.embed_dim <= 0 || config.hidden_size <= 0 ||
        config.num_classes < 1) {
        throw std::invalid_argument(
            "SequenceClassifier: vocab_size, embed_dim, hidden_size, and num_classes must be > 0");
    }
    if (!is_valid_cell(config.cell)) {
        throw std::invalid_argument("SequenceClassifier: invalid CellType enumerator");
    }
    const Eigen::Index enc_out_dim = config.bidirectional
                                         ? checked_mul_2(config.hidden_size, "SequenceClassifier")
                                         : config.hidden_size;
    impl_ = std::make_unique<Impl>(config, enc_out_dim);
}

SequenceClassifier::~SequenceClassifier() = default;

ai::Tensor SequenceClassifier::forward_tokens(const ai::IntTensor& token_ids,
                                              const std::vector<std::size_t>& lengths) {
    const ai::IntTensor ids_c =
        validate_2d_token_tensor(token_ids, impl_->config.vocab_size, "SequenceClassifier");
    const std::size_t batch = ids_c.dim(0);
    const std::size_t seq_len = ids_c.dim(1);
    if (lengths.size() != batch) {
        throw std::invalid_argument(
            "SequenceClassifier::forward_tokens: lengths size must match batch dimension B");
    }
    std::vector<std::size_t> last_valid(batch);
    for (std::size_t b = 0; b < batch; ++b) {
        if (lengths[b] < 1U || lengths[b] > seq_len) {
            throw std::invalid_argument(
                "SequenceClassifier::forward_tokens: each length must lie in [1, T_src]");
        }
        last_valid[b] = lengths[b] - 1U;
    }

    const ai::Tensor embedded = impl_->embedding.forward(ids_c);
    const EncForwardResult enc_res = run_encoder_forward(impl_->encoder, embedded);
    const ai::Tensor enc_out = enc_res.output.contiguous();
    const auto hidden_sz = static_cast<std::size_t>(impl_->config.hidden_size);
    const ai::Tensor pooled = gather_hidden_init(
        enc_out, batch, seq_len, hidden_sz, impl_->config.bidirectional, last_valid, {});
    ai::Tensor logits = impl_->head.forward(pooled);

    if (ai::is_grad_enabled()) {
        impl_->cached_batch = batch;
        impl_->cached_seq_len = seq_len;
        impl_->cached_last_valid = std::move(last_valid);
        impl_->has_cache = true;
    }
    return logits;
}

void SequenceClassifier::backward_tokens(const ai::Tensor& grad_logits) {
    if (!impl_->has_cache) {
        throw std::logic_error(
            "SequenceClassifier::backward_tokens called before a grad-enabled forward_tokens()");
    }
    if (!ai::is_grad_enabled()) {
        throw std::logic_error(
            "SequenceClassifier::backward_tokens requires active gradient tracking "
            "(NoGradGuard disallowed)");
    }
    const auto num_classes = static_cast<std::size_t>(impl_->config.num_classes);
    if (grad_logits.empty() || grad_logits.rank() != 2 ||
        grad_logits.dim(0) != impl_->cached_batch || grad_logits.dim(1) != num_classes) {
        throw std::invalid_argument(
            "SequenceClassifier::backward_tokens: grad_logits shape must match (B, num_classes)");
    }

    const ai::Tensor d_pooled = impl_->head.backward(grad_logits.contiguous()).contiguous();
    const auto enc_out_dim = static_cast<std::size_t>(impl_->enc_out_dim);
    const auto hidden_sz = static_cast<std::size_t>(impl_->config.hidden_size);
    ai::Tensor d_enc_out(ai::TensorShape({impl_->cached_batch, impl_->cached_seq_len, enc_out_dim}),
                         0.0f);
    scatter_hidden_grad(d_enc_out,
                        d_pooled,
                        impl_->cached_batch,
                        impl_->cached_seq_len,
                        hidden_sz,
                        impl_->config.bidirectional,
                        impl_->cached_last_valid,
                        {});
    const ai::Tensor d_embedded = run_encoder_backward(
        impl_->encoder, d_enc_out, std::nullopt, impl_->cached_batch, enc_out_dim);
    impl_->embedding.backward(d_embedded);
}

ai::Tensor SequenceClassifier::forward(const ai::Tensor& input) {
    static_cast<void>(input);
    throw std::logic_error(
        "SequenceClassifier::forward(Tensor) is unsupported; use forward_tokens()");
}

ai::Tensor SequenceClassifier::backward(const ai::Tensor& grad_output) {
    static_cast<void>(grad_output);
    throw std::logic_error(
        "SequenceClassifier::backward(Tensor) is unsupported; use backward_tokens()");
}

std::vector<ai::Parameter*> SequenceClassifier::parameters() {
    std::vector<ai::Parameter*> params;
    append_params(params, impl_->embedding.parameters());
    append_params(params, encoder_parameters(impl_->encoder));
    append_params(params, impl_->head.parameters());
    return ai::collect_unique_parameters(params);
}

std::vector<ai::NamedParameter> SequenceClassifier::named_parameters() {
    std::vector<ai::NamedParameter> entries;
    append_named_params(entries, "embedding.", impl_->embedding.named_parameters());
    append_named_params(entries, "encoder.", encoder_named_parameters(impl_->encoder));
    append_named_params(entries, "head.", impl_->head.named_parameters());
    return ai::collect_unique_named_parameters(entries);
}

void SequenceClassifier::set_training(bool training) {
    ai::Module::set_training(training);
    encoder_set_training(impl_->encoder, training);
    impl_->head.set_training(training);
}

const ClassifierConfig& SequenceClassifier::config() const noexcept {
    return impl_->config;
}

struct Seq2Seq::Impl {
    Seq2SeqConfig config;
    Eigen::Index enc_out_dim;
    bool has_attention;
    ai::Embedding src_embedding;
    ai::Embedding tgt_embedding;
    EncoderVariant encoder;
    std::unique_ptr<ai::Linear> enc_to_dec_h;
    std::unique_ptr<ai::Linear> enc_to_dec_c;
    DecoderCellVariant decoder_cell;
    AttentionVariant attention;
    ai::Linear output_proj;

    bool has_cache{false};
    Seq2SeqCache cache;

    Impl(const Seq2SeqConfig& cfg, Eigen::Index out_dim, Eigen::Index proj_in_dim)
        : config(cfg),
          enc_out_dim(out_dim),
          has_attention(cfg.attention != AttentionType::None),
          src_embedding(cfg.src_vocab_size,
                        cfg.embed_dim,
                        ai::models::derive_seed(cfg.seed, 0U),
                        ai::kPadTokenId),
          tgt_embedding(cfg.tgt_vocab_size,
                        cfg.embed_dim,
                        ai::models::derive_seed(cfg.seed, 1U),
                        ai::kPadTokenId),
          encoder(make_encoder(cfg.cell,
                               cfg.bidirectional,
                               cfg.embed_dim,
                               cfg.hidden_size,
                               ai::models::derive_seed(cfg.seed, 2U))),
          enc_to_dec_h(cfg.bidirectional
                           ? std::make_unique<ai::Linear>(out_dim,
                                                          cfg.hidden_size,
                                                          ai::InitStrategy::Xavier,
                                                          ai::models::derive_seed(cfg.seed, 3U))
                           : nullptr),
          enc_to_dec_c((cfg.bidirectional && cfg.cell == CellType::LSTM)
                           ? std::make_unique<ai::Linear>(out_dim,
                                                          cfg.hidden_size,
                                                          ai::InitStrategy::Xavier,
                                                          ai::models::derive_seed(cfg.seed, 4U))
                           : nullptr),
          decoder_cell(make_decoder_cell(
              cfg.cell, cfg.embed_dim, cfg.hidden_size, ai::models::derive_seed(cfg.seed, 5U))),
          attention(make_attention(
              cfg.attention, cfg.hidden_size, out_dim, ai::models::derive_seed(cfg.seed, 6U))),
          output_proj(proj_in_dim,
                      cfg.tgt_vocab_size,
                      ai::InitStrategy::Xavier,
                      ai::models::derive_seed(cfg.seed, 7U)) {}

    [[nodiscard]] DecoderState init_decoder_state(const ai::Tensor& enc_outputs,
                                                  const std::optional<ai::Tensor>& enc_c_n,
                                                  std::size_t batch,
                                                  std::size_t src_len,
                                                  const ValidLengths& valid) {
        const auto hidden_sz = static_cast<std::size_t>(config.hidden_size);
        const ai::Tensor enc_h_init = gather_hidden_init(enc_outputs,
                                                         batch,
                                                         src_len,
                                                         hidden_sz,
                                                         config.bidirectional,
                                                         valid.last_valid,
                                                         valid.all_padded);
        ai::Tensor dec_h0 =
            enc_to_dec_h ? tanh_tensor(enc_to_dec_h->forward(enc_h_init)) : enc_h_init;
        std::optional<ai::Tensor> dec_c0;
        if (config.cell == CellType::LSTM) {
            if (!enc_c_n.has_value()) {
                throw std::logic_error("Seq2Seq: missing LSTM encoder final cell state");
            }
            const ai::Tensor c_n_contig = enc_c_n->contiguous();
            dec_c0 = enc_to_dec_c ? enc_to_dec_c->forward(c_n_contig).contiguous() : c_n_contig;
        }
        return DecoderState{std::move(dec_h0), std::move(dec_c0)};
    }
};

Seq2Seq::Seq2Seq(const Seq2SeqConfig& config) {
    if (config.src_vocab_size <= 0 || config.tgt_vocab_size <= 0 || config.embed_dim <= 0 ||
        config.hidden_size <= 0) {
        throw std::invalid_argument(
            "Seq2Seq: src_vocab_size, tgt_vocab_size, embed_dim, and hidden_size must be > 0");
    }
    if (!is_valid_cell(config.cell)) {
        throw std::invalid_argument("Seq2Seq: invalid CellType enumerator");
    }
    if (!is_valid_attention(config.attention)) {
        throw std::invalid_argument("Seq2Seq: invalid AttentionType enumerator");
    }
    const Eigen::Index enc_out_dim =
        config.bidirectional ? checked_mul_2(config.hidden_size, "Seq2Seq") : config.hidden_size;
    const Eigen::Index proj_in_dim = (config.attention != AttentionType::None)
                                         ? checked_add(config.hidden_size, enc_out_dim, "Seq2Seq")
                                         : config.hidden_size;
    impl_ = std::make_unique<Impl>(config, enc_out_dim, proj_in_dim);
}

Seq2Seq::~Seq2Seq() = default;

Seq2SeqOutput Seq2Seq::forward_seq2seq(const ai::IntTensor& src_ids,
                                       const std::optional<ai::IntTensor>& src_padding_mask,
                                       const ai::IntTensor& dec_inputs,
                                       float teacher_forcing_ratio,
                                       std::mt19937* rng) {
    if (!std::isfinite(teacher_forcing_ratio) || teacher_forcing_ratio < 0.0f ||
        teacher_forcing_ratio > 1.0f) {
        throw std::invalid_argument(
            "Seq2Seq::forward_seq2seq: teacher_forcing_ratio must be finite in [0.0, 1.0]");
    }
    const bool stochastic_tf = (teacher_forcing_ratio > 0.0f && teacher_forcing_ratio < 1.0f);
    if (stochastic_tf && rng == nullptr) {
        throw std::invalid_argument(
            "Seq2Seq::forward_seq2seq: rng must not be null when 0.0 < teacher_forcing_ratio < "
            "1.0");
    }

    const ai::IntTensor src_ids_c =
        validate_2d_token_tensor(src_ids, impl_->config.src_vocab_size, "Seq2Seq::src_ids");
    const ai::IntTensor dec_inputs_c =
        validate_2d_token_tensor(dec_inputs, impl_->config.tgt_vocab_size, "Seq2Seq::dec_inputs");
    const std::size_t batch = src_ids_c.dim(0);
    const std::size_t src_len = src_ids_c.dim(1);
    const std::size_t tgt_len = dec_inputs_c.dim(1);
    if (dec_inputs_c.dim(0) != batch) {
        throw std::invalid_argument(
            "Seq2Seq::forward_seq2seq: dec_inputs batch dimension must match src_ids");
    }

    const bool has_mask = src_padding_mask.has_value();
    const ai::IntTensor mask_snapshot =
        validate_padding_mask(src_padding_mask, batch, src_len, "Seq2Seq::forward_seq2seq");
    const std::optional<ai::IntTensor> mask_opt =
        has_mask ? std::optional<ai::IntTensor>(mask_snapshot) : std::nullopt;

    const ai::Tensor src_emb = impl_->src_embedding.forward(src_ids_c);
    const EncForwardResult enc_res = run_encoder_forward(impl_->encoder, src_emb);
    const ai::Tensor enc_outputs = enc_res.output.contiguous();
    const ValidLengths valid =
        compute_last_valid(has_mask ? &mask_snapshot : nullptr, batch, src_len);

    DecoderState state = impl_->init_decoder_state(enc_outputs, enc_res.c_n, batch, src_len, valid);
    const ai::Tensor dec_h0 = state.h;

    const auto tgt_vocab = static_cast<std::size_t>(impl_->config.tgt_vocab_size);
    ai::Tensor all_logits = ai::Tensor::uninitialized(ai::TensorShape({batch, tgt_len, tgt_vocab}));
    std::optional<ai::Tensor> all_attn_weights;
    if (impl_->has_attention) {
        all_attn_weights = ai::Tensor::uninitialized(ai::TensorShape({batch, tgt_len, src_len}));
    }

    const bool record_cache = ai::is_grad_enabled();
    Seq2SeqCache next_cache;
    if (record_cache) {
        next_cache.enc_outputs = enc_outputs;
        next_cache.mask = mask_snapshot;
        next_cache.has_mask = has_mask;
        next_cache.last_valid = valid.last_valid;
        next_cache.all_padded = valid.all_padded;
        next_cache.dec_h0 = dec_h0;
        next_cache.batch = batch;
        next_cache.src_len = src_len;
        next_cache.tgt_len = tgt_len;
        next_cache.steps.reserve(tgt_len);
    }

    std::optional<std::bernoulli_distribution> tf_dist;
    if (stochastic_tf) {
        tf_dist.emplace(static_cast<double>(teacher_forcing_ratio));
    }

    ai::Tensor prev_logits;
    for (std::size_t t = 0; t < tgt_len; ++t) {
        ai::IntTensor chosen_t;
        if (t == 0U) {
            chosen_t = slice_step_2d(dec_inputs_c, 0U);
        } else {
            bool use_tf = false;
            if (teacher_forcing_ratio >= 1.0f) {
                use_tf = true;
            } else if (teacher_forcing_ratio <= 0.0f) {
                use_tf = false;
            } else {
                if (!tf_dist.has_value()) {
                    throw std::logic_error(
                        "Seq2Seq::forward_seq2seq: missing teacher forcing distribution");
                }
                use_tf = (*tf_dist)(*rng);
            }
            chosen_t = use_tf ? slice_step_2d(dec_inputs_c, t)
                              : argmax_rows(prev_logits, batch, tgt_vocab);
        }

        if (record_cache) {
            next_cache.steps.push_back(StepCache{chosen_t, state.h, state.c});
        }

        const ai::Tensor x_emb = impl_->tgt_embedding.forward(chosen_t);
        state = run_cell_forward(impl_->decoder_cell, x_emb, state.h, state.c);

        ai::Tensor step_logits;
        if (impl_->has_attention) {
            if (!all_attn_weights.has_value()) {
                throw std::logic_error(
                    "Seq2Seq::forward_seq2seq: missing attention weights buffer");
            }
            const ai::AttentionOutput attn_out =
                run_attention_forward(impl_->attention, state.h, enc_outputs, mask_opt);
            write_step_slice(*all_attn_weights, attn_out.weights, batch, tgt_len, src_len, t);
            const ai::Tensor proj_in = concat_last_dim_2d(state.h, attn_out.context);
            step_logits = impl_->output_proj.forward(proj_in).contiguous();
        } else {
            step_logits = impl_->output_proj.forward(state.h).contiguous();
        }

        write_step_slice(all_logits, step_logits, batch, tgt_len, tgt_vocab, t);
        prev_logits = std::move(step_logits);
    }

    if (record_cache) {
        impl_->cache = std::move(next_cache);
        impl_->has_cache = true;
    }

    return Seq2SeqOutput{std::move(all_logits), std::move(all_attn_weights)};
}

void Seq2Seq::backward_seq2seq(const ai::Tensor& grad_logits) {
    if (!impl_->has_cache) {
        throw std::logic_error(
            "Seq2Seq::backward_seq2seq called before a grad-enabled forward_seq2seq()");
    }
    if (!ai::is_grad_enabled()) {
        throw std::logic_error(
            "Seq2Seq::backward_seq2seq requires active gradient tracking (NoGradGuard disallowed)");
    }

    const Seq2SeqCache& cache = impl_->cache;
    const auto tgt_vocab = static_cast<std::size_t>(impl_->config.tgt_vocab_size);
    if (grad_logits.empty() || grad_logits.rank() != 3 || grad_logits.dim(0) != cache.batch ||
        grad_logits.dim(1) != cache.tgt_len || grad_logits.dim(2) != tgt_vocab) {
        throw std::invalid_argument(
            "Seq2Seq::backward_seq2seq: grad_logits shape must match (B, T_tgt, tgt_vocab_size)");
    }

    const ai::Tensor grad_logits_c = grad_logits.contiguous();
    const auto hidden_sz = static_cast<std::size_t>(impl_->config.hidden_size);
    const auto enc_out_dim = static_cast<std::size_t>(impl_->enc_out_dim);
    const std::optional<ai::IntTensor> mask_opt =
        cache.has_mask ? std::optional<ai::IntTensor>(cache.mask) : std::nullopt;

    ai::Tensor d_enc_outputs(ai::TensorShape({cache.batch, cache.src_len, enc_out_dim}), 0.0f);
    ai::Tensor d_h_next(ai::TensorShape({cache.batch, hidden_sz}), 0.0f);
    std::optional<ai::Tensor> d_c_next;
    if (impl_->config.cell == CellType::LSTM) {
        d_c_next = ai::Tensor(ai::TensorShape({cache.batch, hidden_sz}), 0.0f);
    }

    for (std::size_t rev = cache.tgt_len; rev > 0; --rev) {
        const std::size_t t = rev - 1U;
        const StepCache& sc = cache.steps[t];

        // Rematerialize step t forward without touching encoder/src_embedding/bridge caches.
        const ai::Tensor x_emb = impl_->tgt_embedding.forward(sc.chosen_t);
        const DecoderState cur_state =
            run_cell_forward(impl_->decoder_cell, x_emb, sc.h_prev, sc.c_prev);
        if (impl_->has_attention) {
            const ai::AttentionOutput attn_out =
                run_attention_forward(impl_->attention, cur_state.h, cache.enc_outputs, mask_opt);
            const ai::Tensor proj_in = concat_last_dim_2d(cur_state.h, attn_out.context);
            static_cast<void>(impl_->output_proj.forward(proj_in));
        } else {
            static_cast<void>(impl_->output_proj.forward(cur_state.h));
        }

        const ai::Tensor d_logits_t =
            read_step_slice(grad_logits_c, cache.batch, cache.tgt_len, tgt_vocab, t);
        const ai::Tensor d_proj_in = impl_->output_proj.backward(d_logits_t).contiguous();

        ai::Tensor d_h_total;
        if (impl_->has_attention) {
            auto [d_h_proj, d_ctx] = split_last_dim_2d(d_proj_in, hidden_sz, enc_out_dim);
            const ai::AttentionBackward attn_bw = run_attention_backward(impl_->attention, d_ctx);
            add_in_place(d_h_proj, attn_bw.grad_query);
            add_in_place(d_enc_outputs, attn_bw.grad_keys);
            add_in_place(d_enc_outputs, attn_bw.grad_values);
            d_h_total = std::move(d_h_proj);
        } else {
            d_h_total = d_proj_in;
        }

        add_in_place(d_h_total, d_h_next);
        CellBackwardResult cell_bw = run_cell_backward(impl_->decoder_cell, d_h_total, d_c_next);
        d_h_next = std::move(cell_bw.grad_h);
        if (d_c_next.has_value()) {
            d_c_next = std::move(cell_bw.grad_c);
        }
        impl_->tgt_embedding.backward(cell_bw.grad_input);
    }

    std::optional<ai::Tensor> d_enc_c_n;
    if (impl_->config.bidirectional) {
        const ai::Tensor d_pre_h = tanh_backward(d_h_next, cache.dec_h0);
        const ai::Tensor d_enc_h_init = impl_->enc_to_dec_h->backward(d_pre_h).contiguous();
        scatter_hidden_grad(d_enc_outputs,
                            d_enc_h_init,
                            cache.batch,
                            cache.src_len,
                            hidden_sz,
                            true,
                            cache.last_valid,
                            cache.all_padded);
        if (impl_->enc_to_dec_c) {
            if (!d_c_next.has_value()) {
                throw std::logic_error(
                    "Seq2Seq::backward_seq2seq: missing LSTM decoder cell gradient");
            }
            d_enc_c_n = impl_->enc_to_dec_c->backward(*d_c_next).contiguous();
        }
    } else {
        scatter_hidden_grad(d_enc_outputs,
                            d_h_next,
                            cache.batch,
                            cache.src_len,
                            hidden_sz,
                            false,
                            cache.last_valid,
                            cache.all_padded);
        if (d_c_next.has_value()) {
            d_enc_c_n = std::move(d_c_next);
        }
    }

    const ai::Tensor d_src_emb =
        run_encoder_backward(impl_->encoder, d_enc_outputs, d_enc_c_n, cache.batch, enc_out_dim);
    impl_->src_embedding.backward(d_src_emb);
}

std::vector<std::vector<std::int32_t>> Seq2Seq::decode_greedy(
    const ai::IntTensor& src_ids,
    const std::optional<ai::IntTensor>& src_padding_mask,
    std::size_t max_len,
    std::int32_t bos_id,
    std::int32_t eos_id) {
    const ai::NoGradGuard no_grad;

    const ai::IntTensor src_ids_c =
        validate_2d_token_tensor(src_ids, impl_->config.src_vocab_size, "Seq2Seq::decode_greedy");
    const std::size_t batch = src_ids_c.dim(0);
    const std::size_t src_len = src_ids_c.dim(1);
    const bool has_mask = src_padding_mask.has_value();
    const ai::IntTensor mask_snapshot =
        validate_padding_mask(src_padding_mask, batch, src_len, "Seq2Seq::decode_greedy");

    const auto tgt_vocab_i64 = static_cast<std::int64_t>(impl_->config.tgt_vocab_size);
    if (static_cast<std::int64_t>(bos_id) < 0 ||
        static_cast<std::int64_t>(bos_id) >= tgt_vocab_i64) {
        throw std::invalid_argument("Seq2Seq::decode_greedy: bos_id out of target vocab range");
    }
    if (static_cast<std::int64_t>(eos_id) < 0 ||
        static_cast<std::int64_t>(eos_id) >= tgt_vocab_i64) {
        throw std::invalid_argument("Seq2Seq::decode_greedy: eos_id out of target vocab range");
    }

    std::vector<std::vector<std::int32_t>> results(batch);
    if (max_len == 0U) {
        return results;
    }

    const std::optional<ai::IntTensor> mask_opt =
        has_mask ? std::optional<ai::IntTensor>(mask_snapshot) : std::nullopt;
    const ai::Tensor src_emb = impl_->src_embedding.forward(src_ids_c);
    const EncForwardResult enc_res = run_encoder_forward(impl_->encoder, src_emb);
    const ai::Tensor enc_outputs = enc_res.output.contiguous();
    const ValidLengths valid =
        compute_last_valid(has_mask ? &mask_snapshot : nullptr, batch, src_len);

    DecoderState state = impl_->init_decoder_state(enc_outputs, enc_res.c_n, batch, src_len, valid);
    const auto tgt_vocab = static_cast<std::size_t>(impl_->config.tgt_vocab_size);

    std::vector<std::uint8_t> finished(batch, 0U);
    std::size_t remaining = batch;
    ai::IntTensor cur_tokens(ai::TensorShape({batch}), bos_id);

    for (std::size_t step = 0; step < max_len && remaining > 0U; ++step) {
        const ai::Tensor x_emb = impl_->tgt_embedding.forward(cur_tokens);
        state = run_cell_forward(impl_->decoder_cell, x_emb, state.h, state.c);

        ai::Tensor step_logits;
        if (impl_->has_attention) {
            const ai::AttentionOutput attn_out =
                run_attention_forward(impl_->attention, state.h, enc_outputs, mask_opt);
            const ai::Tensor proj_in = concat_last_dim_2d(state.h, attn_out.context);
            step_logits = impl_->output_proj.forward(proj_in).contiguous();
        } else {
            step_logits = impl_->output_proj.forward(state.h).contiguous();
        }

        cur_tokens = argmax_rows(step_logits, batch, tgt_vocab);
        const std::int32_t* tok_ptr = cur_tokens.data();
        for (std::size_t b = 0; b < batch; ++b) {
            if (finished[b] != 0U) {
                continue;
            }
            const std::int32_t pred = tok_ptr[b];
            if (pred == eos_id) {
                finished[b] = 1U;
                --remaining;
            } else if (pred != bos_id) {
                results[b].push_back(pred);
            }
        }
    }

    return results;
}

ai::Tensor Seq2Seq::forward(const ai::Tensor& input) {
    static_cast<void>(input);
    throw std::logic_error("Seq2Seq::forward(Tensor) is unsupported; use forward_seq2seq()");
}

ai::Tensor Seq2Seq::backward(const ai::Tensor& grad_output) {
    static_cast<void>(grad_output);
    throw std::logic_error("Seq2Seq::backward(Tensor) is unsupported; use backward_seq2seq()");
}

std::vector<ai::Parameter*> Seq2Seq::parameters() {
    std::vector<ai::Parameter*> params;
    append_params(params, impl_->src_embedding.parameters());
    append_params(params, impl_->tgt_embedding.parameters());
    append_params(params, encoder_parameters(impl_->encoder));
    if (impl_->enc_to_dec_h) {
        append_params(params, impl_->enc_to_dec_h->parameters());
    }
    if (impl_->enc_to_dec_c) {
        append_params(params, impl_->enc_to_dec_c->parameters());
    }
    append_params(params, cell_parameters(impl_->decoder_cell));
    append_params(params, attention_parameters(impl_->attention));
    append_params(params, impl_->output_proj.parameters());
    return ai::collect_unique_parameters(params);
}

std::vector<ai::NamedParameter> Seq2Seq::named_parameters() {
    std::vector<ai::NamedParameter> entries;
    append_named_params(entries, "src_embedding.", impl_->src_embedding.named_parameters());
    append_named_params(entries, "tgt_embedding.", impl_->tgt_embedding.named_parameters());
    append_named_params(entries, "encoder.", encoder_named_parameters(impl_->encoder));
    if (impl_->enc_to_dec_h) {
        append_named_params(entries, "enc_to_dec_h.", impl_->enc_to_dec_h->named_parameters());
    }
    if (impl_->enc_to_dec_c) {
        append_named_params(entries, "enc_to_dec_c.", impl_->enc_to_dec_c->named_parameters());
    }
    append_named_params(entries, "decoder_cell.", cell_named_parameters(impl_->decoder_cell));
    if (impl_->has_attention) {
        append_named_params(entries, "attention.", attention_named_parameters(impl_->attention));
    }
    append_named_params(entries, "output_proj.", impl_->output_proj.named_parameters());
    return ai::collect_unique_named_parameters(entries);
}

void Seq2Seq::set_training(bool training) {
    ai::Module::set_training(training);
    encoder_set_training(impl_->encoder, training);
    if (impl_->enc_to_dec_h) {
        impl_->enc_to_dec_h->set_training(training);
    }
    if (impl_->enc_to_dec_c) {
        impl_->enc_to_dec_c->set_training(training);
    }
    impl_->output_proj.set_training(training);
}

const Seq2SeqConfig& Seq2Seq::config() const noexcept {
    return impl_->config;
}

}  // namespace ai::rnn
