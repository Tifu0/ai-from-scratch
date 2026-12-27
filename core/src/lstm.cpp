#include "ai/rnn.hpp"

#include "rnn_common.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace {

constexpr Eigen::Index kLstmGates = 4;

template <typename LayerT>
constexpr Eigen::Index gate_multiplier_for() noexcept {
    if constexpr (std::same_as<LayerT, LSTM>) {
        return 4;
    } else if constexpr (std::same_as<LayerT, GRU>) {
        return 3;
    } else {
        return 1;
    }
}

void lstm_step_forward(const Tensor::ConstMatrixMap& x_proj,
                       const Tensor::ConstMatrixMap& h_prev,
                       const Tensor::ConstMatrixMap& c_prev,
                       const Tensor::ConstMatrixMap& w_hh,
                       const float* b_hh_ptr,
                       Tensor::MatrixMap& gates_out,
                       Tensor::MatrixMap& c_next_out,
                       Tensor::MatrixMap& tanh_c_out,
                       Tensor::MatrixMap& h_next_out,
                       Eigen::Index hidden_size) {
    gates_out.noalias() = h_prev * w_hh.transpose();
    gates_out.array() += x_proj.array();
    if (b_hh_ptr != nullptr) {
        const Eigen::Map<const Eigen::RowVectorXf> b_hh_row(b_hh_ptr, kLstmGates * hidden_size);
        gates_out.rowwise() += b_hh_row;
    }

    auto i_gate = gates_out.middleCols(0, hidden_size);
    auto f_gate = gates_out.middleCols(hidden_size, hidden_size);
    auto g_gate = gates_out.middleCols(2 * hidden_size, hidden_size);
    auto o_gate = gates_out.middleCols(3 * hidden_size, hidden_size);

    const auto sig = [](float v) noexcept { return detail::sigmoid_stable(v); };
    i_gate.array() = i_gate.array().unaryExpr(sig);
    f_gate.array() = f_gate.array().unaryExpr(sig);
    g_gate.array() = g_gate.array().tanh();
    o_gate.array() = o_gate.array().unaryExpr(sig);

    c_next_out.array() = f_gate.array() * c_prev.array() + i_gate.array() * g_gate.array();
    tanh_c_out.array() = c_next_out.array().tanh();
    h_next_out.array() = o_gate.array() * tanh_c_out.array();
}

void lstm_step_backward(const Tensor::ConstMatrixMap& dh_in,
                        Tensor::MatrixMap& dc_carry,
                        const Tensor::ConstMatrixMap& gates,
                        const Tensor::ConstMatrixMap& tanh_c,
                        const Tensor::ConstMatrixMap& c_prev,
                        const Tensor::ConstMatrixMap& w_hh,
                        Tensor::MatrixMap& da_out,
                        Tensor::MatrixMap& dh_prev_out,
                        Eigen::Index hidden_size) {
    const auto i_gate = gates.middleCols(0, hidden_size);
    const auto f_gate = gates.middleCols(hidden_size, hidden_size);
    const auto g_gate = gates.middleCols(2 * hidden_size, hidden_size);
    const auto o_gate = gates.middleCols(3 * hidden_size, hidden_size);

    auto da_i = da_out.middleCols(0, hidden_size);
    auto da_f = da_out.middleCols(hidden_size, hidden_size);
    auto da_g = da_out.middleCols(2 * hidden_size, hidden_size);
    auto da_o = da_out.middleCols(3 * hidden_size, hidden_size);

    da_o.array() = dh_in.array() * tanh_c.array() * o_gate.array() * (1.0f - o_gate.array());
    dc_carry.array() += dh_in.array() * o_gate.array() * (1.0f - tanh_c.array().square());

    da_i.array() = dc_carry.array() * g_gate.array() * i_gate.array() * (1.0f - i_gate.array());
    da_f.array() = dc_carry.array() * c_prev.array() * f_gate.array() * (1.0f - f_gate.array());
    da_g.array() = dc_carry.array() * i_gate.array() * (1.0f - g_gate.array().square());

    dc_carry.array() *= f_gate.array();
    dh_prev_out.noalias() = da_out * w_hh;
}

template <typename LayerT>
void validate_bidir_child_params(const LayerT& layer, const char* caller) {
    detail::validate_recurrent_params(layer.weight_ih(),
                                      layer.weight_hh(),
                                      layer.bias_ih(),
                                      layer.bias_hh(),
                                      layer.input_size(),
                                      layer.hidden_size(),
                                      gate_multiplier_for<LayerT>(),
                                      layer.has_bias(),
                                      caller);
}

TensorShape lstm_weight_ih_shape(Eigen::Index hidden_size,
                                 Eigen::Index input_size,
                                 const char* context) {
    const Eigen::Index gate_rows = detail::checked_mul_index(kLstmGates, hidden_size, context);
    return TensorShape({static_cast<std::size_t>(gate_rows), static_cast<std::size_t>(input_size)});
}

TensorShape lstm_weight_hh_shape(Eigen::Index hidden_size, const char* context) {
    const Eigen::Index gate_rows = detail::checked_mul_index(kLstmGates, hidden_size, context);
    return TensorShape(
        {static_cast<std::size_t>(gate_rows), static_cast<std::size_t>(hidden_size)});
}

TensorShape lstm_bias_shape(Eigen::Index hidden_size, const char* context) {
    const Eigen::Index gate_rows = detail::checked_mul_index(kLstmGates, hidden_size, context);
    return TensorShape({static_cast<std::size_t>(gate_rows)});
}

}  // namespace

// ============================================================================
// LSTMCell
// ============================================================================

LSTMCell::LSTMCell(Eigen::Index input_size,
                   Eigen::Index hidden_size,
                   std::uint32_t seed,
                   bool use_bias)
    : input_size_(detail::require_positive_dim(input_size, "LSTMCell input_size must be > 0")),
      hidden_size_(detail::require_positive_dim(hidden_size, "LSTMCell hidden_size must be > 0")),
      use_bias_(use_bias),
      weight_ih_(lstm_weight_ih_shape(hidden_size_, input_size_, "LSTMCell 4 * hidden_size")),
      weight_hh_(lstm_weight_hh_shape(hidden_size_, "LSTMCell 4 * hidden_size")),
      bias_ih_(use_bias_ ? Parameter(lstm_bias_shape(hidden_size_, "LSTMCell 4 * hidden_size"))
                         : Parameter{}),
      bias_hh_(use_bias_ ? Parameter(lstm_bias_shape(hidden_size_, "LSTMCell 4 * hidden_size"))
                         : Parameter{}) {
    detail::init_recurrent_weights(
        weight_ih_, weight_hh_, input_size_, hidden_size_, kLstmGates, seed);
    if (use_bias_) {
        bias_ih_.data.as_vector().segment(hidden_size_, hidden_size_).setOnes();
    }
}

LSTMState LSTMCell::forward(const Tensor& input, const std::optional<LSTMState>& prev_state) {
    detail::validate_2d_input(input, input_size_, "LSTMCell::forward");
    const std::size_t B = input.dim(0);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const std::size_t G = static_cast<std::size_t>(kLstmGates) * H;
    if (prev_state.has_value()) {
        detail::validate_state_tensor(prev_state->h, B, H, "LSTMCell::forward", "prev_state.h");
        detail::validate_state_tensor(prev_state->c, B, H, "LSTMCell::forward", "prev_state.c");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kLstmGates,
                                      use_bias_,
                                      "LSTMCell::forward");

    const Eigen::Index B_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index H_idx = hidden_size_;
    const Eigen::Index G_idx = kLstmGates * H_idx;
    const Eigen::Index D_idx = input_size_;

    const Tensor x_c = input.contiguous();
    Tensor h_prev_buf =
        prev_state.has_value() ? prev_state->h.clone() : Tensor(TensorShape({B, H}));
    Tensor c_prev_buf =
        prev_state.has_value() ? prev_state->c.clone() : Tensor(TensorShape({B, H}));

    Tensor x_proj = Tensor::uninitialized(TensorShape({B, G}));
    auto x_proj_mat = x_proj.as_row_major_matrix(B_idx, G_idx);
    const Tensor::ConstMatrixMap w_ih_mat(weight_ih_.data.data(), G_idx, D_idx);
    const Tensor::ConstMatrixMap w_hh_mat(weight_hh_.data.data(), G_idx, H_idx);
    x_proj_mat.noalias() = x_c.as_row_major_matrix(B_idx, D_idx) * w_ih_mat.transpose();
    const float* b_hh_ptr = nullptr;
    if (use_bias_) {
        x_proj_mat.rowwise() += bias_ih_.data.as_vector().transpose();
        b_hh_ptr = bias_hh_.data.data();
    }

    Tensor h_next = Tensor::uninitialized(TensorShape({B, H}));
    Tensor c_next = Tensor::uninitialized(TensorShape({B, H}));
    auto h_next_mat = h_next.as_row_major_matrix(B_idx, H_idx);
    auto c_next_mat = c_next.as_row_major_matrix(B_idx, H_idx);
    const Tensor::ConstMatrixMap h_prev_mat(h_prev_buf.data(), B_idx, H_idx);
    const Tensor::ConstMatrixMap c_prev_mat(c_prev_buf.data(), B_idx, H_idx);
    const Tensor::ConstMatrixMap x_proj_const(x_proj.data(), B_idx, G_idx);

    if (is_grad_enabled()) {
        Tensor input_copy = x_c.clone();
        Tensor gates = Tensor::uninitialized(TensorShape({B, G}));
        Tensor tanh_c = Tensor::uninitialized(TensorShape({B, H}));
        auto gates_mat = gates.as_row_major_matrix(B_idx, G_idx);
        auto tanh_c_mat = tanh_c.as_row_major_matrix(B_idx, H_idx);

        lstm_step_forward(x_proj_const,
                          h_prev_mat,
                          c_prev_mat,
                          w_hh_mat,
                          b_hh_ptr,
                          gates_mat,
                          c_next_mat,
                          tanh_c_mat,
                          h_next_mat,
                          H_idx);

        cached_input_ = std::move(input_copy);
        cached_h_prev_ = std::move(h_prev_buf);
        cached_c_prev_ = std::move(c_prev_buf);
        cached_gates_ = std::move(gates);
        cached_tanh_c_ = std::move(tanh_c);
    } else {
        Tensor gates = Tensor::uninitialized(TensorShape({B, G}));
        Tensor tanh_c = Tensor::uninitialized(TensorShape({B, H}));
        auto gates_mat = gates.as_row_major_matrix(B_idx, G_idx);
        auto tanh_c_mat = tanh_c.as_row_major_matrix(B_idx, H_idx);

        lstm_step_forward(x_proj_const,
                          h_prev_mat,
                          c_prev_mat,
                          w_hh_mat,
                          b_hh_ptr,
                          gates_mat,
                          c_next_mat,
                          tanh_c_mat,
                          h_next_mat,
                          H_idx);
    }

    return LSTMState{std::move(h_next), std::move(c_next)};
}

LSTMCellBackward LSTMCell::backward(const LSTMState& grad_next_state) {
    if (cached_input_.empty() || cached_h_prev_.empty() || cached_c_prev_.empty() ||
        cached_gates_.empty() || cached_tanh_c_.empty()) {
        throw std::logic_error("LSTMCell::backward called before grad-enabled forward");
    }
    const std::size_t B = cached_input_.dim(0);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const std::size_t D = static_cast<std::size_t>(input_size_);
    const std::size_t G = static_cast<std::size_t>(kLstmGates) * H;
    detail::validate_state_tensor(
        grad_next_state.h, B, H, "LSTMCell::backward", "grad_next_state.h");
    detail::validate_state_tensor(
        grad_next_state.c, B, H, "LSTMCell::backward", "grad_next_state.c");
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kLstmGates,
                                      use_bias_,
                                      "LSTMCell::backward");

    const Eigen::Index B_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index H_idx = hidden_size_;
    const Eigen::Index G_idx = kLstmGates * H_idx;
    const Eigen::Index D_idx = input_size_;

    const Tensor dh_c = grad_next_state.h.contiguous();
    Tensor dc_prev = grad_next_state.c.clone();
    Tensor da = Tensor::uninitialized(TensorShape({B, G}));
    Tensor grad_h = Tensor::uninitialized(TensorShape({B, H}));
    Tensor grad_input = Tensor::uninitialized(TensorShape({B, D}));

    auto dc_mat = dc_prev.as_row_major_matrix(B_idx, H_idx);
    auto da_mat = da.as_row_major_matrix(B_idx, G_idx);
    auto grad_h_mat = grad_h.as_row_major_matrix(B_idx, H_idx);
    const Tensor::ConstMatrixMap w_ih_mat(weight_ih_.data.data(), G_idx, D_idx);
    const Tensor::ConstMatrixMap w_hh_mat(weight_hh_.data.data(), G_idx, H_idx);

    lstm_step_backward(dh_c.as_row_major_matrix(B_idx, H_idx),
                       dc_mat,
                       Tensor::ConstMatrixMap(cached_gates_.data(), B_idx, G_idx),
                       Tensor::ConstMatrixMap(cached_tanh_c_.data(), B_idx, H_idx),
                       Tensor::ConstMatrixMap(cached_c_prev_.data(), B_idx, H_idx),
                       w_hh_mat,
                       da_mat,
                       grad_h_mat,
                       H_idx);

    const auto da_const = Tensor::ConstMatrixMap(da.data(), B_idx, G_idx);
    const auto x_mat = cached_input_.as_row_major_matrix(B_idx, D_idx);
    const auto h_prev_mat = cached_h_prev_.as_row_major_matrix(B_idx, H_idx);

    weight_ih_.grad.as_row_major_matrix(G_idx, D_idx).noalias() += da_const.transpose() * x_mat;
    weight_hh_.grad.as_row_major_matrix(G_idx, H_idx).noalias() +=
        da_const.transpose() * h_prev_mat;
    if (use_bias_) {
        const Eigen::VectorXf da_colsum = da_const.colwise().sum().transpose();
        bias_ih_.grad.as_vector().noalias() += da_colsum;
        bias_hh_.grad.as_vector().noalias() += da_colsum;
    }

    grad_input.as_row_major_matrix(B_idx, D_idx).noalias() = da_const * w_ih_mat;
    return LSTMCellBackward{std::move(grad_input),
                            LSTMState{std::move(grad_h), std::move(dc_prev)}};
}

std::vector<Parameter*> LSTMCell::parameters() {
    if (use_bias_) {
        return {&weight_ih_, &weight_hh_, &bias_ih_, &bias_hh_};
    }
    return {&weight_ih_, &weight_hh_};
}

std::vector<NamedParameter> LSTMCell::named_parameters() {
    if (use_bias_) {
        return {
            {"weight_ih", &weight_ih_},
            {"weight_hh", &weight_hh_},
            {"bias_ih", &bias_ih_},
            {"bias_hh", &bias_hh_},
        };
    }
    return {
        {"weight_ih", &weight_ih_},
        {"weight_hh", &weight_hh_},
    };
}

void LSTMCell::zero_grad() {
    weight_ih_.zero_grad();
    weight_hh_.zero_grad();
    if (use_bias_) {
        bias_ih_.zero_grad();
        bias_hh_.zero_grad();
    }
}

Eigen::Index LSTMCell::input_size() const noexcept {
    return input_size_;
}

Eigen::Index LSTMCell::hidden_size() const noexcept {
    return hidden_size_;
}

bool LSTMCell::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& LSTMCell::weight_ih() const noexcept {
    return weight_ih_;
}

const Parameter& LSTMCell::weight_hh() const noexcept {
    return weight_hh_;
}

const Parameter& LSTMCell::bias_ih() const noexcept {
    return bias_ih_;
}

const Parameter& LSTMCell::bias_hh() const noexcept {
    return bias_hh_;
}

// ============================================================================
// LSTM
// ============================================================================

LSTM::LSTM(Eigen::Index input_size,
           Eigen::Index hidden_size,
           std::uint32_t seed,
           bool return_sequences,
           bool use_bias)
    : input_size_(detail::require_positive_dim(input_size, "LSTM input_size must be > 0")),
      hidden_size_(detail::require_positive_dim(hidden_size, "LSTM hidden_size must be > 0")),
      return_sequences_(return_sequences),
      use_bias_(use_bias),
      weight_ih_(lstm_weight_ih_shape(hidden_size_, input_size_, "LSTM 4 * hidden_size")),
      weight_hh_(lstm_weight_hh_shape(hidden_size_, "LSTM 4 * hidden_size")),
      bias_ih_(use_bias_ ? Parameter(lstm_bias_shape(hidden_size_, "LSTM 4 * hidden_size"))
                         : Parameter{}),
      bias_hh_(use_bias_ ? Parameter(lstm_bias_shape(hidden_size_, "LSTM 4 * hidden_size"))
                         : Parameter{}) {
    detail::init_recurrent_weights(
        weight_ih_, weight_hh_, input_size_, hidden_size_, kLstmGates, seed);
    if (use_bias_) {
        bias_ih_.data.as_vector().segment(hidden_size_, hidden_size_).setOnes();
    }
}

LSTMOutput LSTM::forward_seq(const Tensor& input, const std::optional<LSTMState>& initial_state) {
    detail::validate_3d_input(input, input_size_, "LSTM::forward_seq");
    const std::size_t B = input.dim(0);
    const std::size_t T = input.dim(1);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const std::size_t G = static_cast<std::size_t>(kLstmGates) * H;
    if (initial_state.has_value()) {
        detail::validate_state_tensor(
            initial_state->h, B, H, "LSTM::forward_seq", "initial_state.h");
        detail::validate_state_tensor(
            initial_state->c, B, H, "LSTM::forward_seq", "initial_state.c");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kLstmGates,
                                      use_bias_,
                                      "LSTM::forward_seq");

    const Eigen::Index B_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index D_idx = input_size_;
    const Eigen::Index H_idx = hidden_size_;
    const Eigen::Index G_idx = kLstmGates * H_idx;
    const Eigen::Index TB_idx = static_cast<Eigen::Index>(T * B);
    const std::size_t bh = B * H;
    const std::size_t bg = B * G;
    const std::size_t bh_bytes = bh * sizeof(float);

    const Tensor x_c = input.contiguous();
    Tensor x_tm;
    detail::transpose_btd_to_tbd(x_c, x_tm);

    // Single fused input-to-hidden GEMM across (T * B, D_in).
    Tensor x_proj_tm = Tensor::uninitialized(TensorShape({T, B, G}));
    auto x_proj_flat = x_proj_tm.as_row_major_matrix(TB_idx, G_idx);
    const Tensor::ConstMatrixMap w_ih_mat(weight_ih_.data.data(), G_idx, D_idx);
    const Tensor::ConstMatrixMap w_hh_mat(weight_hh_.data.data(), G_idx, H_idx);
    x_proj_flat.noalias() = x_tm.as_row_major_matrix(TB_idx, D_idx) * w_ih_mat.transpose();
    const float* b_hh_ptr = nullptr;
    if (use_bias_) {
        x_proj_flat.rowwise() += bias_ih_.data.as_vector().transpose();
        b_hh_ptr = bias_hh_.data.data();
    }

    Tensor h_all_tm = return_sequences_ ? Tensor::uninitialized(TensorShape({T, B, H})) : Tensor{};
    Tensor h_n = Tensor::uninitialized(TensorShape({B, H}));
    Tensor c_n = Tensor::uninitialized(TensorShape({B, H}));

    const float* x_proj_base = x_proj_tm.data();
    const Tensor h0_c = initial_state.has_value() ? initial_state->h.contiguous() : Tensor{};
    const Tensor c0_c = initial_state.has_value() ? initial_state->c.contiguous() : Tensor{};

    if (is_grad_enabled()) {
        Tensor h_prev_tm = Tensor::uninitialized(TensorShape({T, B, H}));
        Tensor c_prev_tm = Tensor::uninitialized(TensorShape({T, B, H}));
        Tensor gates_tm = Tensor::uninitialized(TensorShape({T, B, G}));
        Tensor tanh_c_tm = Tensor::uninitialized(TensorShape({T, B, H}));

        float* h_prev_base = h_prev_tm.data();
        float* c_prev_base = c_prev_tm.data();
        float* gates_base = gates_tm.data();
        float* tanh_c_base = tanh_c_tm.data();

        if (initial_state.has_value()) {
            std::memcpy(h_prev_base, h0_c.data(), bh_bytes);
            std::memcpy(c_prev_base, c0_c.data(), bh_bytes);
        } else {
            std::fill_n(h_prev_base, bh, 0.0f);
            std::fill_n(c_prev_base, bh, 0.0f);
        }

        for (std::size_t t = 0; t < T; ++t) {
            const bool is_last = (t + 1 == T);
            const Tensor::ConstMatrixMap x_proj_t(x_proj_base + t * bg, B_idx, G_idx);
            const Tensor::ConstMatrixMap h_prev_t(h_prev_base + t * bh, B_idx, H_idx);
            const Tensor::ConstMatrixMap c_prev_t(c_prev_base + t * bh, B_idx, H_idx);
            Tensor::MatrixMap gates_t(gates_base + t * bg, B_idx, G_idx);
            Tensor::MatrixMap tanh_c_t(tanh_c_base + t * bh, B_idx, H_idx);
            float* h_next_ptr = is_last ? h_n.data() : (h_prev_base + (t + 1) * bh);
            float* c_next_ptr = is_last ? c_n.data() : (c_prev_base + (t + 1) * bh);
            Tensor::MatrixMap h_next_t(h_next_ptr, B_idx, H_idx);
            Tensor::MatrixMap c_next_t(c_next_ptr, B_idx, H_idx);

            lstm_step_forward(x_proj_t,
                              h_prev_t,
                              c_prev_t,
                              w_hh_mat,
                              b_hh_ptr,
                              gates_t,
                              c_next_t,
                              tanh_c_t,
                              h_next_t,
                              H_idx);

            if (return_sequences_) {
                std::memcpy(h_all_tm.data() + t * bh, h_next_ptr, bh_bytes);
            }
        }

        cached_x_tm_ = std::move(x_tm);
        cached_h_prev_tm_ = std::move(h_prev_tm);
        cached_c_prev_tm_ = std::move(c_prev_tm);
        cached_gates_tm_ = std::move(gates_tm);
        cached_tanh_c_tm_ = std::move(tanh_c_tm);
    } else {
        Tensor h_prev_step = initial_state.has_value() ? h0_c.clone() : Tensor(TensorShape({B, H}));
        Tensor c_prev_step = initial_state.has_value() ? c0_c.clone() : Tensor(TensorShape({B, H}));
        Tensor gates_step = Tensor::uninitialized(TensorShape({B, G}));
        Tensor tanh_c_step = Tensor::uninitialized(TensorShape({B, H}));

        const Tensor::ConstMatrixMap h_prev_t(h_prev_step.data(), B_idx, H_idx);
        const Tensor::ConstMatrixMap c_prev_t(c_prev_step.data(), B_idx, H_idx);
        auto gates_t = gates_step.as_row_major_matrix(B_idx, G_idx);
        auto tanh_c_t = tanh_c_step.as_row_major_matrix(B_idx, H_idx);
        auto h_next_t = h_n.as_row_major_matrix(B_idx, H_idx);
        auto c_next_t = c_n.as_row_major_matrix(B_idx, H_idx);

        for (std::size_t t = 0; t < T; ++t) {
            const Tensor::ConstMatrixMap x_proj_t(x_proj_base + t * bg, B_idx, G_idx);
            lstm_step_forward(x_proj_t,
                              h_prev_t,
                              c_prev_t,
                              w_hh_mat,
                              b_hh_ptr,
                              gates_t,
                              c_next_t,
                              tanh_c_t,
                              h_next_t,
                              H_idx);

            if (return_sequences_) {
                std::memcpy(h_all_tm.data() + t * bh, h_n.data(), bh_bytes);
            }
            if (t + 1 < T) {
                std::memcpy(h_prev_step.data(), h_n.data(), bh_bytes);
                std::memcpy(c_prev_step.data(), c_n.data(), bh_bytes);
            }
        }
    }

    Tensor output = return_sequences_ ? detail::transpose_tbd_to_btd(h_all_tm) : h_n.clone();
    return LSTMOutput{std::move(output), LSTMState{std::move(h_n), std::move(c_n)}};
}

LSTMBackward LSTM::backward_seq(const Tensor& grad_output,
                                const std::optional<LSTMState>& grad_final_state) {
    if (cached_x_tm_.empty() || cached_h_prev_tm_.empty() || cached_c_prev_tm_.empty() ||
        cached_gates_tm_.empty() || cached_tanh_c_tm_.empty()) {
        throw std::logic_error("LSTM::backward_seq called before grad-enabled forward");
    }
    const std::size_t T = cached_x_tm_.dim(0);
    const std::size_t B = cached_x_tm_.dim(1);
    const std::size_t D = cached_x_tm_.dim(2);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const std::size_t G = static_cast<std::size_t>(kLstmGates) * H;
    const TensorShape expected_out =
        return_sequences_ ? TensorShape({B, T, H}) : TensorShape({B, H});
    if (grad_output.empty() || grad_output.shape() != expected_out) {
        throw std::invalid_argument(
            "LSTM::backward_seq grad_output shape does not match forward output");
    }
    if (grad_final_state.has_value()) {
        detail::validate_state_tensor(
            grad_final_state->h, B, H, "LSTM::backward_seq", "grad_final_state.h");
        detail::validate_state_tensor(
            grad_final_state->c, B, H, "LSTM::backward_seq", "grad_final_state.c");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kLstmGates,
                                      use_bias_,
                                      "LSTM::backward_seq");

    const Eigen::Index B_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index T_idx = static_cast<Eigen::Index>(T);
    const Eigen::Index D_idx = input_size_;
    const Eigen::Index H_idx = hidden_size_;
    const Eigen::Index G_idx = kLstmGates * H_idx;
    const Eigen::Index TB_idx = static_cast<Eigen::Index>(T * B);
    const std::size_t bh = B * H;
    const std::size_t bg = B * G;

    const Tensor grad_out_c = grad_output.contiguous();
    Tensor grad_out_tm;
    if (return_sequences_) {
        detail::transpose_btd_to_tbd(grad_out_c, grad_out_tm);
    }

    Tensor dh_carry =
        grad_final_state.has_value() ? grad_final_state->h.clone() : Tensor(TensorShape({B, H}));
    Tensor dc_carry =
        grad_final_state.has_value() ? grad_final_state->c.clone() : Tensor(TensorShape({B, H}));
    Tensor dh_prev_buf = Tensor::uninitialized(TensorShape({B, H}));
    Tensor da_tm = Tensor::uninitialized(TensorShape({T, B, G}));

    const Tensor::ConstMatrixMap w_ih_mat(weight_ih_.data.data(), G_idx, D_idx);
    const Tensor::ConstMatrixMap w_hh_mat(weight_hh_.data.data(), G_idx, H_idx);
    const float* gates_base = cached_gates_tm_.data();
    const float* tanh_c_base = cached_tanh_c_tm_.data();
    const float* c_prev_base = cached_c_prev_tm_.data();
    float* da_base = da_tm.data();
    const float* grad_out_base = return_sequences_ ? grad_out_tm.data() : grad_out_c.data();

    for (Eigen::Index t = T_idx - 1; t >= 0; --t) {
        const std::size_t tu = static_cast<std::size_t>(t);
        auto dh_mat = dh_carry.as_row_major_matrix(B_idx, H_idx);
        if (return_sequences_) {
            const Tensor::ConstMatrixMap grad_out_t(grad_out_base + tu * bh, B_idx, H_idx);
            dh_mat.array() += grad_out_t.array();
        } else if (t == T_idx - 1) {
            const Tensor::ConstMatrixMap grad_out_last(grad_out_base, B_idx, H_idx);
            dh_mat.array() += grad_out_last.array();
        }

        auto dc_mat = dc_carry.as_row_major_matrix(B_idx, H_idx);
        const Tensor::ConstMatrixMap dh_const(dh_carry.data(), B_idx, H_idx);
        const Tensor::ConstMatrixMap gates_t(gates_base + tu * bg, B_idx, G_idx);
        const Tensor::ConstMatrixMap tanh_c_t(tanh_c_base + tu * bh, B_idx, H_idx);
        const Tensor::ConstMatrixMap c_prev_t(c_prev_base + tu * bh, B_idx, H_idx);
        Tensor::MatrixMap da_t(da_base + tu * bg, B_idx, G_idx);
        auto dh_prev_mat = dh_prev_buf.as_row_major_matrix(B_idx, H_idx);

        lstm_step_backward(
            dh_const, dc_mat, gates_t, tanh_c_t, c_prev_t, w_hh_mat, da_t, dh_prev_mat, H_idx);
        std::swap(dh_carry, dh_prev_buf);
    }

    // Single GEMMs across (T * B, ...) for parameter gradients and dX.
    const auto da_flat = da_tm.as_row_major_matrix(TB_idx, G_idx);
    const auto x_flat = cached_x_tm_.as_row_major_matrix(TB_idx, D_idx);
    const auto h_prev_flat = cached_h_prev_tm_.as_row_major_matrix(TB_idx, H_idx);

    weight_ih_.grad.as_row_major_matrix(G_idx, D_idx).noalias() += da_flat.transpose() * x_flat;
    weight_hh_.grad.as_row_major_matrix(G_idx, H_idx).noalias() +=
        da_flat.transpose() * h_prev_flat;
    if (use_bias_) {
        const Eigen::VectorXf da_colsum = da_flat.colwise().sum().transpose();
        bias_ih_.grad.as_vector().noalias() += da_colsum;
        bias_hh_.grad.as_vector().noalias() += da_colsum;
    }

    Tensor dx_tm = Tensor::uninitialized(TensorShape({T, B, D}));
    dx_tm.as_row_major_matrix(TB_idx, D_idx).noalias() = da_flat * w_ih_mat;
    Tensor dx_btd = detail::transpose_tbd_to_btd(dx_tm);

    return LSTMBackward{std::move(dx_btd), LSTMState{std::move(dh_carry), std::move(dc_carry)}};
}

Tensor LSTM::forward(const Tensor& input) {
    return forward_seq(input, std::nullopt).output;
}

Tensor LSTM::backward(const Tensor& grad_output) {
    return backward_seq(grad_output, std::nullopt).grad_input;
}

std::vector<Parameter*> LSTM::parameters() {
    if (use_bias_) {
        return {&weight_ih_, &weight_hh_, &bias_ih_, &bias_hh_};
    }
    return {&weight_ih_, &weight_hh_};
}

std::vector<NamedParameter> LSTM::named_parameters() {
    if (use_bias_) {
        return {
            {"weight_ih", &weight_ih_},
            {"weight_hh", &weight_hh_},
            {"bias_ih", &bias_ih_},
            {"bias_hh", &bias_hh_},
        };
    }
    return {
        {"weight_ih", &weight_ih_},
        {"weight_hh", &weight_hh_},
    };
}

Eigen::Index LSTM::input_size() const noexcept {
    return input_size_;
}

Eigen::Index LSTM::hidden_size() const noexcept {
    return hidden_size_;
}

bool LSTM::return_sequences() const noexcept {
    return return_sequences_;
}

bool LSTM::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& LSTM::weight_ih() const noexcept {
    return weight_ih_;
}

const Parameter& LSTM::weight_hh() const noexcept {
    return weight_hh_;
}

const Parameter& LSTM::bias_ih() const noexcept {
    return bias_ih_;
}

const Parameter& LSTM::bias_hh() const noexcept {
    return bias_hh_;
}

// ============================================================================
// Bidirectional<LayerT>
// ============================================================================

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
Bidirectional<LayerT>::Bidirectional(Eigen::Index input_size,
                                     Eigen::Index hidden_size,
                                     std::uint32_t seed,
                                     bool return_sequences,
                                     bool use_bias)
    : Bidirectional(
          input_size, hidden_size, detail::derive_two_seeds(seed), return_sequences, use_bias) {}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
Bidirectional<LayerT>::Bidirectional(Eigen::Index input_size,
                                     Eigen::Index hidden_size,
                                     const std::array<std::uint32_t, 2>& seeds,
                                     bool return_sequences,
                                     bool use_bias)
    : fwd_(input_size, hidden_size, seeds[0], return_sequences, use_bias),
      bwd_(input_size, hidden_size, seeds[1], return_sequences, use_bias) {}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
typename Bidirectional<LayerT>::OutputType Bidirectional<LayerT>::forward_seq(
    const Tensor& input, const std::optional<StateType>& initial_state) {
    detail::validate_3d_input(input, input_size(), "Bidirectional::forward_seq");
    const std::size_t B = input.dim(0);
    const std::size_t two_H = 2U * static_cast<std::size_t>(hidden_size());

    if constexpr (std::same_as<LayerT, LSTM>) {
        if (initial_state.has_value()) {
            detail::validate_state_tensor(
                initial_state->h, B, two_H, "Bidirectional::forward_seq", "initial_state.h");
            detail::validate_state_tensor(
                initial_state->c, B, two_H, "Bidirectional::forward_seq", "initial_state.c");
        }
    } else {
        if (initial_state.has_value()) {
            detail::validate_state_tensor(
                *initial_state, B, two_H, "Bidirectional::forward_seq", "initial_state");
        }
    }

    validate_bidir_child_params(fwd_, "Bidirectional::forward_seq (fwd)");
    validate_bidir_child_params(bwd_, "Bidirectional::forward_seq (bwd)");

    const Tensor x_c = input.contiguous();
    const Tensor x_rev = detail::reverse_time_btd(x_c);

    if constexpr (std::same_as<LayerT, LSTM>) {
        std::optional<LSTMState> fwd_s0;
        std::optional<LSTMState> bwd_s0;
        if (initial_state.has_value()) {
            Tensor hf;
            Tensor hb;
            Tensor cf;
            Tensor cb;
            detail::split_last_dim_2d(initial_state->h.contiguous(), hf, hb);
            detail::split_last_dim_2d(initial_state->c.contiguous(), cf, cb);
            fwd_s0 = LSTMState{std::move(hf), std::move(cf)};
            bwd_s0 = LSTMState{std::move(hb), std::move(cb)};
        }

        const LSTMOutput fwd_out = fwd_.forward_seq(x_c, fwd_s0);
        const LSTMOutput bwd_out = bwd_.forward_seq(x_rev, bwd_s0);

        Tensor output = return_sequences()
                            ? detail::concat_bidir_btd(fwd_out.output, bwd_out.output)
                            : detail::concat_last_dim_2d(fwd_out.output, bwd_out.output);
        Tensor h_n = detail::concat_last_dim_2d(fwd_out.state.h, bwd_out.state.h);
        Tensor c_n = detail::concat_last_dim_2d(fwd_out.state.c, bwd_out.state.c);

        if (is_grad_enabled()) {
            cached_output_shape_ = output.shape();
            cached_state_shape_ = h_n.shape();
            has_cached_forward_ = true;
        }
        return LSTMOutput{std::move(output), LSTMState{std::move(h_n), std::move(c_n)}};
    } else {
        std::optional<Tensor> fwd_h0;
        std::optional<Tensor> bwd_h0;
        if (initial_state.has_value()) {
            Tensor hf;
            Tensor hb;
            detail::split_last_dim_2d(initial_state->contiguous(), hf, hb);
            fwd_h0 = std::move(hf);
            bwd_h0 = std::move(hb);
        }

        const RNNOutput fwd_out = fwd_.forward_seq(x_c, fwd_h0);
        const RNNOutput bwd_out = bwd_.forward_seq(x_rev, bwd_h0);

        Tensor output = return_sequences()
                            ? detail::concat_bidir_btd(fwd_out.output, bwd_out.output)
                            : detail::concat_last_dim_2d(fwd_out.output, bwd_out.output);
        Tensor h_n = detail::concat_last_dim_2d(fwd_out.h_n, bwd_out.h_n);

        if (is_grad_enabled()) {
            cached_output_shape_ = output.shape();
            cached_state_shape_ = h_n.shape();
            has_cached_forward_ = true;
        }
        return RNNOutput{std::move(output), std::move(h_n)};
    }
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
typename Bidirectional<LayerT>::BackwardType Bidirectional<LayerT>::backward_seq(
    const Tensor& grad_output, const std::optional<StateType>& grad_final_state) {
    if (!has_cached_forward_) {
        throw std::logic_error("Bidirectional::backward_seq called before grad-enabled forward");
    }
    if (grad_output.empty() || grad_output.shape() != cached_output_shape_) {
        throw std::invalid_argument(
            "Bidirectional::backward_seq grad_output shape does not match forward output");
    }

    const std::size_t B = cached_state_shape_[0];
    const std::size_t two_H = cached_state_shape_[1];

    if constexpr (std::same_as<LayerT, LSTM>) {
        if (grad_final_state.has_value()) {
            detail::validate_state_tensor(
                grad_final_state->h, B, two_H, "Bidirectional::backward_seq", "grad_final_state.h");
            detail::validate_state_tensor(
                grad_final_state->c, B, two_H, "Bidirectional::backward_seq", "grad_final_state.c");
        }
    } else {
        if (grad_final_state.has_value()) {
            detail::validate_state_tensor(
                *grad_final_state, B, two_H, "Bidirectional::backward_seq", "grad_final_state");
        }
    }

    validate_bidir_child_params(fwd_, "Bidirectional::backward_seq (fwd)");
    validate_bidir_child_params(bwd_, "Bidirectional::backward_seq (bwd)");

    const Tensor grad_out_c = grad_output.contiguous();
    Tensor grad_out_fwd;
    Tensor grad_out_bwd;
    if (return_sequences()) {
        detail::split_bidir_btd(grad_out_c, grad_out_fwd, grad_out_bwd);
    } else {
        detail::split_last_dim_2d(grad_out_c, grad_out_fwd, grad_out_bwd);
    }

    if constexpr (std::same_as<LayerT, LSTM>) {
        std::optional<LSTMState> grad_s_fwd;
        std::optional<LSTMState> grad_s_bwd;
        if (grad_final_state.has_value()) {
            Tensor ghf;
            Tensor ghb;
            Tensor gcf;
            Tensor gcb;
            detail::split_last_dim_2d(grad_final_state->h.contiguous(), ghf, ghb);
            detail::split_last_dim_2d(grad_final_state->c.contiguous(), gcf, gcb);
            grad_s_fwd = LSTMState{std::move(ghf), std::move(gcf)};
            grad_s_bwd = LSTMState{std::move(ghb), std::move(gcb)};
        }

        LSTMBackward fwd_grads = fwd_.backward_seq(grad_out_fwd, grad_s_fwd);
        LSTMBackward bwd_grads = bwd_.backward_seq(grad_out_bwd, grad_s_bwd);

        const Tensor dx_bwd = detail::reverse_time_btd(bwd_grads.grad_input);
        Tensor dx = std::move(fwd_grads.grad_input);
        const Eigen::Index numel = static_cast<Eigen::Index>(dx.numel());
        Eigen::Map<Eigen::ArrayXf>(dx.data(), numel) +=
            Eigen::Map<const Eigen::ArrayXf>(dx_bwd.data(), numel);

        Tensor dh0 = detail::concat_last_dim_2d(fwd_grads.grad_state0.h, bwd_grads.grad_state0.h);
        Tensor dc0 = detail::concat_last_dim_2d(fwd_grads.grad_state0.c, bwd_grads.grad_state0.c);
        return LSTMBackward{std::move(dx), LSTMState{std::move(dh0), std::move(dc0)}};
    } else {
        std::optional<Tensor> grad_h_fwd;
        std::optional<Tensor> grad_h_bwd;
        if (grad_final_state.has_value()) {
            Tensor ghf;
            Tensor ghb;
            detail::split_last_dim_2d(grad_final_state->contiguous(), ghf, ghb);
            grad_h_fwd = std::move(ghf);
            grad_h_bwd = std::move(ghb);
        }

        RNNBackward fwd_grads = fwd_.backward_seq(grad_out_fwd, grad_h_fwd);
        RNNBackward bwd_grads = bwd_.backward_seq(grad_out_bwd, grad_h_bwd);

        const Tensor dx_bwd = detail::reverse_time_btd(bwd_grads.grad_input);
        Tensor dx = std::move(fwd_grads.grad_input);
        const Eigen::Index numel = static_cast<Eigen::Index>(dx.numel());
        Eigen::Map<Eigen::ArrayXf>(dx.data(), numel) +=
            Eigen::Map<const Eigen::ArrayXf>(dx_bwd.data(), numel);

        Tensor dh0 = detail::concat_last_dim_2d(fwd_grads.grad_h0, bwd_grads.grad_h0);
        return RNNBackward{std::move(dx), std::move(dh0)};
    }
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
Tensor Bidirectional<LayerT>::forward(const Tensor& input) {
    return forward_seq(input, std::nullopt).output;
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
Tensor Bidirectional<LayerT>::backward(const Tensor& grad_output) {
    return backward_seq(grad_output, std::nullopt).grad_input;
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
std::vector<Parameter*> Bidirectional<LayerT>::parameters() {
    std::vector<Parameter*> params = fwd_.parameters();
    const std::vector<Parameter*> bwd_params = bwd_.parameters();
    params.insert(params.end(), bwd_params.begin(), bwd_params.end());
    return collect_unique_parameters(params);
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
std::vector<NamedParameter> Bidirectional<LayerT>::named_parameters() {
    std::vector<NamedParameter> named;
    for (const auto& [name, ptr] : fwd_.named_parameters()) {
        named.emplace_back("fwd." + name, ptr);
    }
    for (const auto& [name, ptr] : bwd_.named_parameters()) {
        named.emplace_back("bwd." + name, ptr);
    }
    return collect_unique_named_parameters(named);
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
void Bidirectional<LayerT>::set_training(bool training) {
    Module::set_training(training);
    fwd_.set_training(training);
    bwd_.set_training(training);
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
Eigen::Index Bidirectional<LayerT>::input_size() const noexcept {
    return fwd_.input_size();
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
Eigen::Index Bidirectional<LayerT>::hidden_size() const noexcept {
    return fwd_.hidden_size();
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
bool Bidirectional<LayerT>::return_sequences() const noexcept {
    return fwd_.return_sequences();
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
bool Bidirectional<LayerT>::has_bias() const noexcept {
    return fwd_.has_bias();
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
const LayerT& Bidirectional<LayerT>::forward_layer() const noexcept {
    return fwd_;
}

template <typename LayerT>
    requires(std::same_as<LayerT, RNN> || std::same_as<LayerT, GRU> || std::same_as<LayerT, LSTM>)
const LayerT& Bidirectional<LayerT>::backward_layer() const noexcept {
    return bwd_;
}

template class Bidirectional<RNN>;
template class Bidirectional<GRU>;
template class Bidirectional<LSTM>;

}  // namespace ai
