#include "ai/rnn.hpp"
#include "rnn_common.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai {

namespace {

constexpr Eigen::Index kRnnGateMultiplier = 1;
constexpr Eigen::Index kGruGateMultiplier = 3;

using RowMajorMap = Eigen::Map<RowMajorMatrixXf>;
using ConstRowMajorMap = Eigen::Map<const RowMajorMatrixXf>;
using ConstRowVecMap = Eigen::Map<const Eigen::RowVectorXf>;

TensorShape weight_ih_shape(Eigen::Index gate_multiplier,
                            Eigen::Index hidden_size,
                            Eigen::Index input_size) {
    const Eigen::Index gate_rows =
        detail::checked_mul_index(gate_multiplier, hidden_size, "recurrent weight_ih rows");
    return TensorShape({static_cast<std::size_t>(gate_rows), static_cast<std::size_t>(input_size)});
}

TensorShape weight_hh_shape(Eigen::Index gate_multiplier, Eigen::Index hidden_size) {
    const Eigen::Index gate_rows =
        detail::checked_mul_index(gate_multiplier, hidden_size, "recurrent weight_hh rows");
    return TensorShape(
        {static_cast<std::size_t>(gate_rows), static_cast<std::size_t>(hidden_size)});
}

TensorShape bias_shape(Eigen::Index gate_multiplier, Eigen::Index hidden_size) {
    const Eigen::Index gate_rows =
        detail::checked_mul_index(gate_multiplier, hidden_size, "recurrent bias rows");
    return TensorShape({static_cast<std::size_t>(gate_rows)});
}

std::vector<Parameter*> collect_params(Parameter& weight_ih,
                                       Parameter& weight_hh,
                                       Parameter& bias_ih,
                                       Parameter& bias_hh,
                                       bool use_bias) {
    if (use_bias) {
        return {&weight_ih, &weight_hh, &bias_ih, &bias_hh};
    }
    return {&weight_ih, &weight_hh};
}

std::vector<NamedParameter> collect_named_params(Parameter& weight_ih,
                                                 Parameter& weight_hh,
                                                 Parameter& bias_ih,
                                                 Parameter& bias_hh,
                                                 bool use_bias) {
    if (use_bias) {
        return {{"weight_ih", &weight_ih},
                {"weight_hh", &weight_hh},
                {"bias_ih", &bias_ih},
                {"bias_hh", &bias_hh}};
    }
    return {{"weight_ih", &weight_ih}, {"weight_hh", &weight_hh}};
}

void zero_param_grads(Parameter& weight_ih,
                      Parameter& weight_hh,
                      Parameter& bias_ih,
                      Parameter& bias_hh,
                      bool use_bias) {
    weight_ih.zero_grad();
    weight_hh.zero_grad();
    if (use_bias) {
        bias_ih.zero_grad();
        bias_hh.zero_grad();
    }
}

void apply_gru_step_forward(const float* gx_ptr,
                            const float* gh_ptr,
                            const float* h_prev_ptr,
                            float* gates_ptr,
                            float* h_next_ptr,
                            Eigen::Index batch,
                            Eigen::Index hidden) {
    const Eigen::Index g_cols = kGruGateMultiplier * hidden;
    const ConstRowMajorMap gx(gx_ptr, batch, g_cols);
    const ConstRowMajorMap gh(gh_ptr, batch, g_cols);
    const ConstRowMajorMap h_prev(h_prev_ptr, batch, hidden);
    RowMajorMap gates(gates_ptr, batch, g_cols);
    RowMajorMap h_next(h_next_ptr, batch, hidden);

    auto r = gates.leftCols(hidden);
    auto z = gates.middleCols(hidden, hidden);
    auto n = gates.rightCols(hidden);

    // Packed gate layout: [r, z, n]. Reset gate r scales only the hidden projection gh_n.
    r.array() = (gx.leftCols(hidden) + gh.leftCols(hidden)).array().unaryExpr([](float x) noexcept {
        return detail::sigmoid_stable(x);
    });
    z.array() = (gx.middleCols(hidden, hidden) + gh.middleCols(hidden, hidden))
                    .array()
                    .unaryExpr([](float x) noexcept { return detail::sigmoid_stable(x); });
    n.array() = (gx.rightCols(hidden).array() + r.array() * gh.rightCols(hidden).array()).tanh();
    h_next.array() = (1.0f - z.array()) * n.array() + z.array() * h_prev.array();
}

// Requires dh_prev_ptr != dh_ptr so dh remains valid while adding dh * z after dgh * W_hh.
void apply_gru_step_backward(const float* dh_ptr,
                             const float* h_prev_ptr,
                             const float* gh_ptr,
                             const float* gates_ptr,
                             const float* w_hh_ptr,
                             float* dgx_ptr,
                             float* dgh_ptr,
                             float* dh_prev_ptr,
                             Eigen::Index batch,
                             Eigen::Index hidden) {
    const Eigen::Index g_cols = kGruGateMultiplier * hidden;
    const ConstRowMajorMap dh(dh_ptr, batch, hidden);
    const ConstRowMajorMap h_prev(h_prev_ptr, batch, hidden);
    const ConstRowMajorMap gh(gh_ptr, batch, g_cols);
    const ConstRowMajorMap gates(gates_ptr, batch, g_cols);
    const ConstRowMajorMap w_hh(w_hh_ptr, g_cols, hidden);
    RowMajorMap dgx(dgx_ptr, batch, g_cols);
    RowMajorMap dgh(dgh_ptr, batch, g_cols);
    RowMajorMap dh_prev(dh_prev_ptr, batch, hidden);

    const auto r = gates.leftCols(hidden).array();
    const auto z = gates.middleCols(hidden, hidden).array();
    const auto n = gates.rightCols(hidden).array();
    const auto gh_n = gh.rightCols(hidden).array();

    auto dgx_r = dgx.leftCols(hidden).array();
    auto dgx_z = dgx.middleCols(hidden, hidden).array();
    auto dgx_n = dgx.rightCols(hidden).array();

    auto dgh_r = dgh.leftCols(hidden).array();
    auto dgh_z = dgh.middleCols(hidden, hidden).array();
    auto dgh_n = dgh.rightCols(hidden).array();

    // da_n = dh * (1 - z) * (1 - n^2); dgx_n = da_n; dgh_n = da_n * r.
    dgx_n = dh.array() * (1.0f - z) * (1.0f - n.square());
    dgh_n = dgx_n * r;

    // da_z = dh * (h_prev - n) * z * (1 - z).
    dgx_z = dh.array() * (h_prev.array() - n) * z * (1.0f - z);
    dgh_z = dgx_z;

    // da_r = da_n * gh_n * r * (1 - r).
    dgx_r = dgx_n * gh_n * r * (1.0f - r);
    dgh_r = dgx_r;

    dh_prev.noalias() = dgh * w_hh;
    dh_prev.array() += dh.array() * z;
}

}  // namespace

RNNCell::RNNCell(Eigen::Index input_size,
                 Eigen::Index hidden_size,
                 std::uint32_t seed,
                 bool use_bias)
    : input_size_(detail::require_positive_dim(input_size, "RNNCell input_size must be positive")),
      hidden_size_(
          detail::require_positive_dim(hidden_size, "RNNCell hidden_size must be positive")),
      use_bias_(use_bias),
      weight_ih_(weight_ih_shape(kRnnGateMultiplier, hidden_size_, input_size_)),
      weight_hh_(weight_hh_shape(kRnnGateMultiplier, hidden_size_)),
      bias_ih_(use_bias_ ? Parameter(bias_shape(kRnnGateMultiplier, hidden_size_)) : Parameter()),
      bias_hh_(use_bias_ ? Parameter(bias_shape(kRnnGateMultiplier, hidden_size_)) : Parameter()) {
    detail::init_recurrent_weights(
        weight_ih_, weight_hh_, input_size_, hidden_size_, kRnnGateMultiplier, seed);
}

Tensor RNNCell::forward(const Tensor& input, const std::optional<Tensor>& h_prev) {
    detail::validate_2d_input(input, input_size_, "RNNCell::forward");
    const std::size_t B = input.dim(0);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    if (h_prev.has_value()) {
        detail::validate_state_tensor(*h_prev, B, H, "RNNCell::forward", "h_prev");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kRnnGateMultiplier,
                                      use_bias_,
                                      "RNNCell::forward");

    const Tensor x_c = input.contiguous();
    const Tensor h_prev_c = h_prev.has_value() ? h_prev->contiguous() : Tensor(TensorShape({B, H}));

    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const ConstRowMajorMap x_map(x_c.data(), b_idx, input_size_);
    const ConstRowMajorMap h_prev_map(h_prev_c.data(), b_idx, hidden_size_);
    const ConstRowMajorMap w_ih(weight_ih_.data.data(), hidden_size_, input_size_);
    const ConstRowMajorMap w_hh(weight_hh_.data.data(), hidden_size_, hidden_size_);

    Tensor x_proj = Tensor::uninitialized(TensorShape({B, H}));
    RowMajorMap x_proj_map(x_proj.data(), b_idx, hidden_size_);
    x_proj_map.noalias() = x_map * w_ih.transpose();
    if (use_bias_) {
        const ConstRowVecMap b_ih_row(bias_ih_.data.data(), hidden_size_);
        x_proj_map.rowwise() += b_ih_row;
    }

    Tensor h_next = Tensor::uninitialized(TensorShape({B, H}));
    RowMajorMap h_next_map(h_next.data(), b_idx, hidden_size_);
    h_next_map.noalias() = h_prev_map * w_hh.transpose();
    if (use_bias_) {
        const ConstRowVecMap b_hh_row(bias_hh_.data.data(), hidden_size_);
        h_next_map.rowwise() += b_hh_row;
    }
    h_next_map.array() = (x_proj_map.array() + h_next_map.array()).tanh();

    if (is_grad_enabled()) {
        Tensor x_cache = x_c.clone();
        Tensor h_prev_cache = h_prev_c.clone();
        Tensor h_next_cache = h_next.clone();
        cached_input_ = std::move(x_cache);
        cached_h_prev_ = std::move(h_prev_cache);
        cached_h_next_ = std::move(h_next_cache);
    }

    return h_next;
}

RNNCellBackward RNNCell::backward(const Tensor& grad_h_next) {
    if (cached_input_.empty() || cached_h_prev_.empty() || cached_h_next_.empty()) {
        throw std::logic_error("RNNCell::backward called before a grad-enabled forward");
    }
    const std::size_t B = cached_input_.dim(0);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const std::size_t D = static_cast<std::size_t>(input_size_);
    detail::validate_state_tensor(grad_h_next, B, H, "RNNCell::backward", "grad_h_next");
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kRnnGateMultiplier,
                                      use_bias_,
                                      "RNNCell::backward");

    const Tensor dh_c = grad_h_next.contiguous();
    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const ConstRowMajorMap dh(dh_c.data(), b_idx, hidden_size_);
    const ConstRowMajorMap h_next(cached_h_next_.data(), b_idx, hidden_size_);
    const ConstRowMajorMap x(cached_input_.data(), b_idx, input_size_);
    const ConstRowMajorMap h_prev(cached_h_prev_.data(), b_idx, hidden_size_);
    const ConstRowMajorMap w_ih(weight_ih_.data.data(), hidden_size_, input_size_);
    const ConstRowMajorMap w_hh(weight_hh_.data.data(), hidden_size_, hidden_size_);

    Tensor da = Tensor::uninitialized(TensorShape({B, H}));
    RowMajorMap da_map(da.data(), b_idx, hidden_size_);
    da_map.array() = dh.array() * (1.0f - h_next.array().square());

    Tensor grad_input = Tensor::uninitialized(TensorShape({B, D}));
    grad_input.as_row_major_matrix(b_idx, input_size_).noalias() = da_map * w_ih;
    Tensor grad_h = Tensor::uninitialized(TensorShape({B, H}));
    grad_h.as_row_major_matrix(b_idx, hidden_size_).noalias() = da_map * w_hh;

    weight_ih_.accumulate_grad_noalias(da_map.transpose() * x);
    weight_hh_.accumulate_grad_noalias(da_map.transpose() * h_prev);
    if (use_bias_) {
        const Eigen::RowVectorXf db = da_map.colwise().sum();
        bias_ih_.accumulate_grad_noalias(db);
        bias_hh_.accumulate_grad_noalias(db);
    }

    return RNNCellBackward{std::move(grad_input), std::move(grad_h)};
}

std::vector<Parameter*> RNNCell::parameters() {
    return collect_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

std::vector<NamedParameter> RNNCell::named_parameters() {
    return collect_named_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

void RNNCell::zero_grad() {
    zero_param_grads(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

Eigen::Index RNNCell::input_size() const noexcept {
    return input_size_;
}

Eigen::Index RNNCell::hidden_size() const noexcept {
    return hidden_size_;
}

bool RNNCell::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& RNNCell::weight_ih() const noexcept {
    return weight_ih_;
}

const Parameter& RNNCell::weight_hh() const noexcept {
    return weight_hh_;
}

const Parameter& RNNCell::bias_ih() const noexcept {
    return bias_ih_;
}

const Parameter& RNNCell::bias_hh() const noexcept {
    return bias_hh_;
}

GRUCell::GRUCell(Eigen::Index input_size,
                 Eigen::Index hidden_size,
                 std::uint32_t seed,
                 bool use_bias)
    : input_size_(detail::require_positive_dim(input_size, "GRUCell input_size must be positive")),
      hidden_size_(
          detail::require_positive_dim(hidden_size, "GRUCell hidden_size must be positive")),
      use_bias_(use_bias),
      weight_ih_(weight_ih_shape(kGruGateMultiplier, hidden_size_, input_size_)),
      weight_hh_(weight_hh_shape(kGruGateMultiplier, hidden_size_)),
      bias_ih_(use_bias_ ? Parameter(bias_shape(kGruGateMultiplier, hidden_size_)) : Parameter()),
      bias_hh_(use_bias_ ? Parameter(bias_shape(kGruGateMultiplier, hidden_size_)) : Parameter()) {
    detail::init_recurrent_weights(
        weight_ih_, weight_hh_, input_size_, hidden_size_, kGruGateMultiplier, seed);
}

Tensor GRUCell::forward(const Tensor& input, const std::optional<Tensor>& h_prev) {
    detail::validate_2d_input(input, input_size_, "GRUCell::forward");
    const std::size_t B = input.dim(0);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const Eigen::Index g_cols = kGruGateMultiplier * hidden_size_;
    const std::size_t g_dim = static_cast<std::size_t>(g_cols);
    if (h_prev.has_value()) {
        detail::validate_state_tensor(*h_prev, B, H, "GRUCell::forward", "h_prev");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kGruGateMultiplier,
                                      use_bias_,
                                      "GRUCell::forward");

    const Tensor x_c = input.contiguous();
    const Tensor h_prev_c = h_prev.has_value() ? h_prev->contiguous() : Tensor(TensorShape({B, H}));

    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const ConstRowMajorMap x_map(x_c.data(), b_idx, input_size_);
    const ConstRowMajorMap h_prev_map(h_prev_c.data(), b_idx, hidden_size_);
    const ConstRowMajorMap w_ih(weight_ih_.data.data(), g_cols, input_size_);
    const ConstRowMajorMap w_hh(weight_hh_.data.data(), g_cols, hidden_size_);

    Tensor gx = Tensor::uninitialized(TensorShape({B, g_dim}));
    Tensor gh = Tensor::uninitialized(TensorShape({B, g_dim}));
    RowMajorMap gx_map(gx.data(), b_idx, g_cols);
    RowMajorMap gh_map(gh.data(), b_idx, g_cols);
    gx_map.noalias() = x_map * w_ih.transpose();
    gh_map.noalias() = h_prev_map * w_hh.transpose();
    if (use_bias_) {
        const ConstRowVecMap b_ih_row(bias_ih_.data.data(), g_cols);
        const ConstRowVecMap b_hh_row(bias_hh_.data.data(), g_cols);
        gx_map.rowwise() += b_ih_row;
        gh_map.rowwise() += b_hh_row;
    }

    Tensor gates = Tensor::uninitialized(TensorShape({B, g_dim}));
    Tensor h_next = Tensor::uninitialized(TensorShape({B, H}));
    apply_gru_step_forward(
        gx.data(), gh.data(), h_prev_c.data(), gates.data(), h_next.data(), b_idx, hidden_size_);

    if (is_grad_enabled()) {
        Tensor x_cache = x_c.clone();
        Tensor h_prev_cache = h_prev_c.clone();
        cached_input_ = std::move(x_cache);
        cached_h_prev_ = std::move(h_prev_cache);
        cached_gh_ = std::move(gh);
        cached_gates_ = std::move(gates);
    }

    return h_next;
}

RNNCellBackward GRUCell::backward(const Tensor& grad_h_next) {
    if (cached_input_.empty() || cached_h_prev_.empty() || cached_gh_.empty() ||
        cached_gates_.empty()) {
        throw std::logic_error("GRUCell::backward called before a grad-enabled forward");
    }
    const std::size_t B = cached_input_.dim(0);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const std::size_t D = static_cast<std::size_t>(input_size_);
    const Eigen::Index g_cols = kGruGateMultiplier * hidden_size_;
    const std::size_t g_dim = static_cast<std::size_t>(g_cols);
    detail::validate_state_tensor(grad_h_next, B, H, "GRUCell::backward", "grad_h_next");
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kGruGateMultiplier,
                                      use_bias_,
                                      "GRUCell::backward");

    const Tensor dh_c = grad_h_next.contiguous();
    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    Tensor dgx = Tensor::uninitialized(TensorShape({B, g_dim}));
    Tensor dgh = Tensor::uninitialized(TensorShape({B, g_dim}));
    Tensor grad_h = Tensor::uninitialized(TensorShape({B, H}));
    apply_gru_step_backward(dh_c.data(),
                            cached_h_prev_.data(),
                            cached_gh_.data(),
                            cached_gates_.data(),
                            weight_hh_.data.data(),
                            dgx.data(),
                            dgh.data(),
                            grad_h.data(),
                            b_idx,
                            hidden_size_);

    const ConstRowMajorMap dgx_map(dgx.data(), b_idx, g_cols);
    const ConstRowMajorMap dgh_map(dgh.data(), b_idx, g_cols);
    const ConstRowMajorMap x_map(cached_input_.data(), b_idx, input_size_);
    const ConstRowMajorMap h_prev_map(cached_h_prev_.data(), b_idx, hidden_size_);
    const ConstRowMajorMap w_ih(weight_ih_.data.data(), g_cols, input_size_);

    Tensor grad_input = Tensor::uninitialized(TensorShape({B, D}));
    grad_input.as_row_major_matrix(b_idx, input_size_).noalias() = dgx_map * w_ih;

    weight_ih_.accumulate_grad_noalias(dgx_map.transpose() * x_map);
    weight_hh_.accumulate_grad_noalias(dgh_map.transpose() * h_prev_map);
    if (use_bias_) {
        bias_ih_.accumulate_grad_noalias(dgx_map.colwise().sum());
        bias_hh_.accumulate_grad_noalias(dgh_map.colwise().sum());
    }

    return RNNCellBackward{std::move(grad_input), std::move(grad_h)};
}

std::vector<Parameter*> GRUCell::parameters() {
    return collect_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

std::vector<NamedParameter> GRUCell::named_parameters() {
    return collect_named_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

void GRUCell::zero_grad() {
    zero_param_grads(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

Eigen::Index GRUCell::input_size() const noexcept {
    return input_size_;
}

Eigen::Index GRUCell::hidden_size() const noexcept {
    return hidden_size_;
}

bool GRUCell::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& GRUCell::weight_ih() const noexcept {
    return weight_ih_;
}

const Parameter& GRUCell::weight_hh() const noexcept {
    return weight_hh_;
}

const Parameter& GRUCell::bias_ih() const noexcept {
    return bias_ih_;
}

const Parameter& GRUCell::bias_hh() const noexcept {
    return bias_hh_;
}

RNN::RNN(Eigen::Index input_size,
         Eigen::Index hidden_size,
         std::uint32_t seed,
         bool return_sequences,
         bool use_bias)
    : input_size_(detail::require_positive_dim(input_size, "RNN input_size must be positive")),
      hidden_size_(detail::require_positive_dim(hidden_size, "RNN hidden_size must be positive")),
      return_sequences_(return_sequences),
      use_bias_(use_bias),
      weight_ih_(weight_ih_shape(kRnnGateMultiplier, hidden_size_, input_size_)),
      weight_hh_(weight_hh_shape(kRnnGateMultiplier, hidden_size_)),
      bias_ih_(use_bias_ ? Parameter(bias_shape(kRnnGateMultiplier, hidden_size_)) : Parameter()),
      bias_hh_(use_bias_ ? Parameter(bias_shape(kRnnGateMultiplier, hidden_size_)) : Parameter()) {
    detail::init_recurrent_weights(
        weight_ih_, weight_hh_, input_size_, hidden_size_, kRnnGateMultiplier, seed);
}

RNNOutput RNN::forward_seq(const Tensor& input, const std::optional<Tensor>& h0) {
    detail::validate_3d_input(input, input_size_, "RNN::forward_seq");
    const std::size_t B = input.dim(0);
    const std::size_t T = input.dim(1);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    if (h0.has_value()) {
        detail::validate_state_tensor(*h0, B, H, "RNN::forward_seq", "h0");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kRnnGateMultiplier,
                                      use_bias_,
                                      "RNN::forward_seq");

    const Tensor input_c = input.contiguous();
    Tensor x_tm;
    detail::transpose_btd_to_tbd(input_c, x_tm);

    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index tb_idx = static_cast<Eigen::Index>(T * B);
    const std::size_t bh = B * H;
    const std::size_t bh_bytes = bh * sizeof(float);

    const ConstRowMajorMap w_ih(weight_ih_.data.data(), hidden_size_, input_size_);
    const ConstRowMajorMap w_hh(weight_hh_.data.data(), hidden_size_, hidden_size_);

    // Fuse all input-to-hidden projections across (T * B) steps into a single GEMM.
    Tensor x_proj_tm = Tensor::uninitialized(TensorShape({T, B, H}));
    RowMajorMap x_proj_flat(x_proj_tm.data(), tb_idx, hidden_size_);
    const ConstRowMajorMap x_flat(x_tm.data(), tb_idx, input_size_);
    x_proj_flat.noalias() = x_flat * w_ih.transpose();
    if (use_bias_) {
        const ConstRowVecMap b_ih_row(bias_ih_.data.data(), hidden_size_);
        x_proj_flat.rowwise() += b_ih_row;
    }

    const bool save_grad = is_grad_enabled();
    Tensor h_n = Tensor::uninitialized(TensorShape({B, H}));
    Tensor h_all_tm;
    if (save_grad || return_sequences_) {
        h_all_tm = Tensor::uninitialized(TensorShape({T, B, H}));
    }
    const float* b_hh_ptr = use_bias_ ? bias_hh_.data.data() : nullptr;

    Tensor output;
    if (save_grad) {
        Tensor h_prev_tm = Tensor::uninitialized(TensorShape({T, B, H}));
        if (h0.has_value()) {
            const Tensor h0_c = h0->contiguous();
            std::memcpy(h_prev_tm.data(), h0_c.data(), bh_bytes);
        } else {
            std::memset(h_prev_tm.data(), 0, bh_bytes);
        }

        for (std::size_t step = 0; step < T; ++step) {
            const ConstRowMajorMap h_prev_t(h_prev_tm.data() + step * bh, b_idx, hidden_size_);
            const ConstRowMajorMap x_proj_t(x_proj_tm.data() + step * bh, b_idx, hidden_size_);
            RowMajorMap h_t(h_all_tm.data() + step * bh, b_idx, hidden_size_);

            h_t.noalias() = h_prev_t * w_hh.transpose();
            if (use_bias_) {
                const ConstRowVecMap b_hh_row(b_hh_ptr, hidden_size_);
                h_t.rowwise() += b_hh_row;
            }
            h_t.array() = (x_proj_t.array() + h_t.array()).tanh();

            if (step + 1 < T) {
                std::memcpy(h_prev_tm.data() + (step + 1) * bh, h_t.data(), bh_bytes);
            }
        }

        std::memcpy(h_n.data(), h_all_tm.data() + (T - 1) * bh, bh_bytes);
        output = return_sequences_ ? detail::transpose_tbd_to_btd(h_all_tm) : h_n.clone();

        cached_x_tm_ = std::move(x_tm);
        cached_h_prev_tm_ = std::move(h_prev_tm);
        cached_h_all_tm_ = std::move(h_all_tm);
    } else {
        Tensor h_prev_step = Tensor::uninitialized(TensorShape({B, H}));
        if (h0.has_value()) {
            const Tensor h0_c = h0->contiguous();
            std::memcpy(h_prev_step.data(), h0_c.data(), bh_bytes);
        } else {
            std::memset(h_prev_step.data(), 0, bh_bytes);
        }

        const ConstRowMajorMap h_prev_t(h_prev_step.data(), b_idx, hidden_size_);
        RowMajorMap h_next_t(h_n.data(), b_idx, hidden_size_);

        for (std::size_t step = 0; step < T; ++step) {
            const ConstRowMajorMap x_proj_t(x_proj_tm.data() + step * bh, b_idx, hidden_size_);
            h_next_t.noalias() = h_prev_t * w_hh.transpose();
            if (use_bias_) {
                const ConstRowVecMap b_hh_row(b_hh_ptr, hidden_size_);
                h_next_t.rowwise() += b_hh_row;
            }
            h_next_t.array() = (x_proj_t.array() + h_next_t.array()).tanh();

            if (return_sequences_) {
                std::memcpy(h_all_tm.data() + step * bh, h_n.data(), bh_bytes);
            }
            if (step + 1 < T) {
                std::memcpy(h_prev_step.data(), h_n.data(), bh_bytes);
            }
        }

        output = return_sequences_ ? detail::transpose_tbd_to_btd(h_all_tm) : h_n.clone();
    }

    return RNNOutput{std::move(output), std::move(h_n)};
}

RNNBackward RNN::backward_seq(const Tensor& grad_output, const std::optional<Tensor>& grad_h_n) {
    if (cached_x_tm_.empty() || cached_h_prev_tm_.empty() || cached_h_all_tm_.empty()) {
        throw std::logic_error("RNN::backward_seq called before a grad-enabled forward");
    }
    const std::size_t T = cached_x_tm_.dim(0);
    const std::size_t B = cached_x_tm_.dim(1);
    const std::size_t D = static_cast<std::size_t>(input_size_);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const TensorShape expected_out_shape =
        return_sequences_ ? TensorShape({B, T, H}) : TensorShape({B, H});
    if (grad_output.empty() || grad_output.shape() != expected_out_shape) {
        throw std::invalid_argument(
            "RNN::backward_seq grad_output shape does not match forward output");
    }
    if (grad_h_n.has_value()) {
        detail::validate_state_tensor(*grad_h_n, B, H, "RNN::backward_seq", "grad_h_n");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kRnnGateMultiplier,
                                      use_bias_,
                                      "RNN::backward_seq");

    const Tensor grad_out_c = grad_output.contiguous();
    Tensor grad_hn_c;
    if (grad_h_n.has_value()) {
        grad_hn_c = grad_h_n->contiguous();
    }
    Tensor grad_out_tm;
    if (return_sequences_) {
        detail::transpose_btd_to_tbd(grad_out_c, grad_out_tm);
    }

    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index tb_idx = static_cast<Eigen::Index>(T * B);
    const std::size_t bh = B * H;
    const std::size_t bh_bytes = bh * sizeof(float);

    const ConstRowMajorMap w_ih(weight_ih_.data.data(), hidden_size_, input_size_);
    const ConstRowMajorMap w_hh(weight_hh_.data.data(), hidden_size_, hidden_size_);

    Tensor da_tm = Tensor::uninitialized(TensorShape({T, B, H}));
    Tensor dh_cur = Tensor::uninitialized(TensorShape({B, H}));
    Tensor dh_prev = Tensor::uninitialized(TensorShape({B, H}));

    for (std::size_t step = T; step-- > 0;) {
        RowMajorMap dh_cur_map(dh_cur.data(), b_idx, hidden_size_);
        if (step == T - 1) {
            if (return_sequences_) {
                std::memcpy(dh_cur.data(), grad_out_tm.data() + step * bh, bh_bytes);
            } else {
                std::memcpy(dh_cur.data(), grad_out_c.data(), bh_bytes);
            }
            if (grad_h_n.has_value()) {
                const ConstRowMajorMap grad_hn_map(grad_hn_c.data(), b_idx, hidden_size_);
                dh_cur_map.array() += grad_hn_map.array();
            }
        } else if (return_sequences_) {
            const ConstRowMajorMap go_t(grad_out_tm.data() + step * bh, b_idx, hidden_size_);
            dh_cur_map.array() += go_t.array();
        }

        const ConstRowMajorMap h_t(cached_h_all_tm_.data() + step * bh, b_idx, hidden_size_);
        RowMajorMap da_t(da_tm.data() + step * bh, b_idx, hidden_size_);
        da_t.array() = dh_cur_map.array() * (1.0f - h_t.array().square());

        RowMajorMap dh_prev_map(dh_prev.data(), b_idx, hidden_size_);
        dh_prev_map.noalias() = da_t * w_hh;
        if (step > 0) {
            std::swap(dh_cur, dh_prev);
        }
    }

    const ConstRowMajorMap da_flat(da_tm.data(), tb_idx, hidden_size_);
    const ConstRowMajorMap x_flat(cached_x_tm_.data(), tb_idx, input_size_);
    const ConstRowMajorMap h_prev_flat(cached_h_prev_tm_.data(), tb_idx, hidden_size_);

    Tensor dx_tm = Tensor::uninitialized(TensorShape({T, B, D}));
    RowMajorMap dx_flat(dx_tm.data(), tb_idx, input_size_);
    dx_flat.noalias() = da_flat * w_ih;
    Tensor grad_input = detail::transpose_tbd_to_btd(dx_tm);

    weight_ih_.accumulate_grad_noalias(da_flat.transpose() * x_flat);
    weight_hh_.accumulate_grad_noalias(da_flat.transpose() * h_prev_flat);
    if (use_bias_) {
        const Eigen::RowVectorXf db = da_flat.colwise().sum();
        bias_ih_.accumulate_grad_noalias(db);
        bias_hh_.accumulate_grad_noalias(db);
    }

    return RNNBackward{std::move(grad_input), std::move(dh_prev)};
}

Tensor RNN::forward(const Tensor& input) {
    return forward_seq(input, std::nullopt).output;
}

Tensor RNN::backward(const Tensor& grad_output) {
    return backward_seq(grad_output, std::nullopt).grad_input;
}

std::vector<Parameter*> RNN::parameters() {
    return collect_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

std::vector<NamedParameter> RNN::named_parameters() {
    return collect_named_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

Eigen::Index RNN::input_size() const noexcept {
    return input_size_;
}

Eigen::Index RNN::hidden_size() const noexcept {
    return hidden_size_;
}

bool RNN::return_sequences() const noexcept {
    return return_sequences_;
}

bool RNN::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& RNN::weight_ih() const noexcept {
    return weight_ih_;
}

const Parameter& RNN::weight_hh() const noexcept {
    return weight_hh_;
}

const Parameter& RNN::bias_ih() const noexcept {
    return bias_ih_;
}

const Parameter& RNN::bias_hh() const noexcept {
    return bias_hh_;
}

GRU::GRU(Eigen::Index input_size,
         Eigen::Index hidden_size,
         std::uint32_t seed,
         bool return_sequences,
         bool use_bias)
    : input_size_(detail::require_positive_dim(input_size, "GRU input_size must be positive")),
      hidden_size_(detail::require_positive_dim(hidden_size, "GRU hidden_size must be positive")),
      return_sequences_(return_sequences),
      use_bias_(use_bias),
      weight_ih_(weight_ih_shape(kGruGateMultiplier, hidden_size_, input_size_)),
      weight_hh_(weight_hh_shape(kGruGateMultiplier, hidden_size_)),
      bias_ih_(use_bias_ ? Parameter(bias_shape(kGruGateMultiplier, hidden_size_)) : Parameter()),
      bias_hh_(use_bias_ ? Parameter(bias_shape(kGruGateMultiplier, hidden_size_)) : Parameter()) {
    detail::init_recurrent_weights(
        weight_ih_, weight_hh_, input_size_, hidden_size_, kGruGateMultiplier, seed);
}

RNNOutput GRU::forward_seq(const Tensor& input, const std::optional<Tensor>& h0) {
    detail::validate_3d_input(input, input_size_, "GRU::forward_seq");
    const std::size_t B = input.dim(0);
    const std::size_t T = input.dim(1);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const Eigen::Index g_cols = kGruGateMultiplier * hidden_size_;
    const std::size_t g_dim = static_cast<std::size_t>(g_cols);
    if (h0.has_value()) {
        detail::validate_state_tensor(*h0, B, H, "GRU::forward_seq", "h0");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kGruGateMultiplier,
                                      use_bias_,
                                      "GRU::forward_seq");

    const Tensor input_c = input.contiguous();
    Tensor x_tm;
    detail::transpose_btd_to_tbd(input_c, x_tm);

    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index tb_idx = static_cast<Eigen::Index>(T * B);
    const std::size_t bh = B * H;
    const std::size_t bh_bytes = bh * sizeof(float);
    const std::size_t bgh = B * g_dim;

    const ConstRowMajorMap w_ih(weight_ih_.data.data(), g_cols, input_size_);
    const ConstRowMajorMap w_hh(weight_hh_.data.data(), g_cols, hidden_size_);

    // Fuse all input-to-hidden gate projections across (T * B) steps into a single GEMM.
    Tensor x_proj_tm = Tensor::uninitialized(TensorShape({T, B, g_dim}));
    RowMajorMap x_proj_flat(x_proj_tm.data(), tb_idx, g_cols);
    const ConstRowMajorMap x_flat(x_tm.data(), tb_idx, input_size_);
    x_proj_flat.noalias() = x_flat * w_ih.transpose();
    if (use_bias_) {
        const ConstRowVecMap b_ih_row(bias_ih_.data.data(), g_cols);
        x_proj_flat.rowwise() += b_ih_row;
    }

    const bool save_grad = is_grad_enabled();
    Tensor h_n = Tensor::uninitialized(TensorShape({B, H}));
    Tensor h_all_tm;
    if (return_sequences_) {
        h_all_tm = Tensor::uninitialized(TensorShape({T, B, H}));
    }
    const float* b_hh_ptr = use_bias_ ? bias_hh_.data.data() : nullptr;

    Tensor output;
    if (save_grad) {
        Tensor h_prev_tm = Tensor::uninitialized(TensorShape({T, B, H}));
        if (h0.has_value()) {
            const Tensor h0_c = h0->contiguous();
            std::memcpy(h_prev_tm.data(), h0_c.data(), bh_bytes);
        } else {
            std::memset(h_prev_tm.data(), 0, bh_bytes);
        }

        Tensor gh_tm = Tensor::uninitialized(TensorShape({T, B, g_dim}));
        Tensor gates_tm = Tensor::uninitialized(TensorShape({T, B, g_dim}));

        for (std::size_t step = 0; step < T; ++step) {
            const float* h_prev_ptr = h_prev_tm.data() + step * bh;
            const float* gx_ptr = x_proj_tm.data() + step * bgh;
            float* gh_ptr = gh_tm.data() + step * bgh;
            float* gates_ptr = gates_tm.data() + step * bgh;

            const ConstRowMajorMap h_prev_t(h_prev_ptr, b_idx, hidden_size_);
            RowMajorMap gh_t(gh_ptr, b_idx, g_cols);
            gh_t.noalias() = h_prev_t * w_hh.transpose();
            if (use_bias_) {
                const ConstRowVecMap b_hh_row(b_hh_ptr, g_cols);
                gh_t.rowwise() += b_hh_row;
            }

            float* h_next_ptr =
                return_sequences_
                    ? (h_all_tm.data() + step * bh)
                    : ((step + 1 < T) ? (h_prev_tm.data() + (step + 1) * bh) : h_n.data());
            apply_gru_step_forward(
                gx_ptr, gh_ptr, h_prev_ptr, gates_ptr, h_next_ptr, b_idx, hidden_size_);

            if (return_sequences_ && step + 1 < T) {
                std::memcpy(h_prev_tm.data() + (step + 1) * bh, h_next_ptr, bh_bytes);
            }
        }

        if (return_sequences_) {
            std::memcpy(h_n.data(), h_all_tm.data() + (T - 1) * bh, bh_bytes);
            output = detail::transpose_tbd_to_btd(h_all_tm);
        } else {
            output = h_n.clone();
        }

        cached_x_tm_ = std::move(x_tm);
        cached_h_prev_tm_ = std::move(h_prev_tm);
        cached_gh_tm_ = std::move(gh_tm);
        cached_gates_tm_ = std::move(gates_tm);
    } else {
        Tensor h_prev_step = Tensor::uninitialized(TensorShape({B, H}));
        if (h0.has_value()) {
            const Tensor h0_c = h0->contiguous();
            std::memcpy(h_prev_step.data(), h0_c.data(), bh_bytes);
        } else {
            std::memset(h_prev_step.data(), 0, bh_bytes);
        }

        Tensor gh_step = Tensor::uninitialized(TensorShape({B, g_dim}));
        Tensor gates_step = Tensor::uninitialized(TensorShape({B, g_dim}));

        const ConstRowMajorMap h_prev_t(h_prev_step.data(), b_idx, hidden_size_);
        RowMajorMap gh_t(gh_step.data(), b_idx, g_cols);

        for (std::size_t step = 0; step < T; ++step) {
            const float* gx_ptr = x_proj_tm.data() + step * bgh;
            gh_t.noalias() = h_prev_t * w_hh.transpose();
            if (use_bias_) {
                const ConstRowVecMap b_hh_row(b_hh_ptr, g_cols);
                gh_t.rowwise() += b_hh_row;
            }

            apply_gru_step_forward(gx_ptr,
                                   gh_step.data(),
                                   h_prev_step.data(),
                                   gates_step.data(),
                                   h_n.data(),
                                   b_idx,
                                   hidden_size_);

            if (return_sequences_) {
                std::memcpy(h_all_tm.data() + step * bh, h_n.data(), bh_bytes);
            }
            if (step + 1 < T) {
                std::memcpy(h_prev_step.data(), h_n.data(), bh_bytes);
            }
        }

        output = return_sequences_ ? detail::transpose_tbd_to_btd(h_all_tm) : h_n.clone();
    }

    return RNNOutput{std::move(output), std::move(h_n)};
}

RNNBackward GRU::backward_seq(const Tensor& grad_output, const std::optional<Tensor>& grad_h_n) {
    if (cached_x_tm_.empty() || cached_h_prev_tm_.empty() || cached_gh_tm_.empty() ||
        cached_gates_tm_.empty()) {
        throw std::logic_error("GRU::backward_seq called before a grad-enabled forward");
    }
    const std::size_t T = cached_x_tm_.dim(0);
    const std::size_t B = cached_x_tm_.dim(1);
    const std::size_t D = static_cast<std::size_t>(input_size_);
    const std::size_t H = static_cast<std::size_t>(hidden_size_);
    const Eigen::Index g_cols = kGruGateMultiplier * hidden_size_;
    const std::size_t g_dim = static_cast<std::size_t>(g_cols);
    const TensorShape expected_out_shape =
        return_sequences_ ? TensorShape({B, T, H}) : TensorShape({B, H});
    if (grad_output.empty() || grad_output.shape() != expected_out_shape) {
        throw std::invalid_argument(
            "GRU::backward_seq grad_output shape does not match forward output");
    }
    if (grad_h_n.has_value()) {
        detail::validate_state_tensor(*grad_h_n, B, H, "GRU::backward_seq", "grad_h_n");
    }
    detail::validate_recurrent_params(weight_ih_,
                                      weight_hh_,
                                      bias_ih_,
                                      bias_hh_,
                                      input_size_,
                                      hidden_size_,
                                      kGruGateMultiplier,
                                      use_bias_,
                                      "GRU::backward_seq");

    const Tensor grad_out_c = grad_output.contiguous();
    Tensor grad_hn_c;
    if (grad_h_n.has_value()) {
        grad_hn_c = grad_h_n->contiguous();
    }
    Tensor grad_out_tm;
    if (return_sequences_) {
        detail::transpose_btd_to_tbd(grad_out_c, grad_out_tm);
    }

    const Eigen::Index b_idx = static_cast<Eigen::Index>(B);
    const Eigen::Index tb_idx = static_cast<Eigen::Index>(T * B);
    const std::size_t bh = B * H;
    const std::size_t bh_bytes = bh * sizeof(float);
    const std::size_t bgh = B * g_dim;

    const ConstRowMajorMap w_ih(weight_ih_.data.data(), g_cols, input_size_);

    Tensor dgx_tm = Tensor::uninitialized(TensorShape({T, B, g_dim}));
    Tensor dgh_tm = Tensor::uninitialized(TensorShape({T, B, g_dim}));
    Tensor dh_cur = Tensor::uninitialized(TensorShape({B, H}));
    Tensor dh_prev = Tensor::uninitialized(TensorShape({B, H}));

    for (std::size_t step = T; step-- > 0;) {
        RowMajorMap dh_cur_map(dh_cur.data(), b_idx, hidden_size_);
        if (step == T - 1) {
            if (return_sequences_) {
                std::memcpy(dh_cur.data(), grad_out_tm.data() + step * bh, bh_bytes);
            } else {
                std::memcpy(dh_cur.data(), grad_out_c.data(), bh_bytes);
            }
            if (grad_h_n.has_value()) {
                const ConstRowMajorMap grad_hn_map(grad_hn_c.data(), b_idx, hidden_size_);
                dh_cur_map.array() += grad_hn_map.array();
            }
        } else if (return_sequences_) {
            const ConstRowMajorMap go_t(grad_out_tm.data() + step * bh, b_idx, hidden_size_);
            dh_cur_map.array() += go_t.array();
        }

        apply_gru_step_backward(dh_cur.data(),
                                cached_h_prev_tm_.data() + step * bh,
                                cached_gh_tm_.data() + step * bgh,
                                cached_gates_tm_.data() + step * bgh,
                                weight_hh_.data.data(),
                                dgx_tm.data() + step * bgh,
                                dgh_tm.data() + step * bgh,
                                dh_prev.data(),
                                b_idx,
                                hidden_size_);
        if (step > 0) {
            std::swap(dh_cur, dh_prev);
        }
    }

    const ConstRowMajorMap dgx_flat(dgx_tm.data(), tb_idx, g_cols);
    const ConstRowMajorMap dgh_flat(dgh_tm.data(), tb_idx, g_cols);
    const ConstRowMajorMap x_flat(cached_x_tm_.data(), tb_idx, input_size_);
    const ConstRowMajorMap h_prev_flat(cached_h_prev_tm_.data(), tb_idx, hidden_size_);

    Tensor dx_tm = Tensor::uninitialized(TensorShape({T, B, D}));
    RowMajorMap dx_flat(dx_tm.data(), tb_idx, input_size_);
    dx_flat.noalias() = dgx_flat * w_ih;
    Tensor grad_input = detail::transpose_tbd_to_btd(dx_tm);

    weight_ih_.accumulate_grad_noalias(dgx_flat.transpose() * x_flat);
    weight_hh_.accumulate_grad_noalias(dgh_flat.transpose() * h_prev_flat);
    if (use_bias_) {
        bias_ih_.accumulate_grad_noalias(dgx_flat.colwise().sum());
        bias_hh_.accumulate_grad_noalias(dgh_flat.colwise().sum());
    }

    return RNNBackward{std::move(grad_input), std::move(dh_prev)};
}

Tensor GRU::forward(const Tensor& input) {
    return forward_seq(input, std::nullopt).output;
}

Tensor GRU::backward(const Tensor& grad_output) {
    return backward_seq(grad_output, std::nullopt).grad_input;
}

std::vector<Parameter*> GRU::parameters() {
    return collect_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

std::vector<NamedParameter> GRU::named_parameters() {
    return collect_named_params(weight_ih_, weight_hh_, bias_ih_, bias_hh_, use_bias_);
}

Eigen::Index GRU::input_size() const noexcept {
    return input_size_;
}

Eigen::Index GRU::hidden_size() const noexcept {
    return hidden_size_;
}

bool GRU::return_sequences() const noexcept {
    return return_sequences_;
}

bool GRU::has_bias() const noexcept {
    return use_bias_;
}

const Parameter& GRU::weight_ih() const noexcept {
    return weight_ih_;
}

const Parameter& GRU::weight_hh() const noexcept {
    return weight_hh_;
}

const Parameter& GRU::bias_ih() const noexcept {
    return bias_ih_;
}

const Parameter& GRU::bias_hh() const noexcept {
    return bias_hh_;
}

}  // namespace ai
