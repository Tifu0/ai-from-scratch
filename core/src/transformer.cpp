#include "ai/transformer.hpp"
#include "ai/normalization.hpp"
#include "transformer_common.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace {

Eigen::Index validate_positive_dim(Eigen::Index dim, const char* name, const char* caller) {
    if (dim <= 0) {
        throw std::invalid_argument(std::string(caller) + " " + name + " must be > 0");
    }
    return dim;
}

void validate_norm_type(NormType norm_type) {
    switch (norm_type) {
        case NormType::LayerNorm:
        case NormType::RMSNorm:
            return;
    }
    throw std::invalid_argument("Invalid NormType");
}

void validate_ffn_type(FFNType ffn_type) {
    switch (ffn_type) {
        case FFNType::GELU:
        case FFNType::SwiGLU:
            return;
    }
    throw std::invalid_argument("Invalid FFNType");
}

std::unique_ptr<Module> make_norm(NormType norm_type, Eigen::Index d_model, float eps) {
    switch (norm_type) {
        case NormType::LayerNorm:
            return std::make_unique<LayerNorm>(d_model, eps, true);
        case NormType::RMSNorm:
            return std::make_unique<RMSNorm>(d_model, eps, true);
    }
    throw std::invalid_argument("Invalid NormType");
}

std::unique_ptr<Module> make_ffn(const TransformerBlockConfig& config, std::uint32_t seed) {
    switch (config.ffn_type) {
        case FFNType::GELU:
            return std::make_unique<FeedForward>(config.d_model,
                                                 config.d_ff,
                                                 seed,
                                                 config.ffn_dropout,
                                                 config.use_bias,
                                                 config.gelu_approx);
        case FFNType::SwiGLU:
            return std::make_unique<SwiGLU>(
                config.d_model, config.d_ff, seed, config.ffn_dropout, config.use_bias);
    }
    throw std::invalid_argument("Invalid FFNType");
}

Eigen::Index validate_block_config(const TransformerBlockConfig& config,
                                   bool is_encoder,
                                   const char* caller) {
    if (is_encoder && config.has_cross_attention) {
        throw std::invalid_argument(std::string(caller) +
                                    " does not support has_cross_attention == true");
    }
    const Eigen::Index d_model = validate_positive_dim(config.d_model, "d_model", caller);
    static_cast<void>(validate_positive_dim(config.d_ff, "d_ff", caller));
    validate_norm_type(config.norm_type);
    validate_ffn_type(config.ffn_type);
    static_cast<void>(detail::validate_dropout_prob(config.resid_dropout, caller));
    static_cast<void>(detail::validate_dropout_prob(config.ffn_dropout, caller));
    static_cast<void>(detail::validate_positive_eps(config.norm_eps, caller));
    return d_model;
}

void validate_block_input(const Tensor& input, Eigen::Index d_model, const char* caller) {
    if (input.empty() || input.rank() != 3 || input.dim(2) != static_cast<std::size_t>(d_model)) {
        throw std::invalid_argument(std::string(caller) +
                                    " input must be non-empty rank-3 with dim(2) == d_model");
    }
}

void append_params(std::vector<Parameter*>& dst, const std::vector<Parameter*>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

struct LinearParamRefs {
    Parameter* weight{nullptr};
    Parameter* bias{nullptr};
};

LinearParamRefs validate_and_get_linear_params(Linear& layer,
                                               Eigen::Index in_features,
                                               Eigen::Index out_features,
                                               bool use_bias,
                                               const char* caller) {
    std::vector<Parameter*> params = layer.parameters();
    const std::size_t expected_count = use_bias ? std::size_t{2} : std::size_t{1};
    if (params.size() != expected_count || params[0] == nullptr ||
        (use_bias && params[1] == nullptr)) {
        throw std::logic_error(std::string(caller) + " child Linear parameter list violated");
    }
    const TensorShape expected_w_shape(
        {static_cast<std::size_t>(out_features), static_cast<std::size_t>(in_features)});
    if (params[0]->empty() || !params[0]->shapes_match() ||
        params[0]->shape() != expected_w_shape) {
        throw std::logic_error(std::string(caller) + " weight Parameter invariant violated");
    }
    Parameter* bias_ptr = nullptr;
    if (use_bias) {
        const TensorShape expected_b_shape({static_cast<std::size_t>(out_features)});
        if (params[1]->empty() || !params[1]->shapes_match() ||
            params[1]->shape() != expected_b_shape) {
            throw std::logic_error(std::string(caller) + " bias Parameter invariant violated");
        }
        bias_ptr = params[1];
    }
    return LinearParamRefs{.weight = params[0], .bias = bias_ptr};
}

constexpr Eigen::Index kSwiGluChunkSize = 256;

void eval_swiglu_gate_into(const Tensor& g, const Tensor& u, Tensor& h) {
    const Eigen::Index n = static_cast<Eigen::Index>(g.numel());
    const float* g_ptr = g.data();
    const float* u_ptr = u.data();
    float* h_ptr = h.data();
    Eigen::Index offset = 0;
    for (; offset + kSwiGluChunkSize <= n; offset += kSwiGluChunkSize) {
        const Eigen::Map<const Eigen::Array<float, kSwiGluChunkSize, 1>> g_c(g_ptr + offset);
        const Eigen::Map<const Eigen::Array<float, kSwiGluChunkSize, 1>> u_c(u_ptr + offset);
        Eigen::Map<Eigen::Array<float, kSwiGluChunkSize, 1>> h_c(h_ptr + offset);
        // Branch-stabilized sigmoid keeps exp argument <= 0 and matches ai::SiLU semantics.
        const Eigen::Array<float, kSwiGluChunkSize, 1> e = (-g_c.abs()).exp();
        const Eigen::Array<float, kSwiGluChunkSize, 1> sig =
            (g_c >= 0.0f).select(1.0f, e) / (1.0f + e);
        h_c = (g_c * sig) * u_c;
    }
    const Eigen::Index rem = n - offset;
    if (rem > 0) {
        const Eigen::Map<const Eigen::ArrayXf> g_c(g_ptr + offset, rem);
        const Eigen::Map<const Eigen::ArrayXf> u_c(u_ptr + offset, rem);
        Eigen::Map<Eigen::ArrayXf> h_c(h_ptr + offset, rem);
        const Eigen::ArrayXf e = (-g_c.abs()).exp();
        const Eigen::ArrayXf sig = (g_c >= 0.0f).select(1.0f, e) / (1.0f + e);
        h_c = (g_c * sig) * u_c;
    }
}

void eval_swiglu_backward_in_place(const Tensor& g, const Tensor& u, Tensor& d_h, Tensor& d_g) {
    // Writes d_g into d_g and overwrites d_h in place with d_u using L1-resident chunks so
    // exp(-|g|) is evaluated strictly once per element without allocating a sigmoid buffer.
    const Eigen::Index n = static_cast<Eigen::Index>(d_h.numel());
    const float* g_ptr = g.data();
    const float* u_ptr = u.data();
    float* dh_ptr = d_h.data();
    float* dg_ptr = d_g.data();
    Eigen::Index offset = 0;
    for (; offset + kSwiGluChunkSize <= n; offset += kSwiGluChunkSize) {
        const Eigen::Map<const Eigen::Array<float, kSwiGluChunkSize, 1>> g_c(g_ptr + offset);
        const Eigen::Map<const Eigen::Array<float, kSwiGluChunkSize, 1>> u_c(u_ptr + offset);
        Eigen::Map<Eigen::Array<float, kSwiGluChunkSize, 1>> dh_c(dh_ptr + offset);
        Eigen::Map<Eigen::Array<float, kSwiGluChunkSize, 1>> dg_c(dg_ptr + offset);
        const Eigen::Array<float, kSwiGluChunkSize, 1> e = (-g_c.abs()).exp();
        const Eigen::Array<float, kSwiGluChunkSize, 1> sig =
            (g_c >= 0.0f).select(1.0f, e) / (1.0f + e);
        const Eigen::Array<float, kSwiGluChunkSize, 1> s = g_c * sig;
        dg_c = (dh_c * u_c) * (sig + s * (1.0f - sig));
        dh_c *= s;
    }
    const Eigen::Index rem = n - offset;
    if (rem > 0) {
        const Eigen::Map<const Eigen::ArrayXf> g_c(g_ptr + offset, rem);
        const Eigen::Map<const Eigen::ArrayXf> u_c(u_ptr + offset, rem);
        Eigen::Map<Eigen::ArrayXf> dh_c(dh_ptr + offset, rem);
        Eigen::Map<Eigen::ArrayXf> dg_c(dg_ptr + offset, rem);
        const Eigen::ArrayXf e = (-g_c.abs()).exp();
        const Eigen::ArrayXf sig = (g_c >= 0.0f).select(1.0f, e) / (1.0f + e);
        const Eigen::ArrayXf s = g_c * sig;
        dg_c = (dh_c * u_c) * (sig + s * (1.0f - sig));
        dh_c *= s;
    }
}

}  // namespace

std::string_view to_string(NormType norm) noexcept {
    switch (norm) {
        case NormType::LayerNorm:
            return "layernorm";
        case NormType::RMSNorm:
            return "rmsnorm";
    }
    return "unknown";
}

std::string_view to_string(FFNType ffn) noexcept {
    switch (ffn) {
        case FFNType::GELU:
            return "gelu";
        case FFNType::SwiGLU:
            return "swiglu";
    }
    return "unknown";
}

FeedForward::FeedForward(Eigen::Index d_model,
                         Eigen::Index d_ff,
                         std::uint32_t seed,
                         float dropout,
                         bool use_bias,
                         GeluApproximation gelu_approx)
    : d_model_(validate_positive_dim(d_model, "d_model", "FeedForward")),
      d_ff_(validate_positive_dim(d_ff, "d_ff", "FeedForward")),
      dropout_p_(detail::validate_dropout_prob(dropout, "FeedForward")),
      use_bias_(use_bias),
      fc1_(d_model, d_ff, InitStrategy::He, detail::derive_distinct_seeds<3>(seed)[0], use_bias),
      act_(gelu_approx),
      dropout_(dropout, detail::derive_distinct_seeds<3>(seed)[1]),
      fc2_(d_ff,
           d_model,
           InitStrategy::Xavier,
           detail::derive_distinct_seeds<3>(seed)[2],
           use_bias) {}

Tensor FeedForward::forward(const Tensor& input) {
    Tensor h = act_.forward(fc1_.forward(input));
    if (dropout_p_ > 0.0f) {
        h = dropout_.forward(h);
    }
    Tensor out = fc2_.forward(h);
    if (is_grad_enabled()) {
        cached_shape_ = input.shape();
    }
    return out;
}

Tensor FeedForward::backward(const Tensor& grad_output) {
    if (cached_shape_.empty()) {
        throw std::logic_error("FeedForward::backward called before a grad-enabled forward() call");
    }
    if (grad_output.shape() != cached_shape_) {
        throw std::invalid_argument(
            "FeedForward::backward grad_output shape does not match cached forward shape");
    }
    Tensor d_h = fc2_.backward(grad_output);
    if (dropout_p_ > 0.0f) {
        d_h = dropout_.backward(d_h);
    }
    return fc1_.backward(act_.backward(d_h));
}

void FeedForward::clear_cache() noexcept {
    cached_shape_ = TensorShape{};
}

std::vector<Parameter*> FeedForward::parameters() {
    std::vector<Parameter*> params;
    append_params(params, fc1_.parameters());
    append_params(params, fc2_.parameters());
    return collect_unique_parameters(params);
}

std::vector<NamedParameter> FeedForward::named_parameters() {
    std::vector<NamedParameter> params;
    detail::append_prefixed_params(params, fc1_.named_parameters(), "fc1.");
    detail::append_prefixed_params(params, fc2_.named_parameters(), "fc2.");
    return collect_unique_named_parameters(params);
}

void FeedForward::set_training(bool training) {
    Module::set_training(training);
    dropout_.set_training(training);
}

Eigen::Index FeedForward::d_model() const noexcept {
    return d_model_;
}

Eigen::Index FeedForward::d_ff() const noexcept {
    return d_ff_;
}

float FeedForward::dropout() const noexcept {
    return dropout_p_;
}

bool FeedForward::has_bias() const noexcept {
    return use_bias_;
}

GeluApproximation FeedForward::gelu_approx() const noexcept {
    return act_.approximation();
}

SwiGLU::SwiGLU(
    Eigen::Index d_model, Eigen::Index d_ff, std::uint32_t seed, float dropout, bool use_bias)
    : d_model_(validate_positive_dim(d_model, "d_model", "SwiGLU")),
      d_ff_(validate_positive_dim(d_ff, "d_ff", "SwiGLU")),
      dropout_p_(detail::validate_dropout_prob(dropout, "SwiGLU")),
      use_bias_(use_bias),
      fc_gate_(
          d_model, d_ff, InitStrategy::He, detail::derive_distinct_seeds<4>(seed)[0], use_bias),
      fc_up_(
          d_model, d_ff, InitStrategy::Xavier, detail::derive_distinct_seeds<4>(seed)[1], use_bias),
      dropout_(dropout, detail::derive_distinct_seeds<4>(seed)[2]),
      fc_down_(d_ff,
               d_model,
               InitStrategy::Xavier,
               detail::derive_distinct_seeds<4>(seed)[3],
               use_bias) {}

Tensor SwiGLU::forward(const Tensor& input) {
    if (input.empty() || input.rank() < 2 ||
        input.dim(input.rank() - 1) != static_cast<std::size_t>(d_model_)) {
        throw std::invalid_argument(
            "SwiGLU::forward input must be non-empty rank >= 2 with trailing dim == d_model");
    }

    const Tensor x_c = input.contiguous();
    const bool grad_enabled = is_grad_enabled();

    Tensor g;
    Tensor u;
    Tensor h;
    {
        NoGradGuard guard;
        g = fc_gate_.forward(x_c);
        u = fc_up_.forward(x_c);
        h = Tensor::uninitialized(g.shape());
        eval_swiglu_gate_into(g, u, h);
    }

    Tensor h_for_down = (dropout_p_ > 0.0f) ? dropout_.forward(h) : std::move(h);
    Tensor out;
    {
        NoGradGuard guard;
        out = fc_down_.forward(h_for_down);
    }

    if (grad_enabled) {
        cached_input_.copy_from(x_c);
        cached_gate_ = std::move(g);
        cached_up_ = std::move(u);
        cached_h_ = std::move(h_for_down);
        cached_shape_ = x_c.shape();
    }
    return out;
}

Tensor SwiGLU::backward(const Tensor& grad_output) {
    if (cached_shape_.empty() || cached_input_.empty() || cached_gate_.empty() ||
        cached_up_.empty() || cached_h_.empty()) {
        throw std::logic_error("SwiGLU::backward called before a grad-enabled forward() call");
    }
    if (grad_output.shape() != cached_shape_) {
        throw std::invalid_argument(
            "SwiGLU::backward grad_output shape does not match cached forward shape");
    }

    const LinearParamRefs gate_params = validate_and_get_linear_params(
        fc_gate_, d_model_, d_ff_, use_bias_, "SwiGLU::backward gate");
    const LinearParamRefs up_params =
        validate_and_get_linear_params(fc_up_, d_model_, d_ff_, use_bias_, "SwiGLU::backward up");
    const LinearParamRefs down_params = validate_and_get_linear_params(
        fc_down_, d_ff_, d_model_, use_bias_, "SwiGLU::backward down");

    const Tensor dy_c = grad_output.contiguous();
    const auto dy_mat = dy_c.flatten_last_dim();
    const auto h_mat = cached_h_.flatten_last_dim();
    const auto w_down = down_params.weight->data.as_row_major_matrix(d_model_, d_ff_);

    down_params.weight->accumulate_grad_noalias(dy_mat.transpose() * h_mat);
    if (use_bias_) {
        down_params.bias->accumulate_grad_noalias(dy_mat.colwise().sum());
    }

    Tensor d_h = Tensor::uninitialized(cached_h_.shape());
    d_h.flatten_last_dim().noalias() = dy_mat * w_down;
    if (dropout_p_ > 0.0f) {
        d_h = dropout_.backward(d_h).contiguous();
    }

    Tensor d_g = Tensor::uninitialized(d_h.shape());
    eval_swiglu_backward_in_place(cached_gate_, cached_up_, d_h, d_g);

    const auto x_mat = cached_input_.flatten_last_dim();
    const auto dg_mat = d_g.flatten_last_dim();
    const auto du_mat = d_h.flatten_last_dim();
    const auto w_gate = gate_params.weight->data.as_row_major_matrix(d_ff_, d_model_);
    const auto w_up = up_params.weight->data.as_row_major_matrix(d_ff_, d_model_);

    gate_params.weight->accumulate_grad_noalias(dg_mat.transpose() * x_mat);
    if (use_bias_) {
        gate_params.bias->accumulate_grad_noalias(dg_mat.colwise().sum());
    }
    up_params.weight->accumulate_grad_noalias(du_mat.transpose() * x_mat);
    if (use_bias_) {
        up_params.bias->accumulate_grad_noalias(du_mat.colwise().sum());
    }

    Tensor grad_input = Tensor::uninitialized(cached_shape_);
    auto dx_mat = grad_input.flatten_last_dim();
    dx_mat.noalias() = dg_mat * w_gate;
    dx_mat.noalias() += du_mat * w_up;
    return grad_input;
}

void SwiGLU::clear_cache() noexcept {
    cached_input_ = Tensor{};
    cached_gate_ = Tensor{};
    cached_up_ = Tensor{};
    cached_h_ = Tensor{};
    cached_shape_ = TensorShape{};
}

std::vector<Parameter*> SwiGLU::parameters() {
    std::vector<Parameter*> params;
    append_params(params, fc_gate_.parameters());
    append_params(params, fc_up_.parameters());
    append_params(params, fc_down_.parameters());
    return collect_unique_parameters(params);
}

std::vector<NamedParameter> SwiGLU::named_parameters() {
    std::vector<NamedParameter> params;
    detail::append_prefixed_params(params, fc_gate_.named_parameters(), "fc_gate.");
    detail::append_prefixed_params(params, fc_up_.named_parameters(), "fc_up.");
    detail::append_prefixed_params(params, fc_down_.named_parameters(), "fc_down.");
    return collect_unique_named_parameters(params);
}

void SwiGLU::set_training(bool training) {
    Module::set_training(training);
    dropout_.set_training(training);
}

Eigen::Index SwiGLU::d_model() const noexcept {
    return d_model_;
}

Eigen::Index SwiGLU::d_ff() const noexcept {
    return d_ff_;
}

float SwiGLU::dropout() const noexcept {
    return dropout_p_;
}

bool SwiGLU::has_bias() const noexcept {
    return use_bias_;
}

TransformerEncoderBlock::TransformerEncoderBlock(const TransformerBlockConfig& config)
    : d_model_(validate_block_config(config, true, "TransformerEncoderBlock")),
      d_ff_(config.d_ff),
      norm_type_(config.norm_type),
      ffn_type_(config.ffn_type),
      resid_dropout_p_(config.resid_dropout),
      norm1_(make_norm(config.norm_type, config.d_model, config.norm_eps)),
      self_attn_(MultiHeadAttentionConfig{
          .embed_dim = config.d_model,
          .n_heads = config.n_heads,
          .n_kv_heads = config.n_kv_heads,
          .is_cross_attention = false,
          .is_causal = false,
          .attn_dropout = config.attn_dropout,
          .use_bias = config.use_bias,
          .use_rope = config.use_rope,
          .rope_max_seq_len = config.rope_max_seq_len,
          .rope_base = config.rope_base,
          .seed = detail::derive_distinct_seeds<4>(config.seed)[0],
      }),
      resid_drop1_(config.resid_dropout, detail::derive_distinct_seeds<4>(config.seed)[2]),
      norm2_(make_norm(config.norm_type, config.d_model, config.norm_eps)),
      ffn_(make_ffn(config, detail::derive_distinct_seeds<4>(config.seed)[1])),
      resid_drop2_(config.resid_dropout, detail::derive_distinct_seeds<4>(config.seed)[3]) {}

Tensor TransformerEncoderBlock::forward(const Tensor& input) {
    return forward(input, std::nullopt, 0);
}

Tensor TransformerEncoderBlock::forward(const Tensor& input,
                                        const std::optional<IntTensor>& padding_mask,
                                        std::size_t position_offset) {
    validate_block_input(input, d_model_, "TransformerEncoderBlock::forward");
    const Tensor x_c = input.contiguous();

    Tensor attn_out = self_attn_.forward(norm1_->forward(x_c), padding_mask, position_offset);
    if (resid_dropout_p_ > 0.0f) {
        attn_out = resid_drop1_.forward(attn_out);
    }
    detail::add_tensor_in_place(attn_out, x_c);

    Tensor ffn_out = ffn_->forward(norm2_->forward(attn_out));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    detail::add_tensor_in_place(ffn_out, attn_out);
    if (is_grad_enabled()) {
        cached_shape_ = x_c.shape();
    }
    return ffn_out;
}

Tensor TransformerEncoderBlock::backward(const Tensor& grad_output) {
    if (cached_shape_.empty()) {
        throw std::logic_error(
            "TransformerEncoderBlock::backward called before a grad-enabled forward() call");
    }
    if (grad_output.shape() != cached_shape_) {
        throw std::invalid_argument(
            "TransformerEncoderBlock::backward grad_output shape does not match cached shape");
    }

    const Tensor dy = grad_output.contiguous();
    const Tensor d_ffn_out = (resid_dropout_p_ > 0.0f) ? resid_drop2_.backward(dy) : dy;
    Tensor d_h = norm2_->backward(ffn_->backward(d_ffn_out));
    detail::add_tensor_in_place(d_h, dy);

    const Tensor d_attn_out = (resid_dropout_p_ > 0.0f) ? resid_drop1_.backward(d_h) : d_h;
    Tensor d_x = norm1_->backward(self_attn_.backward(d_attn_out));
    detail::add_tensor_in_place(d_x, d_h);
    return d_x;
}

std::vector<Parameter*> TransformerEncoderBlock::parameters() {
    std::vector<Parameter*> params;
    append_params(params, norm1_->parameters());
    append_params(params, self_attn_.parameters());
    append_params(params, norm2_->parameters());
    append_params(params, ffn_->parameters());
    return collect_unique_parameters(params);
}

std::vector<NamedParameter> TransformerEncoderBlock::named_parameters() {
    std::vector<NamedParameter> params;
    detail::append_prefixed_params(params, norm1_->named_parameters(), "norm1.");
    detail::append_prefixed_params(params, self_attn_.named_parameters(), "self_attn.");
    detail::append_prefixed_params(params, norm2_->named_parameters(), "norm2.");
    detail::append_prefixed_params(params, ffn_->named_parameters(), "ffn.");
    return collect_unique_named_parameters(params);
}

void TransformerEncoderBlock::set_training(bool training) {
    Module::set_training(training);
    norm1_->set_training(training);
    self_attn_.set_training(training);
    resid_drop1_.set_training(training);
    norm2_->set_training(training);
    ffn_->set_training(training);
    resid_drop2_.set_training(training);
}

Eigen::Index TransformerEncoderBlock::d_model() const noexcept {
    return d_model_;
}

Eigen::Index TransformerEncoderBlock::d_ff() const noexcept {
    return d_ff_;
}

Eigen::Index TransformerEncoderBlock::n_heads() const noexcept {
    return self_attn_.n_heads();
}

Eigen::Index TransformerEncoderBlock::n_kv_heads() const noexcept {
    return self_attn_.n_kv_heads();
}

NormType TransformerEncoderBlock::norm_type() const noexcept {
    return norm_type_;
}

FFNType TransformerEncoderBlock::ffn_type() const noexcept {
    return ffn_type_;
}

bool TransformerEncoderBlock::has_rope() const noexcept {
    return self_attn_.has_rope();
}

TransformerDecoderBlock::TransformerDecoderBlock(const TransformerBlockConfig& config)
    : d_model_(validate_block_config(config, false, "TransformerDecoderBlock")),
      d_ff_(config.d_ff),
      norm_type_(config.norm_type),
      ffn_type_(config.ffn_type),
      has_cross_attention_(config.has_cross_attention),
      resid_dropout_p_(config.resid_dropout),
      norm1_(make_norm(config.norm_type, config.d_model, config.norm_eps)),
      self_attn_(MultiHeadAttentionConfig{
          .embed_dim = config.d_model,
          .n_heads = config.n_heads,
          .n_kv_heads = config.n_kv_heads,
          .is_cross_attention = false,
          .is_causal = true,
          .attn_dropout = config.attn_dropout,
          .use_bias = config.use_bias,
          .use_rope = config.use_rope,
          .rope_max_seq_len = config.rope_max_seq_len,
          .rope_base = config.rope_base,
          .seed = detail::derive_distinct_seeds<6>(config.seed)[0],
      }),
      resid_drop1_(config.resid_dropout, detail::derive_distinct_seeds<6>(config.seed)[3]),
      cross_norm_(config.has_cross_attention
                      ? make_norm(config.norm_type, config.d_model, config.norm_eps)
                      : nullptr),
      cross_attn_(config.has_cross_attention
                      ? std::make_unique<MultiHeadAttention>(MultiHeadAttentionConfig{
                            .embed_dim = config.d_model,
                            .n_heads = config.n_heads,
                            .n_kv_heads = config.n_kv_heads,
                            .is_cross_attention = true,
                            .is_causal = false,
                            .attn_dropout = config.attn_dropout,
                            .use_bias = config.use_bias,
                            .use_rope = false,
                            .rope_max_seq_len = 0,
                            .rope_base = 10000.0f,
                            .seed = detail::derive_distinct_seeds<6>(config.seed)[1],
                        })
                      : nullptr),
      resid_drop_cross_(
          config.has_cross_attention
              ? std::make_unique<Dropout>(config.resid_dropout,
                                          detail::derive_distinct_seeds<6>(config.seed)[4])
              : nullptr),
      norm2_(make_norm(config.norm_type, config.d_model, config.norm_eps)),
      ffn_(make_ffn(config, detail::derive_distinct_seeds<6>(config.seed)[2])),
      resid_drop2_(config.resid_dropout, detail::derive_distinct_seeds<6>(config.seed)[5]) {}

Tensor TransformerDecoderBlock::forward(const Tensor& input) {
    return forward(input, std::nullopt, 0);
}

Tensor TransformerDecoderBlock::forward(const Tensor& input,
                                        const std::optional<IntTensor>& padding_mask,
                                        std::size_t position_offset) {
    if (has_cross_attention_) {
        throw std::logic_error(
            "TransformerDecoderBlock::forward cannot be called when has_cross_attention() is true");
    }
    validate_block_input(input, d_model_, "TransformerDecoderBlock::forward");
    const Tensor x_c = input.contiguous();

    Tensor attn_out = self_attn_.forward(norm1_->forward(x_c), padding_mask, position_offset);
    if (resid_dropout_p_ > 0.0f) {
        attn_out = resid_drop1_.forward(attn_out);
    }
    detail::add_tensor_in_place(attn_out, x_c);

    Tensor ffn_out = ffn_->forward(norm2_->forward(attn_out));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    detail::add_tensor_in_place(ffn_out, attn_out);
    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::DecoderOnly;
        cached_shape_ = x_c.shape();
    }
    return ffn_out;
}

Tensor TransformerDecoderBlock::forward_cross(const Tensor& input,
                                              const Tensor& memory,
                                              const std::optional<IntTensor>& self_padding_mask,
                                              const std::optional<IntTensor>& memory_padding_mask,
                                              std::size_t position_offset) {
    if (!has_cross_attention_) {
        throw std::logic_error(
            "TransformerDecoderBlock::forward_cross requires has_cross_attention() == true");
    }
    validate_block_input(input, d_model_, "TransformerDecoderBlock::forward_cross input");
    validate_block_input(memory, d_model_, "TransformerDecoderBlock::forward_cross memory");
    if (input.dim(0) != memory.dim(0)) {
        throw std::invalid_argument(
            "TransformerDecoderBlock::forward_cross input and memory batch sizes must match");
    }

    const Tensor x_c = input.contiguous();
    const Tensor mem_c = memory.contiguous();

    Tensor self_out = self_attn_.forward(norm1_->forward(x_c), self_padding_mask, position_offset);
    if (resid_dropout_p_ > 0.0f) {
        self_out = resid_drop1_.forward(self_out);
    }
    detail::add_tensor_in_place(self_out, x_c);

    Tensor cross_out = cross_attn_->forward_cross(
        cross_norm_->forward(self_out), mem_c, mem_c, memory_padding_mask);
    if (resid_dropout_p_ > 0.0f) {
        cross_out = resid_drop_cross_->forward(cross_out);
    }
    detail::add_tensor_in_place(cross_out, self_out);

    Tensor ffn_out = ffn_->forward(norm2_->forward(cross_out));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    detail::add_tensor_in_place(ffn_out, cross_out);
    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::Cross;
        cached_shape_ = x_c.shape();
    }
    return ffn_out;
}

Tensor TransformerDecoderBlock::forward_cached(const Tensor& input,
                                               KVCache& kv_cache,
                                               std::size_t layer_idx,
                                               const std::optional<IntTensor>& key_padding_mask) {
    if (is_grad_enabled()) {
        throw std::logic_error(
            "TransformerDecoderBlock::forward_cached requires an active NoGradGuard");
    }
    if (has_cross_attention_) {
        throw std::logic_error(
            "TransformerDecoderBlock::forward_cached cannot be called when "
            "has_cross_attention() is true");
    }
    validate_block_input(input, d_model_, "TransformerDecoderBlock::forward_cached");
    const Tensor x_c = input.contiguous();

    Tensor attn_out =
        self_attn_.forward_cached(norm1_->forward(x_c), kv_cache, layer_idx, key_padding_mask);
    if (resid_dropout_p_ > 0.0f) {
        attn_out = resid_drop1_.forward(attn_out);
    }
    detail::add_tensor_in_place(attn_out, x_c);

    Tensor ffn_out = ffn_->forward(norm2_->forward(attn_out));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    detail::add_tensor_in_place(ffn_out, attn_out);
    return ffn_out;
}

Tensor TransformerDecoderBlock::backward(const Tensor& grad_output) {
    if (cached_mode_ != CachedMode::DecoderOnly || cached_shape_.empty()) {
        throw std::logic_error(
            "TransformerDecoderBlock::backward called before a grad-enabled forward() call");
    }
    if (grad_output.shape() != cached_shape_) {
        throw std::invalid_argument(
            "TransformerDecoderBlock::backward grad_output shape does not match cached shape");
    }

    const Tensor dy = grad_output.contiguous();
    const Tensor d_ffn_out = (resid_dropout_p_ > 0.0f) ? resid_drop2_.backward(dy) : dy;
    Tensor d_h = norm2_->backward(ffn_->backward(d_ffn_out));
    detail::add_tensor_in_place(d_h, dy);

    const Tensor d_attn_out = (resid_dropout_p_ > 0.0f) ? resid_drop1_.backward(d_h) : d_h;
    Tensor d_x = norm1_->backward(self_attn_.backward(d_attn_out));
    detail::add_tensor_in_place(d_x, d_h);
    return d_x;
}

TransformerDecoderBackward TransformerDecoderBlock::backward_cross(const Tensor& grad_output) {
    if (cached_mode_ != CachedMode::Cross || cached_shape_.empty()) {
        throw std::logic_error(
            "TransformerDecoderBlock::backward_cross called before a grad-enabled "
            "forward_cross() call");
    }
    if (grad_output.shape() != cached_shape_) {
        throw std::invalid_argument(
            "TransformerDecoderBlock::backward_cross grad_output shape does not match "
            "cached shape");
    }

    const Tensor dy = grad_output.contiguous();
    const Tensor d_ffn_out = (resid_dropout_p_ > 0.0f) ? resid_drop2_.backward(dy) : dy;
    Tensor d_h2 = norm2_->backward(ffn_->backward(d_ffn_out));
    detail::add_tensor_in_place(d_h2, dy);

    const Tensor d_cross_out = (resid_dropout_p_ > 0.0f) ? resid_drop_cross_->backward(d_h2) : d_h2;
    MHACrossBackward cross_grads = cross_attn_->backward_cross(d_cross_out);
    Tensor d_h1 = cross_norm_->backward(cross_grads.grad_query);
    detail::add_tensor_in_place(d_h1, d_h2);

    Tensor grad_memory = cross_grads.grad_key.contiguous();
    detail::add_tensor_in_place(grad_memory, cross_grads.grad_value.contiguous());

    const Tensor d_self_out = (resid_dropout_p_ > 0.0f) ? resid_drop1_.backward(d_h1) : d_h1;
    Tensor grad_input = norm1_->backward(self_attn_.backward(d_self_out));
    detail::add_tensor_in_place(grad_input, d_h1);

    return TransformerDecoderBackward{.grad_input = std::move(grad_input),
                                      .grad_memory = std::move(grad_memory)};
}

std::vector<Parameter*> TransformerDecoderBlock::parameters() {
    std::vector<Parameter*> params;
    append_params(params, norm1_->parameters());
    append_params(params, self_attn_.parameters());
    if (cross_norm_ != nullptr) {
        append_params(params, cross_norm_->parameters());
    }
    if (cross_attn_ != nullptr) {
        append_params(params, cross_attn_->parameters());
    }
    append_params(params, norm2_->parameters());
    append_params(params, ffn_->parameters());
    return collect_unique_parameters(params);
}

std::vector<NamedParameter> TransformerDecoderBlock::named_parameters() {
    std::vector<NamedParameter> params;
    detail::append_prefixed_params(params, norm1_->named_parameters(), "norm1.");
    detail::append_prefixed_params(params, self_attn_.named_parameters(), "self_attn.");
    if (cross_norm_ != nullptr) {
        detail::append_prefixed_params(params, cross_norm_->named_parameters(), "cross_norm.");
    }
    if (cross_attn_ != nullptr) {
        detail::append_prefixed_params(params, cross_attn_->named_parameters(), "cross_attn.");
    }
    detail::append_prefixed_params(params, norm2_->named_parameters(), "norm2.");
    detail::append_prefixed_params(params, ffn_->named_parameters(), "ffn.");
    return collect_unique_named_parameters(params);
}

void TransformerDecoderBlock::set_training(bool training) {
    Module::set_training(training);
    norm1_->set_training(training);
    self_attn_.set_training(training);
    resid_drop1_.set_training(training);
    if (cross_norm_ != nullptr) {
        cross_norm_->set_training(training);
    }
    if (cross_attn_ != nullptr) {
        cross_attn_->set_training(training);
    }
    if (resid_drop_cross_ != nullptr) {
        resid_drop_cross_->set_training(training);
    }
    norm2_->set_training(training);
    ffn_->set_training(training);
    resid_drop2_.set_training(training);
}

Eigen::Index TransformerDecoderBlock::d_model() const noexcept {
    return d_model_;
}

Eigen::Index TransformerDecoderBlock::d_ff() const noexcept {
    return d_ff_;
}

Eigen::Index TransformerDecoderBlock::n_heads() const noexcept {
    return self_attn_.n_heads();
}

Eigen::Index TransformerDecoderBlock::n_kv_heads() const noexcept {
    return self_attn_.n_kv_heads();
}

bool TransformerDecoderBlock::has_cross_attention() const noexcept {
    return has_cross_attention_;
}

NormType TransformerDecoderBlock::norm_type() const noexcept {
    return norm_type_;
}

FFNType TransformerDecoderBlock::ffn_type() const noexcept {
    return ffn_type_;
}

bool TransformerDecoderBlock::has_rope() const noexcept {
    return self_attn_.has_rope();
}

}  // namespace ai
