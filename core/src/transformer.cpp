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

Tensor add_tensors(const Tensor& a, const Tensor& b) {
    const Tensor a_c = a.contiguous();
    const Tensor b_c = b.contiguous();
    Tensor out = Tensor::uninitialized(a_c.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(a_c.numel());
    const Eigen::Map<const Eigen::ArrayXf> a_arr(a_c.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> b_arr(b_c.data(), n);
    Eigen::Map<Eigen::ArrayXf> out_arr(out.data(), n);
    out_arr = a_arr + b_arr;
    return out;
}

}  // namespace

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
    const Tensor g = fc_gate_.forward(input);
    const Tensor s = silu_.forward(g);
    const Tensor u = fc_up_.forward(input);

    Tensor h = Tensor::uninitialized(s.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(s.numel());
    const Eigen::Map<const Eigen::ArrayXf> s_arr(s.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> u_arr(u.data(), n);
    Eigen::Map<Eigen::ArrayXf> h_arr(h.data(), n);
    h_arr = s_arr * u_arr;

    Tensor out = (dropout_p_ > 0.0f) ? fc_down_.forward(dropout_.forward(h)) : fc_down_.forward(h);
    if (is_grad_enabled()) {
        cached_silu_out_.copy_from(s);
        cached_up_out_.copy_from(u);
        cached_shape_ = input.shape();
    }
    return out;
}

Tensor SwiGLU::backward(const Tensor& grad_output) {
    if (cached_shape_.empty() || cached_silu_out_.empty() || cached_up_out_.empty()) {
        throw std::logic_error("SwiGLU::backward called before a grad-enabled forward() call");
    }
    if (grad_output.shape() != cached_shape_) {
        throw std::invalid_argument(
            "SwiGLU::backward grad_output shape does not match cached forward shape");
    }

    Tensor d_hd = fc_down_.backward(grad_output);
    const Tensor d_h =
        (dropout_p_ > 0.0f) ? dropout_.backward(d_hd).contiguous() : d_hd.contiguous();

    const Eigen::Index n = static_cast<Eigen::Index>(d_h.numel());
    Tensor d_s = Tensor::uninitialized(d_h.shape());
    Tensor d_u = Tensor::uninitialized(d_h.shape());

    const Eigen::Map<const Eigen::ArrayXf> dh_arr(d_h.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> s_arr(cached_silu_out_.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> u_arr(cached_up_out_.data(), n);
    Eigen::Map<Eigen::ArrayXf> ds_arr(d_s.data(), n);
    Eigen::Map<Eigen::ArrayXf> du_arr(d_u.data(), n);
    ds_arr = dh_arr * u_arr;
    du_arr = dh_arr * s_arr;

    const Tensor d_g = silu_.backward(d_s);
    Tensor dx_gate = fc_gate_.backward(d_g);
    const Tensor dx_up = fc_up_.backward(d_u);
    detail::add_tensor_in_place(dx_gate, dx_up);
    return dx_gate;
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
    const Tensor h = add_tensors(x_c, attn_out);

    Tensor ffn_out = ffn_->forward(norm2_->forward(h));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    Tensor y = add_tensors(h, ffn_out);
    if (is_grad_enabled()) {
        cached_shape_ = x_c.shape();
    }
    return y;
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
    const Tensor h = add_tensors(x_c, attn_out);

    Tensor ffn_out = ffn_->forward(norm2_->forward(h));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    Tensor y = add_tensors(h, ffn_out);
    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::DecoderOnly;
        cached_shape_ = x_c.shape();
    }
    return y;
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
    const Tensor h1 = add_tensors(x_c, self_out);

    Tensor cross_out =
        cross_attn_->forward_cross(cross_norm_->forward(h1), mem_c, mem_c, memory_padding_mask);
    if (resid_dropout_p_ > 0.0f) {
        cross_out = resid_drop_cross_->forward(cross_out);
    }
    const Tensor h2 = add_tensors(h1, cross_out);

    Tensor ffn_out = ffn_->forward(norm2_->forward(h2));
    if (resid_dropout_p_ > 0.0f) {
        ffn_out = resid_drop2_.forward(ffn_out);
    }
    Tensor y = add_tensors(h2, ffn_out);
    if (is_grad_enabled()) {
        cached_mode_ = CachedMode::Cross;
        cached_shape_ = x_c.shape();
    }
    return y;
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
