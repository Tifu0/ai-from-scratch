/**
 * @file transformer_model.cpp
 * @brief Implementation of Stage 4 Encoder-Decoder and Decoder-Only Transformer models.
 */

#include "transformer_model.hpp"

#include "ai/embedding.hpp"
#include "ai/init.hpp"
#include "ai/linear.hpp"
#include "ai/normalization.hpp"
#include "ai/positional.hpp"
#include "ai/regularization.hpp"
#include "seed_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ai::transformer {
namespace {

constexpr float kLayerNormEps = 1e-5f;
constexpr float kRMSNormEps = 1e-6f;
constexpr float kDefaultRopeBase = 10000.0f;

[[nodiscard]] bool is_valid_arch(TransformerArch arch) noexcept {
    return arch == TransformerArch::EncoderDecoder || arch == TransformerArch::DecoderOnly;
}

[[nodiscard]] bool is_valid_pos(PositionalType pos) noexcept {
    return pos == PositionalType::Sinusoidal || pos == PositionalType::RoPE;
}

[[nodiscard]] bool is_valid_norm(ai::NormType norm) noexcept {
    return norm == ai::NormType::LayerNorm || norm == ai::NormType::RMSNorm;
}

[[nodiscard]] bool is_valid_ffn(ai::FFNType ffn) noexcept {
    return ffn == ai::FFNType::GELU || ffn == ai::FFNType::SwiGLU;
}

[[nodiscard]] bool ends_with(const std::string& text, const std::string& suffix) noexcept {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

[[nodiscard]] TransformerConfig resolve_config(const TransformerConfig& raw) {
    validate_config(raw);
    TransformerConfig resolved = raw;
    if (resolved.arch == TransformerArch::DecoderOnly && resolved.tgt_vocab_size == 0) {
        resolved.tgt_vocab_size = resolved.src_vocab_size;
    }
    if (resolved.n_kv_heads == 0) {
        resolved.n_kv_heads = resolved.n_heads;
    }
    return resolved;
}

[[nodiscard]] float norm_eps_for(ai::NormType norm_type) noexcept {
    return (norm_type == ai::NormType::LayerNorm) ? kLayerNormEps : kRMSNormEps;
}

[[nodiscard]] std::unique_ptr<ai::Module> make_norm(ai::NormType norm_type, Eigen::Index d_model) {
    if (norm_type == ai::NormType::LayerNorm) {
        return std::make_unique<ai::LayerNorm>(d_model, kLayerNormEps, true);
    }
    return std::make_unique<ai::RMSNorm>(d_model, kRMSNormEps, true);
}

[[nodiscard]] ai::TransformerBlockConfig make_block_config(const TransformerConfig& cfg,
                                                           bool has_cross_attention,
                                                           std::uint32_t seed) noexcept {
    ai::TransformerBlockConfig block;
    block.d_model = cfg.d_model;
    block.n_heads = cfg.n_heads;
    block.n_kv_heads = cfg.n_kv_heads;
    block.d_ff = cfg.d_ff;
    block.norm_type = cfg.norm_type;
    block.ffn_type = cfg.ffn_type;
    block.gelu_approx = ai::GeluApproximation::Exact;
    block.norm_eps = norm_eps_for(cfg.norm_type);
    block.attn_dropout = cfg.dropout;
    block.ffn_dropout = cfg.dropout;
    block.resid_dropout = cfg.dropout;
    block.use_bias = false;
    block.use_rope = (cfg.pos_type == PositionalType::RoPE);
    block.rope_max_seq_len = block.use_rope ? cfg.max_seq_len : Eigen::Index{0};
    block.rope_base = kDefaultRopeBase;
    block.has_cross_attention = has_cross_attention;
    block.seed = seed;
    return block;
}

void scale_tensor_inplace(ai::Tensor& tensor, float scale) {
    if (scale == 1.0f || tensor.empty()) {
        return;
    }
    Eigen::Map<Eigen::ArrayXf> map(tensor.data(), static_cast<Eigen::Index>(tensor.numel()));
    map *= scale;
}

void add_tensor_inplace(ai::Tensor& dst, const ai::Tensor& src) {
    ai::Tensor src_contig;
    const ai::Tensor* src_ptr = &src;
    if (!src.is_contiguous()) {
        src_contig = src.contiguous();
        src_ptr = &src_contig;
    }
    Eigen::Map<Eigen::ArrayXf> dst_map(dst.data(), static_cast<Eigen::Index>(dst.numel()));
    Eigen::Map<const Eigen::ArrayXf> src_map(src_ptr->data(),
                                             static_cast<Eigen::Index>(src_ptr->numel()));
    dst_map += src_map;
}

void validate_token_and_mask(const ai::IntTensor& ids,
                             const std::optional<ai::IntTensor>& mask,
                             Eigen::Index vocab_size,
                             Eigen::Index max_seq_len,
                             std::size_t position_offset,
                             const char* label) {
    if (ids.rank() != 2 || ids.empty()) {
        throw std::invalid_argument(std::string(label) +
                                    " requires non-empty rank-2 token IDs of shape (B, T)");
    }
    const std::size_t max_len = static_cast<std::size_t>(max_seq_len);
    const std::size_t seq_len = ids.dim(1);
    if (position_offset > max_len || seq_len > max_len - position_offset) {
        throw std::out_of_range(std::string(label) +
                                " sequence length plus offset exceeds "
                                "max_seq_len");
    }
    if (mask.has_value()) {
        if (mask->shape() != ids.shape()) {
            throw std::invalid_argument(std::string(label) +
                                        " padding mask shape must match token IDs shape");
        }
        ai::IntTensor mask_contig;
        const ai::IntTensor* mask_ptr = &(*mask);
        if (!mask->is_contiguous()) {
            mask_contig = mask->contiguous();
            mask_ptr = &mask_contig;
        }
        const std::int32_t* mp = mask_ptr->data();
        for (std::size_t i = 0; i < mask_ptr->numel(); ++i) {
            if (mp[i] != 0 && mp[i] != 1) {
                throw std::invalid_argument(std::string(label) +
                                            " padding mask entries must be strictly 0 or 1");
            }
        }
    }
    ai::IntTensor ids_contig;
    const ai::IntTensor* ids_ptr = &ids;
    if (!ids.is_contiguous()) {
        ids_contig = ids.contiguous();
        ids_ptr = &ids_contig;
    }
    const std::int32_t* ip = ids_ptr->data();
    const auto v_max = static_cast<std::int32_t>(vocab_size);
    for (std::size_t i = 0; i < ids_ptr->numel(); ++i) {
        if (ip[i] < 0 || ip[i] >= v_max) {
            throw std::invalid_argument(std::string(label) +
                                        " token ID out of range [0, vocab_size - 1]");
        }
    }
}

void validate_special_token(std::int32_t tok, Eigen::Index vocab_size, const char* name) {
    if (tok < 0 || static_cast<Eigen::Index>(tok) >= vocab_size) {
        throw std::invalid_argument(std::string(name) + " out of range [0, vocab_size - 1]");
    }
}

void append_prefixed(std::vector<ai::NamedParameter>& out,
                     const std::string& prefix,
                     const std::vector<ai::NamedParameter>& items) {
    for (const auto& [name, ptr] : items) {
        out.emplace_back(prefix + name, ptr);
    }
}

void append_ptrs(std::vector<ai::Parameter*>& out, const std::vector<ai::Parameter*>& items) {
    out.insert(out.end(), items.begin(), items.end());
}

[[nodiscard]] std::int32_t argmax_row(const float* row, std::size_t width) noexcept {
    std::size_t best_idx = 0;
    float best_val = row[0];
    for (std::size_t i = 1; i < width; ++i) {
        if (row[i] > best_val) {
            best_val = row[i];
            best_idx = i;
        }
    }
    return static_cast<std::int32_t>(best_idx);
}

}  // namespace

std::string_view to_string(TransformerArch arch) noexcept {
    switch (arch) {
        case TransformerArch::EncoderDecoder:
            return "encoder_decoder";
        case TransformerArch::DecoderOnly:
            return "decoder_only";
    }
    return "unknown";
}

std::string_view to_string(PositionalType pos) noexcept {
    switch (pos) {
        case PositionalType::Sinusoidal:
            return "sinusoidal";
        case PositionalType::RoPE:
            return "rope";
    }
    return "unknown";
}

std::string_view to_string(ai::NormType norm) noexcept {
    switch (norm) {
        case ai::NormType::LayerNorm:
            return "layernorm";
        case ai::NormType::RMSNorm:
            return "rmsnorm";
    }
    return "unknown";
}

std::string_view to_string(ai::FFNType ffn) noexcept {
    switch (ffn) {
        case ai::FFNType::GELU:
            return "gelu";
        case ai::FFNType::SwiGLU:
            return "swiglu";
    }
    return "unknown";
}

void validate_config(const TransformerConfig& config) {
    if (!is_valid_arch(config.arch)) {
        throw std::invalid_argument("Invalid TransformerArch enumerator");
    }
    if (!is_valid_norm(config.norm_type)) {
        throw std::invalid_argument("Invalid NormType enumerator");
    }
    if (!is_valid_pos(config.pos_type)) {
        throw std::invalid_argument("Invalid PositionalType enumerator");
    }
    if (!is_valid_ffn(config.ffn_type)) {
        throw std::invalid_argument("Invalid FFNType enumerator");
    }
    if (config.src_vocab_size <= 0) {
        throw std::invalid_argument("TransformerConfig::src_vocab_size must be > 0");
    }
    if (config.arch == TransformerArch::DecoderOnly) {
        if (config.tgt_vocab_size != 0 && config.tgt_vocab_size != config.src_vocab_size) {
            throw std::invalid_argument(
                "DecoderOnly requires tgt_vocab_size == 0 or tgt_vocab_size == src_vocab_size");
        }
    } else if (config.tgt_vocab_size <= 0) {
        throw std::invalid_argument(
            "EncoderDecoder requires TransformerConfig::tgt_vocab_size > 0");
    }
    if (config.d_model <= 0) {
        throw std::invalid_argument("TransformerConfig::d_model must be > 0");
    }
    if (config.n_layers == 0) {
        throw std::invalid_argument("TransformerConfig::n_layers must be > 0");
    }
    if (config.n_heads <= 0) {
        throw std::invalid_argument("TransformerConfig::n_heads must be > 0");
    }
    if (config.d_ff <= 0) {
        throw std::invalid_argument("TransformerConfig::d_ff must be > 0");
    }
    if (config.max_seq_len <= 0) {
        throw std::invalid_argument("TransformerConfig::max_seq_len must be > 0");
    }
    if (config.n_kv_heads < 0) {
        throw std::invalid_argument("TransformerConfig::n_kv_heads must be >= 0");
    }
    if (config.d_model % config.n_heads != 0) {
        throw std::invalid_argument("TransformerConfig requires d_model % n_heads == 0");
    }
    const Eigen::Index kv_heads = (config.n_kv_heads == 0) ? config.n_heads : config.n_kv_heads;
    if (config.n_heads % kv_heads != 0) {
        throw std::invalid_argument("TransformerConfig requires n_heads % n_kv_heads == 0");
    }
    const Eigen::Index head_dim = config.d_model / config.n_heads;
    if (config.pos_type == PositionalType::RoPE && (head_dim % 2 != 0)) {
        throw std::invalid_argument("RoPE requires even head_dim (d_model / n_heads)");
    }
    if (!std::isfinite(config.dropout) || config.dropout < 0.0f || config.dropout >= 1.0f) {
        throw std::invalid_argument("TransformerConfig::dropout must be finite and in [0.0, 1.0)");
    }
}

std::vector<ai::ParamGroup> build_param_groups(ai::Module& model, float weight_decay) {
    if (!std::isfinite(weight_decay) || weight_decay < 0.0f) {
        throw std::invalid_argument("build_param_groups weight_decay must be finite and >= 0.0");
    }
    const std::vector<ai::NamedParameter> named =
        ai::collect_unique_named_parameters(model.named_parameters());

    std::vector<ai::Parameter*> decay_params;
    std::vector<ai::Parameter*> no_decay_params;
    decay_params.reserve(named.size());
    no_decay_params.reserve(named.size());

    for (const auto& [name, ptr] : named) {
        const bool is_bias = (name == "bias") || ends_with(name, ".bias");
        const bool is_1d = (ptr->data.rank() == 1);
        if (is_bias || is_1d) {
            no_decay_params.push_back(ptr);
        } else {
            decay_params.push_back(ptr);
        }
    }

    std::vector<ai::ParamGroup> groups;
    if (!decay_params.empty()) {
        groups.push_back(ai::ParamGroup{std::move(decay_params), std::nullopt, weight_decay});
    }
    if (!no_decay_params.empty()) {
        groups.push_back(ai::ParamGroup{std::move(no_decay_params), std::nullopt, 0.0f});
    }
    return groups;
}

std::size_t count_parameters(ai::Module& model) {
    std::size_t total = 0;
    for (const ai::Parameter* ptr : model.parameters()) {
        if (ptr != nullptr) {
            total += ptr->data.numel();
        }
    }
    return total;
}

struct EncoderDecoderTransformer::Impl {
    TransformerConfig cfg;
    float emb_scale;
    ai::Embedding src_embedding;
    ai::Embedding tgt_embedding;
    std::unique_ptr<ai::SinusoidalPositionalEncoding> src_pos_enc;
    std::unique_ptr<ai::SinusoidalPositionalEncoding> tgt_pos_enc;
    ai::Dropout src_emb_drop;
    ai::Dropout tgt_emb_drop;
    std::vector<std::unique_ptr<ai::TransformerEncoderBlock>> encoder_blocks;
    std::unique_ptr<ai::Module> encoder_norm;
    std::vector<std::unique_ptr<ai::TransformerDecoderBlock>> decoder_blocks;
    std::unique_ptr<ai::Module> decoder_norm;
    ai::Linear lm_head;
    bool has_cache{false};
    ai::TensorShape cached_logits_shape;

    explicit Impl(const TransformerConfig& c)
        : cfg(c),
          emb_scale((c.pos_type == PositionalType::Sinusoidal)
                        ? static_cast<float>(std::sqrt(static_cast<double>(c.d_model)))
                        : 1.0f),
          src_embedding(
              c.src_vocab_size, c.d_model, ai::models::derive_seed(c.seed, 0U), ai::kPadTokenId),
          tgt_embedding(
              c.tgt_vocab_size, c.d_model, ai::models::derive_seed(c.seed, 1U), ai::kPadTokenId),
          src_pos_enc(
              (c.pos_type == PositionalType::Sinusoidal)
                  ? std::make_unique<ai::SinusoidalPositionalEncoding>(c.d_model, c.max_seq_len)
                  : nullptr),
          tgt_pos_enc(
              (c.pos_type == PositionalType::Sinusoidal)
                  ? std::make_unique<ai::SinusoidalPositionalEncoding>(c.d_model, c.max_seq_len)
                  : nullptr),
          src_emb_drop(c.dropout, ai::models::derive_seed(c.seed, 2U)),
          tgt_emb_drop(c.dropout, ai::models::derive_seed(c.seed, 3U)),
          encoder_norm(make_norm(c.norm_type, c.d_model)),
          decoder_norm(make_norm(c.norm_type, c.d_model)),
          lm_head(c.d_model,
                  c.tgt_vocab_size,
                  ai::InitStrategy::Xavier,
                  ai::models::derive_seed(c.seed, 4U),
                  false) {
        encoder_blocks.reserve(c.n_layers);
        decoder_blocks.reserve(c.n_layers);
        std::uint32_t seed_idx = 5U;
        for (std::size_t i = 0; i < c.n_layers; ++i) {
            encoder_blocks.push_back(std::make_unique<ai::TransformerEncoderBlock>(
                make_block_config(c, false, ai::models::derive_seed(c.seed, seed_idx++))));
        }
        for (std::size_t i = 0; i < c.n_layers; ++i) {
            decoder_blocks.push_back(std::make_unique<ai::TransformerDecoderBlock>(
                make_block_config(c, true, ai::models::derive_seed(c.seed, seed_idx++))));
        }
    }

    ai::Tensor encode(const ai::IntTensor& src_ids,
                      const std::optional<ai::IntTensor>& src_padding_mask) {
        ai::Tensor h = src_embedding.forward(src_ids);
        scale_tensor_inplace(h, emb_scale);
        if (src_pos_enc != nullptr) {
            h = src_pos_enc->forward(h);
        }
        if (cfg.dropout > 0.0f) {
            h = src_emb_drop.forward(h);
        }
        for (auto& block : encoder_blocks) {
            h = block->forward(h, src_padding_mask, 0U);
        }
        return encoder_norm->forward(h);
    }

    ai::Tensor decode(const ai::IntTensor& dec_inputs,
                      const ai::Tensor& memory,
                      const std::optional<ai::IntTensor>& dec_padding_mask,
                      const std::optional<ai::IntTensor>& src_padding_mask) {
        ai::Tensor h = tgt_embedding.forward(dec_inputs);
        scale_tensor_inplace(h, emb_scale);
        if (tgt_pos_enc != nullptr) {
            h = tgt_pos_enc->forward(h);
        }
        if (cfg.dropout > 0.0f) {
            h = tgt_emb_drop.forward(h);
        }
        for (auto& block : decoder_blocks) {
            h = block->forward_cross(h, memory, dec_padding_mask, src_padding_mask, 0U);
        }
        h = decoder_norm->forward(h);
        return lm_head.forward(h);
    }
};

EncoderDecoderTransformer::EncoderDecoderTransformer(const TransformerConfig& config)
    : impl_(nullptr) {
    const TransformerConfig resolved = resolve_config(config);
    if (resolved.arch != TransformerArch::EncoderDecoder) {
        throw std::invalid_argument(
            "EncoderDecoderTransformer requires config.arch == TransformerArch::EncoderDecoder");
    }
    impl_ = std::make_unique<Impl>(resolved);
}

EncoderDecoderTransformer::~EncoderDecoderTransformer() = default;

ai::Tensor EncoderDecoderTransformer::forward_seq2seq(
    const ai::IntTensor& src_ids,
    const std::optional<ai::IntTensor>& src_padding_mask,
    const ai::IntTensor& dec_inputs,
    const std::optional<ai::IntTensor>& dec_padding_mask) {
    validate_token_and_mask(src_ids,
                            src_padding_mask,
                            impl_->cfg.src_vocab_size,
                            impl_->cfg.max_seq_len,
                            0U,
                            "EncoderDecoderTransformer src_ids");
    validate_token_and_mask(dec_inputs,
                            dec_padding_mask,
                            impl_->cfg.tgt_vocab_size,
                            impl_->cfg.max_seq_len,
                            0U,
                            "EncoderDecoderTransformer dec_inputs");
    if (src_ids.dim(0) != dec_inputs.dim(0)) {
        throw std::invalid_argument(
            "EncoderDecoderTransformer requires matching batch size between src_ids and "
            "dec_inputs");
    }

    const ai::Tensor memory = impl_->encode(src_ids, src_padding_mask);
    ai::Tensor logits = impl_->decode(dec_inputs, memory, dec_padding_mask, src_padding_mask);
    if (ai::is_grad_enabled()) {
        impl_->has_cache = true;
        impl_->cached_logits_shape = logits.shape();
    }
    return logits;
}

void EncoderDecoderTransformer::backward_seq2seq(const ai::Tensor& grad_logits) {
    if (!impl_->has_cache) {
        throw std::logic_error(
            "EncoderDecoderTransformer::backward_seq2seq called before grad-enabled forward");
    }
    if (!ai::is_grad_enabled()) {
        throw std::logic_error(
            "EncoderDecoderTransformer::backward_seq2seq cannot run under NoGradGuard");
    }
    if (grad_logits.shape() != impl_->cached_logits_shape) {
        throw std::invalid_argument(
            "EncoderDecoderTransformer::backward_seq2seq grad_logits shape mismatch");
    }

    ai::Tensor d_dec = impl_->lm_head.backward(grad_logits);
    d_dec = impl_->decoder_norm->backward(d_dec);

    ai::Tensor d_memory;
    for (std::size_t idx = impl_->decoder_blocks.size(); idx > 0; --idx) {
        ai::TransformerDecoderBackward bk = impl_->decoder_blocks[idx - 1]->backward_cross(d_dec);
        d_dec = std::move(bk.grad_input);
        if (idx == impl_->decoder_blocks.size()) {
            d_memory = std::move(bk.grad_memory);
        } else {
            add_tensor_inplace(d_memory, bk.grad_memory);
        }
    }

    if (impl_->cfg.dropout > 0.0f) {
        d_dec = impl_->tgt_emb_drop.backward(d_dec);
    }
    if (impl_->tgt_pos_enc != nullptr) {
        d_dec = impl_->tgt_pos_enc->backward(d_dec);
    }
    scale_tensor_inplace(d_dec, impl_->emb_scale);
    impl_->tgt_embedding.backward(d_dec);

    ai::Tensor d_enc = impl_->encoder_norm->backward(d_memory);
    for (std::size_t idx = impl_->encoder_blocks.size(); idx > 0; --idx) {
        d_enc = impl_->encoder_blocks[idx - 1]->backward(d_enc);
    }
    if (impl_->cfg.dropout > 0.0f) {
        d_enc = impl_->src_emb_drop.backward(d_enc);
    }
    if (impl_->src_pos_enc != nullptr) {
        d_enc = impl_->src_pos_enc->backward(d_enc);
    }
    scale_tensor_inplace(d_enc, impl_->emb_scale);
    impl_->src_embedding.backward(d_enc);
}

std::vector<std::vector<std::int32_t>> EncoderDecoderTransformer::decode_greedy(
    const ai::IntTensor& src_ids,
    const std::optional<ai::IntTensor>& src_padding_mask,
    std::size_t max_len,
    std::int32_t bos_id,
    std::int32_t eos_id) {
    validate_token_and_mask(src_ids,
                            src_padding_mask,
                            impl_->cfg.src_vocab_size,
                            impl_->cfg.max_seq_len,
                            0U,
                            "EncoderDecoderTransformer::decode_greedy src_ids");
    validate_special_token(bos_id, impl_->cfg.tgt_vocab_size, "bos_id");
    validate_special_token(eos_id, impl_->cfg.tgt_vocab_size, "eos_id");
    if (max_len > static_cast<std::size_t>(impl_->cfg.max_seq_len)) {
        throw std::out_of_range(
            "EncoderDecoderTransformer::decode_greedy max_len exceeds max_seq_len");
    }

    const std::size_t batch_size = src_ids.dim(0);
    std::vector<std::vector<std::int32_t>> outputs(batch_size);
    if (max_len == 0U) {
        return outputs;
    }

    ai::TrainingModeGuard mode_guard(*this, false);
    ai::NoGradGuard no_grad;

    const ai::Tensor memory = impl_->encode(src_ids, src_padding_mask);
    ai::IntTensor dec_seq(ai::TensorShape({batch_size, 1U}));
    std::fill_n(dec_seq.data(), batch_size, bos_id);
    std::vector<bool> finished(batch_size, false);
    const std::size_t vocab_size = static_cast<std::size_t>(impl_->cfg.tgt_vocab_size);
    std::vector<std::int32_t> step_tokens(batch_size, eos_id);

    for (std::size_t step = 0; step < max_len; ++step) {
        const ai::Tensor logits = impl_->decode(dec_seq, memory, std::nullopt, src_padding_mask);
        const std::size_t cur_len = step + 1U;
        const float* base = logits.data();
        bool all_finished = true;

        for (std::size_t b = 0; b < batch_size; ++b) {
            if (finished[b]) {
                step_tokens[b] = eos_id;
                continue;
            }
            const float* row = base + ((b * cur_len + step) * vocab_size);
            const std::int32_t next_id = argmax_row(row, vocab_size);
            step_tokens[b] = next_id;
            if (next_id == eos_id) {
                finished[b] = true;
            } else {
                if (next_id != bos_id) {
                    outputs[b].push_back(next_id);
                }
                all_finished = false;
            }
        }
        if (all_finished || step + 1U == max_len) {
            break;
        }

        ai::IntTensor next_seq(ai::TensorShape({batch_size, cur_len + 1U}));
        const std::int32_t* src_ptr = dec_seq.data();
        std::int32_t* dst_ptr = next_seq.data();
        for (std::size_t b = 0; b < batch_size; ++b) {
            std::int32_t* dst_row = dst_ptr + b * (cur_len + 1U);
            std::memcpy(dst_row, src_ptr + b * cur_len, cur_len * sizeof(std::int32_t));
            dst_row[cur_len] = step_tokens[b];
        }
        dec_seq = std::move(next_seq);
    }

    return outputs;
}

ai::Tensor EncoderDecoderTransformer::forward(const ai::Tensor&) {
    throw std::logic_error(
        "EncoderDecoderTransformer::forward is unsupported; call forward_seq2seq()");
}

ai::Tensor EncoderDecoderTransformer::backward(const ai::Tensor&) {
    throw std::logic_error(
        "EncoderDecoderTransformer::backward is unsupported; call backward_seq2seq()");
}

std::vector<ai::Parameter*> EncoderDecoderTransformer::parameters() {
    std::vector<ai::Parameter*> raw;
    append_ptrs(raw, impl_->src_embedding.parameters());
    append_ptrs(raw, impl_->tgt_embedding.parameters());
    for (auto& block : impl_->encoder_blocks) {
        append_ptrs(raw, block->parameters());
    }
    append_ptrs(raw, impl_->encoder_norm->parameters());
    for (auto& block : impl_->decoder_blocks) {
        append_ptrs(raw, block->parameters());
    }
    append_ptrs(raw, impl_->decoder_norm->parameters());
    append_ptrs(raw, impl_->lm_head.parameters());
    return ai::collect_unique_parameters(raw);
}

std::vector<ai::NamedParameter> EncoderDecoderTransformer::named_parameters() {
    std::vector<ai::NamedParameter> raw;
    append_prefixed(raw, "src_embedding.", impl_->src_embedding.named_parameters());
    append_prefixed(raw, "tgt_embedding.", impl_->tgt_embedding.named_parameters());
    for (std::size_t i = 0; i < impl_->encoder_blocks.size(); ++i) {
        append_prefixed(raw,
                        "encoder." + std::to_string(i) + ".",
                        impl_->encoder_blocks[i]->named_parameters());
    }
    append_prefixed(raw, "encoder_norm.", impl_->encoder_norm->named_parameters());
    for (std::size_t i = 0; i < impl_->decoder_blocks.size(); ++i) {
        append_prefixed(raw,
                        "decoder." + std::to_string(i) + ".",
                        impl_->decoder_blocks[i]->named_parameters());
    }
    append_prefixed(raw, "decoder_norm.", impl_->decoder_norm->named_parameters());
    append_prefixed(raw, "lm_head.", impl_->lm_head.named_parameters());
    return ai::collect_unique_named_parameters(raw);
}

void EncoderDecoderTransformer::set_training(bool training) {
    ai::Module::set_training(training);
    impl_->src_emb_drop.set_training(training);
    impl_->tgt_emb_drop.set_training(training);
    for (auto& block : impl_->encoder_blocks) {
        block->set_training(training);
    }
    impl_->encoder_norm->set_training(training);
    for (auto& block : impl_->decoder_blocks) {
        block->set_training(training);
    }
    impl_->decoder_norm->set_training(training);
    impl_->lm_head.set_training(training);
}

const TransformerConfig& EncoderDecoderTransformer::config() const noexcept {
    return impl_->cfg;
}

struct DecoderOnlyTransformer::Impl {
    TransformerConfig cfg;
    float emb_scale;
    ai::Embedding embedding;
    std::unique_ptr<ai::SinusoidalPositionalEncoding> pos_enc;
    ai::Dropout emb_drop;
    std::vector<std::unique_ptr<ai::TransformerDecoderBlock>> blocks;
    std::unique_ptr<ai::Module> final_norm;
    ai::Linear lm_head;
    bool has_cache{false};
    ai::TensorShape cached_logits_shape;

    explicit Impl(const TransformerConfig& c)
        : cfg(c),
          emb_scale((c.pos_type == PositionalType::Sinusoidal)
                        ? static_cast<float>(std::sqrt(static_cast<double>(c.d_model)))
                        : 1.0f),
          embedding(
              c.src_vocab_size, c.d_model, ai::models::derive_seed(c.seed, 0U), ai::kPadTokenId),
          pos_enc((c.pos_type == PositionalType::Sinusoidal)
                      ? std::make_unique<ai::SinusoidalPositionalEncoding>(c.d_model, c.max_seq_len)
                      : nullptr),
          emb_drop(c.dropout, ai::models::derive_seed(c.seed, 1U)),
          final_norm(make_norm(c.norm_type, c.d_model)),
          lm_head(c.d_model,
                  c.src_vocab_size,
                  ai::InitStrategy::Xavier,
                  ai::models::derive_seed(c.seed, 2U),
                  false) {
        blocks.reserve(c.n_layers);
        for (std::size_t i = 0; i < c.n_layers; ++i) {
            blocks.push_back(std::make_unique<ai::TransformerDecoderBlock>(make_block_config(
                c, false, ai::models::derive_seed(c.seed, static_cast<std::uint32_t>(3U + i)))));
        }
    }
};

DecoderOnlyTransformer::DecoderOnlyTransformer(const TransformerConfig& config) : impl_(nullptr) {
    const TransformerConfig resolved = resolve_config(config);
    if (resolved.arch != TransformerArch::DecoderOnly) {
        throw std::invalid_argument(
            "DecoderOnlyTransformer requires config.arch == TransformerArch::DecoderOnly");
    }
    impl_ = std::make_unique<Impl>(resolved);
}

DecoderOnlyTransformer::~DecoderOnlyTransformer() = default;

ai::Tensor DecoderOnlyTransformer::forward_tokens(const ai::IntTensor& token_ids,
                                                  const std::optional<ai::IntTensor>& padding_mask,
                                                  std::size_t position_offset) {
    validate_token_and_mask(token_ids,
                            padding_mask,
                            impl_->cfg.src_vocab_size,
                            impl_->cfg.max_seq_len,
                            position_offset,
                            "DecoderOnlyTransformer token_ids");

    ai::Tensor h = impl_->embedding.forward(token_ids);
    scale_tensor_inplace(h, impl_->emb_scale);
    if (impl_->pos_enc != nullptr) {
        h = impl_->pos_enc->forward(h, position_offset);
    }
    if (impl_->cfg.dropout > 0.0f) {
        h = impl_->emb_drop.forward(h);
    }
    for (auto& block : impl_->blocks) {
        h = block->forward(h, padding_mask, position_offset);
    }
    h = impl_->final_norm->forward(h);
    ai::Tensor logits = impl_->lm_head.forward(h);
    if (ai::is_grad_enabled()) {
        impl_->has_cache = true;
        impl_->cached_logits_shape = logits.shape();
    }
    return logits;
}

void DecoderOnlyTransformer::backward_tokens(const ai::Tensor& grad_logits) {
    if (!impl_->has_cache) {
        throw std::logic_error(
            "DecoderOnlyTransformer::backward_tokens called before grad-enabled forward");
    }
    if (!ai::is_grad_enabled()) {
        throw std::logic_error(
            "DecoderOnlyTransformer::backward_tokens cannot run under NoGradGuard");
    }
    if (grad_logits.shape() != impl_->cached_logits_shape) {
        throw std::invalid_argument(
            "DecoderOnlyTransformer::backward_tokens grad_logits shape mismatch");
    }

    ai::Tensor d_h = impl_->lm_head.backward(grad_logits);
    d_h = impl_->final_norm->backward(d_h);
    for (std::size_t idx = impl_->blocks.size(); idx > 0; --idx) {
        d_h = impl_->blocks[idx - 1]->backward(d_h);
    }
    if (impl_->cfg.dropout > 0.0f) {
        d_h = impl_->emb_drop.backward(d_h);
    }
    if (impl_->pos_enc != nullptr) {
        d_h = impl_->pos_enc->backward(d_h);
    }
    scale_tensor_inplace(d_h, impl_->emb_scale);
    impl_->embedding.backward(d_h);
}

std::vector<std::vector<std::int32_t>> DecoderOnlyTransformer::decode_greedy(
    const std::vector<std::vector<std::int32_t>>& prompts,
    std::size_t max_new_tokens,
    std::int32_t eos_id) {
    validate_special_token(eos_id, impl_->cfg.src_vocab_size, "eos_id");
    std::vector<std::vector<std::int32_t>> outputs(prompts.size());
    if (prompts.empty()) {
        return outputs;
    }

    const auto max_len = static_cast<std::size_t>(impl_->cfg.max_seq_len);
    const auto v_max = static_cast<std::int32_t>(impl_->cfg.src_vocab_size);
    std::map<std::size_t, std::vector<std::size_t>> length_groups;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const auto& p = prompts[i];
        if (p.empty()) {
            throw std::invalid_argument(
                "DecoderOnlyTransformer::decode_greedy requires non-empty prompts");
        }
        for (const std::int32_t tok : p) {
            if (tok < 0 || tok >= v_max) {
                throw std::invalid_argument(
                    "DecoderOnlyTransformer::decode_greedy prompt token out of range");
            }
        }
        if (max_new_tokens > 0U &&
            (p.size() > max_len || (max_new_tokens - 1U) > max_len - p.size())) {
            throw std::out_of_range(
                "DecoderOnlyTransformer::decode_greedy prompt + max_new_tokens exceeds "
                "max_seq_len");
        }
        length_groups[p.size()].push_back(i);
    }

    if (max_new_tokens == 0U) {
        return outputs;
    }

    ai::TrainingModeGuard mode_guard(*this, false);
    ai::NoGradGuard no_grad;
    const auto vocab_size = static_cast<std::size_t>(impl_->cfg.src_vocab_size);

    for (const auto& [prompt_len, indices] : length_groups) {
        const std::size_t group_size = indices.size();
        ai::IntTensor seq(ai::TensorShape({group_size, prompt_len}));
        for (std::size_t g = 0; g < group_size; ++g) {
            std::memcpy(seq.data() + g * prompt_len,
                        prompts[indices[g]].data(),
                        prompt_len * sizeof(std::int32_t));
        }

        std::vector<bool> finished(group_size, false);
        std::vector<std::int32_t> step_tokens(group_size, eos_id);

        for (std::size_t step = 0; step < max_new_tokens; ++step) {
            const std::size_t cur_len = prompt_len + step;
            const ai::Tensor logits = forward_tokens(seq, std::nullopt, 0U);
            const float* base = logits.data();
            bool all_finished = true;

            for (std::size_t g = 0; g < group_size; ++g) {
                if (finished[g]) {
                    step_tokens[g] = eos_id;
                    continue;
                }
                const float* row = base + ((g * cur_len + (cur_len - 1U)) * vocab_size);
                const std::int32_t next_id = argmax_row(row, vocab_size);
                step_tokens[g] = next_id;
                if (next_id == eos_id) {
                    finished[g] = true;
                } else {
                    outputs[indices[g]].push_back(next_id);
                    all_finished = false;
                }
            }
            if (all_finished || step + 1U == max_new_tokens) {
                break;
            }

            ai::IntTensor next_seq(ai::TensorShape({group_size, cur_len + 1U}));
            const std::int32_t* src_ptr = seq.data();
            std::int32_t* dst_ptr = next_seq.data();
            for (std::size_t g = 0; g < group_size; ++g) {
                std::int32_t* dst_row = dst_ptr + g * (cur_len + 1U);
                std::memcpy(dst_row, src_ptr + g * cur_len, cur_len * sizeof(std::int32_t));
                dst_row[cur_len] = step_tokens[g];
            }
            seq = std::move(next_seq);
        }
    }

    return outputs;
}

ai::Tensor DecoderOnlyTransformer::forward(const ai::Tensor&) {
    throw std::logic_error("DecoderOnlyTransformer::forward is unsupported; call forward_tokens()");
}

ai::Tensor DecoderOnlyTransformer::backward(const ai::Tensor&) {
    throw std::logic_error(
        "DecoderOnlyTransformer::backward is unsupported; call backward_tokens()");
}

std::vector<ai::Parameter*> DecoderOnlyTransformer::parameters() {
    std::vector<ai::Parameter*> raw;
    append_ptrs(raw, impl_->embedding.parameters());
    for (auto& block : impl_->blocks) {
        append_ptrs(raw, block->parameters());
    }
    append_ptrs(raw, impl_->final_norm->parameters());
    append_ptrs(raw, impl_->lm_head.parameters());
    return ai::collect_unique_parameters(raw);
}

std::vector<ai::NamedParameter> DecoderOnlyTransformer::named_parameters() {
    std::vector<ai::NamedParameter> raw;
    append_prefixed(raw, "embedding.", impl_->embedding.named_parameters());
    for (std::size_t i = 0; i < impl_->blocks.size(); ++i) {
        append_prefixed(
            raw, "blocks." + std::to_string(i) + ".", impl_->blocks[i]->named_parameters());
    }
    append_prefixed(raw, "final_norm.", impl_->final_norm->named_parameters());
    append_prefixed(raw, "lm_head.", impl_->lm_head.named_parameters());
    return ai::collect_unique_named_parameters(raw);
}

void DecoderOnlyTransformer::set_training(bool training) {
    ai::Module::set_training(training);
    impl_->emb_drop.set_training(training);
    for (auto& block : impl_->blocks) {
        block->set_training(training);
    }
    impl_->final_norm->set_training(training);
    impl_->lm_head.set_training(training);
}

const TransformerConfig& DecoderOnlyTransformer::config() const noexcept {
    return impl_->cfg;
}

}  // namespace ai::transformer
