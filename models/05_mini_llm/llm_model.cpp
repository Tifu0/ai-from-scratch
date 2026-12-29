/**
 * @file llm_model.cpp
 * @brief Implementation of the Stage 5 weight-tied RoPE decoder-only `MiniLLM`.
 */

#include "llm_model.hpp"

#include "ai/embedding.hpp"
#include "ai/normalization.hpp"
#include "ai/regularization.hpp"
#include "seed_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai::llm {
namespace {

constexpr float kLayerNormEps = 1e-5f;
constexpr float kRMSNormEps = 1e-6f;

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

[[nodiscard]] float norm_eps_for(ai::NormType norm_type) noexcept {
    return (norm_type == ai::NormType::LayerNorm) ? kLayerNormEps : kRMSNormEps;
}

[[nodiscard]] std::unique_ptr<ai::Module> make_norm(ai::NormType norm_type, Eigen::Index d_model) {
    if (norm_type == ai::NormType::LayerNorm) {
        return std::make_unique<ai::LayerNorm>(d_model, kLayerNormEps, true);
    }
    return std::make_unique<ai::RMSNorm>(d_model, kRMSNormEps, true);
}

[[nodiscard]] MiniLLMConfig resolve_config(const MiniLLMConfig& raw) {
    validate_config(raw);
    MiniLLMConfig resolved = raw;
    if (resolved.n_kv_heads == 0) {
        resolved.n_kv_heads = resolved.n_heads;
    }
    if (resolved.d_ff == 0) {
        resolved.d_ff = default_d_ff(resolved.d_model, resolved.ffn_type);
    }
    return resolved;
}

[[nodiscard]] ai::TransformerBlockConfig make_block_config(const MiniLLMConfig& cfg,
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
    block.use_rope = true;
    block.rope_max_seq_len = cfg.max_seq_len;
    block.rope_base = cfg.rope_base;
    block.has_cross_attention = false;
    block.seed = seed;
    return block;
}

void validate_tied_weight(const ai::Parameter* weight,
                          Eigen::Index vocab_size,
                          Eigen::Index d_model,
                          const char* caller) {
    const ai::TensorShape expected(
        {static_cast<std::size_t>(vocab_size), static_cast<std::size_t>(d_model)});
    if (weight == nullptr || weight->empty() || !weight->shapes_match() ||
        weight->shape() != expected) {
        throw std::logic_error(std::string(caller) + " tied embedding weight invariant violated");
    }
}

void validate_input_ids(const ai::IntTensor& input_ids,
                        Eigen::Index vocab_size,
                        Eigen::Index max_seq_len,
                        std::size_t position_offset,
                        const char* caller) {
    if (input_ids.rank() != 2 || input_ids.empty()) {
        throw std::invalid_argument(std::string(caller) +
                                    " requires non-empty rank-2 token IDs of shape (B, T)");
    }
    const std::size_t max_len = static_cast<std::size_t>(max_seq_len);
    const std::size_t seq_len = input_ids.dim(1);
    if (position_offset > max_len || seq_len > max_len - position_offset) {
        throw std::out_of_range(std::string(caller) +
                                " sequence length plus offset exceeds max_seq_len");
    }
    ai::IntTensor ids_contig;
    const ai::IntTensor* ids_ptr = &input_ids;
    if (!input_ids.is_contiguous()) {
        ids_contig = input_ids.contiguous();
        ids_ptr = &ids_contig;
    }
    const std::int32_t* data = ids_ptr->data();
    const auto v_max = static_cast<std::int32_t>(vocab_size);
    for (std::size_t i = 0; i < ids_ptr->numel(); ++i) {
        if (data[i] < 0 || data[i] >= v_max) {
            throw std::invalid_argument(std::string(caller) +
                                        " token ID out of range [0, vocab_size - 1]");
        }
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

}  // namespace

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

Eigen::Index default_d_ff(Eigen::Index d_model, ai::FFNType ffn_type) {
    if (d_model <= 0) {
        throw std::invalid_argument("default_d_ff requires d_model > 0");
    }
    if (!is_valid_ffn(ffn_type)) {
        throw std::invalid_argument("Invalid FFNType enumerator in default_d_ff");
    }
    if (ffn_type == ai::FFNType::GELU) {
        if (d_model > std::numeric_limits<Eigen::Index>::max() / 4) {
            throw std::invalid_argument("default_d_ff overflowed Eigen::Index for GELU");
        }
        return d_model * 4;
    }
    // LLaMA-style SwiGLU width: round (8 * d_model / 3) up to the next multiple of 8 (min 8).
    if (d_model > std::numeric_limits<Eigen::Index>::max() / 8) {
        throw std::invalid_argument("default_d_ff overflowed Eigen::Index for SwiGLU");
    }
    const Eigen::Index raw = (d_model * 8) / 3;
    const Eigen::Index rounded = ((raw + 7) / 8) * 8;
    return std::max<Eigen::Index>(8, rounded);
}

void validate_config(const MiniLLMConfig& config) {
    if (!is_valid_norm(config.norm_type)) {
        throw std::invalid_argument("Invalid NormType enumerator");
    }
    if (!is_valid_ffn(config.ffn_type)) {
        throw std::invalid_argument("Invalid FFNType enumerator");
    }
    if (config.vocab_size <= 0 ||
        config.vocab_size > static_cast<Eigen::Index>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("MiniLLMConfig::vocab_size must be in [1, INT32_MAX]");
    }
    if (config.d_model <= 0) {
        throw std::invalid_argument("MiniLLMConfig::d_model must be > 0");
    }
    if (config.n_layers == 0U) {
        throw std::invalid_argument("MiniLLMConfig::n_layers must be > 0");
    }
    if (config.n_heads <= 0) {
        throw std::invalid_argument("MiniLLMConfig::n_heads must be > 0");
    }
    if (config.n_kv_heads < 0) {
        throw std::invalid_argument("MiniLLMConfig::n_kv_heads must be >= 0");
    }
    if (config.d_ff < 0) {
        throw std::invalid_argument("MiniLLMConfig::d_ff must be >= 0");
    }
    if (config.d_ff == 0) {
        static_cast<void>(default_d_ff(config.d_model, config.ffn_type));
    }
    if (config.max_seq_len <= 0) {
        throw std::invalid_argument("MiniLLMConfig::max_seq_len must be > 0");
    }
    if (config.d_model % config.n_heads != 0) {
        throw std::invalid_argument("MiniLLMConfig requires d_model % n_heads == 0");
    }
    const Eigen::Index kv_heads = (config.n_kv_heads == 0) ? config.n_heads : config.n_kv_heads;
    if (config.n_heads % kv_heads != 0) {
        throw std::invalid_argument("MiniLLMConfig requires n_heads % n_kv_heads == 0");
    }
    const Eigen::Index head_dim = config.d_model / config.n_heads;
    if (head_dim % 2 != 0) {
        throw std::invalid_argument("MiniLLMConfig requires even head_dim for RoPE");
    }
    if (!std::isfinite(config.dropout) || config.dropout < 0.0f || config.dropout >= 1.0f) {
        throw std::invalid_argument("MiniLLMConfig::dropout must be finite and in [0.0, 1.0)");
    }
    if (!std::isfinite(config.rope_base) || config.rope_base <= 1.0f) {
        throw std::invalid_argument("MiniLLMConfig::rope_base must be finite and > 1.0");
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

struct MiniLLM::Impl {
    MiniLLMConfig cfg;
    Eigen::Index head_dim;
    // padding_idx MUST stay std::nullopt so tied LMHead row 0 stays trainable and keeps its grad.
    ai::Embedding embedding;
    ai::Parameter* tied_weight{nullptr};
    ai::Dropout emb_drop;
    std::vector<std::unique_ptr<ai::TransformerDecoderBlock>> blocks;
    std::unique_ptr<ai::Module> final_norm;
    ai::Tensor cached_hidden;
    ai::TensorShape cached_logits_shape;
    bool has_cache{false};

    explicit Impl(const MiniLLMConfig& c)
        : cfg(c),
          head_dim(c.d_model / c.n_heads),
          embedding(c.vocab_size, c.d_model, ai::models::derive_seed(c.seed, 0U), std::nullopt),
          emb_drop(c.dropout, ai::models::derive_seed(c.seed, 1U)),
          final_norm(make_norm(c.norm_type, c.d_model)) {
        const std::vector<ai::Parameter*> emb_params = embedding.parameters();
        if (emb_params.size() != 1U || emb_params[0] == nullptr) {
            throw std::logic_error("Embedding::parameters() must expose exactly one weight");
        }
        tied_weight = emb_params[0];
        validate_tied_weight(tied_weight, cfg.vocab_size, cfg.d_model, "MiniLLM::MiniLLM");

        blocks.reserve(c.n_layers);
        for (std::size_t i = 0; i < c.n_layers; ++i) {
            blocks.push_back(std::make_unique<ai::TransformerDecoderBlock>(make_block_config(
                c, ai::models::derive_seed(c.seed, static_cast<std::uint32_t>(2U + i)))));
        }
    }

    [[nodiscard]] ai::Tensor project_lm_head(const ai::Tensor& hidden) const {
        ai::Tensor h_scratch;
        const ai::Tensor* h_ptr = &hidden;
        if (!hidden.is_contiguous()) {
            h_scratch = hidden.contiguous();
            h_ptr = &h_scratch;
        }
        const ai::TensorShape out_shape(
            {h_ptr->dim(0), h_ptr->dim(1), static_cast<std::size_t>(cfg.vocab_size)});
        ai::Tensor logits = ai::Tensor::uninitialized(out_shape);
        const auto h_mat = h_ptr->flatten_last_dim();
        const auto w_mat = tied_weight->data.as_row_major_matrix(cfg.vocab_size, cfg.d_model);
        logits.flatten_last_dim().noalias() = h_mat * w_mat.transpose();
        return logits;
    }
};

MiniLLM::MiniLLM(const MiniLLMConfig& config)
    : impl_(std::make_unique<Impl>(resolve_config(config))) {}

MiniLLM::~MiniLLM() = default;

ai::Tensor MiniLLM::forward_tokens(const ai::IntTensor& input_ids) {
    validate_tied_weight(
        impl_->tied_weight, impl_->cfg.vocab_size, impl_->cfg.d_model, "MiniLLM::forward_tokens");
    validate_input_ids(
        input_ids, impl_->cfg.vocab_size, impl_->cfg.max_seq_len, 0U, "MiniLLM::forward_tokens");

    ai::Tensor h = impl_->embedding.forward(input_ids);
    if (impl_->cfg.dropout > 0.0f) {
        h = impl_->emb_drop.forward(h);
    }
    for (auto& block : impl_->blocks) {
        h = block->forward(h, std::nullopt, 0U);
    }
    h = impl_->final_norm->forward(h);

    if (ai::is_grad_enabled()) {
        impl_->cached_hidden.copy_from(h);
    }
    ai::Tensor logits = impl_->project_lm_head(h);
    if (ai::is_grad_enabled()) {
        impl_->has_cache = true;
        impl_->cached_logits_shape = logits.shape();
    }
    return logits;
}

void MiniLLM::backward_tokens(const ai::Tensor& grad_logits) {
    if (!impl_->has_cache) {
        throw std::logic_error("MiniLLM::backward_tokens called before grad-enabled forward");
    }
    if (!ai::is_grad_enabled()) {
        throw std::logic_error("MiniLLM::backward_tokens cannot run under NoGradGuard");
    }
    if (grad_logits.shape() != impl_->cached_logits_shape) {
        throw std::invalid_argument("MiniLLM::backward_tokens grad_logits shape mismatch");
    }
    validate_tied_weight(
        impl_->tied_weight, impl_->cfg.vocab_size, impl_->cfg.d_model, "MiniLLM::backward_tokens");

    const ai::Tensor dy_c = grad_logits.contiguous();
    const auto dy_mat = dy_c.flatten_last_dim();
    const auto h_mat = impl_->cached_hidden.flatten_last_dim();
    const auto w_mat =
        impl_->tied_weight->data.as_row_major_matrix(impl_->cfg.vocab_size, impl_->cfg.d_model);

    ai::Tensor d_h = ai::Tensor::uninitialized(impl_->cached_hidden.shape());
    d_h.flatten_last_dim().noalias() = dy_mat * w_mat;
    impl_->tied_weight->accumulate_grad_noalias(dy_mat.transpose() * h_mat);

    d_h = impl_->final_norm->backward(d_h);
    for (std::size_t idx = impl_->blocks.size(); idx > 0U; --idx) {
        d_h = impl_->blocks[idx - 1U]->backward(d_h);
    }
    if (impl_->cfg.dropout > 0.0f) {
        d_h = impl_->emb_drop.backward(d_h);
    }
    impl_->embedding.backward(d_h);
}

ai::Tensor MiniLLM::forward_cached(const ai::IntTensor& input_ids, ai::KVCache& kv_cache) {
    if (ai::is_grad_enabled()) {
        throw std::logic_error("MiniLLM::forward_cached requires an active NoGradGuard");
    }
    if (is_training()) {
        throw std::logic_error(
            "MiniLLM::forward_cached requires evaluation mode (set_training(false))");
    }
    validate_tied_weight(
        impl_->tied_weight, impl_->cfg.vocab_size, impl_->cfg.d_model, "MiniLLM::forward_cached");
    if (input_ids.rank() != 2 || input_ids.empty()) {
        throw std::invalid_argument(
            "MiniLLM::forward_cached requires non-empty rank-2 token IDs of shape (B, T)");
    }
    const std::size_t batch_size = input_ids.dim(0);
    const std::size_t seq_len = input_ids.dim(1);

    if (kv_cache.num_layers() != impl_->cfg.n_layers) {
        throw std::invalid_argument(
            "MiniLLM::forward_cached KVCache num_layers does not match model");
    }
    if (kv_cache.batch_size() != batch_size) {
        throw std::invalid_argument(
            "MiniLLM::forward_cached KVCache batch_size does not match input");
    }
    if (kv_cache.n_kv_heads() != static_cast<std::size_t>(impl_->cfg.n_kv_heads)) {
        throw std::invalid_argument(
            "MiniLLM::forward_cached KVCache n_kv_heads does not match model");
    }
    if (kv_cache.head_dim() != static_cast<std::size_t>(impl_->head_dim)) {
        throw std::invalid_argument(
            "MiniLLM::forward_cached KVCache head_dim does not match model");
    }

    const std::size_t pos_offset = kv_cache.seq_len(0U);
    for (std::size_t l = 1U; l < impl_->cfg.n_layers; ++l) {
        if (kv_cache.seq_len(l) != pos_offset) {
            throw std::invalid_argument(
                "MiniLLM::forward_cached requires uniform sequence cursors across all cache "
                "layers");
        }
    }
    if (pos_offset > kv_cache.max_seq_len() || seq_len > kv_cache.max_seq_len() - pos_offset) {
        throw std::invalid_argument(
            "MiniLLM::forward_cached sequence length exceeds KVCache max_seq_len");
    }
    validate_input_ids(input_ids,
                       impl_->cfg.vocab_size,
                       impl_->cfg.max_seq_len,
                       pos_offset,
                       "MiniLLM::forward_cached");

    ai::Tensor h = impl_->embedding.forward(input_ids);
    if (impl_->cfg.dropout > 0.0f) {
        h = impl_->emb_drop.forward(h);
    }
    for (std::size_t l = 0U; l < impl_->blocks.size(); ++l) {
        h = impl_->blocks[l]->forward_cached(h, kv_cache, l, std::nullopt);
    }
    h = impl_->final_norm->forward(h);
    return impl_->project_lm_head(h);
}

ai::KVCache MiniLLM::make_kv_cache(std::size_t batch_size, std::size_t max_seq_len) const {
    const std::size_t resolved_max =
        (max_seq_len == 0U) ? static_cast<std::size_t>(impl_->cfg.max_seq_len) : max_seq_len;
    return ai::KVCache(impl_->cfg.n_layers,
                       batch_size,
                       static_cast<std::size_t>(impl_->cfg.n_kv_heads),
                       resolved_max,
                       static_cast<std::size_t>(impl_->head_dim));
}

ai::Tensor MiniLLM::forward(const ai::Tensor&) {
    throw std::logic_error("MiniLLM::forward is unsupported; call forward_tokens()");
}

ai::Tensor MiniLLM::backward(const ai::Tensor&) {
    throw std::logic_error("MiniLLM::backward is unsupported; call backward_tokens()");
}

std::vector<ai::Parameter*> MiniLLM::parameters() {
    std::vector<ai::Parameter*> raw;
    append_ptrs(raw, impl_->embedding.parameters());
    for (auto& block : impl_->blocks) {
        append_ptrs(raw, block->parameters());
    }
    append_ptrs(raw, impl_->final_norm->parameters());
    return ai::collect_unique_parameters(raw);
}

std::vector<ai::NamedParameter> MiniLLM::named_parameters() {
    std::vector<ai::NamedParameter> raw;
    append_prefixed(raw, "embedding.", impl_->embedding.named_parameters());
    for (std::size_t i = 0U; i < impl_->blocks.size(); ++i) {
        append_prefixed(
            raw, "blocks." + std::to_string(i) + ".", impl_->blocks[i]->named_parameters());
    }
    append_prefixed(raw, "final_norm.", impl_->final_norm->named_parameters());
    return ai::collect_unique_named_parameters(raw);
}

void MiniLLM::set_training(bool training) {
    ai::Module::set_training(training);
    impl_->emb_drop.set_training(training);
    for (auto& block : impl_->blocks) {
        block->set_training(training);
    }
    impl_->final_norm->set_training(training);
}

const MiniLLMConfig& MiniLLM::config() const noexcept {
    return impl_->cfg;
}

Eigen::Index MiniLLM::resolved_kv_heads() const noexcept {
    return impl_->cfg.n_kv_heads;
}

Eigen::Index MiniLLM::head_dim() const noexcept {
    return impl_->head_dim;
}

}  // namespace ai::llm
