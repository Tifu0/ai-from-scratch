#include "ai/bpe.hpp"
#include "ai/kv_cache.hpp"
#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/sampling.hpp"
#include "ai/schedulers.hpp"
#include "ai/serialization.hpp"
#include "ai/token_dataset.hpp"
#include "grad_check.hpp"
#include "llm_cli.hpp"
#include "llm_generate.hpp"
#include "llm_model.hpp"
#include "llm_trainer.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

class ArgvBuilder {
public:
    explicit ArgvBuilder(std::vector<std::string> args) : storage_(std::move(args)) {
        ptrs_.reserve(storage_.size() + 1U);
        for (std::string& s : storage_) {
            ptrs_.push_back(s.data());
        }
        ptrs_.push_back(nullptr);
    }

    [[nodiscard]] int argc() const noexcept {
        return static_cast<int>(storage_.size());
    }

    [[nodiscard]] char** argv() noexcept {
        return ptrs_.data();
    }

private:
    std::vector<std::string> storage_;
    std::vector<char*> ptrs_;
};

[[nodiscard]] ai::IntTensor make_int_tensor(const ai::TensorShape& shape,
                                            const std::vector<std::int32_t>& vals) {
    ai::IntTensor t(shape);
    AI_CHECK_MSG(t.numel() == vals.size(), "make_int_tensor size mismatch");
    for (std::size_t i = 0; i < vals.size(); ++i) {
        t.data()[i] = vals[i];
    }
    return t;
}

[[nodiscard]] ai::Tensor make_random_tensor(const ai::TensorShape& shape, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    ai::Tensor t(shape);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = dist(rng);
    }
    return t;
}

[[nodiscard]] bool float_bitwise_equal(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

[[nodiscard]] bool tensors_bitwise_equal(const ai::Tensor& a, const ai::Tensor& b) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const ai::Tensor ac = a.contiguous();
    const ai::Tensor bc = b.contiguous();
    for (std::size_t i = 0; i < ac.numel(); ++i) {
        if (!float_bitwise_equal(ac.data()[i], bc.data()[i])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool ends_with(const std::string& text, const std::string& suffix) noexcept {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

[[nodiscard]] float max_abs_diff_slice(const ai::Tensor& full_logits,
                                       std::size_t pos_offset,
                                       const ai::Tensor& chunk_logits) {
    AI_CHECK_MSG(full_logits.rank() == 3 && chunk_logits.rank() == 3, "expected rank-3 logits");
    const std::size_t batch = chunk_logits.dim(0);
    const std::size_t t_chunk = chunk_logits.dim(1);
    const std::size_t vocab = chunk_logits.dim(2);
    AI_CHECK_MSG(full_logits.dim(0) == batch && full_logits.dim(2) == vocab,
                 "batch/vocab mismatch");
    const ai::Tensor full_c = full_logits.contiguous();
    const ai::Tensor chunk_c = chunk_logits.contiguous();
    const std::size_t t_full = full_c.dim(1);
    float max_diff = 0.0f;
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t t = 0; t < t_chunk; ++t) {
            const float* pf = full_c.data() + ((b * t_full + pos_offset + t) * vocab);
            const float* pc = chunk_c.data() + ((b * t_chunk + t) * vocab);
            for (std::size_t v = 0; v < vocab; ++v) {
                const float diff = std::abs(pf[v] - pc[v]);
                if (diff > max_diff) {
                    max_diff = diff;
                }
            }
        }
    }
    return max_diff;
}

void assert_cache_storage_ptrs(const ai::KVCache& cache,
                               const std::vector<const float*>& k_ptrs,
                               const std::vector<const float*>& v_ptrs) {
    AI_CHECK_MSG(cache.num_layers() == k_ptrs.size(), "cache layer count mismatch");
    for (std::size_t l = 0; l < cache.num_layers(); ++l) {
        AI_CHECK_MSG(cache.key_storage(l).data() == k_ptrs[l],
                     "KVCache key storage reallocated during forward_cached");
        AI_CHECK_MSG(cache.value_storage(l).data() == v_ptrs[l],
                     "KVCache value storage reallocated during forward_cached");
    }
}

void zero_decoder_blocks_for_identity(ai::llm::MiniLLM& model) {
    // Zeroing all block parameters makes every Pre-Norm block act as an exact residual identity
    // (h_out = x + 0 + 0), so logits depend strictly on the current token's embedding row.
    for (const auto& [name, ptr] : model.named_parameters()) {
        if (name.rfind("blocks.", 0U) == 0U) {
            ptr->data.fill(0.0f);
        }
    }
}

void check_weight_tying_grad_check(ai::NormType norm_type,
                                   ai::FFNType ffn_type,
                                   Eigen::Index n_heads,
                                   Eigen::Index n_kv_heads,
                                   std::uint32_t seed) {
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 7;
    cfg.d_model = 8;
    cfg.n_layers = 2;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = n_kv_heads;
    cfg.d_ff = 12;
    cfg.max_seq_len = 8;
    cfg.norm_type = norm_type;
    cfg.ffn_type = ffn_type;
    cfg.dropout = 0.0f;
    cfg.seed = seed;

    ai::llm::MiniLLM model(cfg);
    AI_CHECK_MSG(model.resolved_kv_heads() == n_kv_heads, "resolved_kv_heads mismatch");
    AI_CHECK_MSG(model.head_dim() == 4, "head_dim mismatch");

    // Unsupported Module::forward / backward throw std::logic_error
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(model.forward(ai::Tensor(ai::TensorShape({1, 2}), 0.0f))); },
        "Module::forward must throw std::logic_error");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(model.backward(ai::Tensor(ai::TensorShape({1, 2}), 0.0f))); },
        "Module::backward must throw std::logic_error");

    // Weight-tying parameter uniqueness: single Parameter* named "embedding.weight"
    const auto params = model.parameters();
    const auto named = model.named_parameters();
    AI_CHECK_MSG(params.size() == named.size(),
                 "parameters() and named_parameters() size mismatch");
    std::unordered_set<const ai::Parameter*> seen;
    std::size_t emb_name_count = 0;
    std::size_t lm_head_name_count = 0;
    ai::Parameter* tied_param = nullptr;
    for (const auto& [name, ptr] : named) {
        AI_CHECK_MSG(ptr != nullptr, "null Parameter* in MiniLLM");
        AI_CHECK_MSG(seen.insert(ptr).second, "duplicate Parameter* exposed by MiniLLM");
        if (name == "embedding.weight") {
            ++emb_name_count;
            tied_param = ptr;
        }
        if (name.find("lm_head") != std::string::npos) {
            ++lm_head_name_count;
        }
    }
    AI_CHECK_MSG(emb_name_count == 1U && lm_head_name_count == 0U && tied_param != nullptr,
                 "tied weight must appear exactly once as 'embedding.weight'");
    AI_CHECK_MSG(tied_param->shape() == ai::TensorShape({7U, 8U}), "tied weight shape mismatch");

    // Finite-difference check explicitly including token ID 0 and repeated tokens
    const ai::IntTensor input_ids =
        make_int_tensor(ai::TensorShape({2U, 4U}), {0, 2, 0, 5, 3, 3, 6, 0});
    const ai::Tensor weights = make_random_tensor(ai::TensorShape({2U, 4U, 7U}), seed + 676U);

    // Confirm backward_tokens rejects calls before forward and under NoGradGuard
    ai::test::expect_throws<std::logic_error>([&]() { model.backward_tokens(weights); },
                                              "backward before forward must throw");

    model.zero_grad();
    const ai::Tensor logits = model.forward_tokens(input_ids);
    AI_CHECK_MSG(logits.shape() == ai::TensorShape({2U, 4U, 7U}), "logits shape mismatch");
    model.backward_tokens(weights);

    // Save analytic gradient on the tied parameter before perturbing
    const ai::Tensor tied_grad_copy = tied_param->grad.clone();
    // Row 0 MUST have non-zero gradient because padding_idx is std::nullopt
    float row0_norm_sq = 0.0f;
    for (std::size_t c = 0; c < 8U; ++c) {
        const float g = tied_grad_copy.data()[c];
        row0_norm_sq += g * g;
    }
    AI_CHECK_MSG(row0_norm_sq > 1e-8f,
                 "row 0 of tied embedding weight must receive gradient from both lookup and head");

    auto eval_weighted_loss = [&]() -> double {
        ai::NoGradGuard guard;
        const ai::Tensor out = model.forward_tokens(input_ids);
        return ai::test::weighted_loss(out, weights);
    };

    // Element-wise finite-difference check on ALL entries of the shared (V, D) weight matrix
    ai::test::check_finite_diff(
        tied_param->data,
        tied_grad_copy,
        eval_weighted_loss,
        1e-3f,
        2e-3f,
        5e-3f,
        "tied Embedding<->LMHead weight gradient mismatch against finite differences");

    // Also spot-check all remaining parameters with directional finite differences
    for (std::size_t idx = 0; idx < named.size(); ++idx) {
        const auto& [name, ptr] = named[idx];
        if (ptr == tied_param) {
            continue;
        }
        const ai::Tensor grad_copy = ptr->grad.clone();
        ai::test::check_directional_finite_diff(
            ptr->data,
            grad_copy,
            eval_weighted_loss,
            static_cast<std::uint32_t>(seed + 800U + idx),
            2U,
            1e-3f,
            2e-3f,
            5e-3f,
            "MiniLLM parameter directional finite-difference mismatch");
    }

    // Also verify backward_tokens under NoGradGuard throws
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            ai::NoGradGuard guard;
            model.backward_tokens(weights);
        },
        "backward_tokens under NoGradGuard must throw");
}

void test_config_and_weight_tying_grad_check() {
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 7;
    cfg.d_model = 8;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = 12;
    cfg.max_seq_len = 8;
    cfg.norm_type = ai::NormType::RMSNorm;
    cfg.ffn_type = ai::FFNType::SwiGLU;
    cfg.dropout = 0.0f;
    cfg.seed = 101U;

    // Invalid configs throw
    {
        auto bad = cfg;
        bad.vocab_size = 0;
        ai::test::expect_throws<std::invalid_argument>([&]() { ai::llm::validate_config(bad); },
                                                       "vocab_size == 0 must throw");
        if constexpr (sizeof(Eigen::Index) > sizeof(std::int32_t)) {
            bad = cfg;
            bad.vocab_size =
                static_cast<Eigen::Index>(std::numeric_limits<std::int32_t>::max()) + 1;
            ai::test::expect_throws<std::invalid_argument>([&]() { ai::llm::validate_config(bad); },
                                                           "vocab_size > INT32_MAX must throw");
        }
        bad = cfg;
        bad.d_model = 6;
        bad.n_heads = 2;
        bad.n_kv_heads = 0;
        ai::test::expect_throws<std::invalid_argument>([&]() { ai::llm::validate_config(bad); },
                                                       "odd head_dim with RoPE must throw");
        bad = cfg;
        bad.n_heads = 2;
        bad.n_kv_heads = 3;
        ai::test::expect_throws<std::invalid_argument>([&]() { ai::llm::validate_config(bad); },
                                                       "indivisible kv_heads must throw");
        bad = cfg;
        bad.rope_base = 1.0f;
        ai::test::expect_throws<std::invalid_argument>([&]() { ai::llm::validate_config(bad); },
                                                       "rope_base <= 1 must throw");
        bad = cfg;
        bad.dropout = 1.0f;
        ai::test::expect_throws<std::invalid_argument>([&]() { ai::llm::validate_config(bad); },
                                                       "dropout == 1.0 must throw");
    }

    AI_CHECK_MSG(ai::llm::default_d_ff(128, ai::FFNType::GELU) == 512,
                 "GELU default_d_ff must be 4 * d_model");
    AI_CHECK_MSG(ai::llm::default_d_ff(128, ai::FFNType::SwiGLU) % 8 == 0 &&
                     ai::llm::default_d_ff(128, ai::FFNType::SwiGLU) >= 336,
                 "SwiGLU default_d_ff must be rounded multiple of 8");

    check_weight_tying_grad_check(ai::NormType::RMSNorm, ai::FFNType::SwiGLU, 2, 1, 101U);
    check_weight_tying_grad_check(ai::NormType::LayerNorm, ai::FFNType::GELU, 2, 2, 151U);
}

void test_forced_eos_and_split_utf8_streaming() {
    ai::BPETokenizer tok(std::vector<std::string>{"<bos>", "<eos>"});
    const auto eos_opt = tok.eos_id();
    AI_CHECK_MSG(eos_opt.has_value(), "tokenizer must expose <eos>");
    const std::int32_t eos_id = *eos_opt;
    const std::int32_t tok_a = tok.encode("a", false, false).at(0);
    const std::int32_t tok_b = tok.encode("b", false, false).at(0);
    const std::size_t d_model = 4U;

    auto find_emb_weight = [](ai::llm::MiniLLM& model) -> ai::Parameter* {
        for (const auto& [name, ptr] : model.named_parameters()) {
            if (name == "embedding.weight") {
                return ptr;
            }
        }
        return nullptr;
    };

    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = static_cast<Eigen::Index>(tok.vocab_size());
    cfg.d_model = static_cast<Eigen::Index>(d_model);
    cfg.n_layers = 1U;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = 8;
    cfg.max_seq_len = 16;
    cfg.norm_type = ai::NormType::RMSNorm;
    cfg.ffn_type = ai::FFNType::SwiGLU;
    cfg.dropout = 0.0f;
    cfg.seed = 808U;

    // 1. Immediate <eos> stop on step 0 (emits 0 tokens)
    {
        ai::llm::MiniLLM model(cfg);
        zero_decoder_blocks_for_identity(model);
        ai::Parameter* emb = find_emb_weight(model);
        AI_CHECK_MSG(emb != nullptr, "embedding.weight missing");
        emb->data.fill(0.0f);
        emb->data.data()[static_cast<std::size_t>(tok_a) * d_model] = 1.0f;
        emb->data.data()[static_cast<std::size_t>(eos_id) * d_model] = 5.0f;

        std::size_t callback_count = 0U;
        const auto res =
            ai::llm::generate_stream(model,
                                     tok,
                                     "a",
                                     10U,
                                     ai::SamplingConfig::greedy(),
                                     42U,
                                     [&](std::int32_t, std::string_view) { ++callback_count; });
        AI_CHECK_MSG(res.generated_ids.empty() && res.generated_tokens == 0U &&
                         callback_count == 0U && res.stopped_on_eos && !res.stopped_on_max_seq_len,
                     "immediate <eos> must stop on step 0 without emitting tokens");
    }

    // 2. Early <eos> stop after emitting 1 token (a -> b -> <eos>) before max_new_tokens = 10
    {
        ai::llm::MiniLLM model(cfg);
        zero_decoder_blocks_for_identity(model);
        ai::Parameter* emb = find_emb_weight(model);
        AI_CHECK_MSG(emb != nullptr, "embedding.weight missing");
        emb->data.fill(0.0f);
        emb->data.data()[static_cast<std::size_t>(tok_a) * d_model] = 1.0f;
        emb->data.data()[static_cast<std::size_t>(tok_b) * d_model + 0U] = 2.0f;
        emb->data.data()[static_cast<std::size_t>(tok_b) * d_model + 1U] = 2.0f;
        emb->data.data()[static_cast<std::size_t>(eos_id) * d_model + 1U] = 5.0f;

        std::vector<std::int32_t> streamed_ids;
        const auto res = ai::llm::generate_stream(
            model,
            tok,
            "a",
            10U,
            ai::SamplingConfig::greedy(),
            42U,
            [&](std::int32_t id, std::string_view) { streamed_ids.push_back(id); });
        AI_CHECK_MSG(res.generated_ids == std::vector<std::int32_t>{tok_b} &&
                         streamed_ids == std::vector<std::int32_t>{tok_b} &&
                         res.generated_tokens == 1U && res.stopped_on_eos &&
                         !res.stopped_on_max_seq_len,
                     "forced <eos> after 1 token must stop immediately before max_new_tokens");
    }

    // 3. Multi-byte UTF-8 accent ('á' = C3 A1) and emoji (U+1F600 = F0 9F 98 80) split across
    //    consecutive byte tokens streamed through generate_stream + Utf8StreamBuffer.
    {
        ai::llm::MiniLLMConfig u_cfg = cfg;
        constexpr std::size_t kDim = 8U;
        u_cfg.d_model = static_cast<Eigen::Index>(kDim);
        u_cfg.d_ff = 16;
        ai::llm::MiniLLM model(u_cfg);
        zero_decoder_blocks_for_identity(model);
        ai::Parameter* emb = find_emb_weight(model);
        AI_CHECK_MSG(emb != nullptr, "embedding.weight missing");
        emb->data.fill(0.0f);

        const std::vector<std::int32_t> chain = {
            tok.encode("!", false, false).at(0),
            tok.encode(std::string_view("\xC3", 1U), false, false).at(0),
            tok.encode(std::string_view("\xA1", 1U), false, false).at(0),
            tok.encode(std::string_view("\xF0", 1U), false, false).at(0),
            tok.encode(std::string_view("\x9F", 1U), false, false).at(0),
            tok.encode(std::string_view("\x98", 1U), false, false).at(0),
            tok.encode(std::string_view("\x80", 1U), false, false).at(0),
            eos_id,
        };
        // w_0 = e_0, w_j = 3^j * (e_{j-1} + e_j), w_7 = 3^7 * e_6 so w_j·w_{j+1} = 3*s_j^2 >
        // w_j·w_j = 2*s_j^2 > w_j·w_{j-1} = (1/3)*s_j^2 > 0 (exact in float32, max 2187).
        float scale = 1.0f;
        for (std::size_t j = 0U; j < chain.size(); ++j) {
            float* row = emb->data.data() + static_cast<std::size_t>(chain[j]) * kDim;
            if (j > 0U) {
                row[j - 1U] = scale;
            }
            if (j + 1U < chain.size()) {
                row[j] = scale;
            }
            scale *= 3.0f;
        }

        ai::llm::Utf8StreamBuffer utf8_buf;
        std::vector<std::string> emitted_chunks;
        std::string combined;
        const auto res = ai::llm::generate_stream(model,
                                                  tok,
                                                  "!",
                                                  16U,
                                                  ai::SamplingConfig::greedy(),
                                                  42U,
                                                  [&](std::int32_t, std::string_view piece) {
                                                      const std::string ready =
                                                          utf8_buf.push(piece);
                                                      if (!ready.empty()) {
                                                          emitted_chunks.push_back(ready);
                                                          combined += ready;
                                                      }
                                                  });
        const std::string tail = utf8_buf.flush();
        AI_CHECK_MSG(tail.empty(), "UTF-8 stream buffer must have no dangling bytes on completion");
        AI_CHECK_MSG(res.stopped_on_eos && res.generated_tokens == 6U,
                     "UTF-8 split sequence must emit 6 byte tokens and stop on <eos>");
        const std::vector<std::string> expected_chunks = {"\xC3\xA1", "\xF0\x9F\x98\x80"};
        AI_CHECK_MSG(emitted_chunks == expected_chunks,
                     "Utf8StreamBuffer must emit complete accent and emoji chunks without splits");
        AI_CHECK_MSG(combined.find("\xEF\xBF\xBD") == std::string::npos,
                     "streamed UTF-8 output must not contain U+FFFD replacement characters");
    }
}

void test_weight_tied_identity_and_corrupt_load_strong_guarantee(const std::filesystem::path& dir) {
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 11;
    cfg.d_model = 8;
    cfg.n_layers = 2U;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = 12;
    cfg.max_seq_len = 8;
    cfg.norm_type = ai::NormType::RMSNorm;
    cfg.ffn_type = ai::FFNType::SwiGLU;
    cfg.dropout = 0.0f;
    cfg.seed = 909U;

    auto read_bytes = [](const std::filesystem::path& p) -> std::vector<std::uint8_t> {
        std::ifstream in(p, std::ios::binary | std::ios::ate);
        AI_CHECK_MSG(in.is_open(), "failed to open checkpoint file for reading");
        const std::streamoff sz = in.tellg();
        AI_CHECK_MSG(sz >= 0, "tellg failed");
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
        in.seekg(0, std::ios::beg);
        if (!bytes.empty()) {
            in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
            AI_CHECK_MSG(static_cast<bool>(in), "failed to read checkpoint bytes");
        }
        return bytes;
    };
    auto write_bytes = [](const std::filesystem::path& p, const std::vector<std::uint8_t>& bytes) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        AI_CHECK_MSG(out.is_open(), "failed to open corrupt checkpoint file for writing");
        if (!bytes.empty()) {
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
            AI_CHECK_MSG(static_cast<bool>(out), "failed to write corrupt checkpoint bytes");
        }
    };
    auto find_tied_param = [](ai::llm::MiniLLM& model) -> ai::Parameter* {
        ai::Parameter* tied = nullptr;
        std::size_t emb_count = 0U;
        std::size_t lm_head_count = 0U;
        std::unordered_set<const ai::Parameter*> unique_ptrs;
        for (const auto& [name, ptr] : model.named_parameters()) {
            AI_CHECK_MSG(unique_ptrs.insert(ptr).second, "duplicate parameter ptr in MiniLLM");
            if (name == "embedding.weight") {
                ++emb_count;
                tied = ptr;
            }
            if (name.find("lm_head") != std::string::npos) {
                ++lm_head_count;
            }
        }
        AI_CHECK_MSG(emb_count == 1U && lm_head_count == 0U && tied != nullptr,
                     "MiniLLM must expose single tied embedding.weight parameter");
        return tied;
    };

    const ai::IntTensor ids = make_int_tensor(ai::TensorShape({2U, 3U}), {0, 2, 4, 1, 0, 7});
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({2U, 3U, 11U}), 910U);

    // 1. Produce a valid source checkpoint after 2 steps so optimizer moments & scheduler advance.
    ai::llm::MiniLLM src(cfg);
    auto src_groups = ai::llm::build_param_groups(src, 0.02f);
    ai::AdamW src_opt(
        ai::ParamGroups::from_vector(std::move(src_groups)), 1e-2f, 0.9f, 0.999f, 1e-8f, 0.02f);
    ai::WarmupCosineLR src_sched(src_opt, 2U, 10U, 1e-3f, 0.5f);
    for (int s = 0; s < 2; ++s) {
        src_opt.zero_grad();
        static_cast<void>(src.forward_tokens(ids));
        src.backward_tokens(dy);
        src_opt.step();
        src_sched.step();
    }
    const std::filesystem::path valid_path = dir / "valid_llm.ckpt";
    const ai::io::Metadata src_meta{{"arch", "mini_llm"}, {"step", "2"}};
    ai::io::save_checkpoint(valid_path, src, &src_opt, &src_sched, src_meta);

    // Also save a valid-CRC32 checkpoint with mismatched d_ff to trigger semantic rejection.
    ai::llm::MiniLLMConfig alt_cfg = cfg;
    alt_cfg.d_ff = 16;
    ai::llm::MiniLLM alt_model(alt_cfg);
    const std::filesystem::path mismatch_path = dir / "mismatch_dff_llm.ckpt";
    ai::io::save_checkpoint(mismatch_path, alt_model);

    // 2. Prepare target with distinct weights, non-zero grads, non-zero optimizer/scheduler state.
    ai::llm::MiniLLMConfig dst_cfg = cfg;
    dst_cfg.seed = 919U;
    ai::llm::MiniLLM dst(dst_cfg);
    auto dst_groups = ai::llm::build_param_groups(dst, 0.02f);
    ai::AdamW dst_opt(
        ai::ParamGroups::from_vector(std::move(dst_groups)), 5e-3f, 0.9f, 0.999f, 1e-8f, 0.02f);
    ai::WarmupCosineLR dst_sched(dst_opt, 3U, 12U, 5e-4f, 0.25f);
    dst_opt.zero_grad();
    static_cast<void>(dst.forward_tokens(ids));
    dst.backward_tokens(dy);
    dst_opt.step();
    dst_sched.step();
    // Leave non-zero Parameter::grad intact on dst before failing load_checkpoint calls.
    ai::Parameter* const tied_before = find_tied_param(dst);
    const float* const tied_grad_before = tied_before->grad.data();

    const auto dst_params = dst.parameters();
    std::vector<ai::Tensor> snap_data;
    std::vector<ai::Tensor> snap_grad;
    snap_data.reserve(dst_params.size());
    snap_grad.reserve(dst_params.size());
    for (const ai::Parameter* p : dst_params) {
        snap_data.push_back(p->data.clone());
        snap_grad.push_back(p->grad.clone());
    }
    const std::size_t snap_opt_step = dst_opt.step_count();
    const float snap_opt_lr = dst_opt.lr();
    const std::size_t snap_sched_step = dst_sched.step_count();
    const std::vector<float> snap_sched_lrs = dst_sched.get_last_lr();
    ai::io::Metadata loaded_meta{{"sentinel", "keep_me"}};
    const ai::io::Metadata snap_meta = loaded_meta;

    const std::filesystem::path snap_ckpt = dir / "dst_before.ckpt";
    ai::io::save_checkpoint(snap_ckpt, dst, &dst_opt, &dst_sched, snap_meta);
    const std::vector<std::uint8_t> snap_ckpt_bytes = read_bytes(snap_ckpt);

    const std::vector<std::uint8_t> good_bytes = read_bytes(valid_path);
    std::vector<std::uint8_t> bad_crc = good_bytes;
    bad_crc[bad_crc.size() / 2U] ^= 0x5AU;
    const std::filesystem::path bad_crc_path = dir / "bad_crc_llm.ckpt";
    write_bytes(bad_crc_path, bad_crc);

    std::vector<std::uint8_t> trunc_bytes(
        good_bytes.begin(),
        good_bytes.begin() + static_cast<std::ptrdiff_t>(good_bytes.size() / 2U));
    const std::filesystem::path trunc_path = dir / "trunc_llm.ckpt";
    write_bytes(trunc_path, trunc_bytes);

    std::vector<std::uint8_t> trailing_bytes = good_bytes;
    trailing_bytes.push_back(0xEEU);
    const std::filesystem::path trailing_path = dir / "trailing_llm.ckpt";
    write_bytes(trailing_path, trailing_bytes);

    const std::filesystem::path after_ckpt = dir / "dst_after.ckpt";
    auto assert_dst_intact = [&](const char* ctx) {
        const auto cur_params = dst.parameters();
        AI_CHECK_MSG(cur_params.size() == dst_params.size(), ctx);
        for (std::size_t i = 0U; i < cur_params.size(); ++i) {
            AI_CHECK_MSG(cur_params[i] == dst_params[i], ctx);
            AI_CHECK_MSG(tensors_bitwise_equal(cur_params[i]->data, snap_data[i]), ctx);
            AI_CHECK_MSG(tensors_bitwise_equal(cur_params[i]->grad, snap_grad[i]), ctx);
        }
        AI_CHECK_MSG(dst_opt.step_count() == snap_opt_step, ctx);
        AI_CHECK_MSG(float_bitwise_equal(dst_opt.lr(), snap_opt_lr), ctx);
        AI_CHECK_MSG(dst_sched.step_count() == snap_sched_step, ctx);
        AI_CHECK_MSG(dst_sched.get_last_lr() == snap_sched_lrs, ctx);
        AI_CHECK_MSG(loaded_meta == snap_meta, ctx);
        ai::io::save_checkpoint(after_ckpt, dst, &dst_opt, &dst_sched, loaded_meta);
        AI_CHECK_MSG(read_bytes(after_ckpt) == snap_ckpt_bytes, ctx);
    };

    ai::test::expect_throws<std::runtime_error>(
        [&]() { ai::io::load_checkpoint(bad_crc_path, dst, &dst_opt, &dst_sched, &loaded_meta); },
        "corrupt CRC32 MiniLLM checkpoint must throw");
    assert_dst_intact("Strong Exception Guarantee violated after CRC32 failure");

    ai::test::expect_throws<std::runtime_error>(
        [&]() { ai::io::load_checkpoint(trunc_path, dst, &dst_opt, &dst_sched, &loaded_meta); },
        "truncated MiniLLM checkpoint must throw");
    assert_dst_intact("Strong Exception Guarantee violated after truncated load");

    ai::test::expect_throws<std::runtime_error>(
        [&]() { ai::io::load_checkpoint(trailing_path, dst, &dst_opt, &dst_sched, &loaded_meta); },
        "trailing-byte MiniLLM checkpoint must throw");
    assert_dst_intact("Strong Exception Guarantee violated after trailing-byte load");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::io::load_checkpoint(mismatch_path, dst, &dst_opt, &dst_sched, &loaded_meta); },
        "mismatched d_ff MiniLLM checkpoint must throw");
    assert_dst_intact("Strong Exception Guarantee violated after shape mismatch load");

    // 3. Valid reload preserves exact weight-tied Parameter* and grad storage while move-committing
    //    new Tensor storage into Parameter::data (Strong Exception Guarantee / alias safety).
    ai::io::load_checkpoint(valid_path, dst, &dst_opt, &dst_sched, &loaded_meta);
    AI_CHECK_MSG(loaded_meta == src_meta, "valid load_checkpoint must update metadata");
    ai::Parameter* const tied_after = find_tied_param(dst);
    AI_CHECK_MSG(tied_after == tied_before,
                 "embedding.weight Parameter* address changed after load_checkpoint");
    AI_CHECK_MSG(tied_after->grad.data() == tied_grad_before,
                 "embedding.weight grad pointer changed after load_checkpoint");

    // Confirm the reloaded embedding.weight memory is literally the matrix used by the output
    // projection by checking exact finite-difference gradient agreement on tied_after post-reload.
    const ai::Tensor weights = make_random_tensor(ai::TensorShape({2U, 3U, 11U}), 922U);
    dst.zero_grad();
    const ai::Tensor reloaded_logits = dst.forward_tokens(ids);
    dst.backward_tokens(weights);
    const ai::Tensor reloaded_tied_grad = tied_after->grad.clone();
    auto eval_reloaded_loss = [&]() -> double {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(dst.forward_tokens(ids), weights);
    };
    ai::test::check_finite_diff(tied_after->data,
                                reloaded_tied_grad,
                                eval_reloaded_loss,
                                1e-3f,
                                2e-3f,
                                5e-3f,
                                "post-reload tied embedding/LMHead gradient mismatch");

    // Mutate an unseen vocab row (id 10, never present in ids) directly through tied_after->data;
    // output logit column 10 must change while other columns stay bitwise identical, proving the
    // output projection reads directly from tied_after's exact storage address.
    constexpr std::size_t kUnseenToken = 10U;
    ai::Tensor orig_row = tied_after->data.slice(0U, kUnseenToken, kUnseenToken + 1U).contiguous();
    float* unseen_ptr =
        tied_after->data.data() + kUnseenToken * static_cast<std::size_t>(cfg.d_model);
    for (Eigen::Index c = 0; c < cfg.d_model; ++c) {
        unseen_ptr[c] += 2.0f;
    }
    ai::Tensor shifted_logits;
    {
        ai::NoGradGuard guard;
        shifted_logits = dst.forward_tokens(ids);
    }
    for (Eigen::Index c = 0; c < cfg.d_model; ++c) {
        unseen_ptr[c] = orig_row.data()[c];
    }
    bool unseen_col_changed = false;
    for (std::size_t b = 0U; b < 2U; ++b) {
        for (std::size_t t = 0U; t < 3U; ++t) {
            for (std::size_t v = 0U; v < 11U; ++v) {
                const float before = reloaded_logits.at({b, t, v});
                const float after = shifted_logits.at({b, t, v});
                if (v == kUnseenToken) {
                    if (before != after) {
                        unseen_col_changed = true;
                    }
                } else {
                    AI_CHECK_MSG(float_bitwise_equal(before, after),
                                 "mutating unseen tied row must only affect its LMHead logit col");
                }
            }
        }
    }
    AI_CHECK_MSG(unseen_col_changed,
                 "mutating embedding.weight post-reload must directly alter LMHead output logits");
}

void check_kv_equivalence_for_config(ai::NormType norm_type,
                                     ai::FFNType ffn_type,
                                     Eigen::Index n_heads,
                                     Eigen::Index n_kv_heads) {
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 19;
    cfg.d_model = 16;
    cfg.n_layers = 3;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = n_kv_heads;
    cfg.d_ff = 24;
    cfg.max_seq_len = 16;
    cfg.norm_type = norm_type;
    cfg.ffn_type = ffn_type;
    cfg.dropout = 0.0f;
    cfg.seed = 202U;

    ai::llm::MiniLLM model(cfg);
    model.set_training(false);

    const std::size_t batch = 2U;
    const std::size_t total_t = 9U;
    const ai::IntTensor full_ids =
        make_int_tensor(ai::TensorShape({batch, total_t}),
                        {1, 4, 0, 7, 18, 3, 2, 9, 5, 11, 6, 15, 0, 12, 8, 14, 1, 10});

    // forward_cached outside NoGradGuard must throw
    {
        ai::KVCache cache = model.make_kv_cache(batch);
        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(model.forward_cached(full_ids, cache)); },
            "forward_cached outside NoGradGuard must throw");
    }

    // forward_cached while is_training() == true must throw even under NoGradGuard
    {
        ai::TrainingModeGuard train_guard(model, true);
        ai::NoGradGuard no_grad;
        ai::KVCache cache = model.make_kv_cache(batch);
        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(model.forward_cached(full_ids, cache)); },
            "forward_cached while is_training() must throw");
    }

    ai::NoGradGuard no_grad;
    const ai::Tensor full_logits = model.forward_tokens(full_ids);

    // 1. Prefill [0, 4) + token-by-token decode [4, 9)
    ai::KVCache cache = model.make_kv_cache(batch);
    std::vector<const float*> k_ptrs;
    std::vector<const float*> v_ptrs;
    for (std::size_t l = 0; l < cache.num_layers(); ++l) {
        k_ptrs.push_back(cache.key_storage(l).data());
        v_ptrs.push_back(cache.value_storage(l).data());
    }

    const ai::IntTensor prefill = full_ids.slice(1, 0, 4).contiguous();
    const ai::Tensor prefill_logits = model.forward_cached(prefill, cache);
    AI_CHECK_MSG(max_abs_diff_slice(full_logits, 0, prefill_logits) < 1e-4f,
                 "prefill forward_cached logits diverged from full forward_tokens");
    assert_cache_storage_ptrs(cache, k_ptrs, v_ptrs);

    for (std::size_t pos = 4; pos < total_t; ++pos) {
        const ai::IntTensor step_tok = full_ids.slice(1, pos, pos + 1).contiguous();
        const ai::Tensor step_logits = model.forward_cached(step_tok, cache);
        AI_CHECK_MSG(step_logits.shape() == ai::TensorShape({batch, 1U, 19U}),
                     "single-step forward_cached shape mismatch");
        AI_CHECK_MSG(max_abs_diff_slice(full_logits, pos, step_logits) < 1e-4f,
                     "token-by-token forward_cached logits diverged from full forward_tokens");
        assert_cache_storage_ptrs(cache, k_ptrs, v_ptrs);
    }

    // 2. Reset + chunked prefill [0, 3), [3, 6), [6, 9)
    cache.reset();
    assert_cache_storage_ptrs(cache, k_ptrs, v_ptrs);
    for (const auto& [start, end] :
         std::vector<std::pair<std::size_t, std::size_t>>{{0, 3}, {3, 6}, {6, 9}}) {
        const ai::IntTensor chunk = full_ids.slice(1, start, end).contiguous();
        const ai::Tensor chunk_logits = model.forward_cached(chunk, cache);
        AI_CHECK_MSG(max_abs_diff_slice(full_logits, start, chunk_logits) < 1e-4f,
                     "chunked forward_cached logits diverged from full forward_tokens");
        assert_cache_storage_ptrs(cache, k_ptrs, v_ptrs);
    }

    // 3. Atomic rejection on non-uniform cursor and capacity overflow
    {
        ai::KVCache torn = model.make_kv_cache(batch, 6U);
        const ai::Tensor dummy_kv(
            ai::TensorShape({batch,
                             static_cast<std::size_t>(model.resolved_kv_heads()),
                             1U,
                             static_cast<std::size_t>(model.head_dim())}),
            0.0f);
        torn.append(0U, dummy_kv, dummy_kv);
        const ai::IntTensor one_tok = full_ids.slice(1, 0, 1).contiguous();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(model.forward_cached(one_tok, torn)); },
            "non-uniform KVCache layer cursors must throw");
        AI_CHECK_MSG(torn.seq_len(0) == 1U && torn.seq_len(1) == 0U,
                     "torn cache cursors must remain unmutated on rejection");

        ai::KVCache small = model.make_kv_cache(batch, 4U);
        const ai::IntTensor five_tok = full_ids.slice(1, 0, 5).contiguous();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(model.forward_cached(five_tok, small)); },
            "cache capacity overflow must throw");
        AI_CHECK_MSG(small.seq_len(0) == 0U, "small cache cursor must remain 0 on overflow");
    }
}

void test_forward_cached_equivalence() {
    check_kv_equivalence_for_config(ai::NormType::RMSNorm, ai::FFNType::SwiGLU, 4, 2);
    check_kv_equivalence_for_config(ai::NormType::LayerNorm, ai::FFNType::GELU, 4, 4);

    // Confirm forward_cached does not clobber an active training backward cache
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 11;
    cfg.d_model = 8;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.d_ff = 12;
    cfg.max_seq_len = 8;
    cfg.seed = 303U;

    ai::llm::MiniLLM model(cfg);
    const ai::IntTensor train_ids = make_int_tensor(ai::TensorShape({1U, 3U}), {1, 2, 3});
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({1U, 3U, 11U}), 304U);
    static_cast<void>(model.forward_tokens(train_ids));
    {
        ai::TrainingModeGuard mode_guard(model, false);
        ai::NoGradGuard no_grad;
        ai::KVCache cache = model.make_kv_cache(1U);
        static_cast<void>(model.forward_cached(train_ids, cache));
    }
    model.zero_grad();
    model.backward_tokens(dy);
}

void test_param_groups() {
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 13;
    cfg.d_model = 8;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = 16;
    cfg.max_seq_len = 8;
    cfg.norm_type = ai::NormType::LayerNorm;
    cfg.seed = 404U;

    ai::llm::MiniLLM model(cfg);
    const auto named = model.named_parameters();
    const auto groups = ai::llm::build_param_groups(model, 0.05f);
    AI_CHECK_MSG(groups.size() == 2U, "expected decay and no_decay groups");
    AI_CHECK_MSG(groups[0].weight_decay == 0.05f, "decay group weight_decay mismatch");
    AI_CHECK_MSG(groups[1].weight_decay == 0.0f, "no_decay group weight_decay must be 0.0f");

    std::unordered_set<const ai::Parameter*> decay_set;
    std::unordered_set<const ai::Parameter*> no_decay_set;
    for (ai::Parameter* p : groups[0].parameters) {
        AI_CHECK_MSG(decay_set.insert(p).second, "duplicate ptr in decay group");
    }
    for (ai::Parameter* p : groups[1].parameters) {
        AI_CHECK_MSG(no_decay_set.insert(p).second, "duplicate ptr in no_decay group");
    }
    AI_CHECK_MSG(decay_set.size() + no_decay_set.size() == named.size(),
                 "param groups union must match named_parameters()");

    for (const auto& [name, ptr] : named) {
        const bool expect_no_decay =
            (name == "bias") || ends_with(name, ".bias") || (ptr->data.rank() == 1);
        if (expect_no_decay) {
            AI_CHECK_MSG(no_decay_set.contains(ptr) && !decay_set.contains(ptr),
                         "1D/bias parameter must reside only in no_decay");
        } else {
            AI_CHECK_MSG(decay_set.contains(ptr) && !no_decay_set.contains(ptr),
                         "2D+ parameter (incl. tied embedding.weight) must reside only in decay");
        }
    }

    // Zero-gradient AdamW step shrinks decay and leaves no_decay bitwise identical
    std::vector<ai::Tensor> decay_before;
    std::vector<ai::Tensor> no_decay_before;
    for (ai::Parameter* p : groups[0].parameters) {
        decay_before.push_back(p->data.clone());
    }
    for (ai::Parameter* p : groups[1].parameters) {
        no_decay_before.push_back(p->data.clone());
    }
    ai::AdamW opt(ai::ParamGroups::from_vector(groups), 1e-2f, 0.9f, 0.999f, 1e-8f, 0.05f);
    opt.zero_grad();
    opt.step();
    for (std::size_t i = 0; i < groups[0].parameters.size(); ++i) {
        AI_CHECK_MSG(!tensors_bitwise_equal(groups[0].parameters[i]->data, decay_before[i]),
                     "decay parameter should shrink under AdamW zero-grad step");
    }
    for (std::size_t i = 0; i < groups[1].parameters.size(); ++i) {
        AI_CHECK_MSG(tensors_bitwise_equal(groups[1].parameters[i]->data, no_decay_before[i]),
                     "no_decay parameter must remain bitwise identical under zero-grad step");
    }
}

void test_eval_dropout_and_generate_edge_cases() {
    ai::BPETokenizer tok;
    tok.train(
        "Once upon a time there was a tiny cat. Once upon a time there was a tiny dog. ", 270U, 2U);

    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = static_cast<Eigen::Index>(tok.vocab_size());
    cfg.d_model = 16;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = 24;
    cfg.max_seq_len = 12;
    cfg.dropout = 0.5f;
    cfg.seed = 505U;

    ai::llm::MiniLLM model(cfg);
    AI_CHECK_MSG(model.is_training(), "model starts in training mode");

    // 1. evaluate_llm enforces eval mode via RAII even when dropout > 0 and restores training mode
    std::vector<std::int32_t> raw_ids = tok.encode(
        "Once upon a time there was a tiny cat. "
        "Once upon a time there was a tiny dog.");
    ai::TokenDataset val_ds(raw_ids, 6U);
    const auto eval1 = ai::llm::evaluate_llm(model, val_ds, 2U, 3U, 99U);
    AI_CHECK_MSG(model.is_training(), "evaluate_llm must restore training mode");
    const auto eval2 = ai::llm::evaluate_llm(model, val_ds, 2U, 3U, 99U);
    AI_CHECK_MSG(model.is_training(), "evaluate_llm must restore training mode on second call");
    AI_CHECK_MSG(eval1.loss == eval2.loss && eval1.perplexity == eval2.perplexity,
                 "evaluate_llm must be deterministic with dropout > 0");

    // 2. generate_stream enforces eval mode via RAII, deterministic with same seed, diverges with
    //    different seed when temperature > 0
    ai::SamplingConfig stoch{
        .temperature = 1.2f, .top_k = 0, .top_p = 1.0f, .repetition_penalty = 1.0f};
    std::string streamed_a;
    const auto g1 = ai::llm::generate_stream(
        model, tok, "Once", 6U, stoch, 42U, [&](std::int32_t, std::string_view piece) {
            streamed_a += piece;
        });
    AI_CHECK_MSG(model.is_training(), "generate_stream must restore training mode");
    const auto g2 = ai::llm::generate_stream(model, tok, "Once", 6U, stoch, 42U);
    AI_CHECK_MSG(
        g1.generated_ids == g2.generated_ids,
        "generate_stream must be deterministic with identical seed (even with dropout > 0)");
    AI_CHECK_MSG(!g1.stopped_on_max_seq_len, "should not hit max_seq_len when within budget");

    bool saw_divergence = false;
    for (std::uint32_t other_seed : {7U, 123U, 999U, 2025U}) {
        const auto g_other = ai::llm::generate_stream(model, tok, "Once", 6U, stoch, other_seed);
        if (g_other.generated_ids != g1.generated_ids) {
            saw_divergence = true;
            break;
        }
    }
    AI_CHECK_MSG(saw_divergence,
                 "generate_stream should diverge across different seeds when T > 0");

    // 3. max_new_tokens == 0 returns cleanly, yet still validates sampling_config first
    const auto g_zero =
        ai::llm::generate_stream(model, tok, "Once", 0U, ai::SamplingConfig::greedy(), 42U);
    AI_CHECK_MSG(
        g_zero.generated_ids.empty() && !g_zero.stopped_on_eos && !g_zero.stopped_on_max_seq_len,
        "max_new_tokens == 0 must return empty result");
    {
        ai::SamplingConfig bad_temp{.temperature = -0.5f};
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(ai::llm::generate_stream(model, tok, "Once", 0U, bad_temp, 42U));
            },
            "max_new_tokens == 0 must still reject negative temperature");
        ai::SamplingConfig bad_top_p{.top_p = 0.0f};
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(ai::llm::generate_stream(model, tok, "Once", 0U, bad_top_p, 42U));
            },
            "max_new_tokens == 0 must still reject top_p == 0");
        ai::SamplingConfig bad_rep{.repetition_penalty = 0.0f};
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(ai::llm::generate_stream(model, tok, "Once", 0U, bad_rep, 42U));
            },
            "max_new_tokens == 0 must still reject repetition_penalty == 0");
    }

    // 3b. Utf8StreamBuffer holds incomplete multi-byte codepoints across pieces and drains on flush
    {
        ai::llm::Utf8StreamBuffer buf;
        AI_CHECK_MSG(buf.push("ok ") == "ok ", "ASCII must emit immediately");
        // 2-byte UTF-8: 'á' = C3 A1
        AI_CHECK_MSG(buf.push("caf\xC3") == "caf", "leading 2-byte UTF-8 must be held back");
        AI_CHECK_MSG(buf.push("\xA1!") == "\xC3\xA1!", "completed 2-byte UTF-8 must emit");
        // 3-byte UTF-8: '€' = E2 82 AC
        AI_CHECK_MSG(buf.push("\xE2").empty(), "1/3 byte must be held back");
        AI_CHECK_MSG(buf.push("\x82").empty(), "2/3 byte must be held back");
        AI_CHECK_MSG(buf.push("\xAC") == "\xE2\x82\xAC", "3/3 byte must emit complete euro sign");
        // 4-byte UTF-8 emoji: U+1F600 = F0 9F 98 80
        AI_CHECK_MSG(buf.push("\xF0\x9F").empty(), "2/4 emoji bytes must be held back");
        AI_CHECK_MSG(buf.push("\x98\x80") == "\xF0\x9F\x98\x80",
                     "4/4 emoji bytes must emit complete emoji");
        // Invalid standalone/overlong/surrogate bytes release without stalling following ASCII
        AI_CHECK_MSG(buf.push("\x80X") == "\x80X", "bare continuation byte must not stall");
        AI_CHECK_MSG(buf.push("\xC0Y") == "\xC0Y", "overlong lead byte must not stall");
        AI_CHECK_MSG(buf.push("\xED\xA0Z") == "\xED\xA0Z", "UTF-16 surrogate must not stall");
        AI_CHECK_MSG(buf.push("\xF4\x90W") == "\xF4\x90W", "out-of-range U+110000 must not stall");
        // Incomplete tail drained cleanly on flush()
        AI_CHECK_MSG(buf.push("\xF0\x9F").empty(), "trailing incomplete emoji held");
        AI_CHECK_MSG(buf.flush() == "\xF0\x9F", "flush() must drain trailing bytes");
        AI_CHECK_MSG(buf.flush().empty(), "second flush() must be empty");
    }

    // 4. Empty prompt uses <bos> when configured
    const auto g_empty =
        ai::llm::generate_stream(model, tok, "", 2U, ai::SamplingConfig::greedy(), 42U);
    const auto bos_id = tok.bos_id();
    AI_CHECK_MSG(
        g_empty.prompt_ids.size() == 1U && bos_id.has_value() && g_empty.prompt_ids[0] == bos_id,
        "empty prompt must start with <bos> when configured");

    // 5. Empty prompt throws explicitly when <bos> is NOT configured
    {
        ai::BPETokenizer no_bos_tok(std::vector<std::string>{"<pad>", "<eos>"});
        ai::llm::MiniLLMConfig nb_cfg = cfg;
        nb_cfg.vocab_size = static_cast<Eigen::Index>(no_bos_tok.vocab_size());
        ai::llm::MiniLLM nb_model(nb_cfg);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(ai::llm::generate_stream(
                    nb_model, no_bos_tok, "", 2U, ai::SamplingConfig::greedy(), 42U));
            },
            "empty prompt without <bos> must throw std::invalid_argument");
    }

    // 6. Prompt exceeding max_seq_len throws before prefill
    const std::string long_prompt(32U, 'a');
    ai::test::expect_throws<std::out_of_range>(
        [&]() {
            static_cast<void>(ai::llm::generate_stream(
                model, tok, long_prompt, 4U, ai::SamplingConfig::greedy(), 42U));
        },
        "prompt longer than max_seq_len must throw std::out_of_range");
    AI_CHECK_MSG(model.is_training(), "training mode preserved after prompt overflow exception");

    // 7. Reaching max_seq_len during autoregressive decoding stops cleanly instead of throwing
    {
        ai::BPETokenizer no_eos_tok(std::vector<std::string>{"<bos>"});
        ai::llm::MiniLLMConfig ne_cfg = cfg;
        ne_cfg.vocab_size = static_cast<Eigen::Index>(no_eos_tok.vocab_size());
        ne_cfg.max_seq_len = 8;
        ai::llm::MiniLLM ne_model(ne_cfg);

        // Prompt length 6, max_seq_len 8, max_new_tokens 10 -> generates 3 tokens (pos 5, 6, 7),
        // then stops cleanly with stopped_on_max_seq_len == true
        std::size_t streamed_count = 0;
        const auto g_cap =
            ai::llm::generate_stream(ne_model,
                                     no_eos_tok,
                                     "abcdef",
                                     10U,
                                     ai::SamplingConfig::greedy(),
                                     42U,
                                     [&](std::int32_t, std::string_view) { ++streamed_count; });
        AI_CHECK_MSG(g_cap.prompt_tokens == 6U && g_cap.generated_tokens == 3U &&
                         streamed_count == 3U && g_cap.stopped_on_max_seq_len &&
                         !g_cap.stopped_on_eos,
                     "decode loop must stop cleanly at max_seq_len");

        // Prompt length == max_seq_len (8): emits 1 token from last valid position and stops cleanly
        const auto g_exact = ai::llm::generate_stream(
            ne_model, no_eos_tok, "abcdefgh", 5U, ai::SamplingConfig::greedy(), 42U);
        AI_CHECK_MSG(g_exact.prompt_tokens == 8U && g_exact.generated_tokens == 1U &&
                         g_exact.stopped_on_max_seq_len,
                     "prompt.size() == max_seq_len must emit 1 token and stop cleanly");
    }
}

void test_trainer_split_grad_accum_and_resume(const std::filesystem::path& dir) {
    // 1. Contiguous --val-split checks
    std::vector<std::int32_t> stream(100U);
    for (std::size_t i = 0; i < stream.size(); ++i) {
        stream[i] = static_cast<std::int32_t>(i % 17U);
    }
    const auto split = ai::llm::split_tokens_contiguous(stream, 4U, 0.1f);
    AI_CHECK_MSG(split.train.size() == 90U && split.val.size() == 10U, "90/10 split sizes wrong");
    AI_CHECK_MSG(split.train.back() == stream[89] && split.val.front() == stream[90],
                 "contiguous split boundary mismatch");

    const auto disabled = ai::llm::split_tokens_contiguous(stream, 4U, 0.0f);
    AI_CHECK_MSG(disabled.train.size() == 100U && disabled.val.empty(),
                 "val_split == 0 must disable split");

    const auto too_short = ai::llm::split_tokens_contiguous(stream, 20U, 0.1f);
    AI_CHECK_MSG(too_short.train.size() == 100U && too_short.val.empty(),
                 "too-short val tail must fall back to no split");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::llm::split_tokens_contiguous(stream, 4U, 1.0f)); },
        "val_split == 1.0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::llm::split_tokens_contiguous(stream, 4U, -0.1f)); },
        "negative val_split must throw");

    // 2. grad_accum_steps == 2 matches single micro-batch of size 2B on identical concatenated windows
    ai::llm::MiniLLMConfig cfg;
    cfg.vocab_size = 17;
    cfg.d_model = 8;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.d_ff = 16;
    cfg.max_seq_len = 8;
    cfg.seed = 606U;

    ai::TokenDataset ds(stream, 4U);
    {
        ai::llm::MiniLLM m_single(cfg);
        ai::llm::MiniLLM m_accum(cfg);

        const ai::TokenBatch b0 = ds.get_batch(std::vector<std::size_t>{0, 1});
        const ai::TokenBatch b1 = ds.get_batch(std::vector<std::size_t>{2, 3});
        const ai::TokenBatch b_all = ds.get_batch(std::vector<std::size_t>{0, 1, 2, 3});

        ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
        m_single.zero_grad();
        const ai::Tensor l_all = m_single.forward_tokens(b_all.input_ids);
        const float loss_all = loss_fn.forward(l_all, b_all.target_ids);
        m_single.backward_tokens(loss_fn.backward());

        m_accum.zero_grad();
        const ai::Tensor l0 = m_accum.forward_tokens(b0.input_ids);
        const float loss0 = loss_fn.forward(l0, b0.target_ids);
        ai::Tensor g0 = loss_fn.backward();
        for (std::size_t i = 0; i < g0.numel(); ++i) {
            g0.data()[i] *= 0.5f;
        }
        m_accum.backward_tokens(g0);

        const ai::Tensor l1 = m_accum.forward_tokens(b1.input_ids);
        const float loss1 = loss_fn.forward(l1, b1.target_ids);
        ai::Tensor g1 = loss_fn.backward();
        for (std::size_t i = 0; i < g1.numel(); ++i) {
            g1.data()[i] *= 0.5f;
        }
        m_accum.backward_tokens(g1);

        AI_CHECK_MSG(ai::test::approx_equal(loss_all, 0.5f * (loss0 + loss1), 1e-5f, 1e-4f),
                     "accumulated loss mismatch");
        const auto p_single = m_single.parameters();
        const auto p_accum = m_accum.parameters();
        for (std::size_t i = 0; i < p_single.size(); ++i) {
            AI_CHECK_MSG(
                ai::test::tensors_approx_equal(p_single[i]->grad, p_accum[i]->grad, 1e-4f, 1e-3f),
                "grad_accum gradients must match single full batch");
        }
    }

    // 3. Bitwise exact mid-schedule resume (uninterrupted 12 steps vs 6 + resume 6)
    const ai::TokenDataset train_ds(split.train, 4U);
    const ai::TokenDataset val_ds(split.val, 4U);

    ai::llm::MiniLLM m_full(cfg);
    auto g_full = ai::llm::build_param_groups(m_full, 0.01f);
    ai::AdamW opt_full(
        ai::ParamGroups::from_vector(std::move(g_full)), 5e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
    ai::WarmupCosineLR sched_full(opt_full, 3U, 12U, 5e-4f, 1.0f / 3.0f);

    ai::llm::LLMTrainOptions opts_full;
    opts_full.total_steps = 12U;
    opts_full.batch_size = 4U;
    opts_full.grad_accum_steps = 2U;
    opts_full.clip_norm = 1.0;
    opts_full.log_every = 1U;
    opts_full.eval_every = 6U;
    opts_full.eval_batches = 2U;
    opts_full.save_every = 6U;
    opts_full.seed = 707U;

    float full_step12_lr = 0.0f;
    const auto res_full = ai::llm::train_llm(m_full,
                                             opt_full,
                                             train_ds,
                                             opts_full,
                                             &sched_full,
                                             &val_ds,
                                             [&](const ai::llm::LLMStepMetrics& m) {
                                                 if (m.step == 12U) {
                                                     full_step12_lr = m.lr;
                                                 }
                                             });

    const std::filesystem::path save_dir = dir / "resume_unit";
    ai::llm::MiniLLM m_part1(cfg);
    auto g_p1 = ai::llm::build_param_groups(m_part1, 0.01f);
    ai::AdamW opt_p1(
        ai::ParamGroups::from_vector(std::move(g_p1)), 5e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
    ai::WarmupCosineLR sched_p1(opt_p1, 3U, 12U, 5e-4f, 1.0f / 3.0f);

    ai::llm::LLMTrainOptions opts_p1 = opts_full;
    opts_p1.stop_at_step = 6U;
    opts_p1.save_dir = save_dir;
    const auto res_p1 = ai::llm::train_llm(m_part1, opt_p1, train_ds, opts_p1, &sched_p1, &val_ds);
    AI_CHECK_MSG(res_p1.final_step == 6U && res_p1.best_step == 6U && res_p1.saved_latest &&
                     res_p1.saved_best,
                 "part 1 must stop at step 6 and save latest.ckpt + best.ckpt on eval step");
    AI_CHECK_MSG(res_full.best_step == 6U || res_full.best_step == 12U,
                 "best_step must only update on eval steps when val_dataset is provided");

    ai::llm::MiniLLM m_part2(cfg);
    auto g_p2 = ai::llm::build_param_groups(m_part2, 0.01f);
    ai::AdamW opt_p2(
        ai::ParamGroups::from_vector(std::move(g_p2)), 5e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
    ai::WarmupCosineLR sched_p2(opt_p2, 3U, 12U, 5e-4f, 1.0f / 3.0f);
    ai::io::Metadata loaded;
    ai::io::load_checkpoint(save_dir / "latest.ckpt", m_part2, &opt_p2, &sched_p2, &loaded);
    AI_CHECK_MSG(loaded.at("step") == "6", "saved step metadata must be 6");
    AI_CHECK_MSG(loaded.at("seed") == "707", "saved seed metadata must be 707");
    AI_CHECK_MSG(loaded.at("batch_size") == "4", "saved batch_size metadata must be 4");
    AI_CHECK_MSG(loaded.at("grad_accum_steps") == "2", "saved grad_accum_steps metadata must be 2");

    // 4. Double-precision perplexity/loss metadata does not overflow float when loss > 88.72
    {
        const std::filesystem::path high_dir = dir / "high_loss_meta";
        ai::llm::MiniLLM m_hi(cfg);
        for (ai::Parameter* p : m_hi.parameters()) {
            if (p->data.rank() == 2) {
                p->data.fill(0.0f);
            }
        }
        // Push tied embedding row 0 strongly negative and row 1 strongly positive for huge loss
        auto named = m_hi.named_parameters();
        for (const auto& [name, p] : named) {
            if (name == "embedding.weight") {
                for (std::size_t r = 0; r < p->data.dim(0); ++r) {
                    for (std::size_t c = 0; c < p->data.dim(1); ++c) {
                        p->data.data()[r * p->data.dim(1) + c] = (r == 0U) ? -25.0f : 25.0f;
                    }
                }
            }
        }
        // Use a tiny dataset whose target is token 0 while inputs drive logits toward row 1
        std::vector<std::int32_t> hi_tokens = {1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
        ai::TokenDataset hi_ds(hi_tokens, 4U);
        auto g_hi = ai::llm::build_param_groups(m_hi, 0.0f);
        ai::AdamW opt_hi(ai::ParamGroups::from_vector(std::move(g_hi)), 0.0f);
        ai::llm::LLMTrainOptions opts_hi;
        opts_hi.total_steps = 1U;
        opts_hi.batch_size = 2U;
        opts_hi.save_every = 1U;
        opts_hi.save_dir = high_dir;
        opts_hi.clip_norm = std::nullopt;
        const auto res_hi = ai::llm::train_llm(m_hi, opt_hi, hi_ds, opts_hi);
        const ai::io::Metadata hi_meta = ai::io::read_checkpoint_metadata(high_dir / "latest.ckpt");
        AI_CHECK_MSG(res_hi.last_loss > 88.72,
                     "test setup requires loss > 88.72 to detect float32 perplexity overflow");
        AI_CHECK_MSG(hi_meta.at("perplexity") != "inf" && hi_meta.at("perplexity") != "+inf",
                     "checkpoint perplexity metadata must remain finite in double precision");
        const double parsed_ppl = std::stod(hi_meta.at("perplexity"));
        AI_CHECK_MSG(std::isfinite(parsed_ppl) && parsed_ppl > 1e38,
                     "checkpoint perplexity metadata must preserve values exceeding FLT_MAX");
    }

    ai::llm::LLMTrainOptions opts_p2 = opts_full;
    opts_p2.start_step = 6U;
    opts_p2.initial_best_loss = res_p1.best_loss;
    float part2_step12_lr = 0.0f;
    const auto res_p2 = ai::llm::train_llm(m_part2,
                                           opt_p2,
                                           train_ds,
                                           opts_p2,
                                           &sched_p2,
                                           &val_ds,
                                           [&](const ai::llm::LLMStepMetrics& m) {
                                               if (m.step == 12U) {
                                                   part2_step12_lr = m.lr;
                                               }
                                           });

    AI_CHECK_MSG(float_bitwise_equal(full_step12_lr, part2_step12_lr),
                 "resumed step 12 LR must be bitwise identical to uninterrupted run");
    AI_CHECK_MSG(res_full.last_loss == res_p2.last_loss,
                 "resumed step 12 loss must match uninterrupted run");
    const auto pf = m_full.parameters();
    const auto pr = m_part2.parameters();
    for (std::size_t i = 0; i < pf.size(); ++i) {
        AI_CHECK_MSG(tensors_bitwise_equal(pf[i]->data, pr[i]->data),
                     "resumed weights must be bitwise identical to uninterrupted run");
    }
}

void test_cli_parse_args() {
    // Help and usage_text content
    {
        ArgvBuilder args({"ai_llm", "--help"});
        const auto cfg = ai::llm::parse_args(args.argc(), args.argv());
        AI_CHECK_MSG(cfg.subcommand == ai::llm::Subcommand::Help, "--help must select Help");
        const std::string help = ai::llm::usage_text("ai_llm");
        AI_CHECK_MSG(help.find("-h") != std::string::npos &&
                         help.find("--help") != std::string::npos &&
                         help.find("min(steps, max(1, steps/10))") != std::string::npos,
                     "usage_text must document -h/--help and exact --warmup-steps formula");
    }

    // Tokenize
    {
        ArgvBuilder args({"ai_llm",
                          "tokenize",
                          "--input",
                          "corpus.txt",
                          "--vocab-size",
                          "512",
                          "--out-tokenizer",
                          "bpe.bin",
                          "--out-tokens",
                          "data.bin"});
        const auto cfg = ai::llm::parse_args(args.argc(), args.argv());
        AI_CHECK_MSG(cfg.subcommand == ai::llm::Subcommand::Tokenize, "expected Tokenize");
        AI_CHECK_MSG(cfg.tokenize.vocab_size == 512U && cfg.tokenize.input_path == "corpus.txt" &&
                         cfg.tokenize.out_tokenizer_path == "bpe.bin" &&
                         cfg.tokenize.out_tokens_path == "data.bin",
                     "tokenize flags mismatch");
    }

    // Train with exact prompt flags
    {
        ArgvBuilder args({"ai_llm",         "train",   "--tokens",     "data.bin",
                          "--tokenizer",    "bpe.bin", "--layers",     "4",
                          "--heads",        "4",       "--kv-heads",   "2",
                          "--d-model",      "128",     "--seq-len",    "128",
                          "--batch-size",   "16",      "--grad-accum", "2",
                          "--steps",        "500",     "--lr",         "3e-4",
                          "--warmup-steps", "50",      "--clip-norm",  "1.0",
                          "--save-dir",     "ckpts/",  "--resume",     "ckpts/latest.ckpt"});
        const auto cfg = ai::llm::parse_args(args.argc(), args.argv());
        AI_CHECK_MSG(cfg.subcommand == ai::llm::Subcommand::Train, "expected Train");
        AI_CHECK_MSG(cfg.train.n_layers == 4U && cfg.train.n_heads == 4 &&
                         cfg.train.n_kv_heads == 2 && cfg.train.d_model == 128 &&
                         cfg.train.seq_len == 128 && cfg.train.batch_size == 16U &&
                         cfg.train.grad_accum_steps == 2U && cfg.train.steps == 500U &&
                         cfg.train.warmup_steps == 50U && cfg.train.resume_path.has_value() &&
                         !cfg.train.min_lr_explicit,
                     "train flags mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.train.val_split, 0.1f, 1e-6f),
                     "default --val-split must be 0.1");
    }

    // Generate with exact prompt flags
    {
        ArgvBuilder args({"ai_llm",           "generate", "--checkpoint",  "ckpts/best.ckpt",
                          "--tokenizer",      "bpe.bin",  "--prompt",      "Once upon",
                          "--max-new-tokens", "64",       "--temperature", "0.8",
                          "--top-k",          "40",       "--top-p",       "0.9",
                          "--rep-penalty",    "1.1",      "--seed",        "42"});
        const auto cfg = ai::llm::parse_args(args.argc(), args.argv());
        AI_CHECK_MSG(cfg.subcommand == ai::llm::Subcommand::Generate, "expected Generate");
        AI_CHECK_MSG(cfg.generate.prompt == "Once upon" && cfg.generate.max_new_tokens == 64U &&
                         cfg.generate.sampling.top_k == 40U && cfg.generate.seed == 42U,
                     "generate flags mismatch");
    }

    // Error rejections
    auto expect_bad = [](std::vector<std::string> raw, const char* msg) {
        ArgvBuilder args(std::move(raw));
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::llm::parse_args(args.argc(), args.argv())); }, msg);
    };

    expect_bad({"ai_llm"}, "missing subcommand must throw");
    expect_bad({"ai_llm", "unknown"}, "unknown subcommand must throw");
    expect_bad({"ai_llm", "tokenize", "--input", "a.txt"}, "missing required tokenize flags");
    expect_bad({"ai_llm",
                "train",
                "--tokens",
                "d.bin",
                "--tokenizer",
                "b.bin",
                "--val-tokens",
                "v.bin",
                "--val-split",
                "0.2"},
               "explicit --val-split with --val-tokens must throw");
    expect_bad(
        {"ai_llm", "train", "--tokens", "d.bin", "--tokenizer", "b.bin", "--val-split", "1.0"},
        "--val-split == 1.0 must throw");
    expect_bad({"ai_llm",
                "train",
                "--tokens",
                "d.bin",
                "--tokenizer",
                "b.bin",
                "--steps",
                "10",
                "--stop-at-step",
                "11"},
               "--stop-at-step > --steps must throw");
    expect_bad({"ai_llm",
                "train",
                "--tokens",
                "d.bin",
                "--tokenizer",
                "b.bin",
                "--d-model",
                "6",
                "--heads",
                "2"},
               "odd head_dim must throw");
    expect_bad({"ai_llm",
                "train",
                "--tokens",
                "d.bin",
                "--tokenizer",
                "b.bin",
                "--kv-heads",
                "2147483648"},
               "--kv-heads > INT32_MAX must throw");
    expect_bad(
        {"ai_llm", "train", "--tokens", "d.bin", "--tokenizer", "b.bin", "--d-ff", "2147483648"},
        "--d-ff > INT32_MAX must throw");
    expect_bad({"ai_llm",
                "train",
                "--tokens",
                "d.bin",
                "--tokenizer",
                "b.bin",
                "--lr",
                "1e-3",
                "--min-lr",
                "2e-3"},
               "--min-lr > --lr must throw");
    expect_bad({"ai_llm", "train", "--tokens", "d.bin", "--tokenizer", "b.bin", "--min-lr", "1e-2"},
               "--min-lr > default --lr must throw");
    expect_bad({"ai_llm",
                "train",
                "--tokens",
                "d.bin",
                "--tokenizer",
                "b.bin",
                "--resume",
                "c.ckpt",
                "--lr",
                "1e-3",
                "--min-lr",
                "2e-3"},
               "--min-lr > explicit --lr on --resume must throw");
    // On --resume without explicit --lr, --min-lr is allowed (checkpoint supplies actual lr)
    {
        ArgvBuilder args({"ai_llm",
                          "train",
                          "--tokens",
                          "d.bin",
                          "--tokenizer",
                          "b.bin",
                          "--resume",
                          "c.ckpt",
                          "--min-lr",
                          "1e-3"});
        const auto cfg = ai::llm::parse_args(args.argc(), args.argv());
        AI_CHECK_MSG(cfg.train.min_lr_explicit && !cfg.train.lr_explicit,
                     "--resume with --min-lr only must parse cleanly");
    }
    expect_bad({"ai_llm",
                "generate",
                "--checkpoint",
                "c.ckpt",
                "--tokenizer",
                "b.bin",
                "--prompt",
                "hi",
                "--top-p",
                "0.0"},
               "top_p == 0.0 must throw");

    // Dataset CRC32 determinism, sensitivity, and 8-char lowercase hex formatting
    {
        const std::vector<std::int32_t> a{1, 2, 3, 4, 5};
        const std::vector<std::int32_t> b{1, 2, 3, 4, 6};
        const std::string crc_a1 = ai::llm::compute_dataset_crc32(a);
        const std::string crc_a2 = ai::llm::compute_dataset_crc32(a);
        const std::string crc_b = ai::llm::compute_dataset_crc32(b);
        AI_CHECK_MSG(crc_a1.size() == 8U && crc_a1 == crc_a2 && crc_a1 != crc_b,
                     "compute_dataset_crc32 must be deterministic, sensitive, and 8 hex chars");
    }

    // Tokenizer fingerprint determinism and sensitivity
    ai::BPETokenizer t1;
    t1.train("aaaa bbbb cccc aaaa bbbb", 262U, 2U);
    ai::BPETokenizer t2;
    t2.train("aaaa bbbb cccc aaaa bbbb", 262U, 2U);
    ai::BPETokenizer t3;
    t3.train("xxxx yyyy zzzz xxxx yyyy", 262U, 2U);
    AI_CHECK_MSG(
        ai::llm::compute_tokenizer_fingerprint(t1) == ai::llm::compute_tokenizer_fingerprint(t2),
        "identical tokenizers must share fingerprint");
    AI_CHECK_MSG(
        ai::llm::compute_tokenizer_fingerprint(t1) != ai::llm::compute_tokenizer_fingerprint(t3),
        "different tokenizers must produce different fingerprints");
}

}  // namespace

int main() {
    ai::test::TempDirGuard temp("llm_model_suite");
    test_config_and_weight_tying_grad_check();
    test_forced_eos_and_split_utf8_streaming();
    test_weight_tied_identity_and_corrupt_load_strong_guarantee(temp.path());
    test_forward_cached_equivalence();
    test_param_groups();
    test_eval_dropout_and_generate_edge_cases();
    test_trainer_split_grad_accum_and_resume(temp.path());
    test_cli_parse_args();
    std::cout << "MiniLLM model tests passed.\n";
    return 0;
}
