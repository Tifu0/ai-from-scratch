#include "ai/kv_cache.hpp"
#include "ai/mha.hpp"
#include "ai/module.hpp"
#include "ai/tensor.hpp"
#include "ai/transformer.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

ai::Tensor make_random_tensor(const ai::TensorShape& shape,
                              std::uint32_t seed,
                              float low = -1.0f,
                              float high = 1.0f) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dist(rng);
    }
    return t;
}

float max_abs_diff(const ai::Tensor& a, const ai::Tensor& b) {
    if (a.shape() != b.shape()) {
        return std::numeric_limits<float>::infinity();
    }
    if (a.empty()) {
        return 0.0f;
    }
    const ai::Tensor ac = a.contiguous();
    const ai::Tensor bc = b.contiguous();
    const float* pa = ac.data();
    const float* pb = bc.data();
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < ac.numel(); ++i) {
        if (!std::isfinite(pa[i]) || !std::isfinite(pb[i])) {
            return std::numeric_limits<float>::infinity();
        }
        max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
    }
    return max_diff;
}

bool all_finite(const ai::Tensor& t) {
    const ai::Tensor tc = t.contiguous();
    const float* ptr = tc.data();
    for (std::size_t i = 0; i < tc.numel(); ++i) {
        if (!std::isfinite(ptr[i])) {
            return false;
        }
    }
    return true;
}

bool is_aligned(const void* ptr, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0;
}

void assert_storage_ptrs_match(const ai::KVCache& cache,
                               const std::vector<const float*>& key_ptrs,
                               const std::vector<const float*>& val_ptrs) {
    AI_CHECK(key_ptrs.size() == cache.num_layers());
    AI_CHECK(val_ptrs.size() == cache.num_layers());
    for (std::size_t layer = 0; layer < cache.num_layers(); ++layer) {
        AI_CHECK(cache.key_storage(layer).data() == key_ptrs[layer]);
        AI_CHECK(cache.value_storage(layer).data() == val_ptrs[layer]);
    }
}

void copy_block_parameters(ai::TransformerDecoderBlock& src, ai::TransformerDecoderBlock& dst) {
    const auto p_src = src.parameters();
    const auto p_dst = dst.parameters();
    AI_CHECK(p_src.size() == p_dst.size());
    for (std::size_t i = 0; i < p_src.size(); ++i) {
        p_dst[i]->data.copy_from(p_src[i]->data);
    }
}

void copy_mha_parameters(ai::MultiHeadAttention& src, ai::MultiHeadAttention& dst) {
    const auto p_src = src.parameters();
    const auto p_dst = dst.parameters();
    AI_CHECK(p_src.size() == p_dst.size());
    for (std::size_t i = 0; i < p_src.size(); ++i) {
        p_dst[i]->data.copy_from(p_src[i]->data);
    }
}

void check_kv_zero_copy_case(std::size_t num_layers,
                             std::size_t batch_size,
                             std::size_t n_heads,
                             std::size_t n_kv_heads,
                             std::size_t max_seq_len,
                             std::size_t head_dim,
                             std::uint32_t seed) {
    ai::KVCache cache(num_layers, batch_size, n_kv_heads, max_seq_len, head_dim);
    AI_CHECK(cache.num_layers() == num_layers);
    AI_CHECK(cache.batch_size() == batch_size);
    AI_CHECK(cache.n_kv_heads() == n_kv_heads);
    AI_CHECK(cache.max_seq_len() == max_seq_len);
    AI_CHECK(cache.head_dim() == head_dim);

    std::vector<const float*> init_key_ptrs(num_layers, nullptr);
    std::vector<const float*> init_val_ptrs(num_layers, nullptr);
    for (std::size_t l = 0; l < num_layers; ++l) {
        AI_CHECK(cache.seq_len(l) == 0);
        AI_CHECK(cache.keys(l).empty());
        AI_CHECK(cache.values(l).empty());
        init_key_ptrs[l] = cache.key_storage(l).data();
        init_val_ptrs[l] = cache.value_storage(l).data();
        AI_CHECK(init_key_ptrs[l] != nullptr);
        AI_CHECK(init_val_ptrs[l] != nullptr);
        AI_CHECK(init_key_ptrs[l] != init_val_ptrs[l]);
        AI_CHECK(is_aligned(init_key_ptrs[l], ai::kTensorAlignment));
        AI_CHECK(is_aligned(init_val_ptrs[l], ai::kTensorAlignment));
        for (std::size_t prev = 0; prev < l; ++prev) {
            AI_CHECK(init_key_ptrs[l] != init_key_ptrs[prev]);
            AI_CHECK(init_val_ptrs[l] != init_val_ptrs[prev]);
        }
    }

    const std::size_t t1 = 3;
    const ai::Tensor k0 = make_random_tensor({batch_size, n_kv_heads, t1, head_dim}, seed);
    const ai::Tensor v0 = make_random_tensor({batch_size, n_kv_heads, t1, head_dim}, seed + 1U);
    cache.append(0, k0, v0);

    // Per-layer cursor independence: other layers remain empty.
    AI_CHECK(cache.seq_len(0) == t1);
    for (std::size_t l = 1; l < num_layers; ++l) {
        AI_CHECK(cache.seq_len(l) == 0);
        AI_CHECK(cache.keys(l).empty());
        AI_CHECK(cache.values(l).empty());
    }

    const ai::Tensor k_view = cache.keys(0);
    const ai::Tensor v_view = cache.values(0);
    AI_CHECK(k_view.shape() == ai::TensorShape({batch_size, n_kv_heads, t1, head_dim}));
    AI_CHECK(v_view.shape() == ai::TensorShape({batch_size, n_kv_heads, t1, head_dim}));
    AI_CHECK(k_view.data() == cache.key_storage(0).data());
    AI_CHECK(v_view.data() == cache.value_storage(0).data());
    AI_CHECK(!k_view.is_contiguous());
    AI_CHECK(!v_view.is_contiguous());

    const std::size_t expected_head_stride = max_seq_len * head_dim;
    const std::size_t expected_batch_stride = n_kv_heads * expected_head_stride;
    AI_CHECK(k_view.strides()[0] == expected_batch_stride);
    AI_CHECK(k_view.strides()[1] == expected_head_stride);
    AI_CHECK(k_view.strides()[2] == head_dim);
    AI_CHECK(k_view.strides()[3] == 1);
    AI_CHECK(v_view.strides()[0] == expected_batch_stride);
    AI_CHECK(v_view.strides()[1] == expected_head_stride);
    AI_CHECK(v_view.strides()[2] == head_dim);
    AI_CHECK(v_view.strides()[3] == 1);
    AI_CHECK(ai::test::tensors_approx_equal(k_view, k0, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(v_view, v0, 0.0f, 0.0f));

    // Direct SDPA verification against contiguous clones on the non-contiguous KVCache view.
    const ai::Tensor q = make_random_tensor({batch_size, n_heads, 1, head_dim}, seed + 2U);
    const ai::Tensor k_compact = k_view.clone();
    const ai::Tensor v_compact = v_view.clone();
    ai::IntTensor mask(ai::TensorShape({batch_size, t1}), 0);
    mask.at({0, 1}) = 1;
    mask.at({batch_size - 1, 0}) = 1;
    for (const auto& opt_mask :
         std::vector<std::optional<ai::IntTensor>>{std::nullopt, std::optional{mask}}) {
        ai::ScaledDotProductAttention s_view;
        ai::ScaledDotProductAttention s_ref;
        ai::NoGradGuard guard;
        const auto o_view = s_view.forward(q, k_view, v_view, true, opt_mask, t1 - 1, false);
        const auto o_ref = s_ref.forward(q, k_compact, v_compact, true, opt_mask, t1 - 1, false);
        AI_CHECK(o_view.weights.empty());
        AI_CHECK(all_finite(o_view.output));
        AI_CHECK(ai::test::tensors_approx_equal(o_view.output, o_ref.output, 0.0f, 0.0f));
    }

    // Fill layer 0 up to max_seq_len and verify full view becomes contiguous without reallocation.
    const std::size_t rem = max_seq_len - t1;
    const ai::Tensor k_rem = make_random_tensor({batch_size, n_kv_heads, rem, head_dim}, seed + 3U);
    const ai::Tensor v_rem = make_random_tensor({batch_size, n_kv_heads, rem, head_dim}, seed + 4U);
    cache.append(0, k_rem, v_rem);
    AI_CHECK(cache.seq_len(0) == max_seq_len);
    const ai::Tensor k_full = cache.keys(0);
    const ai::Tensor v_full = cache.values(0);
    AI_CHECK(k_full.data() == init_key_ptrs[0]);
    AI_CHECK(v_full.data() == init_val_ptrs[0]);
    AI_CHECK(k_full.is_contiguous());
    AI_CHECK(v_full.is_contiguous());
    AI_CHECK(ai::test::tensors_approx_equal(k_full.slice(2, 0, t1), k0, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(k_full.slice(2, t1, max_seq_len), k_rem, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(v_full.slice(2, 0, t1), v0, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(v_full.slice(2, t1, max_seq_len), v_rem, 0.0f, 0.0f));
    assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);

    // Independent cursor values across remaining layers.
    for (std::size_t l = 1; l < num_layers; ++l) {
        const std::size_t len = std::min(l + 1, max_seq_len - 1);
        const ai::Tensor kl = make_random_tensor({batch_size, n_kv_heads, len, head_dim},
                                                 seed + 10U + static_cast<std::uint32_t>(l));
        const ai::Tensor vl = make_random_tensor({batch_size, n_kv_heads, len, head_dim},
                                                 seed + 20U + static_cast<std::uint32_t>(l));
        cache.append(l, kl, vl);
        AI_CHECK(cache.seq_len(l) == len);
        AI_CHECK(cache.keys(l).data() == init_key_ptrs[l]);
        AI_CHECK(!cache.keys(l).is_contiguous());
        AI_CHECK(ai::test::tensors_approx_equal(cache.keys(l), kl, 0.0f, 0.0f));
        AI_CHECK(ai::test::tensors_approx_equal(cache.values(l), vl, 0.0f, 0.0f));
    }

    cache.reset();
    assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
    for (std::size_t l = 0; l < num_layers; ++l) {
        AI_CHECK(cache.seq_len(l) == 0);
        AI_CHECK(cache.keys(l).empty());
        AI_CHECK(cache.values(l).empty());
    }
}

void test_kv_cache_zero_copy_and_strides() {
    // GQA with B > 1 and n_kv_heads > 1
    check_kv_zero_copy_case(3, 3, 6, 2, 12, 8, 100U);
    // MHA with B > 1 and n_kv_heads == n_heads > 1
    check_kv_zero_copy_case(1, 3, 4, 4, 10, 4, 200U);
    // MQA with B > 1 and n_kv_heads == 1
    check_kv_zero_copy_case(2, 3, 4, 1, 12, 8, 250U);
}

void run_mha_schedule_check(ai::MultiHeadAttention& mha,
                            ai::KVCache& cache,
                            const ai::Tensor& x,
                            const ai::Tensor& ref,
                            const std::vector<std::pair<std::size_t, std::size_t>>& ranges,
                            float tol) {
    const std::vector<const float*> init_key_ptrs{cache.key_storage(0).data()};
    const std::vector<const float*> init_val_ptrs{cache.value_storage(0).data()};
    AI_CHECK(init_key_ptrs[0] != nullptr);
    AI_CHECK(init_val_ptrs[0] != nullptr);

    for (const auto& [start, end] : ranges) {
        const ai::Tensor chunk = x.slice(1, start, end).contiguous();
        const ai::Tensor out = mha.forward_cached(chunk, cache, 0);
        AI_CHECK(cache.seq_len(0) == end);
        assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
        const ai::Tensor ref_slice = ref.slice(1, start, end);
        const float delta = max_abs_diff(out, ref_slice);
        AI_CHECK_MSG(delta < tol, "MHA forward_cached mismatch vs full forward");
    }
    cache.reset();
    AI_CHECK(cache.seq_len(0) == 0);
    assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
}

void verify_mha_cached_case(const ai::MultiHeadAttentionConfig& cfg,
                            std::size_t batch_size,
                            std::size_t seq_len,
                            std::size_t max_seq_len,
                            std::uint32_t data_seed) {
    ai::MultiHeadAttention mha(cfg);
    mha.set_training(false);

    const std::size_t d_model = static_cast<std::size_t>(cfg.embed_dim);
    const std::size_t n_kv_heads = static_cast<std::size_t>(mha.n_kv_heads());
    const std::size_t head_dim = static_cast<std::size_t>(mha.head_dim());
    const ai::Tensor x = make_random_tensor({batch_size, seq_len, d_model}, data_seed);

    ai::NoGradGuard guard;
    const ai::Tensor ref = mha.forward(x);
    ai::KVCache cache(1, batch_size, n_kv_heads, max_seq_len, head_dim);

    // 1. Prefill [0, 4) + token-by-token decode [4, T)
    std::vector<std::pair<std::size_t, std::size_t>> prefill_decode{{0, 4}};
    for (std::size_t t = 4; t < seq_len; ++t) {
        prefill_decode.emplace_back(t, t + 1);
    }
    run_mha_schedule_check(mha, cache, x, ref, prefill_decode, 1e-4f);

    // 2. Chunked prefill [0, 3), [3, 7), [7, T)
    const std::vector<std::pair<std::size_t, std::size_t>> chunked{{0, 3}, {3, 7}, {7, seq_len}};
    run_mha_schedule_check(mha, cache, x, ref, chunked, 1e-4f);

    // 3. Single-token prefill [0, 1) + token-by-token decode [1, T)
    std::vector<std::pair<std::size_t, std::size_t>> single_step;
    single_step.reserve(seq_len);
    for (std::size_t t = 0; t < seq_len; ++t) {
        single_step.emplace_back(t, t + 1);
    }
    run_mha_schedule_check(mha, cache, x, ref, single_step, 1e-4f);

    // Verify deterministic repeat after reset().
    const ai::Tensor rep_first = mha.forward_cached(x.slice(1, 0, 4).contiguous(), cache, 0);
    AI_CHECK(max_abs_diff(rep_first, ref.slice(1, 0, 4)) < 1e-4f);
}

void test_mha_forward_cached_equivalence() {
    // B=1, MHA, no RoPE
    verify_mha_cached_case(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 16,
            .n_heads = 4,
            .n_kv_heads = 4,
            .is_causal = true,
            .use_bias = true,
            .use_rope = false,
            .seed = 300U,
        },
        1,
        11,
        16,
        301U);

    // B=1, MHA, with RoPE
    verify_mha_cached_case(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 16,
            .n_heads = 4,
            .n_kv_heads = 4,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 310U,
        },
        1,
        11,
        16,
        311U);

    // B=1, GQA (H=8, H_kv=2), with RoPE
    verify_mha_cached_case(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 32,
            .n_heads = 8,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 320U,
        },
        1,
        11,
        16,
        321U);

    // B=3 (>1), GQA (H=6, H_kv=2, n_kv_heads>1), with RoPE
    verify_mha_cached_case(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 24,
            .n_heads = 6,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_bias = true,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 330U,
        },
        3,
        11,
        16,
        331U);

    // B=2, MQA (H=4, H_kv=1), with RoPE
    verify_mha_cached_case(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 16,
            .n_heads = 4,
            .n_kv_heads = 1,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 335U,
        },
        2,
        11,
        16,
        336U);

    // B=2, MQA (H=4, H_kv=1), without RoPE
    verify_mha_cached_case(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 16,
            .n_heads = 4,
            .n_kv_heads = 1,
            .is_causal = true,
            .use_bias = true,
            .use_rope = false,
            .seed = 337U,
        },
        2,
        11,
        16,
        338U);

    // Eval mode with configured attn_dropout > 0 matches zero-dropout full forward.
    const ai::MultiHeadAttentionConfig drop_cfg{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 2,
        .is_causal = true,
        .attn_dropout = 0.5f,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .seed = 340U,
    };
    ai::MultiHeadAttentionConfig zero_cfg = drop_cfg;
    zero_cfg.attn_dropout = 0.0f;
    ai::MultiHeadAttention mha_drop(drop_cfg);
    ai::MultiHeadAttention mha_zero(zero_cfg);
    copy_mha_parameters(mha_drop, mha_zero);
    mha_drop.set_training(false);
    mha_zero.set_training(false);
    const ai::Tensor x = make_random_tensor({2, 9, 16}, 341U);
    ai::NoGradGuard guard;
    const ai::Tensor ref = mha_zero.forward(x);
    ai::KVCache cache(1, 2, 2, 16, 4);
    run_mha_schedule_check(
        mha_drop, cache, x, ref, {{0, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 9}}, 1e-4f);
}

void run_decoder_schedule_check(ai::TransformerDecoderBlock& block,
                                ai::KVCache& cache,
                                const ai::Tensor& x,
                                const ai::Tensor& ref,
                                const std::vector<std::pair<std::size_t, std::size_t>>& ranges,
                                float tol) {
    const std::vector<const float*> init_key_ptrs{cache.key_storage(0).data()};
    const std::vector<const float*> init_val_ptrs{cache.value_storage(0).data()};
    for (const auto& [start, end] : ranges) {
        const ai::Tensor chunk = x.slice(1, start, end).contiguous();
        const ai::Tensor out = block.forward_cached(chunk, cache, 0);
        AI_CHECK(cache.seq_len(0) == end);
        assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
        AI_CHECK_MSG(max_abs_diff(out, ref.slice(1, start, end)) < tol,
                     "TransformerDecoderBlock forward_cached mismatch vs full forward");
    }
    cache.reset();
    AI_CHECK(cache.seq_len(0) == 0);
    assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
}

void verify_decoder_cached_case(const ai::TransformerBlockConfig& cfg,
                                std::size_t batch_size,
                                std::size_t seq_len,
                                std::size_t max_seq_len,
                                std::uint32_t data_seed) {
    ai::TransformerDecoderBlock block(cfg);
    block.set_training(false);

    const std::size_t d_model = static_cast<std::size_t>(cfg.d_model);
    const std::size_t n_kv_heads = static_cast<std::size_t>(block.n_kv_heads());
    const std::size_t head_dim = d_model / static_cast<std::size_t>(cfg.n_heads);
    const ai::Tensor x = make_random_tensor({batch_size, seq_len, d_model}, data_seed);

    ai::NoGradGuard guard;
    const ai::Tensor ref = block.forward(x);
    ai::KVCache cache(1, batch_size, n_kv_heads, max_seq_len, head_dim);

    std::vector<std::pair<std::size_t, std::size_t>> prefill_decode{{0, 4}};
    for (std::size_t t = 4; t < seq_len; ++t) {
        prefill_decode.emplace_back(t, t + 1);
    }
    run_decoder_schedule_check(block, cache, x, ref, prefill_decode, 1e-4f);

    const std::vector<std::pair<std::size_t, std::size_t>> chunked{{0, 3}, {3, 7}, {7, seq_len}};
    run_decoder_schedule_check(block, cache, x, ref, chunked, 1e-4f);

    std::vector<std::pair<std::size_t, std::size_t>> single_step;
    single_step.reserve(seq_len);
    for (std::size_t t = 0; t < seq_len; ++t) {
        single_step.emplace_back(t, t + 1);
    }
    run_decoder_schedule_check(block, cache, x, ref, single_step, 1e-4f);
}

void test_decoder_block_and_stack_cached_equivalence() {
    for (std::size_t batch_size : {std::size_t{1}, std::size_t{2}}) {
        verify_decoder_cached_case(
            ai::TransformerBlockConfig{
                .d_model = 16,
                .n_heads = 4,
                .n_kv_heads = 2,
                .d_ff = 32,
                .norm_type = ai::NormType::LayerNorm,
                .ffn_type = ai::FFNType::GELU,
                .use_bias = true,
                .use_rope = true,
                .rope_max_seq_len = 16,
                .seed = 400U + static_cast<std::uint32_t>(batch_size),
            },
            batch_size,
            11,
            16,
            410U + static_cast<std::uint32_t>(batch_size));

        verify_decoder_cached_case(
            ai::TransformerBlockConfig{
                .d_model = 16,
                .n_heads = 4,
                .n_kv_heads = 2,
                .d_ff = 32,
                .norm_type = ai::NormType::RMSNorm,
                .ffn_type = ai::FFNType::SwiGLU,
                .use_bias = false,
                .use_rope = true,
                .rope_max_seq_len = 16,
                .seed = 420U + static_cast<std::uint32_t>(batch_size),
            },
            batch_size,
            11,
            16,
            430U + static_cast<std::uint32_t>(batch_size));
    }

    // Remaining NormType x FFNType combinations, use_rope = false, and MQA (n_kv_heads = 1).
    verify_decoder_cached_case(
        ai::TransformerBlockConfig{
            .d_model = 16,
            .n_heads = 4,
            .n_kv_heads = 2,
            .d_ff = 32,
            .norm_type = ai::NormType::LayerNorm,
            .ffn_type = ai::FFNType::SwiGLU,
            .use_bias = true,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 440U,
        },
        2,
        11,
        16,
        441U);
    verify_decoder_cached_case(
        ai::TransformerBlockConfig{
            .d_model = 16,
            .n_heads = 4,
            .n_kv_heads = 1,
            .d_ff = 32,
            .norm_type = ai::NormType::LayerNorm,
            .ffn_type = ai::FFNType::SwiGLU,
            .use_bias = false,
            .use_rope = false,
            .seed = 442U,
        },
        2,
        11,
        16,
        443U);
    verify_decoder_cached_case(
        ai::TransformerBlockConfig{
            .d_model = 16,
            .n_heads = 4,
            .n_kv_heads = 1,
            .d_ff = 32,
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::GELU,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 444U,
        },
        2,
        11,
        16,
        445U);
    verify_decoder_cached_case(
        ai::TransformerBlockConfig{
            .d_model = 16,
            .n_heads = 4,
            .n_kv_heads = 2,
            .d_ff = 32,
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::GELU,
            .use_bias = true,
            .use_rope = false,
            .seed = 446U,
        },
        2,
        11,
        16,
        447U);

    // Multi-layer stack (L = 3) sharing one KVCache(3, ...) with B = 2 and H_kv = 2.
    constexpr std::size_t kLayers = 3;
    constexpr std::size_t kBatch = 2;
    constexpr std::size_t kSeqLen = 11;
    constexpr std::size_t kMaxSeq = 16;
    constexpr Eigen::Index kDModel = 24;
    constexpr Eigen::Index kHeads = 4;
    constexpr Eigen::Index kKvHeads = 2;
    constexpr std::size_t kHeadDim = static_cast<std::size_t>(kDModel / kHeads);

    ai::TransformerDecoderBlock layer0(ai::TransformerBlockConfig{
        .d_model = kDModel,
        .n_heads = kHeads,
        .n_kv_heads = kKvHeads,
        .d_ff = 48,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
        .seed = 450U,
    });
    ai::TransformerDecoderBlock layer1(ai::TransformerBlockConfig{
        .d_model = kDModel,
        .n_heads = kHeads,
        .n_kv_heads = kKvHeads,
        .d_ff = 48,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
        .seed = 451U,
    });
    ai::TransformerDecoderBlock layer2(ai::TransformerBlockConfig{
        .d_model = kDModel,
        .n_heads = kHeads,
        .n_kv_heads = kKvHeads,
        .d_ff = 48,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
        .seed = 452U,
    });
    std::vector<ai::TransformerDecoderBlock*> blocks{&layer0, &layer1, &layer2};
    for (auto* blk : blocks) {
        blk->set_training(false);
    }

    const ai::Tensor x =
        make_random_tensor({kBatch, kSeqLen, static_cast<std::size_t>(kDModel)}, 453U);
    ai::NoGradGuard guard;

    ai::Tensor ref = x;
    for (auto* blk : blocks) {
        ref = blk->forward(ref);
    }

    ai::KVCache cache(kLayers, kBatch, static_cast<std::size_t>(kKvHeads), kMaxSeq, kHeadDim);
    std::vector<const float*> init_key_ptrs;
    std::vector<const float*> init_val_ptrs;
    for (std::size_t l = 0; l < kLayers; ++l) {
        init_key_ptrs.push_back(cache.key_storage(l).data());
        init_val_ptrs.push_back(cache.value_storage(l).data());
    }

    auto run_stack_schedule = [&](const std::vector<std::pair<std::size_t, std::size_t>>& ranges) {
        for (const auto& [start, end] : ranges) {
            ai::Tensor h = x.slice(1, start, end).contiguous();
            for (std::size_t l = 0; l < kLayers; ++l) {
                h = blocks[l]->forward_cached(h, cache, l);
                // Verify per-layer independent cursor updates immediately.
                AI_CHECK(cache.seq_len(l) == end);
                for (std::size_t after = l + 1; after < kLayers; ++after) {
                    AI_CHECK(cache.seq_len(after) == start);
                }
                assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
            }
            AI_CHECK(cache.seq_len(0) == cache.seq_len(1));
            AI_CHECK(cache.seq_len(1) == cache.seq_len(2));
            AI_CHECK(cache.seq_len(0) == end);
            AI_CHECK_MSG(max_abs_diff(h, ref.slice(1, start, end)) < 1e-4f,
                         "3-layer TransformerDecoderBlock stack mismatch");
        }
        cache.reset();
        assert_storage_ptrs_match(cache, init_key_ptrs, init_val_ptrs);
        for (std::size_t l = 0; l < kLayers; ++l) {
            AI_CHECK(cache.seq_len(l) == 0);
        }
    };

    std::vector<std::pair<std::size_t, std::size_t>> prefill_decode{{0, 4}};
    for (std::size_t t = 4; t < kSeqLen; ++t) {
        prefill_decode.emplace_back(t, t + 1);
    }
    run_stack_schedule(prefill_decode);
    run_stack_schedule({{0, 3}, {3, 7}, {7, kSeqLen}});

    std::vector<std::pair<std::size_t, std::size_t>> single_step;
    single_step.reserve(kSeqLen);
    for (std::size_t t = 0; t < kSeqLen; ++t) {
        single_step.emplace_back(t, t + 1);
    }
    run_stack_schedule(single_step);
}

void test_padding_mask_and_isolation() {
    constexpr std::size_t kBatch = 2;
    constexpr std::size_t kSeqLen = 8;
    constexpr std::size_t kDModel = 16;
    constexpr std::size_t kMaxSeq = 12;

    ai::IntTensor full_mask(ai::TensorShape({kBatch, kSeqLen}), 0);
    full_mask.at({0, 1}) = 1;
    full_mask.at({0, 5}) = 1;
    full_mask.at({1, 0}) = 1;  // empty causal prefix for query 0 in batch row 1

    const ai::Tensor x = make_random_tensor({kBatch, kSeqLen, kDModel}, 500U);
    ai::Tensor x_perturbed = x.clone();
    for (std::size_t b = 0; b < kBatch; ++b) {
        for (std::size_t t = 0; t < kSeqLen; ++t) {
            if (full_mask.at({b, t}) == 1) {
                for (std::size_t d = 0; d < kDModel; ++d) {
                    x_perturbed.at({b, t, d}) = (t % 2 == 0) ? 1e4f : -1e4f;
                }
            }
        }
    }

    // 1. MultiHeadAttention padding mask equivalence, strict isolation, and validation.
    {
        ai::MultiHeadAttention mha(ai::MultiHeadAttentionConfig{
            .embed_dim = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 501U,
        });
        mha.set_training(false);

        ai::NoGradGuard guard;
        const ai::Tensor ref = mha.forward(x, full_mask);
        ai::KVCache cache_clean(1, kBatch, 2, kMaxSeq, 4);
        ai::KVCache cache_pert(1, kBatch, 2, kMaxSeq, 4);

        const std::vector<std::pair<std::size_t, std::size_t>> schedule{
            {0, 4}, {4, 5}, {5, 6}, {6, 8}};
        for (const auto& [start, end] : schedule) {
            const ai::IntTensor step_mask = full_mask.slice(1, 0, end).contiguous();
            const ai::Tensor out_clean =
                mha.forward_cached(x.slice(1, start, end).contiguous(), cache_clean, 0, step_mask);
            const ai::Tensor out_pert = mha.forward_cached(
                x_perturbed.slice(1, start, end).contiguous(), cache_pert, 0, step_mask);
            AI_CHECK(all_finite(out_clean));
            AI_CHECK(all_finite(out_pert));
            AI_CHECK(max_abs_diff(out_clean, ref.slice(1, start, end)) < 1e-4f);

            // Unpadded query positions must see strictly 0.0f delta from perturbed <pad> tokens.
            for (std::size_t b = 0; b < kBatch; ++b) {
                for (std::size_t local_t = 0; local_t < end - start; ++local_t) {
                    const std::size_t global_t = start + local_t;
                    if (full_mask.at({b, global_t}) == 0) {
                        for (std::size_t d = 0; d < kDModel; ++d) {
                            AI_CHECK(out_clean.at({b, local_t, d}) == out_pert.at({b, local_t, d}));
                        }
                    }
                }
            }
        }

        // Row 1 query 0 had an empty causal prefix and must stay finite (zero attention context).
        cache_clean.reset();
        const ai::Tensor one_tok = x.slice(1, 0, 1).contiguous();
        const ai::IntTensor mask_len1 = full_mask.slice(1, 0, 1).contiguous();
        const ai::Tensor out_t0 = mha.forward_cached(one_tok, cache_clean, 0, mask_len1);
        for (std::size_t d = 0; d < kDModel; ++d) {
            AI_CHECK(out_t0.at({1, 0, d}) == 0.0f);
        }

        // Advance to seq_len == 4 and validate error cases against (B, old_len + T_q).
        cache_clean.reset();
        static_cast<void>(mha.forward_cached(
            x.slice(1, 0, 4).contiguous(), cache_clean, 0, full_mask.slice(1, 0, 4).contiguous()));
        AI_CHECK(cache_clean.seq_len(0) == 4);

        const ai::Tensor dec_tok = x.slice(1, 4, 5).contiguous();
        const ai::IntTensor wrong_len_mask(ai::TensorShape({kBatch, 1}), 0);  // (B, T_q) != (B, 5)
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(mha.forward_cached(dec_tok, cache_clean, 0, wrong_len_mask)); },
            "MHA forward_cached mask with shape (B, T_q) during decode must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);

        const ai::IntTensor wrong_batch_mask(ai::TensorShape({1, 5}), 0);
        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                static_cast<void>(mha.forward_cached(dec_tok, cache_clean, 0, wrong_batch_mask));
            },
            "MHA forward_cached mask with wrong batch size must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);

        const ai::IntTensor wrong_rank_mask(ai::TensorShape({5}), 0);
        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                static_cast<void>(mha.forward_cached(dec_tok, cache_clean, 0, wrong_rank_mask));
            },
            "MHA forward_cached mask with wrong rank must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);

        ai::IntTensor bad_val_mask(ai::TensorShape({kBatch, 5}), 0);
        bad_val_mask.at({0, 2}) = 2;
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(mha.forward_cached(dec_tok, cache_clean, 0, bad_val_mask)); },
            "MHA forward_cached mask with value 2 must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);

        bad_val_mask.at({0, 2}) = -1;
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(mha.forward_cached(dec_tok, cache_clean, 0, bad_val_mask)); },
            "MHA forward_cached mask with value -1 must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);
    }

    // 2. TransformerDecoderBlock padding mask equivalence, isolation, and validation.
    {
        ai::TransformerDecoderBlock dec(ai::TransformerBlockConfig{
            .d_model = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .d_ff = 32,
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::SwiGLU,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 510U,
        });
        dec.set_training(false);

        ai::NoGradGuard guard;
        const ai::Tensor ref = dec.forward(x, full_mask);
        ai::KVCache cache_clean(1, kBatch, 2, kMaxSeq, 4);
        ai::KVCache cache_pert(1, kBatch, 2, kMaxSeq, 4);
        for (const auto& [start, end] :
             std::vector<std::pair<std::size_t, std::size_t>>{{0, 4}, {4, 5}, {5, 6}, {6, 8}}) {
            const ai::IntTensor step_mask = full_mask.slice(1, 0, end).contiguous();
            const ai::Tensor out_clean =
                dec.forward_cached(x.slice(1, start, end).contiguous(), cache_clean, 0, step_mask);
            const ai::Tensor out_pert = dec.forward_cached(
                x_perturbed.slice(1, start, end).contiguous(), cache_pert, 0, step_mask);
            AI_CHECK(all_finite(out_clean));
            AI_CHECK(all_finite(out_pert));
            AI_CHECK(max_abs_diff(out_clean, ref.slice(1, start, end)) < 1e-4f);
            for (std::size_t b = 0; b < kBatch; ++b) {
                for (std::size_t local_t = 0; local_t < end - start; ++local_t) {
                    const std::size_t global_t = start + local_t;
                    if (full_mask.at({b, global_t}) == 0) {
                        for (std::size_t d = 0; d < kDModel; ++d) {
                            AI_CHECK(out_clean.at({b, local_t, d}) == out_pert.at({b, local_t, d}));
                        }
                    }
                }
            }
        }

        cache_clean.reset();
        static_cast<void>(dec.forward_cached(
            x.slice(1, 0, 4).contiguous(), cache_clean, 0, full_mask.slice(1, 0, 4).contiguous()));
        const ai::Tensor dec_tok = x.slice(1, 4, 5).contiguous();
        const ai::IntTensor wrong_len_mask(ai::TensorShape({kBatch, 1}), 0);
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(dec.forward_cached(dec_tok, cache_clean, 0, wrong_len_mask)); },
            "DecoderBlock forward_cached mask with shape (B, T_q) must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);

        ai::IntTensor bad_val_mask(ai::TensorShape({kBatch, 5}), 0);
        bad_val_mask.at({1, 4}) = 2;
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(dec.forward_cached(dec_tok, cache_clean, 0, bad_val_mask)); },
            "DecoderBlock forward_cached mask with value 2 must throw");
        AI_CHECK(cache_clean.seq_len(0) == 4);
    }

    // 3. Exact isolation when masked <pad> positions contain NaN, +inf, and -inf.
    {
        ai::Tensor x_poisoned = x.clone();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (std::size_t b = 0; b < kBatch; ++b) {
            for (std::size_t t = 0; t < kSeqLen; ++t) {
                if (full_mask.at({b, t}) == 1) {
                    for (std::size_t d = 0; d < kDModel; ++d) {
                        const std::size_t kind = (b + t + d) % 3;
                        x_poisoned.at({b, t, d}) =
                            (kind == 0) ? qnan : ((kind == 1) ? pos_inf : neg_inf);
                    }
                }
            }
        }

        const std::vector<std::pair<std::size_t, std::size_t>> schedule{
            {0, 4}, {4, 5}, {5, 6}, {6, 8}};

        ai::MultiHeadAttention mha(ai::MultiHeadAttentionConfig{
            .embed_dim = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 1,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 520U,
        });
        ai::TransformerDecoderBlock dec(ai::TransformerBlockConfig{
            .d_model = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 1,
            .d_ff = 32,
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::GELU,
            .use_bias = true,
            .use_rope = false,
            .seed = 521U,
        });
        mha.set_training(false);
        dec.set_training(false);

        ai::NoGradGuard guard;
        ai::KVCache mha_clean(1, kBatch, 1, kMaxSeq, 4);
        ai::KVCache mha_pois(1, kBatch, 1, kMaxSeq, 4);
        ai::KVCache dec_clean(1, kBatch, 1, kMaxSeq, 4);
        ai::KVCache dec_pois(1, kBatch, 1, kMaxSeq, 4);

        for (const auto& [start, end] : schedule) {
            const ai::IntTensor step_mask = full_mask.slice(1, 0, end).contiguous();
            const ai::Tensor x_c = x.slice(1, start, end).contiguous();
            const ai::Tensor x_p = x_poisoned.slice(1, start, end).contiguous();

            const ai::Tensor mo_c = mha.forward_cached(x_c, mha_clean, 0, step_mask);
            const ai::Tensor mo_p = mha.forward_cached(x_p, mha_pois, 0, step_mask);
            const ai::Tensor do_c = dec.forward_cached(x_c, dec_clean, 0, step_mask);
            const ai::Tensor do_p = dec.forward_cached(x_p, dec_pois, 0, step_mask);

            for (std::size_t b = 0; b < kBatch; ++b) {
                for (std::size_t local_t = 0; local_t < end - start; ++local_t) {
                    if (full_mask.at({b, start + local_t}) == 0) {
                        for (std::size_t d = 0; d < kDModel; ++d) {
                            const float mv_c = mo_c.at({b, local_t, d});
                            const float mv_p = mo_p.at({b, local_t, d});
                            const float dv_c = do_c.at({b, local_t, d});
                            const float dv_p = do_p.at({b, local_t, d});
                            AI_CHECK_MSG(std::isfinite(mv_p) && mv_p == mv_c,
                                         "MHA unpadded output contaminated by NaN/inf <pad>");
                            AI_CHECK_MSG(std::isfinite(dv_p) && dv_p == dv_c,
                                         "DecoderBlock unpadded output contaminated by NaN/inf "
                                         "<pad>");
                        }
                    }
                }
            }
        }
    }
}

void test_guards_cross_rejection_and_backward_protection() {
    constexpr std::size_t kBatch = 2;
    constexpr std::size_t kDModel = 16;
    constexpr std::size_t kMaxSeq = 12;

    const ai::Tensor x = make_random_tensor({kBatch, 4, kDModel}, 600U);
    const ai::Tensor x_tok = make_random_tensor({kBatch, 1, kDModel}, 601U);
    const ai::Tensor dy = make_random_tensor({kBatch, 4, kDModel}, 602U);

    // 1. NoGradGuard enforcement on fresh and partially filled caches.
    {
        ai::MultiHeadAttention mha(ai::MultiHeadAttentionConfig{
            .embed_dim = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 610U,
        });
        ai::TransformerDecoderBlock dec(ai::TransformerBlockConfig{
            .d_model = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .d_ff = 32,
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::SwiGLU,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 611U,
        });
        mha.set_training(false);
        dec.set_training(false);
        ai::KVCache cache(2, kBatch, 2, kMaxSeq, 4);

        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(mha.forward_cached(x, cache, 0)); },
            "MHA forward_cached outside NoGradGuard must throw");
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(dec.forward_cached(x, cache, 1)); },
            "DecoderBlock forward_cached outside NoGradGuard must throw");
        AI_CHECK(cache.seq_len(0) == 0);
        AI_CHECK(cache.seq_len(1) == 0);

        {
            ai::NoGradGuard guard;
            static_cast<void>(mha.forward_cached(x.slice(1, 0, 3).contiguous(), cache, 0));
            static_cast<void>(dec.forward_cached(x.slice(1, 0, 2).contiguous(), cache, 1));
        }
        AI_CHECK(cache.seq_len(0) == 3);
        AI_CHECK(cache.seq_len(1) == 2);

        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(mha.forward_cached(x_tok, cache, 0)); },
            "MHA forward_cached outside NoGradGuard on non-empty cache must throw");
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(dec.forward_cached(x_tok, cache, 1)); },
            "DecoderBlock forward_cached outside NoGradGuard on non-empty cache must throw");
        AI_CHECK(cache.seq_len(0) == 3);
        AI_CHECK(cache.seq_len(1) == 2);

        // Training mode rejection under NoGradGuard leaves cache cursors untouched.
        mha.set_training(true);
        dec.set_training(true);
        {
            ai::NoGradGuard guard;
            ai::test::expect_throws<std::logic_error>(
                [&] { static_cast<void>(mha.forward_cached(x_tok, cache, 0)); },
                "MHA forward_cached in training mode must throw");
            ai::test::expect_throws<std::logic_error>(
                [&] { static_cast<void>(dec.forward_cached(x_tok, cache, 1)); },
                "DecoderBlock forward_cached in training mode must throw");
        }
        AI_CHECK(cache.seq_len(0) == 3);
        AI_CHECK(cache.seq_len(1) == 2);
    }

    // 2. Cross-attention and non-causal rejection.
    {
        ai::MultiHeadAttention cross_mha(ai::MultiHeadAttentionConfig{
            .embed_dim = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_cross_attention = true,
            .seed = 620U,
        });
        ai::MultiHeadAttention non_causal_mha(ai::MultiHeadAttentionConfig{
            .embed_dim = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_cross_attention = false,
            .is_causal = false,
            .seed = 622U,
        });
        ai::TransformerDecoderBlock cross_dec(ai::TransformerBlockConfig{
            .d_model = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .d_ff = 32,
            .has_cross_attention = true,
            .seed = 621U,
        });
        cross_mha.set_training(false);
        non_causal_mha.set_training(false);
        cross_dec.set_training(false);
        ai::KVCache cache(2, kBatch, 2, kMaxSeq, 4);
        ai::NoGradGuard guard;
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(cross_mha.forward_cached(x, cache, 0)); },
            "cross-attention MHA forward_cached must throw");
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(non_causal_mha.forward_cached(x, cache, 0)); },
            "non-causal MHA forward_cached must throw");
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(cross_dec.forward_cached(x, cache, 1)); },
            "cross-attention DecoderBlock forward_cached must throw");
        AI_CHECK(cache.seq_len(0) == 0);
        AI_CHECK(cache.seq_len(1) == 0);
    }

    // 3. Active backward cache protection for MHA and TransformerDecoderBlock.
    {
        const ai::MultiHeadAttentionConfig cfg{
            .embed_dim = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_bias = true,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 630U,
        };
        ai::MultiHeadAttention mha_ref(cfg);
        ai::MultiHeadAttention mha_test(cfg);
        copy_mha_parameters(mha_ref, mha_test);
        mha_ref.zero_grad();
        mha_test.zero_grad();

        static_cast<void>(mha_ref.forward(x));
        static_cast<void>(mha_test.forward(x));
        {
            mha_test.set_training(false);
            ai::NoGradGuard guard;
            ai::KVCache cache(1, kBatch, 2, kMaxSeq, 4);
            static_cast<void>(mha_test.forward_cached(x, cache, 0));
            static_cast<void>(mha_test.forward_cached(x_tok, cache, 0));
            AI_CHECK(cache.seq_len(0) == 5);
        }
        mha_test.set_training(true);

        const ai::Tensor dx_ref = mha_ref.backward(dy);
        const ai::Tensor dx_test = mha_test.backward(dy);
        AI_CHECK(ai::test::tensors_approx_equal(dx_ref, dx_test, 0.0f, 0.0f));
        const auto p_ref = mha_ref.parameters();
        const auto p_test = mha_test.parameters();
        for (std::size_t i = 0; i < p_ref.size(); ++i) {
            AI_CHECK(ai::test::tensors_approx_equal(p_ref[i]->grad, p_test[i]->grad, 0.0f, 0.0f));
        }
    }

    {
        const ai::TransformerBlockConfig cfg{
            .d_model = static_cast<Eigen::Index>(kDModel),
            .n_heads = 4,
            .n_kv_heads = 2,
            .d_ff = 32,
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::SwiGLU,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeq),
            .seed = 640U,
        };
        ai::TransformerDecoderBlock dec_ref(cfg);
        ai::TransformerDecoderBlock dec_test(cfg);
        copy_block_parameters(dec_ref, dec_test);
        dec_ref.zero_grad();
        dec_test.zero_grad();

        static_cast<void>(dec_ref.forward(x));
        static_cast<void>(dec_test.forward(x));
        {
            ai::TrainingModeGuard mode_guard(dec_test, false);
            ai::NoGradGuard guard;
            ai::KVCache cache(1, kBatch, 2, kMaxSeq, 4);
            static_cast<void>(dec_test.forward_cached(x, cache, 0));
            static_cast<void>(dec_test.forward_cached(x_tok, cache, 0));
            AI_CHECK(cache.seq_len(0) == 5);
        }

        const ai::Tensor dx_ref = dec_ref.backward(dy);
        const ai::Tensor dx_test = dec_test.backward(dy);
        AI_CHECK(ai::test::tensors_approx_equal(dx_ref, dx_test, 0.0f, 0.0f));
        const auto p_ref = dec_ref.parameters();
        const auto p_test = dec_test.parameters();
        for (std::size_t i = 0; i < p_ref.size(); ++i) {
            AI_CHECK(ai::test::tensors_approx_equal(p_ref[i]->grad, p_test[i]->grad, 0.0f, 0.0f));
        }
    }
}

void test_errors_atomicity_move_and_append_validation() {
    // 1. KVCache construction validation: zero dimensions and overflow.
    ai::test::expect_throws<std::invalid_argument>([] { ai::KVCache c(0, 2, 2, 8, 4); },
                                                   "num_layers == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::KVCache c(2, 0, 2, 8, 4); },
                                                   "batch_size == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::KVCache c(2, 2, 0, 8, 4); },
                                                   "n_kv_heads == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::KVCache c(2, 2, 2, 0, 4); },
                                                   "max_seq_len == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::KVCache c(2, 2, 2, 8, 0); },
                                                   "head_dim == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] {
            const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            ai::KVCache c(max_sz, max_sz, 2, 2, 2);
        },
        "overflowing KVCache dimensions must throw");

    // 2. Safe reset() on empty cache and out-of-range layer_idx checks.
    ai::KVCache cache(2, 2, 2, 8, 4);
    const float* k0_ptr = cache.key_storage(0).data();
    const float* v0_ptr = cache.value_storage(0).data();
    cache.reset();
    AI_CHECK(cache.seq_len(0) == 0);
    AI_CHECK(cache.key_storage(0).data() == k0_ptr);
    AI_CHECK(cache.value_storage(0).data() == v0_ptr);

    const ai::Tensor valid_kv = make_random_tensor({2, 2, 3, 4}, 700U);
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cache.seq_len(2)); },
                                               "seq_len out-of-range layer_idx must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cache.keys(2)); },
                                               "keys out-of-range layer_idx must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cache.values(2)); },
                                               "values out-of-range layer_idx must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cache.key_storage(2)); },
                                               "key_storage out-of-range layer_idx must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cache.value_storage(2)); },
                                               "value_storage out-of-range layer_idx must throw");
    ai::test::expect_throws<std::out_of_range>([&] { cache.append(2, valid_kv, valid_kv); },
                                               "append out-of-range layer_idx must throw");

    // 3. KVCache::append validation and atomicity.
    const ai::Tensor k_init = make_random_tensor({2, 2, 3, 4}, 701U);
    const ai::Tensor v_init = make_random_tensor({2, 2, 3, 4}, 702U);
    cache.append(0, k_init, v_init);
    AI_CHECK(cache.seq_len(0) == 3);

    const ai::Tensor empty_t;
    ai::test::expect_throws<std::invalid_argument>([&] { cache.append(0, empty_t, v_init); },
                                                   "append with empty key must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { cache.append(0, k_init, empty_t); },
                                                   "append with empty value must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { cache.append(0, make_random_tensor({2, 2, 4}, 703U), valid_kv); },
        "append with rank-3 key must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { cache.append(0, valid_kv, make_random_tensor({2, 2, 1, 2, 4}, 704U)); },
        "append with rank-5 value must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            cache.append(
                0, make_random_tensor({1, 2, 1, 4}, 705U), make_random_tensor({2, 2, 1, 4}, 706U));
        },
        "append with mismatched batch_size must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            cache.append(
                0, make_random_tensor({2, 1, 1, 4}, 707U), make_random_tensor({2, 1, 1, 4}, 708U));
        },
        "append with mismatched n_kv_heads must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            cache.append(
                0, make_random_tensor({2, 2, 1, 3}, 709U), make_random_tensor({2, 2, 1, 3}, 710U));
        },
        "append with mismatched head_dim must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            cache.append(
                0, make_random_tensor({2, 2, 1, 4}, 711U), make_random_tensor({2, 2, 2, 4}, 712U));
        },
        "append with mismatched k/v T_new must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            cache.append(
                0, make_random_tensor({2, 2, 6, 4}, 713U), make_random_tensor({2, 2, 6, 4}, 714U));
        },
        "append exceeding max_seq_len must throw");
    AI_CHECK(cache.seq_len(0) == 3);
    AI_CHECK(ai::test::tensors_approx_equal(cache.keys(0), k_init, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(cache.values(0), v_init, 0.0f, 0.0f));

    // 4. Non-contiguous strided inputs (permuted and sliced) append accurately.
    const ai::Tensor k_raw = make_random_tensor({2, 3, 2, 4}, 720U);
    const ai::Tensor v_raw = make_random_tensor({2, 3, 2, 4}, 721U);
    const ai::Tensor k_perm = k_raw.permute({0, 2, 1, 3});  // inner (T, head_dim) non-contiguous
    const ai::Tensor v_perm = v_raw.permute({0, 2, 1, 3});
    AI_CHECK(!k_perm.is_contiguous());
    AI_CHECK(!v_perm.is_contiguous());
    cache.append(0, k_perm, v_perm);
    AI_CHECK(cache.seq_len(0) == 6);
    AI_CHECK(ai::test::tensors_approx_equal(
        cache.keys(0).slice(2, 3, 6), k_perm.contiguous(), 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        cache.values(0).slice(2, 3, 6), v_perm.contiguous(), 0.0f, 0.0f));

    const ai::Tensor k_big = make_random_tensor({2, 2, 5, 4}, 722U);
    const ai::Tensor v_big = make_random_tensor({2, 2, 5, 4}, 723U);
    const ai::Tensor k_sl = k_big.slice(2, 1, 3);  // outer-strided, inner (T, head_dim) contiguous
    const ai::Tensor v_sl = v_big.slice(2, 1, 3);
    AI_CHECK(!k_sl.is_contiguous());
    cache.append(0, k_sl, v_sl);
    AI_CHECK(cache.seq_len(0) == 8);
    AI_CHECK(ai::test::tensors_approx_equal(
        cache.keys(0).slice(2, 6, 8), k_sl.contiguous(), 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        cache.values(0).slice(2, 6, 8), v_sl.contiguous(), 0.0f, 0.0f));

    // 5. Move-construction and move-assignment preserve storage pointers, cursors, and values.
    const ai::Tensor k_l1 = make_random_tensor({2, 2, 2, 4}, 730U);
    const ai::Tensor v_l1 = make_random_tensor({2, 2, 2, 4}, 731U);
    cache.append(1, k_l1, v_l1);
    const std::vector<const float*> pre_move_k{cache.key_storage(0).data(),
                                               cache.key_storage(1).data()};
    const std::vector<const float*> pre_move_v{cache.value_storage(0).data(),
                                               cache.value_storage(1).data()};
    const ai::Tensor snap_k0 = cache.keys(0).clone();
    const ai::Tensor snap_v1 = cache.values(1).clone();

    ai::KVCache moved(std::move(cache));
    AI_CHECK(moved.num_layers() == 2);
    AI_CHECK(moved.seq_len(0) == 8);
    AI_CHECK(moved.seq_len(1) == 2);
    assert_storage_ptrs_match(moved, pre_move_k, pre_move_v);
    AI_CHECK(ai::test::tensors_approx_equal(moved.keys(0), snap_k0, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(moved.values(1), snap_v1, 0.0f, 0.0f));

    ai::KVCache assigned(1, 1, 1, 1, 1);
    assigned = std::move(moved);
    AI_CHECK(assigned.num_layers() == 2);
    AI_CHECK(assigned.batch_size() == 2);
    AI_CHECK(assigned.seq_len(0) == 8);
    AI_CHECK(assigned.seq_len(1) == 2);
    assert_storage_ptrs_match(assigned, pre_move_k, pre_move_v);
    AI_CHECK(ai::test::tensors_approx_equal(assigned.keys(0), snap_k0, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(assigned.values(1), snap_v1, 0.0f, 0.0f));

    // 6. forward_cached dimension mismatch, capacity overflow, and RoPE overflow atomicity.
    ai::MultiHeadAttention mha_rope(ai::MultiHeadAttentionConfig{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 2,
        .is_causal = true,
        .use_rope = true,
        .rope_max_seq_len = 6,
        .seed = 740U,
    });
    ai::TransformerDecoderBlock dec_rope(ai::TransformerBlockConfig{
        .d_model = 16,
        .n_heads = 4,
        .n_kv_heads = 2,
        .d_ff = 32,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .use_rope = true,
        .rope_max_seq_len = 6,
        .seed = 741U,
    });
    mha_rope.set_training(false);
    dec_rope.set_training(false);

    ai::NoGradGuard guard;
    ai::KVCache rope_cache(2, 2, 2, 12, 4);
    const ai::Tensor x4 = make_random_tensor({2, 4, 16}, 742U);
    const ai::Tensor x3 = make_random_tensor({2, 3, 16}, 743U);

    // Invalid input shapes & out-of-range layer_idx
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(mha_rope.forward_cached(empty_t, rope_cache, 0)); },
        "MHA forward_cached empty input must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(
                mha_rope.forward_cached(make_random_tensor({2, 16}, 744U), rope_cache, 0));
        },
        "MHA forward_cached rank-2 input must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(
                mha_rope.forward_cached(make_random_tensor({2, 2, 8}, 745U), rope_cache, 0));
        },
        "MHA forward_cached wrong embed_dim must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(mha_rope.forward_cached(x4, rope_cache, 2)); },
        "MHA forward_cached out-of-range layer_idx must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(dec_rope.forward_cached(x4, rope_cache, 2)); },
        "DecoderBlock forward_cached out-of-range layer_idx must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(dec_rope.forward_cached(empty_t, rope_cache, 1)); },
        "DecoderBlock forward_cached empty input must throw");

    // Mismatched KVCache batch_size, n_kv_heads, head_dim
    ai::KVCache bad_batch(1, 3, 2, 12, 4);
    ai::KVCache bad_heads(1, 2, 4, 12, 4);
    ai::KVCache bad_hdim(1, 2, 2, 12, 8);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(mha_rope.forward_cached(x4, bad_batch, 0)); },
        "MHA forward_cached mismatched batch_size must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(mha_rope.forward_cached(x4, bad_heads, 0)); },
        "MHA forward_cached mismatched n_kv_heads must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(mha_rope.forward_cached(x4, bad_hdim, 0)); },
        "MHA forward_cached mismatched head_dim must throw");

    // RoPE overflow (pos_offset + T = 7 > rope_max_seq_len = 6, still <= cache max_seq_len = 12).
    static_cast<void>(mha_rope.forward_cached(x4, rope_cache, 0));
    static_cast<void>(dec_rope.forward_cached(x4, rope_cache, 1));
    AI_CHECK(rope_cache.seq_len(0) == 4);
    AI_CHECK(rope_cache.seq_len(1) == 4);
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(mha_rope.forward_cached(x3, rope_cache, 0)); },
        "MHA forward_cached RoPE bound overflow must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(dec_rope.forward_cached(x3, rope_cache, 1)); },
        "DecoderBlock forward_cached RoPE bound overflow must throw");
    AI_CHECK(rope_cache.seq_len(0) == 4);
    AI_CHECK(rope_cache.seq_len(1) == 4);

    // KVCache capacity overflow (pos_offset + T = 6 > max_seq_len = 5, within rope_max_seq_len = 16).
    ai::MultiHeadAttention mha_big_rope(ai::MultiHeadAttentionConfig{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 2,
        .is_causal = true,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .seed = 750U,
    });
    ai::TransformerDecoderBlock dec_big_rope(ai::TransformerBlockConfig{
        .d_model = 16,
        .n_heads = 4,
        .n_kv_heads = 2,
        .d_ff = 32,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .seed = 751U,
    });
    mha_big_rope.set_training(false);
    dec_big_rope.set_training(false);
    ai::KVCache small_cache(2, 2, 2, 5, 4);
    static_cast<void>(mha_big_rope.forward_cached(x4, small_cache, 0));
    static_cast<void>(dec_big_rope.forward_cached(x4, small_cache, 1));
    AI_CHECK(small_cache.seq_len(0) == 4);
    AI_CHECK(small_cache.seq_len(1) == 4);
    const ai::Tensor x2 = make_random_tensor({2, 2, 16}, 752U);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(mha_big_rope.forward_cached(x2, small_cache, 0)); },
        "MHA forward_cached capacity overflow must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(dec_big_rope.forward_cached(x2, small_cache, 1)); },
        "DecoderBlock forward_cached capacity overflow must throw");
    AI_CHECK(small_cache.seq_len(0) == 4);
    AI_CHECK(small_cache.seq_len(1) == 4);
}

}  // namespace

int main() {
    test_kv_cache_zero_copy_and_strides();
    test_mha_forward_cached_equivalence();
    test_decoder_block_and_stack_cached_equivalence();
    test_padding_mask_and_isolation();
    test_guards_cross_rejection_and_backward_protection();
    test_errors_atomicity_move_and_append_validation();
    return 0;
}
