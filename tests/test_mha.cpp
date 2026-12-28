#include "ai/mha.hpp"
#include "ai/tensor.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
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

bool all_finite(const ai::Tensor& t) {
    const ai::Tensor tc = t.contiguous();
    const float* p = tc.data();
    for (std::size_t i = 0; i < tc.numel(); ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

void test_sdpa_errors_and_offset_validation() {
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::ScaledDotProductAttention sdpa(-0.1f); }, "negative dropout must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::ScaledDotProductAttention sdpa(1.0f); },
                                                   "dropout >= 1.0 must throw");

    ai::ScaledDotProductAttention sdpa;
    const ai::Tensor q = make_random_tensor(ai::TensorShape({2, 4, 4, 6}), 10U);
    const ai::Tensor k = make_random_tensor(ai::TensorShape({2, 2, 4, 6}), 11U);
    const ai::Tensor v = make_random_tensor(ai::TensorShape({2, 2, 4, 5}), 12U);

    // Causal offset invariant: query_position_offset + T_q <= T_k
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(sdpa.forward(q, k, v, true, std::nullopt, 1)); },
        "causal query_position_offset + T_q > T_k must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(
                sdpa.forward(q, k, v, true, std::nullopt, std::numeric_limits<std::size_t>::max()));
        },
        "causal overflow query_position_offset must throw");

    // Non-divisible GQA head count
    const ai::Tensor k_bad = make_random_tensor(ai::TensorShape({2, 3, 4, 6}), 13U);
    const ai::Tensor v_bad = make_random_tensor(ai::TensorShape({2, 3, 4, 5}), 14U);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(sdpa.forward(q, k_bad, v_bad, false)); },
        "H % H_kv != 0 must throw");

    // Invalid mask value
    ai::IntTensor bad_mask(ai::TensorShape({2, 4}), 0);
    bad_mask.at({0, 2}) = 2;
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(sdpa.forward(q, k, v, false, bad_mask)); },
        "mask value outside {0, 1} must throw");

    // NoGradGuard
    {
        ai::NoGradGuard guard;
        const auto out = sdpa.forward(q, k, v, true);
        AI_CHECK(out.output.shape() == ai::TensorShape({2, 4, 4, 5}));
    }
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(sdpa.backward(make_random_tensor({2, 4, 4, 5}, 15U))); },
        "SDPA backward after NoGradGuard must throw");
}

void test_sdpa_causal_empty_prefix_and_all_padded() {
    ai::ScaledDotProductAttention sdpa;
    const std::size_t B = 2;
    const std::size_t H = 2;
    const std::size_t T = 4;
    const std::size_t D = 4;

    const ai::Tensor q = make_random_tensor(ai::TensorShape({B, H, T, D}), 20U);
    ai::Tensor k = make_random_tensor(ai::TensorShape({B, H, T, D}), 21U);
    ai::Tensor v = make_random_tensor(ai::TensorShape({B, H, T, D}), 22U);

    // Row 0: left-padded [1, 1, 0, 0] -> queries 0 and 1 have EMPTY causal prefix!
    // Row 1: all-padded [1, 1, 1, 1] -> all queries have EMPTY valid key set!
    ai::IntTensor mask(ai::TensorShape({B, T}), 0);
    mask.at({0, 0}) = 1;
    mask.at({0, 1}) = 1;
    mask.at({1, 0}) = 1;
    mask.at({1, 1}) = 1;
    mask.at({1, 2}) = 1;
    mask.at({1, 3}) = 1;

    // Poison every padded key/value with NaN / +/-Inf
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (std::size_t h = 0; h < H; ++h) {
        for (std::size_t d = 0; d < D; ++d) {
            k.at({0, h, 0, d}) = nan_v;
            v.at({0, h, 0, d}) = inf_v;
            k.at({0, h, 1, d}) = -inf_v;
            v.at({0, h, 1, d}) = nan_v;
            for (std::size_t t = 0; t < T; ++t) {
                k.at({1, h, t, d}) = nan_v;
                v.at({1, h, t, d}) = (t % 2 == 0) ? inf_v : -inf_v;
            }
        }
    }

    const auto out = sdpa.forward(q, k, v, true, mask, 0);
    AI_CHECK(all_finite(out.output));
    AI_CHECK(all_finite(out.weights));

    // Queries 0 and 1 in row 0 must be strictly 0.0f
    for (std::size_t h = 0; h < H; ++h) {
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t d = 0; d < D; ++d) {
                AI_CHECK(out.output.at({0, h, i, d}) == 0.0f);
            }
            for (std::size_t j = 0; j < T; ++j) {
                AI_CHECK(out.weights.at({0, h, i, j}) == 0.0f);
            }
        }
        // Query 2 sees only key 2 -> weight[2] == 1.0f
        AI_CHECK(ai::test::approx_equal(out.weights.at({0, h, 2, 2}), 1.0f, 1e-6f));
        AI_CHECK(out.weights.at({0, h, 2, 3}) == 0.0f);
        // Row 1 completely zero
        for (std::size_t i = 0; i < T; ++i) {
            for (std::size_t d = 0; d < D; ++d) {
                AI_CHECK(out.output.at({1, h, i, d}) == 0.0f);
            }
            for (std::size_t j = 0; j < T; ++j) {
                AI_CHECK(out.weights.at({1, h, i, j}) == 0.0f);
            }
        }
    }

    const ai::Tensor dy = make_random_tensor(ai::TensorShape({B, H, T, D}), 23U);
    const auto grads = sdpa.backward(dy);
    AI_CHECK(all_finite(grads.grad_query));
    AI_CHECK(all_finite(grads.grad_key));
    AI_CHECK(all_finite(grads.grad_value));
    for (std::size_t h = 0; h < H; ++h) {
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t d = 0; d < D; ++d) {
                AI_CHECK(grads.grad_query.at({0, h, i, d}) == 0.0f);
                AI_CHECK(grads.grad_key.at({0, h, i, d}) == 0.0f);
                AI_CHECK(grads.grad_value.at({0, h, i, d}) == 0.0f);
            }
        }
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t d = 0; d < D; ++d) {
                AI_CHECK(grads.grad_query.at({1, h, t, d}) == 0.0f);
                AI_CHECK(grads.grad_key.at({1, h, t, d}) == 0.0f);
                AI_CHECK(grads.grad_value.at({1, h, t, d}) == 0.0f);
            }
        }
    }
}

void test_sdpa_strict_causality_and_padding_isolation() {
    const std::size_t B = 2;
    const std::size_t H = 4;
    const std::size_t H_kv = 2;
    const std::size_t T = 5;
    const std::size_t D = 4;

    // 1. Strict causality property (changing token t > cut produces exact 0.0f delta at <= cut)
    const std::size_t cut = 2;
    const ai::Tensor q1 = make_random_tensor(ai::TensorShape({B, H, T, D}), 30U);
    const ai::Tensor k1 = make_random_tensor(ai::TensorShape({B, H_kv, T, D}), 31U);
    const ai::Tensor v1 = make_random_tensor(ai::TensorShape({B, H_kv, T, D}), 32U);
    ai::Tensor q2 = q1.clone();
    ai::Tensor k2 = k1.clone();
    ai::Tensor v2 = v1.clone();
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = cut + 1; t < T; ++t) {
            for (std::size_t h = 0; h < H; ++h) {
                for (std::size_t d = 0; d < D; ++d) {
                    q2.at({b, h, t, d}) = 1e4f;
                }
            }
            for (std::size_t h = 0; h < H_kv; ++h) {
                for (std::size_t d = 0; d < D; ++d) {
                    k2.at({b, h, t, d}) = -1e4f;
                    v2.at({b, h, t, d}) = 1e4f;
                }
            }
        }
    }

    ai::Tensor dy(ai::TensorShape({B, H, T, D}), 0.0f);
    const ai::Tensor dy_prefix = make_random_tensor(ai::TensorShape({B, H, cut + 1, D}), 33U);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t t = 0; t <= cut; ++t) {
                for (std::size_t d = 0; d < D; ++d) {
                    dy.at({b, h, t, d}) = dy_prefix.at({b, h, t, d});
                }
            }
        }
    }

    ai::ScaledDotProductAttention sdpa1;
    ai::ScaledDotProductAttention sdpa2;
    const auto out1 = sdpa1.forward(q1, k1, v1, true);
    const auto out2 = sdpa2.forward(q2, k2, v2, true);
    const auto g1 = sdpa1.backward(dy);
    const auto g2 = sdpa2.backward(dy);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t <= cut; ++t) {
            for (std::size_t h = 0; h < H; ++h) {
                for (std::size_t d = 0; d < D; ++d) {
                    AI_CHECK(out1.output.at({b, h, t, d}) == out2.output.at({b, h, t, d}));
                    AI_CHECK(g1.grad_query.at({b, h, t, d}) == g2.grad_query.at({b, h, t, d}));
                }
                for (std::size_t j = 0; j < T; ++j) {
                    AI_CHECK(out1.weights.at({b, h, t, j}) == out2.weights.at({b, h, t, j}));
                }
            }
            for (std::size_t h = 0; h < H_kv; ++h) {
                for (std::size_t d = 0; d < D; ++d) {
                    AI_CHECK(g1.grad_key.at({b, h, t, d}) == g2.grad_key.at({b, h, t, d}));
                    AI_CHECK(g1.grad_value.at({b, h, t, d}) == g2.grad_value.at({b, h, t, d}));
                }
            }
        }
    }

    // 2. Padding-mask isolation with NaN / +/-Inf perturbations
    ai::IntTensor mask(ai::TensorShape({B, T}), 0);
    mask.at({0, 3}) = 1;
    mask.at({0, 4}) = 1;
    mask.at({1, 0}) = 1;
    ai::Tensor k_p = k1.clone();
    ai::Tensor v_p = v1.clone();
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t < T; ++t) {
            if (mask.at({b, t}) == 1) {
                for (std::size_t h = 0; h < H_kv; ++h) {
                    for (std::size_t d = 0; d < D; ++d) {
                        k_p.at({b, h, t, d}) = (t % 2 == 0) ? nan_v : inf_v;
                        v_p.at({b, h, t, d}) = (d % 2 == 0) ? -inf_v : nan_v;
                    }
                }
            }
        }
    }

    const ai::Tensor dy_full = make_random_tensor(ai::TensorShape({B, H, T, D}), 34U);
    const auto op1 = sdpa1.forward(q1, k1, v1, false, mask);
    const auto op2 = sdpa2.forward(q1, k_p, v_p, false, mask);
    const auto gp1 = sdpa1.backward(dy_full);
    const auto gp2 = sdpa2.backward(dy_full);

    AI_CHECK(ai::test::tensors_approx_equal(op1.output, op2.output, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(op1.weights, op2.weights, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(gp1.grad_query, gp2.grad_query, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(gp1.grad_key, gp2.grad_key, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(gp1.grad_value, gp2.grad_value, 0.0f, 0.0f));
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t < T; ++t) {
            if (mask.at({b, t}) == 1) {
                for (std::size_t h = 0; h < H_kv; ++h) {
                    for (std::size_t d = 0; d < D; ++d) {
                        AI_CHECK(gp2.grad_key.at({b, h, t, d}) == 0.0f);
                        AI_CHECK(gp2.grad_value.at({b, h, t, d}) == 0.0f);
                    }
                }
            }
        }
    }
}

void test_sdpa_dropout_determinism_and_eval() {
    const ai::Tensor q = make_random_tensor(ai::TensorShape({2, 4, 4, 4}), 40U);
    const ai::Tensor k = make_random_tensor(ai::TensorShape({2, 2, 4, 4}), 41U);
    const ai::Tensor v = make_random_tensor(ai::TensorShape({2, 2, 4, 4}), 42U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({2, 4, 4, 4}), 43U);

    ai::ScaledDotProductAttention s1(0.5f, 777U);
    ai::ScaledDotProductAttention s2(0.5f, 777U);
    const auto o1 = s1.forward(q, k, v, true);
    const auto o2 = s2.forward(q, k, v, true);
    AI_CHECK(ai::test::tensors_approx_equal(o1.output, o2.output, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(o1.weights, o2.weights, 0.0f, 0.0f));

    // At least one entry dropped in training mode
    bool saw_dropped = false;
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            if (o1.weights.at({0, 0, i, j}) == 0.0f) {
                saw_dropped = true;
            }
        }
    }
    AI_CHECK(saw_dropped);

    const auto g1 = s1.backward(dy);
    const auto g2 = s2.backward(dy);
    AI_CHECK(ai::test::tensors_approx_equal(g1.grad_query, g2.grad_query, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(g1.grad_key, g2.grad_key, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(g1.grad_value, g2.grad_value, 0.0f, 0.0f));

    // Eval disables dropout completely
    s1.set_training(false);
    ai::ScaledDotProductAttention s_zero(0.0f, 777U);
    const auto o_eval = s1.forward(q, k, v, true);
    const auto o_zero = s_zero.forward(q, k, v, true);
    AI_CHECK(ai::test::tensors_approx_equal(o_eval.output, o_zero.output, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(o_eval.weights, o_zero.weights, 0.0f, 0.0f));
}

void test_sdpa_finite_difference() {
    auto check_case = [](std::size_t B,
                         std::size_t H,
                         std::size_t H_kv,
                         std::size_t Tq,
                         std::size_t Tk,
                         std::size_t dk,
                         std::size_t dv,
                         bool causal,
                         const std::optional<ai::IntTensor>& mask,
                         std::size_t q_offset,
                         std::uint32_t seed,
                         const char* tag) {
        ai::ScaledDotProductAttention sdpa;
        ai::Tensor q = make_random_tensor({B, H, Tq, dk}, seed);
        ai::Tensor k = make_random_tensor({B, H_kv, Tk, dk}, seed + 1U);
        ai::Tensor v = make_random_tensor({B, H_kv, Tk, dv}, seed + 2U);
        const ai::Tensor w = make_random_tensor({B, H, Tq, dv}, seed + 3U);

        static_cast<void>(sdpa.forward(q, k, v, causal, mask, q_offset));
        const auto g = sdpa.backward(w);
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(sdpa.forward(q, k, v, causal, mask, q_offset).output, w);
        };
        ai::test::check_finite_diff(q, g.grad_query, eval_loss, 1e-3f, 1e-3f, 2e-3f, tag);
        ai::test::check_finite_diff(k, g.grad_key, eval_loss, 1e-3f, 1e-3f, 2e-3f, tag);
        ai::test::check_finite_diff(v, g.grad_value, eval_loss, 1e-3f, 1e-3f, 2e-3f, tag);
    };

    check_case(2, 2, 2, 3, 3, 4, 3, false, std::nullopt, 0, 50U, "SDPA unmasked");
    check_case(2, 2, 2, 3, 3, 4, 3, true, std::nullopt, 0, 60U, "SDPA causal");
    check_case(2, 4, 2, 2, 5, 4, 3, true, std::nullopt, 3, 70U, "SDPA GQA causal kv-offset");
    check_case(1, 2, 1, 1, 1, 4, 3, false, std::nullopt, 0, 75U, "SDPA B=1 T=1 unmasked");
    check_case(1, 2, 1, 1, 1, 4, 3, true, std::nullopt, 0, 76U, "SDPA B=1 T=1 causal");

    ai::IntTensor mask(ai::TensorShape({2, 4}), 0);
    mask.at({0, 0}) = 1;  // empty causal prefix at i=0
    mask.at({1, 3}) = 1;
    check_case(2, 4, 2, 4, 4, 4, 3, true, mask, 0, 80U, "SDPA GQA causal+padding");
}

void test_sdpa_and_mha_dropout_finite_difference() {
    // 1. SDPA finite-diff with active dropout (replaying the exact fixed-seed mask on each eval).
    auto check_sdpa_drop = [](bool causal,
                              const std::optional<ai::IntTensor>& mask,
                              std::uint32_t data_seed,
                              const char* tag) {
        constexpr float kDropP = 0.5f;
        constexpr std::uint32_t kDropSeed = 778U;
        ai::ScaledDotProductAttention sdpa(kDropP, kDropSeed);
        ai::ScaledDotProductAttention sdpa_nodrop(0.0f, kDropSeed);
        ai::Tensor q = make_random_tensor({2, 4, 4, 4}, data_seed);
        ai::Tensor k = make_random_tensor({2, 2, 4, 4}, data_seed + 1U);
        ai::Tensor v = make_random_tensor({2, 2, 4, 3}, data_seed + 2U);
        const ai::Tensor w = make_random_tensor({2, 4, 4, 3}, data_seed + 3U);

        const auto out = sdpa.forward(q, k, v, causal, mask, 0, true);
        const auto out_nodrop = sdpa_nodrop.forward(q, k, v, causal, mask, 0, true);
        AI_CHECK(!ai::test::tensors_approx_equal(out.output, out_nodrop.output, 1e-6f, 0.0f));
        const auto g = sdpa.backward(w);

        auto eval_loss = [&]() {
            ai::ScaledDotProductAttention sdpa_eval(kDropP, kDropSeed);
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(
                sdpa_eval.forward(q, k, v, causal, mask, 0, false).output, w);
        };
        ai::test::check_finite_diff(q, g.grad_query, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
        ai::test::check_finite_diff(k, g.grad_key, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
        ai::test::check_finite_diff(v, g.grad_value, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
    };

    check_sdpa_drop(false, std::nullopt, 810U, "SDPA dropout unmasked");
    ai::IntTensor drop_mask(ai::TensorShape({2, 4}), 0);
    drop_mask.at({0, 3}) = 1;
    drop_mask.at({1, 0}) = 1;
    check_sdpa_drop(true, drop_mask, 820U, "SDPA dropout causal+padding");

    // 2. MHA finite-diff with active attn_dropout, GQA, RoPE, causal, mask, and offset > 0.
    const ai::MultiHeadAttentionConfig cfg{
        .embed_dim = 8,
        .n_heads = 4,
        .n_kv_heads = 2,
        .is_causal = true,
        .attn_dropout = 0.4f,
        .use_bias = true,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .seed = 830U,
    };
    ai::MultiHeadAttentionConfig nodrop_cfg = cfg;
    nodrop_cfg.attn_dropout = 0.0f;
    ai::MultiHeadAttention mha(cfg);
    ai::MultiHeadAttention mha_nodrop(nodrop_cfg);
    auto params = mha.parameters();
    auto nodrop_params = mha_nodrop.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
        nodrop_params[i]->data.copy_from(params[i]->data);
    }

    ai::Tensor x = make_random_tensor({2, 3, 8}, 831U);
    const ai::Tensor w = make_random_tensor({2, 3, 8}, 832U);
    ai::IntTensor mask(ai::TensorShape({2, 3}), 0);
    mask.at({1, 2}) = 1;
    constexpr std::size_t kOffset = 3;

    mha.zero_grad();
    const ai::Tensor y_drop = mha.forward(x, mask, kOffset);
    const ai::Tensor y_nodrop = mha_nodrop.forward(x, mask, kOffset);
    AI_CHECK(!ai::test::tensors_approx_equal(y_drop, y_nodrop, 1e-6f, 0.0f));
    const ai::Tensor dx = mha.backward(w);
    const auto named = mha.named_parameters();
    std::vector<ai::Tensor> param_grads;
    for (const auto& [name, p] : named) {
        static_cast<void>(name);
        param_grads.push_back(p->grad.clone());
    }

    auto eval_mha = [&]() {
        ai::MultiHeadAttention mha_eval(cfg);
        auto dst = mha_eval.parameters();
        for (std::size_t i = 0; i < params.size(); ++i) {
            dst[i]->data.copy_from(params[i]->data);
        }
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(mha_eval.forward(x, mask, kOffset), w);
    };
    ai::test::check_finite_diff(x, dx, eval_mha, 1e-3f, 2e-3f, 4e-3f, "MHA dropout dX");
    for (std::size_t i = 0; i < named.size(); ++i) {
        ai::test::check_finite_diff(named[i].second->data,
                                    param_grads[i],
                                    eval_mha,
                                    1e-3f,
                                    2e-3f,
                                    4e-3f,
                                    named[i].first.c_str());
    }
}

void test_mha_gqa_equivalence_rope_offset_and_cross_seeds() {
    // 1. GQA with n_kv_heads == n_heads is bitwise identical to default n_kv_heads == 0
    ai::MultiHeadAttention mha_default(ai::MultiHeadAttentionConfig{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 0,
        .is_causal = true,
        .use_bias = true,
        .use_rope = true,
        .rope_max_seq_len = 32,
        .seed = 900U,
    });
    ai::MultiHeadAttention mha_explicit(ai::MultiHeadAttentionConfig{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 4,
        .is_causal = true,
        .use_bias = true,
        .use_rope = true,
        .rope_max_seq_len = 32,
        .seed = 900U,
    });
    AI_CHECK(mha_explicit.n_kv_heads() == 4);
    AI_CHECK(mha_default.named_parameters()[0].first == "qkv_proj.weight");
    AI_CHECK(mha_default.named_parameters()[0].second->shape() == ai::TensorShape({48, 16}));

    const ai::Tensor x = make_random_tensor(ai::TensorShape({2, 5, 16}), 901U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({2, 5, 16}), 902U);
    const ai::Tensor y1 = mha_default.forward(x, std::nullopt, 6);
    const ai::Tensor y2 = mha_explicit.forward(x, std::nullopt, 6);
    AI_CHECK(ai::test::tensors_approx_equal(y1, y2, 0.0f, 0.0f));

    // Verify RoPE + position_offset > 0 did NOT break causality (passing 0 to sdpa_)
    ai::Tensor x_mut = x.clone();
    for (std::size_t t = 1; t < 5; ++t) {
        for (std::size_t d = 0; d < 16; ++d) {
            x_mut.at({0, t, d}) = 100.0f;
        }
    }
    const ai::Tensor y_mut = mha_default.forward(x_mut, std::nullopt, 6);
    for (std::size_t d = 0; d < 16; ++d) {
        AI_CHECK(y1.at({0, 0, d}) == y_mut.at({0, 0, d}));
    }

    // Re-run clean forward before backward comparison and check exact causality of dX.
    static_cast<void>(mha_default.forward(x, std::nullopt, 6));
    const ai::Tensor dx1 = mha_default.backward(dy);
    const ai::Tensor dx2 = mha_explicit.backward(dy);
    AI_CHECK(ai::test::tensors_approx_equal(dx1, dx2, 0.0f, 0.0f));
    const auto p1 = mha_default.parameters();
    const auto p2 = mha_explicit.parameters();
    AI_CHECK(p1.size() == p2.size());
    for (std::size_t i = 0; i < p1.size(); ++i) {
        AI_CHECK(ai::test::tensors_approx_equal(p1[i]->grad, p2[i]->grad, 0.0f, 0.0f));
    }

    // Strict causality of forward output and backward dX in MHA (GQA + RoPE + offset > 0).
    ai::MultiHeadAttention mha_causal(ai::MultiHeadAttentionConfig{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 2,
        .is_causal = true,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = 32,
        .seed = 905U,
    });
    constexpr std::size_t kCut = 1;
    ai::Tensor x_future = x.clone();
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = kCut + 1; t < 5; ++t) {
            for (std::size_t d = 0; d < 16; ++d) {
                x_future.at({b, t, d}) = -100.0f;
            }
        }
    }
    ai::Tensor dy_prefix_only(ai::TensorShape({2, 5, 16}), 0.0f);
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t <= kCut; ++t) {
            for (std::size_t d = 0; d < 16; ++d) {
                dy_prefix_only.at({b, t, d}) = dy.at({b, t, d});
            }
        }
    }
    mha_causal.zero_grad();
    const ai::Tensor yc1 = mha_causal.forward(x, std::nullopt, 6);
    const ai::Tensor dxc1 = mha_causal.backward(dy_prefix_only);
    mha_causal.zero_grad();
    const ai::Tensor yc2 = mha_causal.forward(x_future, std::nullopt, 6);
    const ai::Tensor dxc2 = mha_causal.backward(dy_prefix_only);
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t <= kCut; ++t) {
            for (std::size_t d = 0; d < 16; ++d) {
                AI_CHECK(yc1.at({b, t, d}) == yc2.at({b, t, d}));
                AI_CHECK(dxc1.at({b, t, d}) == dxc2.at({b, t, d}));
            }
        }
        for (std::size_t t = kCut + 1; t < 5; ++t) {
            for (std::size_t d = 0; d < 16; ++d) {
                AI_CHECK(dxc2.at({b, t, d}) == 0.0f);
            }
        }
    }

    // 2. Cross-attention distinct sibling seeds (q_proj, k_proj, v_proj)
    ai::MultiHeadAttention cross(ai::MultiHeadAttentionConfig{
        .embed_dim = 16,
        .n_heads = 4,
        .n_kv_heads = 4,
        .is_cross_attention = true,
        .use_bias = false,
        .seed = 950U,
    });
    const auto cnamed = cross.named_parameters();
    AI_CHECK(cnamed.size() == 4);
    AI_CHECK(cnamed[0].first == "q_proj.weight");
    AI_CHECK(cnamed[1].first == "k_proj.weight");
    AI_CHECK(cnamed[2].first == "v_proj.weight");
    AI_CHECK(cnamed[3].first == "o_proj.weight");
    AI_CHECK(!ai::test::tensors_approx_equal(
        cnamed[0].second->data, cnamed[1].second->data, 1e-6f, 0.0f));
    AI_CHECK(!ai::test::tensors_approx_equal(
        cnamed[1].second->data, cnamed[2].second->data, 1e-6f, 0.0f));
    AI_CHECK(!ai::test::tensors_approx_equal(
        cnamed[0].second->data, cnamed[2].second->data, 1e-6f, 0.0f));

    // Reject RoPE in cross-attention and mode mismatches
    ai::test::expect_throws<std::invalid_argument>(
        [] {
            ai::MultiHeadAttention bad(ai::MultiHeadAttentionConfig{
                .embed_dim = 16,
                .n_heads = 4,
                .is_cross_attention = true,
                .use_rope = true,
                .rope_max_seq_len = 16,
                .seed = 1U,
            });
        },
        "RoPE with cross-attention must throw");
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(cross.forward(x)); },
                                              "self forward on cross MHA must throw");
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(mha_default.forward_cross(x, x, x)); },
        "forward_cross on self MHA must throw");
}

void test_mha_finite_difference() {
    // Self-attention GQA + RoPE + causal + padding + position_offset > 0
    {
        ai::MultiHeadAttention mha(ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_bias = true,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 1001U,
        });
        ai::Tensor x = make_random_tensor({2, 3, 8}, 1002U);
        const ai::Tensor w = make_random_tensor({2, 3, 8}, 1003U);
        ai::IntTensor mask(ai::TensorShape({2, 3}), 0);
        mask.at({1, 2}) = 1;
        constexpr std::size_t kOffset = 4;

        mha.zero_grad();
        static_cast<void>(mha.forward(x, mask, kOffset));
        const ai::Tensor dx = mha.backward(w);
        const auto named = mha.named_parameters();
        std::vector<ai::Tensor> param_grads;
        for (const auto& [name, p] : named) {
            static_cast<void>(name);
            param_grads.push_back(p->grad.clone());
        }

        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(mha.forward(x, mask, kOffset), w);
        };
        ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 2e-3f, 3e-3f, "MHA self dX");
        for (std::size_t i = 0; i < named.size(); ++i) {
            ai::test::check_finite_diff(named[i].second->data,
                                        param_grads[i],
                                        eval_loss,
                                        1e-3f,
                                        2e-3f,
                                        3e-3f,
                                        named[i].first.c_str());
        }
    }

    // Cross-attention GQA with distinct Q, K, V and padding mask
    {
        ai::MultiHeadAttention cross(ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_cross_attention = true,
            .use_bias = true,
            .seed = 1101U,
        });
        ai::Tensor q = make_random_tensor({2, 2, 8}, 1102U);
        ai::Tensor k = make_random_tensor({2, 3, 8}, 1103U);
        ai::Tensor v = make_random_tensor({2, 3, 8}, 1104U);
        const ai::Tensor w = make_random_tensor({2, 2, 8}, 1105U);
        ai::IntTensor mask(ai::TensorShape({2, 3}), 0);
        mask.at({0, 2}) = 1;

        cross.zero_grad();
        static_cast<void>(cross.forward_cross(q, k, v, mask));
        const auto grads = cross.backward_cross(w);
        const auto named = cross.named_parameters();
        std::vector<ai::Tensor> param_grads;
        for (const auto& [name, p] : named) {
            static_cast<void>(name);
            param_grads.push_back(p->grad.clone());
        }

        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(cross.forward_cross(q, k, v, mask), w);
        };
        ai::test::check_finite_diff(
            q, grads.grad_query, eval_loss, 1e-3f, 2e-3f, 3e-3f, "MHA cross dQ");
        ai::test::check_finite_diff(
            k, grads.grad_key, eval_loss, 1e-3f, 2e-3f, 3e-3f, "MHA cross dK");
        ai::test::check_finite_diff(
            v, grads.grad_value, eval_loss, 1e-3f, 2e-3f, 3e-3f, "MHA cross dV");
        for (std::size_t i = 0; i < named.size(); ++i) {
            ai::test::check_finite_diff(named[i].second->data,
                                        param_grads[i],
                                        eval_loss,
                                        1e-3f,
                                        2e-3f,
                                        3e-3f,
                                        named[i].first.c_str());
        }
    }

    auto check_self_fd = [](const ai::MultiHeadAttentionConfig& cfg,
                            const ai::TensorShape& shape,
                            const std::optional<ai::IntTensor>& mask,
                            std::size_t offset,
                            std::size_t expected_params,
                            std::uint32_t data_seed,
                            const char* tag) {
        ai::MultiHeadAttention mha(cfg);
        const auto named = mha.named_parameters();
        AI_CHECK(named.size() == expected_params);
        ai::Tensor x = make_random_tensor(shape, data_seed);
        const ai::Tensor w = make_random_tensor(shape, data_seed + 1U);

        mha.zero_grad();
        static_cast<void>(mha.forward(x, mask, offset));
        const ai::Tensor dx = mha.backward(w);
        std::vector<ai::Tensor> param_grads;
        for (const auto& [name, p] : named) {
            static_cast<void>(name);
            param_grads.push_back(p->grad.clone());
        }

        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(mha.forward(x, mask, offset), w);
        };
        ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
        for (std::size_t i = 0; i < named.size(); ++i) {
            ai::test::check_finite_diff(named[i].second->data,
                                        param_grads[i],
                                        eval_loss,
                                        1e-3f,
                                        2e-3f,
                                        3e-3f,
                                        named[i].first.c_str());
        }
    };

    // Self-attention no-bias GQA + RoPE + causal + padding
    {
        ai::IntTensor mask(ai::TensorShape({2, 3}), 0);
        mask.at({0, 2}) = 1;
        check_self_fd(
            ai::MultiHeadAttentionConfig{
                .embed_dim = 8,
                .n_heads = 4,
                .n_kv_heads = 2,
                .is_causal = true,
                .use_bias = false,
                .use_rope = true,
                .rope_max_seq_len = 16,
                .seed = 1120U,
            },
            {2, 3, 8},
            mask,
            4,
            2,
            1121U,
            "MHA self no-bias GQA dX");
    }

    // MQA (n_kv_heads == 1) self-attention no-bias + RoPE + causal + offset
    check_self_fd(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 1,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 1130U,
        },
        {2, 3, 8},
        std::nullopt,
        2,
        2,
        1131U,
        "MHA self MQA dX");

    // Edge cases: B=1/T=1, B=1/T=3, B=2/T=1
    check_self_fd(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 1,
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 1140U,
        },
        {1, 1, 8},
        std::nullopt,
        5,
        2,
        1141U,
        "MHA self B=1 T=1 dX");
    check_self_fd(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_causal = false,
            .use_bias = true,
            .seed = 1145U,
        },
        {1, 3, 8},
        std::nullopt,
        0,
        4,
        1146U,
        "MHA self B=1 T=3 dX");
    check_self_fd(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 2,
            .is_causal = true,
            .use_bias = true,
            .use_rope = true,
            .rope_max_seq_len = 16,
            .seed = 1148U,
        },
        {2, 1, 8},
        std::nullopt,
        3,
        4,
        1149U,
        "MHA self B=2 T=1 dX");

    // Cross-attention MQA no-bias + padding + B=1/T=1 edge case
    auto check_cross_fd = [](const ai::MultiHeadAttentionConfig& cfg,
                             std::size_t B,
                             std::size_t Tq,
                             std::size_t Tk,
                             const std::optional<ai::IntTensor>& mask,
                             std::size_t expected_params,
                             std::uint32_t data_seed,
                             const char* tag) {
        ai::MultiHeadAttention cross(cfg);
        const auto named = cross.named_parameters();
        AI_CHECK(named.size() == expected_params);
        ai::Tensor q =
            make_random_tensor({B, Tq, static_cast<std::size_t>(cfg.embed_dim)}, data_seed);
        ai::Tensor k =
            make_random_tensor({B, Tk, static_cast<std::size_t>(cfg.embed_dim)}, data_seed + 1U);
        ai::Tensor v =
            make_random_tensor({B, Tk, static_cast<std::size_t>(cfg.embed_dim)}, data_seed + 2U);
        const ai::Tensor w =
            make_random_tensor({B, Tq, static_cast<std::size_t>(cfg.embed_dim)}, data_seed + 3U);

        cross.zero_grad();
        static_cast<void>(cross.forward_cross(q, k, v, mask));
        const auto grads = cross.backward_cross(w);
        std::vector<ai::Tensor> param_grads;
        for (const auto& [name, p] : named) {
            static_cast<void>(name);
            param_grads.push_back(p->grad.clone());
        }
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(cross.forward_cross(q, k, v, mask), w);
        };
        ai::test::check_finite_diff(q, grads.grad_query, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
        ai::test::check_finite_diff(k, grads.grad_key, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
        ai::test::check_finite_diff(v, grads.grad_value, eval_loss, 1e-3f, 2e-3f, 3e-3f, tag);
        for (std::size_t i = 0; i < named.size(); ++i) {
            ai::test::check_finite_diff(named[i].second->data,
                                        param_grads[i],
                                        eval_loss,
                                        1e-3f,
                                        2e-3f,
                                        3e-3f,
                                        named[i].first.c_str());
        }
    };

    {
        ai::IntTensor mask(ai::TensorShape({2, 3}), 0);
        mask.at({1, 2}) = 1;
        check_cross_fd(
            ai::MultiHeadAttentionConfig{
                .embed_dim = 8,
                .n_heads = 4,
                .n_kv_heads = 1,
                .is_cross_attention = true,
                .use_bias = false,
                .seed = 1150U,
            },
            2,
            2,
            3,
            mask,
            4,
            1151U,
            "MHA cross MQA no-bias");
    }
    check_cross_fd(
        ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 4,
            .n_kv_heads = 1,
            .is_cross_attention = true,
            .use_bias = false,
            .seed = 1160U,
        },
        1,
        1,
        1,
        std::nullopt,
        4,
        1161U,
        "MHA cross B=1 T=1");
}

void test_sdpa_need_weights_false_and_isolation() {
    const std::size_t B = 2;
    const std::size_t H = 4;
    const std::size_t H_kv = 2;
    const std::size_t T_q = 4;
    const std::size_t T_k = 6;
    const std::size_t d_k = 4;
    const std::size_t d_v = 5;

    const ai::Tensor q = make_random_tensor({B, H, T_q, d_k}, 1200U);
    const ai::Tensor k_clean = make_random_tensor({B, H_kv, T_k, d_k}, 1201U);
    const ai::Tensor v_clean = make_random_tensor({B, H_kv, T_k, d_v}, 1202U);
    ai::Tensor k_masked = k_clean.clone();
    ai::Tensor v_masked = v_clean.clone();
    const ai::Tensor dy = make_random_tensor({B, H, T_q, d_v}, 1203U);

    ai::IntTensor mask(ai::TensorShape({B, T_k}), 0);
    mask.at({0, 0}) = 1;  // empty causal prefix for q=0 when offset=0
    mask.at({0, 5}) = 1;
    mask.at({1, 0}) = 1;
    mask.at({1, 1}) = 1;
    mask.at({1, 2}) = 1;
    mask.at({1, 3}) = 1;
    mask.at({1, 4}) = 1;
    mask.at({1, 5}) = 1;  // all-padded batch row

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t < T_k; ++t) {
            if (mask.at({b, t}) == 1) {
                for (std::size_t h = 0; h < H_kv; ++h) {
                    for (std::size_t d = 0; d < d_k; ++d) {
                        k_masked.at({b, h, t, d}) = nan_v;
                    }
                    for (std::size_t d = 0; d < d_v; ++d) {
                        v_masked.at({b, h, t, d}) = (t % 2 == 0) ? inf_v : -inf_v;
                    }
                }
            }
        }
    }

    auto check_pair = [&](bool causal,
                          const std::optional<ai::IntTensor>& m,
                          std::size_t offset,
                          float drop_p,
                          bool no_grad) {
        const ai::Tensor& k_in = m.has_value() ? k_masked : k_clean;
        const ai::Tensor& v_in = m.has_value() ? v_masked : v_clean;
        ai::ScaledDotProductAttention s_with(drop_p, 321U);
        ai::ScaledDotProductAttention s_without(drop_p, 321U);
        if (no_grad) {
            s_with.set_training(false);
            s_without.set_training(false);
            ai::NoGradGuard guard;
            const auto o_with = s_with.forward(q, k_in, v_in, causal, m, offset, true);
            const auto o_without = s_without.forward(q, k_in, v_in, causal, m, offset, false);
            AI_CHECK(!o_with.weights.empty());
            AI_CHECK(o_without.weights.empty());
            AI_CHECK(all_finite(o_without.output));
            // Non-causal fused no-grad path uses row-by-row GEMV whereas need_weights=true uses
            // GEMM, so AVX2/FMA contraction order can differ by ~1 ULP in float32.
            const float tol = causal ? 0.0f : 1e-5f;
            AI_CHECK(ai::test::tensors_approx_equal(o_with.output, o_without.output, tol, tol));
            return;
        }

        auto o_with = s_with.forward(q, k_in, v_in, causal, m, offset, true);
        const auto o_without = s_without.forward(q, k_in, v_in, causal, m, offset, false);
        AI_CHECK(!o_with.weights.empty());
        AI_CHECK(o_without.weights.empty());
        AI_CHECK(all_finite(o_without.output));
        AI_CHECK(ai::test::tensors_approx_equal(o_with.output, o_without.output, 0.0f, 0.0f));

        // Mutating caller-visible weights must not corrupt s_with's backward cache.
        o_with.weights.fill(nan_v);
        const auto g_with = s_with.backward(dy);
        const auto g_without = s_without.backward(dy);
        AI_CHECK(
            ai::test::tensors_approx_equal(g_with.grad_query, g_without.grad_query, 0.0f, 0.0f));
        AI_CHECK(ai::test::tensors_approx_equal(g_with.grad_key, g_without.grad_key, 0.0f, 0.0f));
        AI_CHECK(
            ai::test::tensors_approx_equal(g_with.grad_value, g_without.grad_value, 0.0f, 0.0f));
    };

    for (bool no_grad : {false, true}) {
        check_pair(false, std::nullopt, 0, 0.0f, no_grad);
        check_pair(true, std::nullopt, 2, 0.0f, no_grad);
        check_pair(false, mask, 0, 0.0f, no_grad);
        check_pair(true, mask, 0, 0.0f, no_grad);
        check_pair(true, mask, 2, 0.0f, no_grad);
        check_pair(true, std::nullopt, 0, 0.5f, no_grad);
    }

    // NoGradGuard with active dropout still returns empty weights and preserves RNG determinism.
    {
        ai::ScaledDotProductAttention s1(0.5f, 999U);
        ai::ScaledDotProductAttention s2(0.5f, 999U);
        ai::NoGradGuard guard;
        const auto o1 = s1.forward(q, k_clean, v_clean, true, std::nullopt, 0, true);
        const auto o2 = s2.forward(q, k_clean, v_clean, true, std::nullopt, 0, false);
        AI_CHECK(o2.weights.empty());
        AI_CHECK(ai::test::tensors_approx_equal(o1.output, o2.output, 0.0f, 0.0f));
    }
}

void test_sdpa_strided_kv_cache_zero_copy() {
    const std::size_t B = 2;
    const std::size_t H = 4;
    const std::size_t H_kv = 2;
    const std::size_t max_seq = 16;
    const std::size_t T_k = 5;
    const std::size_t T_q = 2;
    const std::size_t d_k = 6;
    const std::size_t d_v = 5;

    ai::Tensor k_cache = make_random_tensor({B, H_kv, max_seq, d_k}, 1300U);
    ai::Tensor v_cache = make_random_tensor({B, H_kv, max_seq, d_v}, 1301U);
    const ai::Tensor q = make_random_tensor({B, H, T_q, d_k}, 1302U);
    const ai::Tensor dy = make_random_tensor({B, H, T_q, d_v}, 1303U);

    // Poison unused tail slots [T_k, max_seq) in the simulated KVCache.
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H_kv; ++h) {
            for (std::size_t t = T_k; t < max_seq; ++t) {
                for (std::size_t d = 0; d < d_k; ++d) {
                    k_cache.at({b, h, t, d}) = (t % 2 == 0) ? nan_v : inf_v;
                }
                for (std::size_t d = 0; d < d_v; ++d) {
                    v_cache.at({b, h, t, d}) = (t % 2 == 0) ? -inf_v : nan_v;
                }
            }
        }
    }

    const ai::Tensor k_view = k_cache.slice(2, 0, T_k);
    const ai::Tensor v_view = v_cache.slice(2, 0, T_k);
    AI_CHECK(!k_view.is_contiguous());
    AI_CHECK(!v_view.is_contiguous());

    const ai::Tensor k_compact = k_view.clone();
    const ai::Tensor v_compact = v_view.clone();

    ai::IntTensor mask(ai::TensorShape({B, T_k}), 0);
    mask.at({0, 1}) = 1;
    mask.at({1, 4}) = 1;

    // Mask length is validated strictly against T_k, not T_q.
    ai::IntTensor bad_len_mask(ai::TensorShape({B, T_q}), 0);
    ai::ScaledDotProductAttention s_err;
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(s_err.forward(q, k_view, v_view, true, bad_len_mask, 3, false)); },
        "mask length T_q != T_k must throw");

    for (const auto& opt_mask :
         std::vector<std::optional<ai::IntTensor>>{std::nullopt, std::optional{mask}}) {
        // NoGrad fused path
        {
            ai::ScaledDotProductAttention s_view;
            ai::ScaledDotProductAttention s_ref;
            ai::NoGradGuard guard;
            const auto o_view = s_view.forward(q, k_view, v_view, true, opt_mask, 3, false);
            const auto o_ref = s_ref.forward(q, k_compact, v_compact, true, opt_mask, 3, false);
            AI_CHECK(o_view.weights.empty());
            AI_CHECK(all_finite(o_view.output));
            AI_CHECK(ai::test::tensors_approx_equal(o_view.output, o_ref.output, 0.0f, 0.0f));
        }
        // Grad-enabled forward + backward
        {
            ai::ScaledDotProductAttention s_view;
            ai::ScaledDotProductAttention s_ref;
            const auto o_view = s_view.forward(q, k_view, v_view, true, opt_mask, 3, true);
            const auto o_ref = s_ref.forward(q, k_compact, v_compact, true, opt_mask, 3, true);
            AI_CHECK(all_finite(o_view.output));
            AI_CHECK(ai::test::tensors_approx_equal(o_view.output, o_ref.output, 0.0f, 0.0f));
            AI_CHECK(ai::test::tensors_approx_equal(o_view.weights, o_ref.weights, 0.0f, 0.0f));
            const auto g_view = s_view.backward(dy);
            const auto g_ref = s_ref.backward(dy);
            AI_CHECK(
                ai::test::tensors_approx_equal(g_view.grad_query, g_ref.grad_query, 0.0f, 0.0f));
            AI_CHECK(ai::test::tensors_approx_equal(g_view.grad_key, g_ref.grad_key, 0.0f, 0.0f));
            AI_CHECK(
                ai::test::tensors_approx_equal(g_view.grad_value, g_ref.grad_value, 0.0f, 0.0f));
        }
    }

    // Explicit KVCache shape (B=2, H_kv=2, max_seq_len=16, d_k=8) sliced to cur_len=5,
    // covering non-causal, causal decode (T_q=1, offset=4), and need_weights=false in grad mode.
    {
        constexpr std::size_t kDk8 = 8;
        ai::Tensor k_buf = make_random_tensor({B, H_kv, max_seq, kDk8}, 1350U);
        ai::Tensor v_buf = make_random_tensor({B, H_kv, max_seq, kDk8}, 1351U);
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t h = 0; h < H_kv; ++h) {
                for (std::size_t t = T_k; t < max_seq; ++t) {
                    for (std::size_t d = 0; d < kDk8; ++d) {
                        k_buf.at({b, h, t, d}) = nan_v;
                        v_buf.at({b, h, t, d}) = inf_v;
                    }
                }
            }
        }
        const ai::Tensor k_sl = k_buf.slice(2, 0, T_k);
        const ai::Tensor v_sl = v_buf.slice(2, 0, T_k);
        AI_CHECK(!k_sl.is_contiguous());
        AI_CHECK(!v_sl.is_contiguous());
        const ai::Tensor k_ref = k_sl.clone();
        const ai::Tensor v_ref = v_sl.clone();

        const ai::Tensor q_dec = make_random_tensor({B, H, 1, kDk8}, 1352U);
        const ai::Tensor dy_dec = make_random_tensor({B, H, 1, kDk8}, 1353U);
        for (bool causal : {false, true}) {
            const std::size_t offset = causal ? 4 : 0;
            {
                ai::ScaledDotProductAttention s_strided;
                ai::ScaledDotProductAttention s_contig;
                ai::NoGradGuard guard;
                const auto o_s = s_strided.forward(q_dec, k_sl, v_sl, causal, mask, offset, false);
                const auto o_c = s_contig.forward(q_dec, k_ref, v_ref, causal, mask, offset, false);
                AI_CHECK(o_s.weights.empty());
                AI_CHECK(all_finite(o_s.output));
                AI_CHECK(ai::test::tensors_approx_equal(o_s.output, o_c.output, 0.0f, 0.0f));
            }
            {
                ai::ScaledDotProductAttention s_strided;
                ai::ScaledDotProductAttention s_contig;
                const auto o_s = s_strided.forward(q_dec, k_sl, v_sl, causal, mask, offset, false);
                const auto o_c = s_contig.forward(q_dec, k_ref, v_ref, causal, mask, offset, false);
                AI_CHECK(o_s.weights.empty());
                AI_CHECK(all_finite(o_s.output));
                AI_CHECK(ai::test::tensors_approx_equal(o_s.output, o_c.output, 0.0f, 0.0f));
                const auto g_s = s_strided.backward(dy_dec);
                const auto g_c = s_contig.backward(dy_dec);
                AI_CHECK(
                    ai::test::tensors_approx_equal(g_s.grad_query, g_c.grad_query, 0.0f, 0.0f));
                AI_CHECK(ai::test::tensors_approx_equal(g_s.grad_key, g_c.grad_key, 0.0f, 0.0f));
                AI_CHECK(
                    ai::test::tensors_approx_equal(g_s.grad_value, g_c.grad_value, 0.0f, 0.0f));
            }
        }
    }
}

void test_sdpa_future_nan_inf_isolation_in_backward() {
    const std::size_t B = 2;
    const std::size_t H = 4;
    const std::size_t H_kv = 2;
    const std::size_t T = 5;
    const std::size_t D = 4;
    const std::size_t cut = 2;

    const ai::Tensor q1 = make_random_tensor({B, H, T, D}, 1400U);
    const ai::Tensor k1 = make_random_tensor({B, H_kv, T, D}, 1401U);
    const ai::Tensor v1 = make_random_tensor({B, H_kv, T, D}, 1402U);
    ai::Tensor q2 = q1.clone();
    ai::Tensor k2 = k1.clone();
    ai::Tensor v2 = v1.clone();

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = cut + 1; t < T; ++t) {
            for (std::size_t h = 0; h < H; ++h) {
                for (std::size_t d = 0; d < D; ++d) {
                    q2.at({b, h, t, d}) = (t % 2 == 0) ? nan_v : inf_v;
                }
            }
            for (std::size_t h = 0; h < H_kv; ++h) {
                for (std::size_t d = 0; d < D; ++d) {
                    k2.at({b, h, t, d}) = (d % 2 == 0) ? -inf_v : nan_v;
                    v2.at({b, h, t, d}) = (d % 2 == 0) ? nan_v : inf_v;
                }
            }
        }
    }

    ai::Tensor dy(ai::TensorShape({B, H, T, D}), 0.0f);
    const ai::Tensor dy_prefix = make_random_tensor({B, H, cut + 1, D}, 1403U);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t t = 0; t <= cut; ++t) {
                for (std::size_t d = 0; d < D; ++d) {
                    dy.at({b, h, t, d}) = dy_prefix.at({b, h, t, d});
                }
            }
        }
    }

    ai::IntTensor mask(ai::TensorShape({B, T}), 0);
    mask.at({0, 4}) = 1;  // t=3 is UNPAD future token poisoned with NaN/Inf, t=4 is padded!
    mask.at({1, 0}) = 1;

    auto verify_case = [&](const std::optional<ai::IntTensor>& opt_mask,
                           float drop_p,
                           bool need_weights) {
        ai::ScaledDotProductAttention s1(drop_p, 555U);
        ai::ScaledDotProductAttention s2(drop_p, 555U);
        const auto o1 = s1.forward(q1, k1, v1, true, opt_mask, 0, need_weights);
        const auto o2 = s2.forward(q2, k2, v2, true, opt_mask, 0, need_weights);
        const auto g1 = s1.backward(dy);
        const auto g2 = s2.backward(dy);

        AI_CHECK(all_finite(g2.grad_query));
        AI_CHECK(all_finite(g2.grad_key));
        AI_CHECK(all_finite(g2.grad_value));
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t t = 0; t <= cut; ++t) {
                for (std::size_t h = 0; h < H; ++h) {
                    for (std::size_t d = 0; d < D; ++d) {
                        AI_CHECK(o1.output.at({b, h, t, d}) == o2.output.at({b, h, t, d}));
                        AI_CHECK(g1.grad_query.at({b, h, t, d}) == g2.grad_query.at({b, h, t, d}));
                    }
                    if (need_weights) {
                        for (std::size_t j = 0; j < T; ++j) {
                            AI_CHECK(o1.weights.at({b, h, t, j}) == o2.weights.at({b, h, t, j}));
                        }
                    }
                }
                for (std::size_t h = 0; h < H_kv; ++h) {
                    for (std::size_t d = 0; d < D; ++d) {
                        AI_CHECK(g1.grad_key.at({b, h, t, d}) == g2.grad_key.at({b, h, t, d}));
                        AI_CHECK(g1.grad_value.at({b, h, t, d}) == g2.grad_value.at({b, h, t, d}));
                    }
                }
            }
            for (std::size_t t = cut + 1; t < T; ++t) {
                for (std::size_t h = 0; h < H; ++h) {
                    for (std::size_t d = 0; d < D; ++d) {
                        AI_CHECK(g2.grad_query.at({b, h, t, d}) == 0.0f);
                    }
                }
                for (std::size_t h = 0; h < H_kv; ++h) {
                    for (std::size_t d = 0; d < D; ++d) {
                        AI_CHECK(g2.grad_key.at({b, h, t, d}) == 0.0f);
                        AI_CHECK(g2.grad_value.at({b, h, t, d}) == 0.0f);
                    }
                }
            }
        }
    };

    for (bool need_weights : {true, false}) {
        verify_case(std::nullopt, 0.0f, need_weights);
        verify_case(mask, 0.0f, need_weights);
        verify_case(std::nullopt, 0.5f, need_weights);
        verify_case(mask, 0.5f, need_weights);
    }

    // Non-causal padded finite-difference with partial zero dy rows and all-padded batch row.
    {
        ai::ScaledDotProductAttention sdpa;
        ai::Tensor q = make_random_tensor({2, 2, 3, 4}, 1450U);
        ai::Tensor k = make_random_tensor({2, 2, 4, 4}, 1451U);
        ai::Tensor v = make_random_tensor({2, 2, 4, 3}, 1452U);
        ai::Tensor w = make_random_tensor({2, 2, 3, 3}, 1453U);
        for (std::size_t h = 0; h < 2; ++h) {
            for (std::size_t d = 0; d < 3; ++d) {
                w.at({0, h, 2, d}) = 0.0f;  // inactive query row in non-causal padded GEMM path
            }
        }
        ai::IntTensor nc_mask(ai::TensorShape({2, 4}), 0);
        nc_mask.at({0, 3}) = 1;
        for (std::size_t j = 0; j < 4; ++j) {
            nc_mask.at({1, j}) = 1;  // all-padded row
        }
        static_cast<void>(sdpa.forward(q, k, v, false, nc_mask, 0, false));
        const auto g = sdpa.backward(w);
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(sdpa.forward(q, k, v, false, nc_mask, 0, false).output,
                                           w);
        };
        ai::test::check_finite_diff(q, g.grad_query, eval_loss, 1e-3f, 1e-3f, 2e-3f, "SDPA nc pad");
        ai::test::check_finite_diff(k, g.grad_key, eval_loss, 1e-3f, 1e-3f, 2e-3f, "SDPA nc pad");
        ai::test::check_finite_diff(v, g.grad_value, eval_loss, 1e-3f, 1e-3f, 2e-3f, "SDPA nc pad");
    }
}

void test_mha_pre_projection_validation_and_cache_control() {
    // 1. RoPE bounds and invalid mask checks must not mutate qkv_proj_ cache on error.
    ai::MultiHeadAttention mha_ref(ai::MultiHeadAttentionConfig{
        .embed_dim = 8,
        .n_heads = 2,
        .is_causal = true,
        .use_bias = true,
        .use_rope = true,
        .rope_max_seq_len = 8,
        .seed = 1500U,
    });
    ai::MultiHeadAttention mha_test(ai::MultiHeadAttentionConfig{
        .embed_dim = 8,
        .n_heads = 2,
        .is_causal = true,
        .use_bias = true,
        .use_rope = true,
        .rope_max_seq_len = 8,
        .seed = 1500U,
    });
    const ai::Tensor x1 = make_random_tensor({2, 4, 8}, 1501U);
    const ai::Tensor x2 = make_random_tensor({2, 4, 8}, 1502U);
    const ai::Tensor dy = make_random_tensor({2, 4, 8}, 1503U);

    mha_ref.zero_grad();
    mha_test.zero_grad();
    static_cast<void>(mha_ref.forward(x1, std::nullopt, 0));
    static_cast<void>(mha_test.forward(x1, std::nullopt, 0));

    // Trigger RoPE out-of-range error and overflow error after valid forward.
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(mha_test.forward(x2, std::nullopt, 6)); },
        "RoPE offset + T > max_seq_len must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] {
            static_cast<void>(
                mha_test.forward(x2, std::nullopt, std::numeric_limits<std::size_t>::max()));
        },
        "RoPE overflow offset must throw");

    // Trigger invalid mask error after valid forward.
    ai::IntTensor bad_mask(ai::TensorShape({2, 4}), 0);
    bad_mask.at({0, 1}) = 2;
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(mha_test.forward(x2, bad_mask, 0)); },
        "invalid mask value must throw");

    // NoGradGuard forward must leave backward cache untouched (decode_greedy invariant).
    {
        ai::NoGradGuard guard;
        static_cast<void>(mha_test.forward(x2, std::nullopt, 2));
    }

    const ai::Tensor dx_ref = mha_ref.backward(dy);
    const ai::Tensor dx_test = mha_test.backward(dy);
    AI_CHECK(ai::test::tensors_approx_equal(dx_ref, dx_test, 0.0f, 0.0f));
    const auto p_ref = mha_ref.parameters();
    const auto p_test = mha_test.parameters();
    for (std::size_t i = 0; i < p_ref.size(); ++i) {
        AI_CHECK(ai::test::tensors_approx_equal(p_ref[i]->grad, p_test[i]->grad, 0.0f, 0.0f));
    }

    // Explicit clear_cache() must invalidate backward cache.
    mha_test.clear_cache();
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(mha_test.backward(dy)); },
                                              "MHA backward after clear_cache() must throw");
    // Repeated clear_cache() is a safe no-op.
    mha_test.clear_cache();
    // Subsequent grad-enabled forward/backward succeeds.
    static_cast<void>(mha_test.forward(x1, std::nullopt, 0));
    AI_CHECK(all_finite(mha_test.backward(dy)));

    // 2. Cross-attention invalid mask shape (T_q != T_k) must not corrupt prior caches.
    ai::MultiHeadAttention cross(ai::MultiHeadAttentionConfig{
        .embed_dim = 8,
        .n_heads = 2,
        .is_cross_attention = true,
        .seed = 1550U,
    });
    const ai::Tensor qc = make_random_tensor({2, 3, 8}, 1551U);
    const ai::Tensor kc = make_random_tensor({2, 5, 8}, 1552U);
    const ai::Tensor vc = make_random_tensor({2, 5, 8}, 1553U);
    const ai::Tensor dyc = make_random_tensor({2, 3, 8}, 1554U);
    ai::IntTensor valid_mask(ai::TensorShape({2, 5}), 0);
    valid_mask.at({0, 4}) = 1;
    ai::IntTensor wrong_mask(ai::TensorShape({2, 3}), 0);
    cross.zero_grad();
    static_cast<void>(cross.forward_cross(qc, kc, vc, valid_mask));
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(cross.forward_cross(qc, kc, vc, wrong_mask)); },
        "cross-attention mask with T_q instead of T_k must throw");
    const auto g_cross = cross.backward_cross(dyc);
    AI_CHECK(all_finite(g_cross.grad_query));
    AI_CHECK(all_finite(g_cross.grad_key));
    AI_CHECK(all_finite(g_cross.grad_value));
    cross.clear_cache();
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(cross.backward_cross(dyc)); },
                                              "cross backward after clear_cache() must throw");

    // 3. Fresh MHA under NoGradGuard and fresh MHA after RoPE out_of_range must throw logic_error.
    {
        ai::MultiHeadAttention fresh_self(ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 2,
            .is_causal = true,
            .use_rope = true,
            .rope_max_seq_len = 8,
            .seed = 1560U,
        });
        {
            ai::NoGradGuard guard;
            static_cast<void>(fresh_self.forward(x1, std::nullopt, 0));
        }
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(fresh_self.backward(dy)); },
            "MHA self backward after NoGradGuard must throw");

        ai::test::expect_throws<std::out_of_range>(
            [&] { static_cast<void>(fresh_self.forward(x1, std::nullopt, 6)); },
            "fresh MHA RoPE out_of_range must throw");
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(fresh_self.backward(dy)); },
            "MHA self backward after failed RoPE forward must throw");

        ai::MultiHeadAttention fresh_cross(ai::MultiHeadAttentionConfig{
            .embed_dim = 8,
            .n_heads = 2,
            .is_cross_attention = true,
            .seed = 1561U,
        });
        {
            ai::NoGradGuard guard;
            static_cast<void>(fresh_cross.forward_cross(qc, kc, vc, valid_mask));
        }
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(fresh_cross.backward_cross(dyc)); },
            "MHA cross backward after NoGradGuard must throw");
    }

    // 4. SDPA explicit clear_cache() + NoGradGuard preservation.
    ai::ScaledDotProductAttention sdpa;
    const ai::Tensor qs = make_random_tensor({2, 2, 4, 4}, 1600U);
    const ai::Tensor ks = make_random_tensor({2, 2, 4, 4}, 1601U);
    const ai::Tensor vs = make_random_tensor({2, 2, 4, 4}, 1602U);
    const ai::Tensor dys = make_random_tensor({2, 2, 4, 4}, 1603U);
    static_cast<void>(sdpa.forward(qs, ks, vs, false, std::nullopt, 0, false));
    {
        ai::NoGradGuard guard;
        static_cast<void>(sdpa.forward(
            make_random_tensor({2, 2, 4, 4}, 1604U), ks, vs, false, std::nullopt, 0, false));
    }
    AI_CHECK(all_finite(sdpa.backward(dys).grad_query));
    sdpa.clear_cache();
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(sdpa.backward(dys)); },
                                              "SDPA backward after clear_cache() must throw");
}

void test_sdpa_large_openmp_paths_and_scratch_reuse() {
    // Above kMinOmpAttentionOps (32768) to exercise OpenMP paths and repeated scratch reuse.
    const std::size_t B = 4;
    const std::size_t H = 4;
    const std::size_t H_kv = 2;
    const std::size_t T = 16;
    const std::size_t D = 16;

    const ai::Tensor q = make_random_tensor({B, H, T, D}, 1700U);
    const ai::Tensor k = make_random_tensor({B, H_kv, T, D}, 1701U);
    const ai::Tensor v = make_random_tensor({B, H_kv, T, D}, 1702U);
    const ai::Tensor dy = make_random_tensor({B, H, T, D}, 1703U);

    ai::IntTensor mask(ai::TensorShape({B, T}), 0);
    mask.at({0, 14}) = 1;
    mask.at({0, 15}) = 1;
    mask.at({2, 0}) = 1;
    mask.at({3, 5}) = 1;

    ai::ScaledDotProductAttention sdpa;
    for (bool causal : {false, true}) {
        for (const auto& opt_mask :
             std::vector<std::optional<ai::IntTensor>>{std::nullopt, std::optional{mask}}) {
            const auto out = sdpa.forward(q, k, v, causal, opt_mask, 0, false);
            AI_CHECK(out.weights.empty());
            AI_CHECK(all_finite(out.output));
            const auto g = sdpa.backward(dy);
            AI_CHECK(all_finite(g.grad_query));
            AI_CHECK(all_finite(g.grad_key));
            AI_CHECK(all_finite(g.grad_value));
            {
                ai::NoGradGuard guard;
                const auto eval_out = sdpa.forward(q, k, v, causal, opt_mask, 0, false);
                AI_CHECK(eval_out.weights.empty());
                AI_CHECK(ai::test::tensors_approx_equal(out.output, eval_out.output, 1e-6f, 1e-6f));
            }
        }
    }
    sdpa.clear_cache();
}

}  // namespace

int main() {
    test_sdpa_errors_and_offset_validation();
    test_sdpa_causal_empty_prefix_and_all_padded();
    test_sdpa_strict_causality_and_padding_isolation();
    test_sdpa_dropout_determinism_and_eval();
    test_sdpa_finite_difference();
    test_sdpa_and_mha_dropout_finite_difference();
    test_sdpa_need_weights_false_and_isolation();
    test_sdpa_strided_kv_cache_zero_copy();
    test_sdpa_future_nan_inf_isolation_in_backward();
    test_mha_gqa_equivalence_rope_offset_and_cross_seeds();
    test_mha_finite_difference();
    test_mha_pre_projection_validation_and_cache_control();
    test_sdpa_large_openmp_paths_and_scratch_reuse();
    return 0;
}
