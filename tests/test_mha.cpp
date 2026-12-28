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

    ai::IntTensor mask(ai::TensorShape({2, 4}), 0);
    mask.at({0, 0}) = 1;  // empty causal prefix at i=0
    mask.at({1, 3}) = 1;
    check_case(2, 4, 2, 4, 4, 4, 3, true, mask, 0, 80U, "SDPA GQA causal+padding");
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

    // Re-run clean forward before backward comparison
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
}

}  // namespace

int main() {
    test_sdpa_errors_and_offset_validation();
    test_sdpa_causal_empty_prefix_and_all_padded();
    test_sdpa_strict_causality_and_padding_isolation();
    test_sdpa_dropout_determinism_and_eval();
    test_sdpa_finite_difference();
    test_mha_gqa_equivalence_rope_offset_and_cross_seeds();
    test_mha_finite_difference();
    return 0;
}
