#include "ai/attention.hpp"
#include "ai/module.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(!std::is_base_of_v<ai::Module, ai::BahdanauAttention>);
static_assert(!std::is_base_of_v<ai::Module, ai::LuongAttention>);
static_assert(!std::is_copy_constructible_v<ai::BahdanauAttention>);
static_assert(!std::is_copy_constructible_v<ai::LuongAttention>);

ai::Tensor make_random_tensor(const ai::TensorShape& shape,
                              std::uint32_t seed,
                              float scale = 0.6f) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(rng);
    }
    return t;
}

bool bitwise_equal(const ai::Tensor& a, const ai::Tensor& b) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const ai::Tensor ac = a.contiguous();
    const ai::Tensor bc = b.contiguous();
    for (std::size_t i = 0; i < ac.numel(); ++i) {
        const float va = ac.data()[i];
        const float vb = bc.data()[i];
        if (std::isnan(va) || std::isnan(vb) || va != vb) {
            return false;
        }
    }
    return true;
}

struct BahdanauWrapper final : ai::Module {
    ai::BahdanauAttention attn;
    BahdanauWrapper(Eigen::Index dq, Eigen::Index dk, Eigen::Index da, std::uint32_t seed)
        : attn(dq, dk, da, seed) {}
    ai::Tensor forward(const ai::Tensor&) override {
        throw std::logic_error("unused");
    }
    ai::Tensor backward(const ai::Tensor&) override {
        throw std::logic_error("unused");
    }
    std::vector<ai::Parameter*> parameters() override {
        return attn.parameters();
    }
    std::vector<ai::NamedParameter> named_parameters() override {
        return attn.named_parameters();
    }
};

template <typename AttnT>
void run_mask_isolation_property(AttnT& attn, Eigen::Index dq, Eigen::Index dk, Eigen::Index dv) {
    std::mt19937 rng(2026U);
    std::uniform_int_distribution<int> bit(0, 1);
    const std::vector<float> poisons{
        1e30f,
        -1e30f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };

    const std::size_t u_dq = static_cast<std::size_t>(dq);
    const std::size_t u_dk = static_cast<std::size_t>(dk);
    const std::size_t u_dv = static_cast<std::size_t>(dv);
    for (std::uint32_t trial = 0; trial < 20; ++trial) {
        const Eigen::Index B = 3;
        const Eigen::Index T = 5;
        const std::size_t u_b = static_cast<std::size_t>(B);
        const std::size_t u_t = static_cast<std::size_t>(T);
        const ai::Tensor q = make_random_tensor(ai::TensorShape({u_b, u_dq}), 100U + trial);
        const ai::Tensor k_clean =
            make_random_tensor(ai::TensorShape({u_b, u_t, u_dk}), 200U + trial);
        const ai::Tensor v_clean =
            make_random_tensor(ai::TensorShape({u_b, u_t, u_dv}), 300U + trial);
        const ai::Tensor g_ctx = make_random_tensor(ai::TensorShape({u_b, u_dv}), 400U + trial);
        const ai::Tensor g_w = make_random_tensor(ai::TensorShape({u_b, u_t}), 500U + trial);

        ai::IntTensor mask(ai::TensorShape({B, T}), 0);
        for (std::size_t b = 0; b < static_cast<std::size_t>(B); ++b) {
            if (b == 2 && trial % 4 == 0) {
                // Force an all-padded row on selected trials.
                for (std::size_t t = 0; t < static_cast<std::size_t>(T); ++t) {
                    mask.at({b, t}) = 1;
                }
            } else {
                for (std::size_t t = 0; t < static_cast<std::size_t>(T); ++t) {
                    mask.at({b, t}) = bit(rng);
                }
            }
        }

        ai::Tensor k_dirty = k_clean.clone();
        ai::Tensor v_dirty = v_clean.clone();
        for (std::size_t b = 0; b < static_cast<std::size_t>(B); ++b) {
            for (std::size_t t = 0; t < static_cast<std::size_t>(T); ++t) {
                if (mask.at({b, t}) == 1) {
                    const float poison = poisons[(trial + b + t) % poisons.size()];
                    for (std::size_t d = 0; d < static_cast<std::size_t>(dk); ++d) {
                        k_dirty.at({b, t, d}) = poison;
                    }
                    for (std::size_t d = 0; d < static_cast<std::size_t>(dv); ++d) {
                        v_dirty.at({b, t, d}) = poison;
                    }
                }
            }
        }

        attn.zero_grad();
        const ai::AttentionOutput out1 = attn.forward(q, k_clean, v_clean, mask);
        const ai::AttentionBackward bwd1 = attn.backward(g_ctx, g_w);
        std::vector<ai::Tensor> pg1;
        for (ai::Parameter* p : attn.parameters()) {
            pg1.push_back(p->grad.clone());
        }

        attn.zero_grad();
        const ai::AttentionOutput out2 = attn.forward(q, k_dirty, v_dirty, mask);
        const ai::AttentionBackward bwd2 = attn.backward(g_ctx, g_w);
        std::vector<ai::Tensor> pg2;
        for (ai::Parameter* p : attn.parameters()) {
            pg2.push_back(p->grad.clone());
        }

        AI_CHECK_MSG(bitwise_equal(out1.context, out2.context), "mask leaked into context");
        AI_CHECK_MSG(bitwise_equal(out1.weights, out2.weights), "mask leaked into weights");
        AI_CHECK_MSG(bitwise_equal(bwd1.grad_query, bwd2.grad_query),
                     "mask leaked into grad_query");
        for (std::size_t i = 0; i < pg1.size(); ++i) {
            AI_CHECK_MSG(bitwise_equal(pg1[i], pg2[i]), "mask leaked into param grad");
        }
        for (std::size_t b = 0; b < static_cast<std::size_t>(B); ++b) {
            for (std::size_t t = 0; t < static_cast<std::size_t>(T); ++t) {
                if (mask.at({b, t}) == 1) {
                    AI_CHECK_MSG(out2.weights.at({b, t}) == 0.0f, "pad weight must be strictly 0");
                    for (std::size_t d = 0; d < static_cast<std::size_t>(dk); ++d) {
                        AI_CHECK_MSG(bwd2.grad_keys.at({b, t, d}) == 0.0f,
                                     "pad grad_key must be 0");
                    }
                    for (std::size_t d = 0; d < static_cast<std::size_t>(dv); ++d) {
                        AI_CHECK_MSG(bwd2.grad_values.at({b, t, d}) == 0.0f,
                                     "pad grad_val must be 0");
                    }
                } else {
                    for (std::size_t d = 0; d < static_cast<std::size_t>(dk); ++d) {
                        AI_CHECK_MSG(bwd1.grad_keys.at({b, t, d}) == bwd2.grad_keys.at({b, t, d}),
                                     "valid grad_key changed under pad perturbation");
                    }
                    for (std::size_t d = 0; d < static_cast<std::size_t>(dv); ++d) {
                        AI_CHECK_MSG(
                            bwd1.grad_values.at({b, t, d}) == bwd2.grad_values.at({b, t, d}),
                            "valid grad_val changed under pad perturbation");
                    }
                }
            }
        }
    }
}

template <typename AttnT>
void check_attention_finite_diff(AttnT& attn,
                                 Eigen::Index dq,
                                 Eigen::Index dk,
                                 Eigen::Index dv,
                                 bool masked,
                                 const char* label) {
    const Eigen::Index B = 2;
    const Eigen::Index T = 4;
    const std::size_t u_b = static_cast<std::size_t>(B);
    const std::size_t u_t = static_cast<std::size_t>(T);
    const std::size_t u_dq = static_cast<std::size_t>(dq);
    const std::size_t u_dk = static_cast<std::size_t>(dk);
    const std::size_t u_dv = static_cast<std::size_t>(dv);
    ai::Tensor q = make_random_tensor(ai::TensorShape({u_b, u_dq}), 17U);
    ai::Tensor k = make_random_tensor(ai::TensorShape({u_b, u_t, u_dk}), 18U);
    ai::Tensor v = make_random_tensor(ai::TensorShape({u_b, u_t, u_dv}), 19U);
    const ai::Tensor g_ctx = make_random_tensor(ai::TensorShape({u_b, u_dv}), 20U, 0.8f);
    const ai::Tensor g_w = make_random_tensor(ai::TensorShape({u_b, u_t}), 21U, 0.8f);
    std::optional<ai::IntTensor> mask = std::nullopt;
    if (masked) {
        mask = ai::IntTensor(ai::TensorShape({B, T}), {0, 0, 1, 1, 0, 1, 0, 0});
    }

    attn.zero_grad();
    static_cast<void>(attn.forward(q, k, v, mask));
    const ai::AttentionBackward grads = attn.backward(g_ctx, g_w);
    std::vector<ai::Tensor> pgrads;
    for (ai::Parameter* p : attn.parameters()) {
        pgrads.push_back(p->grad.clone());
    }

    auto eval_loss = [&] {
        ai::NoGradGuard g;
        const ai::AttentionOutput o = attn.forward(q, k, v, mask);
        return ai::test::weighted_loss(o.context, g_ctx) + ai::test::weighted_loss(o.weights, g_w);
    };

    ai::test::check_finite_diff(q, grads.grad_query, eval_loss, 1e-3f, 2e-3f, 3e-3f, label);
    ai::test::check_finite_diff(k, grads.grad_keys, eval_loss, 1e-3f, 2e-3f, 3e-3f, label);
    ai::test::check_finite_diff(v, grads.grad_values, eval_loss, 1e-3f, 2e-3f, 3e-3f, label);
    for (std::size_t i = 0; i < attn.parameters().size(); ++i) {
        ai::test::check_finite_diff(
            attn.parameters()[i]->data, pgrads[i], eval_loss, 1e-3f, 2e-3f, 3e-3f, label);
    }
}

template <typename AttnT>
void run_scratch_reuse_and_no_grad_check(AttnT& attn,
                                         Eigen::Index dq,
                                         Eigen::Index dk,
                                         Eigen::Index dv) {
    const std::vector<float> poisons{
        1e30f,
        -1e30f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    const std::vector<std::size_t> seq_lengths{7, 3, 11, 1, 5};
    const std::size_t u_b = 2;
    const std::size_t u_dq = static_cast<std::size_t>(dq);
    const std::size_t u_dk = static_cast<std::size_t>(dk);
    const std::size_t u_dv = static_cast<std::size_t>(dv);

    for (std::size_t idx = 0; idx < seq_lengths.size(); ++idx) {
        const std::size_t T = seq_lengths[idx];
        const std::uint32_t seed_base = 700U + static_cast<std::uint32_t>(idx * 13U);
        const ai::Tensor q = make_random_tensor(ai::TensorShape({u_b, u_dq}), seed_base);
        const ai::Tensor k_clean =
            make_random_tensor(ai::TensorShape({u_b, T, u_dk}), seed_base + 1U);
        const ai::Tensor v_clean =
            make_random_tensor(ai::TensorShape({u_b, T, u_dv}), seed_base + 2U);
        const ai::Tensor g_ctx = make_random_tensor(ai::TensorShape({u_b, u_dv}), seed_base + 3U);
        const ai::Tensor g_w = make_random_tensor(ai::TensorShape({u_b, T}), seed_base + 4U);

        ai::IntTensor mask(ai::TensorShape({u_b, T}), 0);
        for (std::size_t b = 0; b < u_b; ++b) {
            for (std::size_t t = 0; t < T; ++t) {
                if ((b == 1 && T > 1 && t + 1 == T) || (T >= 3 && (t + b) % 3 == 2)) {
                    mask.at({b, t}) = 1;
                }
            }
        }

        ai::Tensor k_dirty = k_clean.clone();
        ai::Tensor v_dirty = v_clean.clone();
        for (std::size_t b = 0; b < u_b; ++b) {
            for (std::size_t t = 0; t < T; ++t) {
                if (mask.at({b, t}) == 1) {
                    const float poison = poisons[(idx + b + t) % poisons.size()];
                    for (std::size_t d = 0; d < u_dk; ++d) {
                        k_dirty.at({b, t, d}) = poison;
                    }
                    for (std::size_t d = 0; d < u_dv; ++d) {
                        v_dirty.at({b, t, d}) = poison;
                    }
                }
            }
        }

        attn.zero_grad();
        const ai::AttentionOutput ref = attn.forward(q, k_clean, v_clean, mask);
        const ai::AttentionBackward ref_bwd = attn.backward(g_ctx, g_w);
        std::vector<ai::Tensor> ref_pg;
        for (ai::Parameter* p : attn.parameters()) {
            ref_pg.push_back(p->grad.clone());
        }

        ai::AttentionOutput no_grad_out;
        {
            ai::NoGradGuard g;
            no_grad_out = attn.forward(q, k_dirty, v_dirty, mask);
        }
        AI_CHECK_MSG(bitwise_equal(ref.context, no_grad_out.context),
                     "NoGradGuard context diverged across scratch reuse");
        AI_CHECK_MSG(bitwise_equal(ref.weights, no_grad_out.weights),
                     "NoGradGuard weights diverged across scratch reuse");

        attn.zero_grad();
        const ai::AttentionOutput dirty = attn.forward(q, k_dirty, v_dirty, mask);
        const ai::AttentionBackward dirty_bwd = attn.backward(g_ctx, g_w);
        AI_CHECK_MSG(bitwise_equal(ref.context, dirty.context),
                     "scratch reuse leaked pad poison into context");
        AI_CHECK_MSG(bitwise_equal(ref.weights, dirty.weights),
                     "scratch reuse leaked pad poison into weights");
        AI_CHECK_MSG(bitwise_equal(ref_bwd.grad_query, dirty_bwd.grad_query),
                     "scratch reuse leaked pad poison into grad_query");
        for (std::size_t i = 0; i < ref_pg.size(); ++i) {
            AI_CHECK_MSG(bitwise_equal(ref_pg[i], attn.parameters()[i]->grad),
                         "scratch reuse leaked pad poison into param grad");
        }
    }
}

void test_basics_errors_and_checkpoint() {
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::LuongAttention bad(3, 4, ai::LuongScore::Dot); },
        "Dot attention with mismatched dims must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::BahdanauAttention bad(0, 4, 3, 1U); },
                                                   "Bahdanau query_dim == 0 must throw");

    ai::LuongAttention dot(4, 4, ai::LuongScore::Dot);
    AI_CHECK(dot.parameters().empty() && dot.named_parameters().empty());
    AI_CHECK(dot.w_a().empty());
    dot.zero_grad();

    ai::LuongAttention gen(3, 4, ai::LuongScore::General, 7U);
    AI_CHECK(gen.parameters().size() == 1 && gen.named_parameters()[0].first == "w_a");

    ai::BahdanauAttention bah(3, 4, 5, 11U);
    AI_CHECK(bah.parameters().size() == 3);
    AI_CHECK(bah.named_parameters()[0].first == "w_q");
    AI_CHECK(bah.named_parameters()[1].first == "w_k");
    AI_CHECK(bah.named_parameters()[2].first == "v");

    // All-padded single row returns strictly zero weights and context.
    const ai::Tensor q = make_random_tensor(ai::TensorShape({1, 3}), 1U);
    const ai::Tensor k = make_random_tensor(ai::TensorShape({1, 3, 4}), 2U);
    const ai::Tensor v = make_random_tensor(ai::TensorShape({1, 3, 2}), 3U);
    const ai::IntTensor all_pad(ai::TensorShape({1, 3}), {1, 1, 1});
    const ai::AttentionOutput out = bah.forward(q, k, v, all_pad);
    for (std::size_t t = 0; t < 3; ++t) {
        AI_CHECK(out.weights.at({0, t}) == 0.0f);
    }
    for (std::size_t d = 0; d < 2; ++d) {
        AI_CHECK(out.context.at({0, d}) == 0.0f);
    }

    // Invalid mask value throws.
    const ai::IntTensor bad_mask(ai::TensorShape({1, 3}), {0, 2, 0});
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(bah.forward(q, k, v, bad_mask)); },
        "mask value outside {0, 1} must throw");

    // NoGradGuard check.
    {
        ai::NoGradGuard g;
        static_cast<void>(gen.forward(q, k, v));
    }
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(gen.backward(ai::Tensor(ai::TensorShape({1, 2}), 1.0f))); },
        "backward after NoGradGuard must throw");

    // Checkpoint round-trip.
    BahdanauWrapper w1(3, 4, 5, 19U);
    BahdanauWrapper w2(3, 4, 5, 29U);
    ai::test::TempDirGuard tmp("attn_ckpt");
    const std::filesystem::path ckpt = tmp.file("attn.aicp");
    ai::io::save_checkpoint(ckpt, w1);
    ai::io::load_checkpoint(ckpt, w2);
    AI_CHECK(ai::test::tensors_approx_equal(w1.attn.w_q().data, w2.attn.w_q().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(w1.attn.v().data, w2.attn.v().data, 0.0f, 0.0f));
}

}  // namespace

int main() {
    test_basics_errors_and_checkpoint();

    ai::BahdanauAttention bah(3, 4, 5, 101U);
    ai::LuongAttention dot(4, 4, ai::LuongScore::Dot);
    ai::LuongAttention gen(3, 4, ai::LuongScore::General, 102U);

    run_mask_isolation_property(bah, 3, 4, 2);
    run_mask_isolation_property(dot, 4, 4, 2);
    run_mask_isolation_property(gen, 3, 4, 2);

    run_scratch_reuse_and_no_grad_check(bah, 3, 4, 2);
    run_scratch_reuse_and_no_grad_check(dot, 4, 4, 2);
    run_scratch_reuse_and_no_grad_check(gen, 3, 4, 2);

    check_attention_finite_diff(bah, 3, 4, 2, false, "Bahdanau unmasked");
    check_attention_finite_diff(bah, 3, 4, 2, true, "Bahdanau masked");
    check_attention_finite_diff(dot, 4, 4, 2, false, "Luong Dot unmasked");
    check_attention_finite_diff(dot, 4, 4, 2, true, "Luong Dot masked");
    check_attention_finite_diff(gen, 3, 4, 2, false, "Luong General unmasked");
    check_attention_finite_diff(gen, 3, 4, 2, true, "Luong General masked");
    return 0;
}
