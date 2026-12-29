#include "ai/serialization.hpp"
#include "ai/tensor.hpp"
#include "ai/transformer.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

ai::Tensor make_random_tensor(const ai::TensorShape& shape, std::uint32_t seed) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dist(rng);
    }
    return t;
}

bool has_prefix(const std::vector<ai::NamedParameter>& named, const std::string& prefix) {
    for (const auto& [name, ptr] : named) {
        static_cast<void>(ptr);
        if (name.starts_with(prefix)) {
            return true;
        }
    }
    return false;
}

void test_ffn_and_swiglu_finite_diff() {
    // FeedForward (Exact and Tanh, with bias and without bias)
    for (ai::GeluApproximation approx :
         {ai::GeluApproximation::Exact, ai::GeluApproximation::Tanh}) {
        for (bool use_bias : {true, false}) {
            ai::FeedForward ffn(6, 12, 101U, 0.0f, use_bias, approx);
            AI_CHECK(ffn.has_bias() == use_bias);
            ai::Tensor x = make_random_tensor({2, 3, 6}, 102U);
            const ai::Tensor w = make_random_tensor({2, 3, 6}, 103U);
            ffn.zero_grad();
            static_cast<void>(ffn.forward(x));
            const ai::Tensor dx = ffn.backward(w);
            const auto named = ffn.named_parameters();
            AI_CHECK(named.size() == (use_bias ? std::size_t{4} : std::size_t{2}));
            std::vector<ai::Tensor> param_grads;
            for (const auto& [n, p] : named) {
                static_cast<void>(n);
                param_grads.push_back(p->grad.clone());
            }
            auto eval_loss = [&]() {
                ai::NoGradGuard guard;
                return ai::test::weighted_loss(ffn.forward(x), w);
            };
            ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 2e-3f, 3e-3f, "FeedForward dX");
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

    // SwiGLU default use_bias must be false
    ai::SwiGLU swiglu_default(6, 10, 200U);
    AI_CHECK(!swiglu_default.has_bias());
    AI_CHECK(swiglu_default.named_parameters().size() == 3);

    // SwiGLU: distinct sibling seeds (fc_gate vs fc_up) and finite-diff
    ai::SwiGLU swiglu(6, 10, 201U, 0.0f, true);
    const auto named = swiglu.named_parameters();
    AI_CHECK(has_prefix(named, "fc_gate."));
    AI_CHECK(has_prefix(named, "fc_up."));
    AI_CHECK(has_prefix(named, "fc_down."));
    AI_CHECK(!ai::test::tensors_approx_equal(
        named[0].second->data, named[2].second->data, 1e-6f, 0.0f));  // fc_gate.w != fc_up.w

    ai::Tensor x = make_random_tensor({2, 3, 6}, 202U);
    const ai::Tensor w = make_random_tensor({2, 3, 6}, 203U);
    swiglu.zero_grad();
    static_cast<void>(swiglu.forward(x));
    const ai::Tensor dx = swiglu.backward(w);
    std::vector<ai::Tensor> param_grads;
    for (const auto& [n, p] : named) {
        static_cast<void>(n);
        param_grads.push_back(p->grad.clone());
    }
    auto eval_loss = [&]() {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(swiglu.forward(x), w);
    };
    ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 2e-3f, 3e-3f, "SwiGLU dX");
    for (std::size_t i = 0; i < named.size(); ++i) {
        ai::test::check_finite_diff(named[i].second->data,
                                    param_grads[i],
                                    eval_loss,
                                    1e-3f,
                                    2e-3f,
                                    3e-3f,
                                    named[i].first.c_str());
    }

    // SwiGLU no-bias finite-diff, non-contiguous input, repeated backward, NoGradGuard,
    // atomic parameter validation, and clear_cache().
    {
        ai::SwiGLU sg_nb(6, 10, 211U, 0.0f, false);
        ai::Tensor x_nb = make_random_tensor({2, 3, 6}, 212U);
        const ai::Tensor w_nb = make_random_tensor({2, 3, 6}, 213U);
        sg_nb.zero_grad();
        const ai::Tensor y_nb = sg_nb.forward(x_nb);
        const ai::Tensor dx_nb = sg_nb.backward(w_nb);
        const auto named_nb = sg_nb.named_parameters();
        AI_CHECK(named_nb.size() == 3);
        std::vector<ai::Tensor> grads_nb;
        for (const auto& [n, p] : named_nb) {
            static_cast<void>(n);
            grads_nb.push_back(p->grad.clone());
        }
        auto eval_nb = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(sg_nb.forward(x_nb), w_nb);
        };
        ai::test::check_finite_diff(x_nb, dx_nb, eval_nb, 1e-3f, 2e-3f, 3e-3f, "SwiGLU no-bias dX");
        for (std::size_t i = 0; i < named_nb.size(); ++i) {
            ai::test::check_finite_diff(named_nb[i].second->data,
                                        grads_nb[i],
                                        eval_nb,
                                        1e-3f,
                                        2e-3f,
                                        3e-3f,
                                        named_nb[i].first.c_str());
        }

        // Repeated backward accumulates cleanly (proves caches are not mutated in backward).
        const ai::Tensor dx_nb2 = sg_nb.backward(w_nb);
        AI_CHECK(ai::test::tensors_approx_equal(dx_nb, dx_nb2, 0.0f, 0.0f));
        for (std::size_t i = 0; i < named_nb.size(); ++i) {
            ai::Tensor expected = grads_nb[i].clone();
            const Eigen::Index n = static_cast<Eigen::Index>(expected.numel());
            Eigen::Map<Eigen::ArrayXf>(expected.data(), n) *= 2.0f;
            AI_CHECK(
                ai::test::tensors_approx_equal(named_nb[i].second->grad, expected, 1e-6f, 1e-6f));
        }

        // Non-contiguous input matches contiguous output and gradient.
        const ai::Tensor x_raw = make_random_tensor({2, 6, 3}, 214U);
        const ai::Tensor x_view = x_raw.permute({0, 2, 1});
        AI_CHECK(!x_view.is_contiguous());
        sg_nb.zero_grad();
        const ai::Tensor y_view = sg_nb.forward(x_view);
        const ai::Tensor dx_view = sg_nb.backward(w_nb);
        sg_nb.zero_grad();
        const ai::Tensor y_contig = sg_nb.forward(x_view.contiguous());
        const ai::Tensor dx_contig = sg_nb.backward(w_nb);
        AI_CHECK(ai::test::tensors_approx_equal(y_view, y_contig, 0.0f, 0.0f));
        AI_CHECK(ai::test::tensors_approx_equal(dx_view, dx_contig, 0.0f, 0.0f));

        // NoGradGuard does not populate cache on a fresh SwiGLU and does not clobber existing cache.
        ai::SwiGLU sg_fresh(6, 10, 215U, 0.0f, false);
        {
            ai::NoGradGuard guard;
            const ai::Tensor y_ng = sg_fresh.forward(x_nb);
            AI_CHECK(ai::test::tensors_approx_equal(
                y_ng,
                [&]() {
                    sg_fresh.zero_grad();
                    ai::NoGradGuard inner;
                    return sg_fresh.forward(x_nb);
                }(),
                0.0f,
                0.0f));
        }
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(sg_fresh.backward(w_nb)); },
            "SwiGLU backward after NoGradGuard must throw");

        // NoGradGuard preserves active cache on sg_nb.
        const ai::Tensor x_other = make_random_tensor({2, 3, 6}, 216U);
        {
            ai::NoGradGuard guard;
            static_cast<void>(sg_nb.forward(x_other));
        }
        const ai::Tensor dx_preserved = sg_nb.backward(w_nb);
        AI_CHECK(ai::test::tensors_approx_equal(dx_preserved, dx_contig, 0.0f, 0.0f));

        // clear_cache() invalidates backward, is idempotent, and preserves weights & mode.
        const ai::Tensor w0_before = sg_nb.named_parameters()[0].second->data.clone();
        sg_nb.set_training(false);
        sg_nb.clear_cache();
        sg_nb.clear_cache();
        AI_CHECK(!sg_nb.is_training());
        AI_CHECK(ai::test::tensors_approx_equal(
            sg_nb.named_parameters()[0].second->data, w0_before, 0.0f, 0.0f));
        ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(sg_nb.backward(w_nb)); },
                                                  "SwiGLU backward after clear_cache() must throw");

        // FeedForward::clear_cache() invalidates backward, is idempotent, preserves weights & mode,
        // and allows a subsequent forward()/backward() cycle cleanly.
        ai::FeedForward ff_cc(6, 12, 219U, 0.0f, true, ai::GeluApproximation::Exact);
        ff_cc.zero_grad();
        const ai::Tensor ff_y_before = ff_cc.forward(x_nb);
        const ai::Tensor ff_dx_before = ff_cc.backward(w_nb);
        const ai::Tensor ff_w0_before = ff_cc.named_parameters()[0].second->data.clone();
        ff_cc.set_training(false);
        ff_cc.clear_cache();
        ff_cc.clear_cache();
        AI_CHECK(!ff_cc.is_training());
        AI_CHECK(ai::test::tensors_approx_equal(
            ff_cc.named_parameters()[0].second->data, ff_w0_before, 0.0f, 0.0f));
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(ff_cc.backward(w_nb)); },
            "FeedForward backward after clear_cache() must throw");
        ff_cc.zero_grad();
        const ai::Tensor ff_y_after = ff_cc.forward(x_nb);
        const ai::Tensor ff_dx_after = ff_cc.backward(w_nb);
        AI_CHECK(ai::test::tensors_approx_equal(ff_y_after, ff_y_before, 0.0f, 0.0f));
        AI_CHECK(ai::test::tensors_approx_equal(ff_dx_after, ff_dx_before, 0.0f, 0.0f));

        // Canonical lowercase string formatters for NormType and FFNType.
        AI_CHECK(ai::to_string(ai::NormType::LayerNorm) == "layernorm");
        AI_CHECK(ai::to_string(ai::NormType::RMSNorm) == "rmsnorm");
        AI_CHECK(ai::to_string(static_cast<ai::NormType>(99)) == "unknown");
        AI_CHECK(ai::to_string(ai::FFNType::GELU) == "gelu");
        AI_CHECK(ai::to_string(ai::FFNType::SwiGLU) == "swiglu");
        AI_CHECK(ai::to_string(static_cast<ai::FFNType>(99)) == "unknown");

        // Dropout path: eval mode matches zero-dropout deterministically; train mode runs cleanly.
        ai::SwiGLU sg_drop(6, 10, 217U, 0.4f, true);
        sg_drop.set_training(true);
        sg_drop.zero_grad();
        const ai::Tensor y_drop = sg_drop.forward(x_nb);
        const ai::Tensor dx_drop = sg_drop.backward(w_nb);
        AI_CHECK(y_drop.shape() == x_nb.shape());
        AI_CHECK(dx_drop.shape() == x_nb.shape());
        sg_drop.set_training(false);
        const ai::Tensor y_drop_eval1 = sg_drop.forward(x_nb);
        const ai::Tensor y_drop_eval2 = sg_drop.forward(x_nb);
        AI_CHECK(ai::test::tensors_approx_equal(y_drop_eval1, y_drop_eval2, 0.0f, 0.0f));

        // Atomic validation failure before mutating any gradient.
        ai::SwiGLU sg_atom(6, 10, 218U, 0.0f, true);
        sg_atom.zero_grad();
        static_cast<void>(sg_atom.forward(x_nb));
        auto atom_params = sg_atom.named_parameters();
        const ai::Tensor gate_grad_before = atom_params[0].second->grad.clone();
        atom_params[4].second->grad =
            ai::Tensor(ai::TensorShape({2, 2}));  // corrupt fc_down.w grad
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(sg_atom.backward(w_nb)); },
            "SwiGLU backward with corrupted fc_down grad must throw");
        AI_CHECK(ai::test::tensors_approx_equal(
            atom_params[0].second->grad, gate_grad_before, 0.0f, 0.0f));
        static_cast<void>(y_nb);
    }
}

void test_encoder_block_and_training_propagation() {
    ai::test::expect_throws<std::invalid_argument>(
        [] {
            ai::TransformerEncoderBlock bad(ai::TransformerBlockConfig{
                .d_model = 8,
                .n_heads = 2,
                .d_ff = 16,
                .has_cross_attention = true,
                .seed = 1U,
            });
        },
        "Encoder block must reject has_cross_attention");

    // Verify set_training(false) propagates into standalone MultiHeadAttention -> attn_dropout
    ai::TransformerBlockConfig drop_cfg{
        .d_model = 8,
        .n_heads = 2,
        .d_ff = 16,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .attn_dropout = 0.5f,
        .ffn_dropout = 0.0f,
        .resid_dropout = 0.0f,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .seed = 301U,
    };
    ai::TransformerBlockConfig zero_cfg = drop_cfg;
    zero_cfg.attn_dropout = 0.0f;

    ai::TransformerEncoderBlock enc_drop(drop_cfg);
    ai::TransformerEncoderBlock enc_zero(zero_cfg);
    const ai::Tensor x = make_random_tensor({2, 4, 8}, 302U);

    // Copy parameters so both blocks have identical weights
    auto p_dst = enc_zero.parameters();
    auto p_src = enc_drop.parameters();
    AI_CHECK(p_dst.size() == p_src.size());
    for (std::size_t i = 0; i < p_dst.size(); ++i) {
        p_dst[i]->data.copy_from(p_src[i]->data);
    }

    enc_drop.set_training(false);
    enc_zero.set_training(false);
    const ai::Tensor y_eval1 = enc_drop.forward(x);
    const ai::Tensor y_eval2 = enc_drop.forward(x);
    const ai::Tensor y_zero = enc_zero.forward(x);
    AI_CHECK(ai::test::tensors_approx_equal(y_eval1, y_eval2, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(y_eval1, y_zero, 0.0f, 0.0f));

    // Finite-diff on LayerNorm + GELU encoder block
    ai::TransformerEncoderBlock enc_fd(ai::TransformerBlockConfig{
        .d_model = 8,
        .n_heads = 2,
        .d_ff = 12,
        .norm_type = ai::NormType::LayerNorm,
        .ffn_type = ai::FFNType::GELU,
        .use_bias = true,
        .seed = 310U,
    });
    ai::Tensor x_fd = make_random_tensor({2, 3, 8}, 311U);
    const ai::Tensor w_fd = make_random_tensor({2, 3, 8}, 312U);
    enc_fd.zero_grad();
    static_cast<void>(enc_fd.forward(x_fd));
    const ai::Tensor dx_fd = enc_fd.backward(w_fd);
    auto eval_loss = [&]() {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(enc_fd.forward(x_fd), w_fd);
    };
    ai::test::check_directional_finite_diff(
        x_fd, dx_fd, eval_loss, 313U, 4, 1e-3f, 2e-3f, 4e-3f, "EncoderBlock dX");
    const auto named = enc_fd.named_parameters();
    for (const auto& [name, param] : named) {
        const ai::Tensor pg = param->grad.clone();
        ai::test::check_directional_finite_diff(
            param->data, pg, eval_loss, 314U, 3, 1e-3f, 2e-3f, 4e-3f, name.c_str());
    }
}

void test_encoder_block_rms_swiglu_gqa_rope_mask_and_no_grad() {
    const ai::TransformerBlockConfig cfg{
        .d_model = 8,
        .n_heads = 4,
        .n_kv_heads = 2,
        .d_ff = 12,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .norm_eps = 1e-5f,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .seed = 320U,
    };
    ai::TransformerEncoderBlock enc(cfg);
    AI_CHECK(enc.norm_type() == ai::NormType::RMSNorm);
    AI_CHECK(enc.ffn_type() == ai::FFNType::SwiGLU);
    AI_CHECK(enc.n_kv_heads() == 2);
    AI_CHECK(enc.has_rope());

    ai::Tensor x = make_random_tensor({2, 3, 8}, 321U);
    const ai::Tensor w = make_random_tensor({2, 3, 8}, 322U);
    ai::IntTensor mask(ai::TensorShape({2, 3}), 0);
    mask.at({0, 2}) = 1;
    mask.at({1, 0}) = 1;
    constexpr std::size_t kOffset = 4;

    enc.zero_grad();
    const ai::Tensor y = enc.forward(x, mask, kOffset);
    AI_CHECK(y.shape() == x.shape());
    const ai::Tensor dx = enc.backward(w);
    auto eval_loss = [&]() {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(enc.forward(x, mask, kOffset), w);
    };
    ai::test::check_directional_finite_diff(
        x, dx, eval_loss, 323U, 4, 1e-3f, 2e-3f, 4e-3f, "EncoderRMS-SwiGLU-GQA-RoPE dX");
    for (const auto& [name, param] : enc.named_parameters()) {
        AI_CHECK(!name.ends_with(".bias"));
        const ai::Tensor pg = param->grad.clone();
        ai::test::check_directional_finite_diff(
            param->data, pg, eval_loss, 324U, 3, 1e-3f, 2e-3f, 4e-3f, name.c_str());
    }

    // NoGradGuard on a fresh EncoderBlock must leave backward cache empty.
    ai::TransformerEncoderBlock fresh(cfg);
    {
        ai::NoGradGuard guard;
        static_cast<void>(fresh.forward(x, mask, kOffset));
    }
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(fresh.backward(w)); },
                                              "EncoderBlock backward after NoGradGuard must throw");
}

void test_decoder_only_causality_grad_and_checkpoint() {
    ai::TransformerBlockConfig cfg{
        .d_model = 8,
        .n_heads = 4,
        .n_kv_heads = 2,
        .d_ff = 12,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .norm_eps = 1e-5f,
        .attn_dropout = 0.0f,
        .ffn_dropout = 0.0f,
        .resid_dropout = 0.0f,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .has_cross_attention = false,
        .seed = 401U,
    };
    ai::TransformerDecoderBlock dec(cfg);
    AI_CHECK(!dec.has_cross_attention());
    AI_CHECK(!has_prefix(dec.named_parameters(), "cross_attn."));
    AI_CHECK(!has_prefix(dec.named_parameters(), "cross_norm."));

    // Reject cross-attention API on decoder-only block
    const ai::Tensor x = make_random_tensor({2, 4, 8}, 402U);
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(dec.forward_cross(x, x)); },
                                              "forward_cross on decoder-only must throw");

    // Strict causality property through full decoder block (with RoPE offset > 0)
    const std::size_t cut = 1;
    ai::Tensor x_mut = x.clone();
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = cut + 1; t < 4; ++t) {
            for (std::size_t d = 0; d < 8; ++d) {
                x_mut.at({b, t, d}) = 50.0f;
            }
        }
    }
    ai::Tensor dy(ai::TensorShape({2, 4, 8}), 0.0f);
    const ai::Tensor dy_pref = make_random_tensor({2, cut + 1, 8}, 403U);
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t <= cut; ++t) {
            for (std::size_t d = 0; d < 8; ++d) {
                dy.at({b, t, d}) = dy_pref.at({b, t, d});
            }
        }
    }

    dec.zero_grad();
    const ai::Tensor y1 = dec.forward(x, std::nullopt, 5);
    const ai::Tensor dx1 = dec.backward(dy);
    dec.zero_grad();
    const ai::Tensor y2 = dec.forward(x_mut, std::nullopt, 5);
    const ai::Tensor dx2 = dec.backward(dy);

    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t <= cut; ++t) {
            for (std::size_t d = 0; d < 8; ++d) {
                AI_CHECK(y1.at({b, t, d}) == y2.at({b, t, d}));
                AI_CHECK(dx1.at({b, t, d}) == dx2.at({b, t, d}));
            }
        }
    }

    // Finite-difference check on decoder-only block
    {
        ai::Tensor x_fd = make_random_tensor({2, 3, 8}, 404U);
        const ai::Tensor w_fd = make_random_tensor({2, 3, 8}, 405U);
        dec.zero_grad();
        static_cast<void>(dec.forward(x_fd, std::nullopt, 3));
        const ai::Tensor dx_fd = dec.backward(w_fd);
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(dec.forward(x_fd, std::nullopt, 3), w_fd);
        };
        ai::test::check_directional_finite_diff(
            x_fd, dx_fd, eval_loss, 406U, 4, 1e-3f, 2e-3f, 4e-3f, "DecoderOnly dX");
        const auto named = dec.named_parameters();
        for (const auto& [name, param] : named) {
            const ai::Tensor pg = param->grad.clone();
            ai::test::check_directional_finite_diff(
                param->data, pg, eval_loss, 407U, 3, 1e-3f, 2e-3f, 4e-3f, name.c_str());
        }
    }

    // NoGradGuard on a fresh decoder-only block must throw std::logic_error on backward().
    {
        ai::TransformerDecoderBlock fresh_dec(cfg);
        {
            ai::NoGradGuard guard;
            static_cast<void>(fresh_dec.forward(x, std::nullopt, 2));
        }
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(fresh_dec.backward(dy)); },
            "DecoderOnly backward after NoGradGuard must throw");
    }

    // AICP checkpoint round-trip
    ai::test::TempDirGuard tmp("transformer_ckpt");
    const auto ckpt_path = tmp.file("decoder.aicp");
    dec.set_training(false);
    const ai::Tensor ref_out = dec.forward(x);
    ai::io::save_checkpoint(ckpt_path, dec);

    ai::TransformerBlockConfig cfg_other = cfg;
    cfg_other.seed = 999U;
    ai::TransformerDecoderBlock reloaded(cfg_other);
    ai::io::load_checkpoint(ckpt_path, reloaded);
    reloaded.set_training(false);
    const ai::Tensor rel_out = reloaded.forward(x);
    AI_CHECK(ai::test::tensors_approx_equal(ref_out, rel_out, 0.0f, 0.0f));
}

void test_decoder_cross_attention_and_training_propagation() {
    ai::TransformerBlockConfig cfg{
        .d_model = 8,
        .n_heads = 4,
        .n_kv_heads = 2,
        .d_ff = 12,
        .norm_type = ai::NormType::LayerNorm,
        .ffn_type = ai::FFNType::GELU,
        .attn_dropout = 0.5f,
        .use_bias = true,
        .has_cross_attention = true,
        .seed = 501U,
    };
    ai::TransformerDecoderBlock dec_drop(cfg);
    AI_CHECK(dec_drop.has_cross_attention());
    AI_CHECK(has_prefix(dec_drop.named_parameters(), "cross_attn."));
    AI_CHECK(has_prefix(dec_drop.named_parameters(), "cross_norm."));

    const ai::Tensor x = make_random_tensor({2, 3, 8}, 502U);
    const ai::Tensor mem = make_random_tensor({2, 4, 8}, 503U);
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(dec_drop.forward(x)); },
                                              "decoder-only forward on cross block must throw");

    // Eval propagation disables dropout in both self_attn and cross_attn
    ai::TransformerBlockConfig zero_cfg = cfg;
    zero_cfg.attn_dropout = 0.0f;
    ai::TransformerDecoderBlock dec_zero(zero_cfg);
    auto pd = dec_zero.parameters();
    auto ps = dec_drop.parameters();
    for (std::size_t i = 0; i < pd.size(); ++i) {
        pd[i]->data.copy_from(ps[i]->data);
    }
    dec_drop.set_training(false);
    dec_zero.set_training(false);
    AI_CHECK(ai::test::tensors_approx_equal(
        dec_drop.forward_cross(x, mem), dec_zero.forward_cross(x, mem), 0.0f, 0.0f));

    // Finite-difference check on cross-attention decoder block
    ai::Tensor x_fd = make_random_tensor({2, 2, 8}, 504U);
    ai::Tensor mem_fd = make_random_tensor({2, 3, 8}, 505U);
    const ai::Tensor w_fd = make_random_tensor({2, 2, 8}, 506U);
    dec_zero.zero_grad();
    static_cast<void>(dec_zero.forward_cross(x_fd, mem_fd));
    const auto grads = dec_zero.backward_cross(w_fd);
    auto eval_loss = [&]() {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(dec_zero.forward_cross(x_fd, mem_fd), w_fd);
    };
    ai::test::check_directional_finite_diff(
        x_fd, grads.grad_input, eval_loss, 507U, 4, 1e-3f, 2e-3f, 4e-3f, "DecoderCross dX");
    ai::test::check_directional_finite_diff(
        mem_fd, grads.grad_memory, eval_loss, 508U, 4, 1e-3f, 2e-3f, 4e-3f, "DecoderCross dMem");
    for (const auto& [name, param] : dec_zero.named_parameters()) {
        const ai::Tensor pg = param->grad.clone();
        ai::test::check_directional_finite_diff(
            param->data, pg, eval_loss, 509U, 3, 1e-3f, 2e-3f, 4e-3f, name.c_str());
    }
}

void test_decoder_cross_rms_swiglu_masks_rope_nobias_and_no_grad() {
    const ai::TransformerBlockConfig cfg{
        .d_model = 8,
        .n_heads = 4,
        .n_kv_heads = 2,
        .d_ff = 12,
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .norm_eps = 1e-5f,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = 16,
        .has_cross_attention = true,
        .seed = 520U,
    };
    ai::TransformerDecoderBlock dec(cfg);
    AI_CHECK(dec.has_cross_attention());
    AI_CHECK(dec.has_rope());
    AI_CHECK(dec.norm_type() == ai::NormType::RMSNorm);
    AI_CHECK(dec.ffn_type() == ai::FFNType::SwiGLU);
    AI_CHECK(dec.n_kv_heads() == 2);

    ai::Tensor x = make_random_tensor({2, 3, 8}, 521U);
    ai::Tensor mem = make_random_tensor({2, 4, 8}, 522U);
    const ai::Tensor w = make_random_tensor({2, 3, 8}, 523U);
    ai::IntTensor self_mask(ai::TensorShape({2, 3}), 0);
    self_mask.at({0, 0}) = 1;  // empty causal prefix at i=0
    ai::IntTensor mem_mask(ai::TensorShape({2, 4}), 0);
    mem_mask.at({1, 3}) = 1;
    constexpr std::size_t kOffset = 3;

    dec.zero_grad();
    const ai::Tensor y = dec.forward_cross(x, mem, self_mask, mem_mask, kOffset);
    AI_CHECK(y.shape() == x.shape());
    const auto grads = dec.backward_cross(w);
    auto eval_loss = [&]() {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(dec.forward_cross(x, mem, self_mask, mem_mask, kOffset), w);
    };
    ai::test::check_directional_finite_diff(
        x, grads.grad_input, eval_loss, 524U, 4, 1e-3f, 2e-3f, 4e-3f, "DecoderCrossRMS dX");
    ai::test::check_directional_finite_diff(
        mem, grads.grad_memory, eval_loss, 525U, 4, 1e-3f, 2e-3f, 4e-3f, "DecoderCrossRMS dMem");
    for (const auto& [name, param] : dec.named_parameters()) {
        AI_CHECK(!name.ends_with(".bias"));
        const ai::Tensor pg = param->grad.clone();
        ai::test::check_directional_finite_diff(
            param->data, pg, eval_loss, 526U, 3, 1e-3f, 2e-3f, 4e-3f, name.c_str());
    }

    // NoGradGuard on a fresh cross-attention decoder block must throw std::logic_error.
    ai::TransformerDecoderBlock fresh_cross(cfg);
    {
        ai::NoGradGuard guard;
        static_cast<void>(fresh_cross.forward_cross(x, mem, self_mask, mem_mask, kOffset));
    }
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(fresh_cross.backward_cross(w)); },
        "DecoderCross backward_cross after NoGradGuard must throw");
}

}  // namespace

int main() {
    test_ffn_and_swiglu_finite_diff();
    test_encoder_block_and_training_propagation();
    test_encoder_block_rms_swiglu_gqa_rope_mask_and_no_grad();
    test_decoder_only_causality_grad_and_checkpoint();
    test_decoder_cross_attention_and_training_propagation();
    test_decoder_cross_rms_swiglu_masks_rope_nobias_and_no_grad();
    return 0;
}
