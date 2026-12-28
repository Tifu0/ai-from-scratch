#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/sequence_data.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "sequence_task_data.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"
#include "transformer_cli.hpp"
#include "transformer_model.hpp"
#include "transformer_trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _MSC_VER
#include <crtdbg.h>
#include <cstdlib>
#endif

namespace {

ai::transformer::CLIConfig parse_vec(std::vector<std::string> args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& s : args) {
        argv.push_back(s.data());
    }
    return ai::transformer::parse_args(static_cast<int>(argv.size()), argv.data());
}

void expect_cli_invalid(const std::vector<std::string>& args, const char* msg) {
    ai::test::expect_throws<std::invalid_argument>([&]() { (void)parse_vec(args); }, msg);
}

bool has_nonzero_finite_grad(const ai::Parameter& p) {
    const ai::Tensor g = p.grad.contiguous();
    const float* ptr = g.data();
    bool any_nonzero = false;
    for (std::size_t i = 0; i < g.numel(); ++i) {
        if (!std::isfinite(ptr[i])) {
            return false;
        }
        if (std::abs(ptr[i]) > 0.0f) {
            any_nonzero = true;
        }
    }
    return any_nonzero;
}

bool ends_with(const std::string& str, const std::string& suffix) {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

ai::IntTensor make_int_tensor(const ai::TensorShape& shape,
                              const std::vector<std::int32_t>& values) {
    ai::IntTensor t(shape);
    AI_CHECK(t.numel() == values.size());
    std::copy(values.begin(), values.end(), t.data());
    return t;
}

ai::Tensor make_random_weights(const ai::TensorShape& shape, std::uint32_t seed) {
    ai::Tensor w(shape);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    float* ptr = w.data();
    for (std::size_t i = 0; i < w.numel(); ++i) {
        ptr[i] = dist(rng);
    }
    return w;
}

class SyntheticBiasModule final : public ai::Module {
public:
    SyntheticBiasModule()
        : weight_(ai::TensorShape({4, 3})),
          bias_(ai::TensorShape({4})),
          proj_bias_(ai::TensorShape({3})),
          norm_gamma_(ai::TensorShape({4})) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        return input;
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output;
    }

    [[nodiscard]] std::vector<ai::Parameter*> parameters() override {
        return {&weight_, &bias_, &proj_bias_, &norm_gamma_};
    }

    [[nodiscard]] std::vector<ai::NamedParameter> named_parameters() override {
        return {
            {"proj.weight", &weight_},
            {"bias", &bias_},
            {"proj.bias", &proj_bias_},
            {"norm.gamma", &norm_gamma_},
        };
    }

private:
    ai::Parameter weight_;
    ai::Parameter bias_;
    ai::Parameter proj_bias_;
    ai::Parameter norm_gamma_;
};

void test_transformer_cli() {
    // Defaults
    {
        const auto cfg = parse_vec({"ai_transformer"});
        AI_CHECK(cfg.task == ai::models::TaskType::Reverse);
        AI_CHECK(!cfg.data_file.has_value());
        AI_CHECK(cfg.arch == ai::transformer::TransformerArch::EncoderDecoder);
        AI_CHECK(cfg.norm == ai::NormType::LayerNorm);
        AI_CHECK(cfg.pos == ai::transformer::PositionalType::Sinusoidal);
        AI_CHECK(cfg.ffn == ai::FFNType::GELU);
        AI_CHECK(cfg.n_layers == 2U);
        AI_CHECK(cfg.n_heads == 4);
        AI_CHECK(cfg.n_kv_heads == 0);
        AI_CHECK(cfg.d_model == 64);
        AI_CHECK(cfg.d_ff == 128);
        AI_CHECK(ai::test::approx_equal(cfg.dropout, 0.0f));
        AI_CHECK(cfg.epochs == 25);
        AI_CHECK(cfg.batch_size == 32);
        AI_CHECK(ai::test::approx_equal(cfg.lr, 3e-3f));
        AI_CHECK(!cfg.lr_explicit);
        AI_CHECK(ai::test::approx_equal(cfg.weight_decay, 0.01f));
        AI_CHECK(!cfg.weight_decay_explicit);
        AI_CHECK(!cfg.warmup_steps.has_value());
        AI_CHECK(ai::test::approx_equal(cfg.clip_norm, 1.0f));
        AI_CHECK(!cfg.save_checkpoint_path.has_value());
        AI_CHECK(!cfg.resume_path.has_value());
        AI_CHECK(cfg.seed == 42U);
        AI_CHECK(!cfg.show_help);
    }

    // Explicit modern GQA + RoPE + RMSNorm + SwiGLU + DecoderOnly flags
    {
        const auto cfg = parse_vec({"ai_transformer",
                                    "--task",
                                    "file",
                                    "--data-file",
                                    "pairs.tsv",
                                    "--arch",
                                    "decoder_only",
                                    "--norm",
                                    "rmsnorm",
                                    "--pos",
                                    "rope",
                                    "--ffn",
                                    "swiglu",
                                    "--layers",
                                    "3",
                                    "--heads",
                                    "8",
                                    "--kv-heads",
                                    "2",
                                    "--d-model",
                                    "64",
                                    "--d-ff",
                                    "192",
                                    "--dropout",
                                    "0.1",
                                    "--epochs",
                                    "12",
                                    "--batch-size",
                                    "16",
                                    "--lr",
                                    "0.002",
                                    "--weight-decay",
                                    "0.05",
                                    "--warmup-steps",
                                    "10",
                                    "--clip-norm",
                                    "2.0",
                                    "--save-checkpoint",
                                    "out.aicp",
                                    "--resume",
                                    "in.aicp",
                                    "--seed",
                                    "123"});
        AI_CHECK(cfg.task == ai::models::TaskType::File);
        AI_CHECK(cfg.data_file.has_value() && *cfg.data_file == "pairs.tsv");
        AI_CHECK(cfg.arch == ai::transformer::TransformerArch::DecoderOnly);
        AI_CHECK(cfg.norm == ai::NormType::RMSNorm);
        AI_CHECK(cfg.pos == ai::transformer::PositionalType::RoPE);
        AI_CHECK(cfg.ffn == ai::FFNType::SwiGLU);
        AI_CHECK(cfg.n_layers == 3U);
        AI_CHECK(cfg.n_heads == 8);
        AI_CHECK(cfg.n_kv_heads == 2);
        AI_CHECK(cfg.d_model == 64);
        AI_CHECK(cfg.d_ff == 192);
        AI_CHECK(ai::test::approx_equal(cfg.dropout, 0.1f));
        AI_CHECK(cfg.epochs == 12);
        AI_CHECK(cfg.batch_size == 16);
        AI_CHECK(ai::test::approx_equal(cfg.lr, 0.002f));
        AI_CHECK(cfg.lr_explicit);
        AI_CHECK(ai::test::approx_equal(cfg.weight_decay, 0.05f));
        AI_CHECK(cfg.weight_decay_explicit);
        AI_CHECK(cfg.warmup_steps.has_value() && *cfg.warmup_steps == 10U);
        AI_CHECK(ai::test::approx_equal(cfg.clip_norm, 2.0f));
        AI_CHECK(cfg.save_checkpoint_path.has_value() && *cfg.save_checkpoint_path == "out.aicp");
        AI_CHECK(cfg.resume_path.has_value() && *cfg.resume_path == "in.aicp");
        AI_CHECK(cfg.seed == 123U);
    }

    // Help
    {
        const auto cfg = parse_vec({"ai_transformer", "--help"});
        AI_CHECK(cfg.show_help);
        const std::string help = ai::transformer::usage_text("ai_transformer");
        for (const char* flag : {"--task",
                                 "--data-file",
                                 "--arch",
                                 "--norm",
                                 "--pos",
                                 "--ffn",
                                 "--layers",
                                 "--heads",
                                 "--kv-heads",
                                 "--d-model",
                                 "--d-ff",
                                 "--dropout",
                                 "--epochs",
                                 "--batch-size",
                                 "--lr",
                                 "--weight-decay",
                                 "--warmup-steps",
                                 "--clip-norm",
                                 "--save-checkpoint",
                                 "--resume",
                                 "--seed"}) {
            AI_CHECK_MSG(help.find(flag) != std::string::npos, flag);
        }
    }

    // Conflicts and divisibility checks
    expect_cli_invalid({"ai_transformer", "--task", "file"}, "--task file requires --data-file");
    expect_cli_invalid({"ai_transformer", "--task", "reverse", "--data-file", "x.tsv"},
                       "--data-file rejected for non-file task");
    expect_cli_invalid({"ai_transformer", "--d-model", "65", "--heads", "4"},
                       "d_model must be divisible by heads");
    expect_cli_invalid({"ai_transformer", "--d-model", "64", "--heads", "4", "--kv-heads", "3"},
                       "heads must be divisible by kv-heads");
    expect_cli_invalid({"ai_transformer", "--d-model", "12", "--heads", "4", "--pos", "rope"},
                       "RoPE requires even head_dim");
    expect_cli_invalid({"ai_transformer", "--dropout", "1.0"}, "dropout must be < 1.0");
    expect_cli_invalid({"ai_transformer", "--dropout", "-0.1"}, "dropout must be >= 0.0");
    expect_cli_invalid({"ai_transformer", "--weight-decay", "-0.01"}, "weight-decay >= 0");
    expect_cli_invalid({"ai_transformer", "--clip-norm", "0.0"}, "clip-norm > 0");
    expect_cli_invalid({"ai_transformer", "--kv-heads", "-1"}, "kv-heads >= 0");
    expect_cli_invalid({"ai_transformer", "--layers", "0"}, "layers > 0");
    expect_cli_invalid({"ai_transformer", "--warmup-steps", "-2"}, "warmup-steps >= 0");
    expect_cli_invalid({"ai_transformer", "--arch", "invalid"}, "invalid arch");
    expect_cli_invalid({"ai_transformer", "--norm", "batchnorm"}, "invalid norm");
    expect_cli_invalid({"ai_transformer", "--pos", "learned"}, "invalid pos");
    expect_cli_invalid({"ai_transformer", "--ffn", "relu"}, "invalid ffn");
    expect_cli_invalid({"ai_transformer", "--data-file", ""}, "empty path");
    expect_cli_invalid({"ai_transformer", "--unknown"}, "unknown flag");
    expect_cli_invalid({"ai_transformer", "positional"}, "positional arg");
    expect_cli_invalid({"ai_transformer", "--seed", "-1"}, "negative seed");

    ai::test::expect_throws<std::invalid_argument>(
        []() { (void)ai::transformer::parse_args(0, nullptr); }, "argc == 0 rejected");
    char* null_argv[2] = {nullptr, nullptr};
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { (void)ai::transformer::parse_args(1, null_argv); }, "null argv[0] rejected");
}

void verify_param_group_exclusion(ai::Module& model, float configured_wd) {
    const auto groups = ai::transformer::build_param_groups(model, configured_wd);
    AI_CHECK(groups.size() == 2U);
    AI_CHECK(groups[0].weight_decay.has_value() &&
             ai::test::approx_equal(*groups[0].weight_decay, configured_wd));
    AI_CHECK(groups[1].weight_decay.has_value() &&
             ai::test::approx_equal(*groups[1].weight_decay, 0.0f));

    std::unordered_set<const ai::Parameter*> decay_set(groups[0].parameters.begin(),
                                                       groups[0].parameters.end());
    std::unordered_set<const ai::Parameter*> no_decay_set(groups[1].parameters.begin(),
                                                          groups[1].parameters.end());
    AI_CHECK(decay_set.size() == groups[0].parameters.size());
    AI_CHECK(no_decay_set.size() == groups[1].parameters.size());

    const auto named = model.named_parameters();
    AI_CHECK(decay_set.size() + no_decay_set.size() == named.size());

    for (const auto& [name, ptr] : named) {
        const bool is_bias = (name == "bias") || ends_with(name, ".bias");
        const bool is_1d = (ptr->data.rank() == 1);
        const bool in_decay = decay_set.contains(ptr);
        const bool in_no_decay = no_decay_set.contains(ptr);
        AI_CHECK(in_decay != in_no_decay);
        if (is_bias || is_1d) {
            AI_CHECK_MSG(in_no_decay, name.c_str());
        } else {
            AI_CHECK_MSG(in_decay, name.c_str());
        }
    }

    ai::AdamW opt(ai::ParamGroups::from_vector(groups), 1e-3f, 0.9f, 0.999f, 1e-8f, configured_wd);
    AI_CHECK(opt.num_param_groups() == 2U);
    AI_CHECK(opt.param_groups()[0].weight_decay.has_value() &&
             ai::test::approx_equal(*opt.param_groups()[0].weight_decay, configured_wd));
    AI_CHECK(opt.param_groups()[1].weight_decay.has_value() &&
             ai::test::approx_equal(*opt.param_groups()[1].weight_decay, 0.0f));
}

void test_transformer_param_groups() {
    // Synthetic module verifying both standalone "bias", nested ".bias", and 1D gamma
    {
        SyntheticBiasModule mod;
        verify_param_group_exclusion(mod, 0.05f);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)ai::transformer::build_param_groups(mod, -0.01f); },
            "negative weight_decay rejected");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                (void)ai::transformer::build_param_groups(mod,
                                                          std::numeric_limits<float>::quiet_NaN());
            },
            "NaN weight_decay rejected");
    }

    // Real EncoderDecoder and DecoderOnly with both LayerNorm and RMSNorm
    for (const auto norm : {ai::NormType::LayerNorm, ai::NormType::RMSNorm}) {
        ai::transformer::TransformerConfig ed_cfg;
        ed_cfg.arch = ai::transformer::TransformerArch::EncoderDecoder;
        ed_cfg.src_vocab_size = 16;
        ed_cfg.tgt_vocab_size = 16;
        ed_cfg.d_model = 16;
        ed_cfg.n_layers = 2;
        ed_cfg.n_heads = 4;
        ed_cfg.d_ff = 32;
        ed_cfg.norm_type = norm;
        ai::transformer::EncoderDecoderTransformer ed(ed_cfg);
        verify_param_group_exclusion(ed, 0.02f);

        ai::transformer::TransformerConfig dec_cfg = ed_cfg;
        dec_cfg.arch = ai::transformer::TransformerArch::DecoderOnly;
        dec_cfg.tgt_vocab_size = 0;
        ai::transformer::DecoderOnlyTransformer dec(dec_cfg);
        verify_param_group_exclusion(dec, 0.03f);
    }
}

void test_transformer_models_and_grad_checks() {
    // Config validation rejections
    {
        ai::transformer::TransformerConfig bad;
        bad.src_vocab_size = 12;
        bad.tgt_vocab_size = 12;
        bad.d_model = 18;
        bad.n_heads = 4;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::transformer::validate_config(bad); }, "d_model % heads != 0");

        bad.d_model = 16;
        bad.n_kv_heads = 3;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::transformer::validate_config(bad); }, "heads % kv_heads != 0");

        bad.n_kv_heads = 0;
        bad.d_model = 12;
        bad.n_heads = 4;
        bad.pos_type = ai::transformer::PositionalType::RoPE;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::transformer::validate_config(bad); }, "odd head_dim with RoPE");
    }

    // EncoderDecoder forward/backward across configurations
    for (const auto norm : {ai::NormType::LayerNorm, ai::NormType::RMSNorm}) {
        for (const auto pos :
             {ai::transformer::PositionalType::Sinusoidal, ai::transformer::PositionalType::RoPE}) {
            for (const auto ffn : {ai::FFNType::GELU, ai::FFNType::SwiGLU}) {
                ai::transformer::TransformerConfig cfg;
                cfg.arch = ai::transformer::TransformerArch::EncoderDecoder;
                cfg.src_vocab_size = 12;
                cfg.tgt_vocab_size = 12;
                cfg.d_model = 8;
                cfg.n_layers = 1;
                cfg.n_heads = 4;
                cfg.n_kv_heads = (pos == ai::transformer::PositionalType::RoPE) ? 2 : 0;
                cfg.d_ff = 16;
                cfg.norm_type = norm;
                cfg.pos_type = pos;
                cfg.ffn_type = ffn;
                cfg.max_seq_len = 16;
                cfg.seed = 17U;

                ai::transformer::EncoderDecoderTransformer model(cfg);
                AI_CHECK(ai::transformer::count_parameters(model) > 0U);

                const ai::IntTensor src =
                    make_int_tensor(ai::TensorShape({2, 4}), {4, 5, 2, 0, 6, 7, 8, 2});
                const ai::IntTensor src_mask =
                    make_int_tensor(ai::TensorShape({2, 4}), {0, 0, 0, 1, 0, 0, 0, 0});
                const ai::IntTensor dec_in =
                    make_int_tensor(ai::TensorShape({2, 3}), {1, 5, 4, 1, 8, 7});
                const ai::IntTensor dec_mask =
                    make_int_tensor(ai::TensorShape({2, 3}), {0, 0, 0, 0, 0, 0});

                ai::Tensor dummy(ai::TensorShape({2, 3}));
                ai::test::expect_throws<std::logic_error>([&]() { (void)model.forward(dummy); },
                                                          "Module::forward rejected");
                ai::test::expect_throws<std::logic_error>([&]() { (void)model.backward(dummy); },
                                                          "Module::backward rejected");

                const ai::Tensor logits = model.forward_seq2seq(src, src_mask, dec_in, dec_mask);
                AI_CHECK(logits.shape() == ai::TensorShape({2, 3, 12}));
                const ai::Tensor grad = make_random_weights(logits.shape(), 5U);
                model.zero_grad();
                model.backward_seq2seq(grad);
                for (const ai::Parameter* p : model.parameters()) {
                    AI_CHECK(has_nonzero_finite_grad(*p));
                }

                // NoGradGuard blocks backward_seq2seq
                {
                    ai::NoGradGuard ng;
                    const ai::Tensor ng_logits =
                        model.forward_seq2seq(src, src_mask, dec_in, dec_mask);
                    AI_CHECK(ng_logits.shape() == logits.shape());
                    ai::test::expect_throws<std::logic_error>(
                        [&]() { model.backward_seq2seq(grad); },
                        "backward_seq2seq throws under NoGradGuard");
                }
            }
        }
    }

    // Central finite-difference gradient check: EncoderDecoder (RMSNorm + RoPE + GQA + SwiGLU)
    {
        ai::transformer::TransformerConfig cfg;
        cfg.arch = ai::transformer::TransformerArch::EncoderDecoder;
        cfg.src_vocab_size = 8;
        cfg.tgt_vocab_size = 8;
        cfg.d_model = 8;
        cfg.n_layers = 1;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.d_ff = 12;
        cfg.norm_type = ai::NormType::RMSNorm;
        cfg.pos_type = ai::transformer::PositionalType::RoPE;
        cfg.ffn_type = ai::FFNType::SwiGLU;
        cfg.max_seq_len = 8;
        cfg.seed = 23U;

        ai::transformer::EncoderDecoderTransformer model(cfg);
        const ai::IntTensor src = make_int_tensor(ai::TensorShape({2, 3}), {4, 5, 0, 6, 7, 2});
        const ai::IntTensor src_mask = make_int_tensor(ai::TensorShape({2, 3}), {0, 0, 1, 0, 0, 0});
        const ai::IntTensor dec_in = make_int_tensor(ai::TensorShape({2, 3}), {1, 4, 0, 1, 7, 6});
        const ai::IntTensor dec_mask = make_int_tensor(ai::TensorShape({2, 3}), {0, 0, 1, 0, 0, 0});
        ai::Tensor weights = make_random_weights(ai::TensorShape({2, 3, 8}), 91U);
        // Zero weights on padded decoder positions (matching CrossEntropyLoss ignore_index=0).
        for (std::size_t b = 0; b < 2U; ++b) {
            for (std::size_t t = 0; t < 3U; ++t) {
                if (dec_mask.data()[b * 3U + t] == 1) {
                    std::fill_n(weights.data() + (b * 3U + t) * 8U, 8U, 0.0f);
                }
            }
        }

        model.zero_grad();
        const ai::Tensor out = model.forward_seq2seq(src, src_mask, dec_in, dec_mask);
        model.backward_seq2seq(weights);

        auto eval_loss = [&]() {
            ai::NoGradGuard ng;
            return ai::test::weighted_loss(model.forward_seq2seq(src, src_mask, dec_in, dec_mask),
                                           weights);
        };

        for (auto& [name, param] : model.named_parameters()) {
            ai::test::check_directional_finite_diff(
                param->data, param->grad, eval_loss, 1337U, 2U, 1e-3f, 2e-3f, 5e-3f, name.c_str());
        }
    }

    // Central finite-difference gradient check + causality: DecoderOnly (RMSNorm + RoPE + GQA + SwiGLU)
    {
        ai::transformer::TransformerConfig cfg;
        cfg.arch = ai::transformer::TransformerArch::DecoderOnly;
        cfg.src_vocab_size = 8;
        cfg.d_model = 8;
        cfg.n_layers = 2;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.d_ff = 12;
        cfg.norm_type = ai::NormType::RMSNorm;
        cfg.pos_type = ai::transformer::PositionalType::RoPE;
        cfg.ffn_type = ai::FFNType::SwiGLU;
        cfg.max_seq_len = 16;
        cfg.seed = 31U;

        ai::transformer::DecoderOnlyTransformer model(cfg);
        const ai::IntTensor ids =
            make_int_tensor(ai::TensorShape({2, 4}), {1, 4, 5, 2, 1, 6, 7, 0});
        const ai::IntTensor mask =
            make_int_tensor(ai::TensorShape({2, 4}), {0, 0, 0, 0, 0, 0, 0, 1});
        ai::Tensor weights = make_random_weights(ai::TensorShape({2, 4, 8}), 47U);
        // Zero weights on padded token positions (matching CrossEntropyLoss ignore_index=0).
        for (std::size_t b = 0; b < 2U; ++b) {
            for (std::size_t t = 0; t < 4U; ++t) {
                if (mask.data()[b * 4U + t] == 1) {
                    std::fill_n(weights.data() + (b * 4U + t) * 8U, 8U, 0.0f);
                }
            }
        }

        model.zero_grad();
        (void)model.forward_tokens(ids, mask);
        model.backward_tokens(weights);

        auto eval_loss = [&]() {
            ai::NoGradGuard ng;
            return ai::test::weighted_loss(model.forward_tokens(ids, mask), weights);
        };

        for (auto& [name, param] : model.named_parameters()) {
            ai::test::check_directional_finite_diff(
                param->data, param->grad, eval_loss, 2025U, 2U, 1e-3f, 2e-3f, 5e-3f, name.c_str());
        }

        // Strict causality: mutating future token t=3 leaves positions 0..2 bitwise unchanged.
        ai::IntTensor ids_mut = make_int_tensor(ai::TensorShape({2, 4}), {1, 4, 5, 7, 1, 6, 7, 5});
        ai::NoGradGuard ng;
        const ai::Tensor base = model.forward_tokens(ids, std::nullopt);
        const ai::Tensor mod = model.forward_tokens(ids_mut, std::nullopt);
        for (std::size_t b = 0; b < 2U; ++b) {
            for (std::size_t t = 0; t < 3U; ++t) {
                for (std::size_t v = 0; v < 8U; ++v) {
                    const std::size_t idx = (b * 4U + t) * 8U + v;
                    AI_CHECK(base.data()[idx] == mod.data()[idx]);
                }
            }
        }

        // Mixed-length decode_greedy preserves order and restores training mode
        model.set_training(true);
        const auto zero_out = model.decode_greedy({{1, 4}, {1, 4, 5}}, 0U);
        AI_CHECK(zero_out.size() == 2U && zero_out[0].empty() && zero_out[1].empty());
        const auto preds = model.decode_greedy({{1, 4, 5}, {1, 4}}, 4U, ai::kEosTokenId);
        AI_CHECK(preds.size() == 2U);
        AI_CHECK(model.is_training());
        for (const auto& seq : preds) {
            AI_CHECK(seq.size() <= 4U);
            for (const std::int32_t tok : seq) {
                AI_CHECK(tok != ai::kEosTokenId);
            }
        }

        // Exact max_seq_len boundary: prompt + max_new_tokens == max_seq_len succeeds; +1 throws.
        std::vector<std::int32_t> long_prompt(12U, 4);
        const auto ok_boundary = model.decode_greedy({long_prompt}, 4U, ai::kEosTokenId);
        AI_CHECK(ok_boundary.size() == 1U && ok_boundary[0].size() <= 4U);
        ai::test::expect_throws<std::out_of_range>(
            [&]() { (void)model.decode_greedy({long_prompt}, 5U, ai::kEosTokenId); },
            "prompt.size() + max_new_tokens > max_seq_len must throw");

        // Verify DecoderOnlyTransformer::decode_greedy omits ai::kBosTokenId when emitted.
        {
            ai::transformer::DecoderOnlyTransformer bos_model(cfg);
            const ai::IntTensor p_tensor = make_int_tensor(ai::TensorShape({1, 2}), {4, 5});
            const ai::Tensor base_logits = bos_model.forward_tokens(p_tensor, std::nullopt);
            ai::Parameter* lm_w = nullptr;
            for (const auto& [name, ptr] : bos_model.named_parameters()) {
                if (name == "lm_head.weight") {
                    lm_w = ptr;
                }
            }
            AI_CHECK(lm_w != nullptr);
            const std::size_t vocab = 8U;
            const std::size_t d_model = static_cast<std::size_t>(cfg.d_model);
            const float* last_row = base_logits.data() + vocab;
            std::size_t best_idx = 0U;
            std::size_t worst_idx = 0U;
            for (std::size_t v = 1U; v < vocab; ++v) {
                if (last_row[v] > last_row[best_idx]) {
                    best_idx = v;
                }
                if (last_row[v] < last_row[worst_idx]) {
                    worst_idx = v;
                }
            }
            AI_CHECK(best_idx != worst_idx);
            std::vector<float> dir(d_model, 0.0f);
            for (std::size_t c = 0U; c < d_model; ++c) {
                dir[c] = 100.0f * (lm_w->data.data()[best_idx * d_model + c] -
                                   lm_w->data.data()[worst_idx * d_model + c]);
            }
            std::fill_n(lm_w->data.data(), lm_w->data.numel(), 0.0f);
            std::copy(dir.begin(),
                      dir.end(),
                      lm_w->data.data() + static_cast<std::size_t>(ai::kBosTokenId) * d_model);
            const ai::Tensor forced_logits = bos_model.forward_tokens(p_tensor, std::nullopt);
            const float* f_row = forced_logits.data() + vocab;
            std::size_t forced_argmax = 0U;
            for (std::size_t v = 1U; v < vocab; ++v) {
                if (f_row[v] > f_row[forced_argmax]) {
                    forced_argmax = v;
                }
            }
            AI_CHECK(forced_argmax == static_cast<std::size_t>(ai::kBosTokenId));
            const auto bos_out = bos_model.decode_greedy({{4, 5}}, 1U, ai::kEosTokenId);
            AI_CHECK(bos_out.size() == 1U && bos_out[0].empty());
        }
    }
}

std::pair<ai::SequenceDataset, ai::SequenceDataset> make_small_reverse_splits(
    std::size_t n_train, std::size_t n_val, std::uint32_t seed, ai::CharTokenizer& tokenizer) {
    const std::vector<std::string> corpus = {"0", "1", "2", "3"};
    tokenizer = ai::CharTokenizer(corpus);
    static constexpr char kAlpha[] = {'0', '1', '2', '3'};
    std::vector<std::string> all;
    all.reserve(256U);
    for (const char a : kAlpha) {
        for (const char b : kAlpha) {
            for (const char c : kAlpha) {
                for (const char d : kAlpha) {
                    all.push_back(std::string{a, b, c, d});
                }
            }
        }
    }
    std::mt19937 rng(seed);
    std::shuffle(all.begin(), all.end(), rng);
    auto build_split = [&](std::size_t start, std::size_t count) {
        std::vector<ai::SequenceSample> samples;
        samples.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const std::string& src = all[start + i];
            std::string tgt = src;
            std::reverse(tgt.begin(), tgt.end());
            samples.push_back(ai::SequenceSample{tokenizer.encode(src, false, true),
                                                 tokenizer.encode(tgt, true, true)});
        }
        return ai::SequenceDataset(std::move(samples));
    };
    return {build_split(0U, n_train), build_split(n_train, n_val)};
}

void test_transformer_convergence_and_checkpoint() {
    ai::test::TempDirGuard tmp("transformer_ckpt");

    // 1. Encoder-Decoder convergence on disjoint 4-symbol reverse + AICP round-trip
    {
        ai::CharTokenizer tokenizer;
        const auto [train_ds, val_ds] = make_small_reverse_splits(192U, 32U, 42U, tokenizer);
        const auto vocab = static_cast<Eigen::Index>(tokenizer.vocab_size());

        ai::transformer::TransformerConfig cfg;
        cfg.arch = ai::transformer::TransformerArch::EncoderDecoder;
        cfg.src_vocab_size = vocab;
        cfg.tgt_vocab_size = vocab;
        cfg.d_model = 24;
        cfg.n_layers = 1;
        cfg.n_heads = 4;
        cfg.d_ff = 48;
        cfg.norm_type = ai::NormType::LayerNorm;
        cfg.pos_type = ai::transformer::PositionalType::Sinusoidal;
        cfg.ffn_type = ai::FFNType::GELU;
        cfg.max_seq_len = 16;
        cfg.seed = 42U;

        ai::transformer::EncoderDecoderTransformer model(cfg);
        auto groups = ai::transformer::build_param_groups(model, 0.01f);
        ai::AdamW optimizer(
            ai::ParamGroups::from_vector(groups), 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f);
        const std::size_t steps_per_epoch = (train_ds.size() + 31U) / 32U;
        const std::size_t total_steps = steps_per_epoch * 30U;
        ai::WarmupCosineLR scheduler(optimizer, 10U, total_steps, 0.0f, 0.1f);

        ai::transformer::TransformerTrainOptions opts;
        opts.epochs = 30;
        opts.batch_size = 32;
        opts.seed = 42U;
        opts.clip_norm = 1.0;
        opts.max_decode_len = 6U;
        const auto ckpt_path = tmp.file("ed_transformer.aicp");
        opts.save_checkpoint_path = ckpt_path;
        opts.checkpoint_metadata = {
            {"arch", "encoder_decoder"},
            {"vocab_bytes_hex", ai::models::encode_vocab_bytes_hex(tokenizer)},
        };

        const auto res =
            ai::transformer::train_encoder_decoder(model, optimizer, train_ds, opts, &scheduler);
        AI_CHECK(res.saved_checkpoint);
        AI_CHECK(scheduler.step_count() == total_steps);
        AI_CHECK(res.history.front().train_loss > res.history.back().train_loss);
        const auto val_eval =
            ai::transformer::evaluate_encoder_decoder(model, val_ds, 32, opts.max_decode_len);
        std::cout << "[test_transformer_model] ED val_exact=" << val_eval.exact_match << "\n";
        AI_CHECK_MSG(val_eval.exact_match >= 0.85f,
                     "Encoder-Decoder Transformer did not converge on reverse");

        // Reload best checkpoint (full state + weights-only) and verify schedule step + identical decode
        ai::transformer::EncoderDecoderTransformer reloaded(cfg);
        auto reloaded_groups = ai::transformer::build_param_groups(reloaded, 0.01f);
        ai::AdamW reloaded_opt(
            ai::ParamGroups::from_vector(reloaded_groups), 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR reloaded_sched(reloaded_opt, 10U, total_steps, 0.0f, 0.1f);
        ai::io::load_checkpoint(ckpt_path, reloaded, &reloaded_opt, &reloaded_sched);
        AI_CHECK(reloaded_sched.step_count() ==
                 static_cast<std::size_t>(res.best_epoch) * steps_per_epoch);

        std::vector<std::size_t> idx = {0, 1, 2, 3, 4, 5, 6, 7};
        const ai::PaddedBatch batch = val_ds.get_batch(idx, ai::kPadTokenId, ai::kPadTokenId);
        ai::transformer::EncoderDecoderTransformer reloaded2(cfg);
        ai::io::load_checkpoint(ckpt_path, reloaded2);
        const auto p1 = reloaded.decode_greedy(batch.inputs,
                                               batch.padding_mask,
                                               opts.max_decode_len,
                                               ai::kBosTokenId,
                                               ai::kEosTokenId);
        const auto p2 = reloaded2.decode_greedy(batch.inputs,
                                                batch.padding_mask,
                                                opts.max_decode_len,
                                                ai::kBosTokenId,
                                                ai::kEosTokenId);
        AI_CHECK(p1 == p2);
    }

    // 2. Decoder-Only convergence on disjoint causal 4-symbol reverse + AICP round-trip
    {
        ai::CharTokenizer tokenizer;
        const auto [train_ds, val_ds] = make_small_reverse_splits(192U, 32U, 77U, tokenizer);
        const auto vocab = static_cast<Eigen::Index>(tokenizer.vocab_size());

        ai::transformer::TransformerConfig cfg;
        cfg.arch = ai::transformer::TransformerArch::DecoderOnly;
        cfg.src_vocab_size = vocab;
        cfg.d_model = 24;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.d_ff = 48;
        cfg.norm_type = ai::NormType::LayerNorm;
        cfg.pos_type = ai::transformer::PositionalType::Sinusoidal;
        cfg.ffn_type = ai::FFNType::GELU;
        cfg.max_seq_len = 16;
        cfg.seed = 77U;

        ai::transformer::DecoderOnlyTransformer model(cfg);
        auto groups = ai::transformer::build_param_groups(model, 0.01f);
        ai::AdamW optimizer(
            ai::ParamGroups::from_vector(groups), 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f);
        const std::size_t steps_per_epoch = (train_ds.size() + 31U) / 32U;
        const std::size_t total_steps = steps_per_epoch * 30U;
        ai::WarmupCosineLR scheduler(optimizer, 10U, total_steps, 0.0f, 0.1f);

        ai::transformer::TransformerTrainOptions opts;
        opts.epochs = 30;
        opts.batch_size = 32;
        opts.seed = 77U;
        opts.clip_norm = 1.0;
        opts.max_decode_len = 6U;
        const auto ckpt_path = tmp.file("dec_transformer.aicp");
        opts.save_checkpoint_path = ckpt_path;

        const auto res =
            ai::transformer::train_decoder_only(model, optimizer, train_ds, opts, &scheduler);
        AI_CHECK(res.saved_checkpoint);
        AI_CHECK(scheduler.step_count() == total_steps);
        AI_CHECK(res.history.front().train_loss > res.history.back().train_loss);
        const auto val_eval =
            ai::transformer::evaluate_decoder_only(model, val_ds, 32, opts.max_decode_len);
        std::cout << "[test_transformer_model] DEC val_exact=" << val_eval.exact_match << "\n";
        AI_CHECK_MSG(val_eval.exact_match >= 0.85f,
                     "Decoder-Only Transformer did not converge on causal reverse");

        ai::transformer::DecoderOnlyTransformer reloaded(cfg);
        const auto causal_val = ai::transformer::build_causal_samples(val_ds);
        std::vector<std::vector<std::int32_t>> prompts;
        for (std::size_t i = 0; i < 8U; ++i) {
            prompts.push_back(causal_val[i].prompt);
        }
        ai::io::save_checkpoint(ckpt_path, model);
        ai::io::load_checkpoint(ckpt_path, reloaded);
        AI_CHECK(model.decode_greedy(prompts, opts.max_decode_len) ==
                 reloaded.decode_greedy(prompts, opts.max_decode_len));
    }
}

void test_transformer_trainer_hardening() {
    ai::test::TempDirGuard tmp("transformer_hardening");
    ai::CharTokenizer tokenizer;
    const auto [train_ds, val_ds] = make_small_reverse_splits(64U, 16U, 99U, tokenizer);
    const auto vocab = static_cast<Eigen::Index>(tokenizer.vocab_size());

    // build_causal_samples rejects empty prompt prefix.
    {
        ai::SequenceDataset bad_ds({ai::SequenceSample{{}, {4, 5}}});
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)ai::transformer::build_causal_samples(bad_ds); },
            "build_causal_samples rejects empty prompt prefix");
    }

    auto make_cfg = [&](ai::transformer::TransformerArch arch) {
        ai::transformer::TransformerConfig cfg;
        cfg.arch = arch;
        cfg.src_vocab_size = vocab;
        cfg.tgt_vocab_size = (arch == ai::transformer::TransformerArch::DecoderOnly) ? 0 : vocab;
        cfg.d_model = 16;
        cfg.n_layers = 1;
        cfg.n_heads = 2;
        cfg.d_ff = 32;
        cfg.max_seq_len = 16;
        cfg.seed = 42U;
        return cfg;
    };

    auto snapshot_params = [](ai::Module& model) {
        std::vector<std::vector<float>> snap;
        for (const ai::Parameter* p : model.parameters()) {
            snap.emplace_back(p->data.data(), p->data.data() + p->data.numel());
        }
        return snap;
    };

    auto params_equal = [](ai::Module& model, const std::vector<std::vector<float>>& snap) {
        const auto params = model.parameters();
        if (params.size() != snap.size()) {
            return false;
        }
        for (std::size_t i = 0; i < params.size(); ++i) {
            const float* ptr = params[i]->data.data();
            if (!std::equal(ptr, ptr + params[i]->data.numel(), snap[i].begin())) {
                return false;
            }
        }
        return true;
    };

    auto poison_lm_head_finite_overflow = [](ai::Module& model) {
        for (const auto& [name, ptr] : model.named_parameters()) {
            if (name == "lm_head.weight") {
                std::fill_n(ptr->data.data(), ptr->data.numel(), 2e38f);
            }
        }
    };

    // 1. M5: Non-finite gradient skips optimizer.step() and scheduler->step() (EncoderDecoder)
    {
        ai::transformer::EncoderDecoderTransformer model(
            make_cfg(ai::transformer::TransformerArch::EncoderDecoder));
        poison_lm_head_finite_overflow(model);
        const auto before = snapshot_params(model);
        auto groups = ai::transformer::build_param_groups(model, 0.01f);
        ai::AdamW opt(ai::ParamGroups::from_vector(groups), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched(opt, 1U, 2U, 0.0f, 0.5f);
        ai::transformer::TransformerTrainOptions opts;
        opts.epochs = 1;
        opts.batch_size = 32;
        opts.clip_norm = 1.0;
        opts.max_decode_len = 6U;
        opts.save_checkpoint_path = tmp.file("never_saved_ed.aicp");
        const auto res =
            ai::transformer::train_encoder_decoder(model, opt, train_ds, opts, &sched, &val_ds);
        AI_CHECK(res.history[0].skipped_steps == 2U);
        AI_CHECK(opt.step_count() == 0U);
        AI_CHECK(sched.step_count() == 0U);
        AI_CHECK(!res.saved_checkpoint);
        AI_CHECK(params_equal(model, before));
    }

    // 2. M5: Non-finite gradient skips optimizer.step() and scheduler->step() (DecoderOnly)
    {
        ai::transformer::DecoderOnlyTransformer model(
            make_cfg(ai::transformer::TransformerArch::DecoderOnly));
        poison_lm_head_finite_overflow(model);
        const auto before = snapshot_params(model);
        auto groups = ai::transformer::build_param_groups(model, 0.01f);
        ai::AdamW opt(ai::ParamGroups::from_vector(groups), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched(opt, 1U, 2U, 0.0f, 0.5f);
        ai::transformer::TransformerTrainOptions opts;
        opts.epochs = 1;
        opts.batch_size = 32;
        opts.clip_norm = 1.0;
        opts.max_decode_len = 6U;
        opts.save_checkpoint_path = tmp.file("never_saved_dec.aicp");
        const auto res =
            ai::transformer::train_decoder_only(model, opt, train_ds, opts, &sched, &val_ds);
        AI_CHECK(res.history[0].skipped_steps == 2U);
        AI_CHECK(opt.step_count() == 0U);
        AI_CHECK(sched.step_count() == 0U);
        AI_CHECK(!res.saved_checkpoint);
        AI_CHECK(params_equal(model, before));
    }

    // 3. M6 & M7: Resume shuffle parity + non-zero effective metrics.lr on final epoch
    {
        const auto cfg = make_cfg(ai::transformer::TransformerArch::EncoderDecoder);
        ai::transformer::EncoderDecoderTransformer cont(cfg);
        auto g_cont = ai::transformer::build_param_groups(cont, 0.01f);
        ai::AdamW opt_cont(ai::ParamGroups::from_vector(g_cont), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched_cont(opt_cont, 1U, 4U, 0.0f, 0.5f);
        ai::transformer::TransformerTrainOptions opts_cont;
        opts_cont.epochs = 2;
        opts_cont.batch_size = 32;
        opts_cont.seed = 123U;
        opts_cont.max_decode_len = 6U;
        const auto res_cont = ai::transformer::train_encoder_decoder(
            cont, opt_cont, train_ds, opts_cont, &sched_cont, &val_ds);
        AI_CHECK(sched_cont.step_count() == 4U);
        AI_CHECK(opt_cont.lr() == 0.0f);
        AI_CHECK(res_cont.history.back().lr > 0.0f);

        const auto ckpt = tmp.file("ed_epoch1.aicp");
        ai::transformer::EncoderDecoderTransformer split_m(cfg);
        auto g_split = ai::transformer::build_param_groups(split_m, 0.01f);
        ai::AdamW opt_split(
            ai::ParamGroups::from_vector(g_split), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched_split(opt_split, 1U, 4U, 0.0f, 0.5f);
        ai::transformer::TransformerTrainOptions opts_e1 = opts_cont;
        opts_e1.epochs = 1;
        opts_e1.save_checkpoint_path = ckpt;
        const auto res_e1 = ai::transformer::train_encoder_decoder(
            split_m, opt_split, train_ds, opts_e1, &sched_split, &val_ds);
        AI_CHECK(res_e1.saved_checkpoint);

        ai::transformer::EncoderDecoderTransformer resumed(cfg);
        auto g_res = ai::transformer::build_param_groups(resumed, 0.01f);
        ai::AdamW opt_res(ai::ParamGroups::from_vector(g_res), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched_res(opt_res, 1U, 4U, 0.0f, 0.5f);
        ai::io::load_checkpoint(ckpt, resumed, &opt_res, &sched_res);
        ai::transformer::TransformerTrainOptions opts_e2 = opts_cont;
        opts_e2.epochs = 1;
        opts_e2.start_epoch = 1;
        opts_e2.initial_best_loss = res_e1.best_loss;
        const auto res_e2 = ai::transformer::train_encoder_decoder(
            resumed, opt_res, train_ds, opts_e2, &sched_res, &val_ds);
        AI_CHECK(res_e2.history[0].epoch == 2);
        AI_CHECK(res_e2.history[0].train_loss == res_cont.history[1].train_loss);
        AI_CHECK(res_e2.history[0].val_loss == res_cont.history[1].val_loss);
        AI_CHECK(params_equal(resumed, snapshot_params(cont)));
    }
    {
        const auto cfg = make_cfg(ai::transformer::TransformerArch::DecoderOnly);
        ai::transformer::DecoderOnlyTransformer cont(cfg);
        auto g_cont = ai::transformer::build_param_groups(cont, 0.01f);
        ai::AdamW opt_cont(ai::ParamGroups::from_vector(g_cont), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched_cont(opt_cont, 1U, 4U, 0.0f, 0.5f);
        ai::transformer::TransformerTrainOptions opts_cont;
        opts_cont.epochs = 2;
        opts_cont.batch_size = 32;
        opts_cont.seed = 321U;
        opts_cont.max_decode_len = 6U;
        const auto res_cont = ai::transformer::train_decoder_only(
            cont, opt_cont, train_ds, opts_cont, &sched_cont, &val_ds);
        AI_CHECK(sched_cont.step_count() == 4U);
        AI_CHECK(opt_cont.lr() == 0.0f);
        AI_CHECK(res_cont.history.back().lr > 0.0f);

        const auto ckpt = tmp.file("dec_epoch1.aicp");
        ai::transformer::DecoderOnlyTransformer split_m(cfg);
        auto g_split = ai::transformer::build_param_groups(split_m, 0.01f);
        ai::AdamW opt_split(
            ai::ParamGroups::from_vector(g_split), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched_split(opt_split, 1U, 4U, 0.0f, 0.5f);
        ai::transformer::TransformerTrainOptions opts_e1 = opts_cont;
        opts_e1.epochs = 1;
        opts_e1.save_checkpoint_path = ckpt;
        const auto res_e1 = ai::transformer::train_decoder_only(
            split_m, opt_split, train_ds, opts_e1, &sched_split, &val_ds);
        AI_CHECK(res_e1.saved_checkpoint);

        ai::transformer::DecoderOnlyTransformer resumed(cfg);
        auto g_res = ai::transformer::build_param_groups(resumed, 0.01f);
        ai::AdamW opt_res(ai::ParamGroups::from_vector(g_res), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::WarmupCosineLR sched_res(opt_res, 1U, 4U, 0.0f, 0.5f);
        ai::io::load_checkpoint(ckpt, resumed, &opt_res, &sched_res);
        ai::transformer::TransformerTrainOptions opts_e2 = opts_cont;
        opts_e2.epochs = 1;
        opts_e2.start_epoch = 1;
        opts_e2.initial_best_loss = res_e1.best_loss;
        const auto res_e2 = ai::transformer::train_decoder_only(
            resumed, opt_res, train_ds, opts_e2, &sched_res, &val_ds);
        AI_CHECK(res_e2.history[0].epoch == 2);
        AI_CHECK(res_e2.history[0].train_loss == res_cont.history[1].train_loss);
        AI_CHECK(res_e2.history[0].val_loss == res_cont.history[1].val_loss);
        AI_CHECK(params_equal(resumed, snapshot_params(cont)));
    }
}

}  // namespace

int main() {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
    test_transformer_cli();
    test_transformer_param_groups();
    test_transformer_models_and_grad_checks();
    test_transformer_convergence_and_checkpoint();
    test_transformer_trainer_hardening();
    std::cout << "test_transformer_model: PASS\n";
    return 0;
}
