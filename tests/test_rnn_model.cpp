#include "ai/losses.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/sequence_data.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "rnn_cli.hpp"
#include "rnn_data.hpp"
#include "rnn_model.hpp"
#include "rnn_trainer.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

ai::rnn::CLIConfig parse_vec(std::vector<std::string> args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& s : args) {
        argv.push_back(s.data());
    }
    return ai::rnn::parse_args(static_cast<int>(argv.size()), argv.data());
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

const ai::Parameter& find_param(ai::Module& model, const std::string& name) {
    for (const auto& [k, ptr] : model.named_parameters()) {
        if (k == name) {
            return *ptr;
        }
    }
    ai::test::fail(__FILE__, __LINE__, "find_param", name.c_str());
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

void test_rnn_cli() {
    // Defaults
    {
        const auto cfg = parse_vec({"ai_rnn"});
        AI_CHECK(cfg.task == ai::rnn::TaskType::Reverse);
        AI_CHECK(cfg.mode == ai::rnn::ModelMode::Seq2Seq);
        AI_CHECK(cfg.cell == ai::rnn::CellType::GRU);
        AI_CHECK(cfg.attention == ai::rnn::AttentionType::Bahdanau);
        AI_CHECK(!cfg.bidirectional);
        AI_CHECK(!cfg.data_file.has_value());
        AI_CHECK(cfg.hidden_size == 64);
        AI_CHECK(cfg.embed_dim == 32);
        AI_CHECK(ai::test::approx_equal(cfg.teacher_forcing, 0.5f));
        AI_CHECK(ai::test::approx_equal(cfg.clip_norm, 5.0f));
        AI_CHECK(cfg.epochs == 20);
        AI_CHECK(cfg.batch_size == 32);
        AI_CHECK(ai::test::approx_equal(cfg.lr, 5e-3f));
        AI_CHECK(!cfg.lr_explicit);
        AI_CHECK(!cfg.save_checkpoint_path.has_value());
        AI_CHECK(!cfg.resume_path.has_value());
        AI_CHECK(cfg.seed == 42U);
        AI_CHECK(!cfg.show_help);
    }

    // Mode-aware default attention regardless of flag order
    {
        const auto cfg1 = parse_vec({"ai_rnn", "--mode", "classify"});
        AI_CHECK(cfg1.mode == ai::rnn::ModelMode::Classify);
        AI_CHECK(cfg1.attention == ai::rnn::AttentionType::None);

        const auto cfg2 = parse_vec({"ai_rnn", "--mode", "classify", "--attention", "none"});
        AI_CHECK(cfg2.attention == ai::rnn::AttentionType::None);

        const auto cfg3 = parse_vec({"ai_rnn",
                                     "--bidirectional",
                                     "--task",
                                     "file",
                                     "--data-file",
                                     "pairs.tsv",
                                     "--cell",
                                     "lstm",
                                     "--attention",
                                     "luong",
                                     "--hidden",
                                     "48",
                                     "--embed-dim",
                                     "16",
                                     "--teacher-forcing",
                                     "0.0",
                                     "--clip-norm",
                                     "2.5",
                                     "--epochs",
                                     "7",
                                     "--batch-size",
                                     "16",
                                     "--lr",
                                     "0.002",
                                     "--save-checkpoint",
                                     "out.aicp",
                                     "--resume",
                                     "in.aicp",
                                     "--seed",
                                     "99"});
        AI_CHECK(cfg3.task == ai::rnn::TaskType::File);
        AI_CHECK(cfg3.data_file.has_value() && *cfg3.data_file == "pairs.tsv");
        AI_CHECK(cfg3.cell == ai::rnn::CellType::LSTM);
        AI_CHECK(cfg3.attention == ai::rnn::AttentionType::Luong);
        AI_CHECK(cfg3.bidirectional);
        AI_CHECK(cfg3.hidden_size == 48);
        AI_CHECK(cfg3.embed_dim == 16);
        AI_CHECK(ai::test::approx_equal(cfg3.teacher_forcing, 0.0f));
        AI_CHECK(ai::test::approx_equal(cfg3.clip_norm, 2.5f));
        AI_CHECK(cfg3.epochs == 7);
        AI_CHECK(cfg3.batch_size == 16);
        AI_CHECK(ai::test::approx_equal(cfg3.lr, 0.002f));
        AI_CHECK(cfg3.lr_explicit);
        AI_CHECK(cfg3.save_checkpoint_path.has_value() && *cfg3.save_checkpoint_path == "out.aicp");
        AI_CHECK(cfg3.resume_path.has_value() && *cfg3.resume_path == "in.aicp");
        AI_CHECK(cfg3.seed == 99U);
    }

    // Help flag & usage text
    {
        const auto h1 = parse_vec({"ai_rnn", "--help"});
        AI_CHECK(h1.show_help);
        const auto h2 = parse_vec({"ai_rnn", "-h"});
        AI_CHECK(h2.show_help);
        const std::string usage = ai::rnn::usage_text("ai_rnn");
        for (const char* flag : {"--task",
                                 "--data-file",
                                 "--mode",
                                 "--cell",
                                 "--attention",
                                 "--bidirectional",
                                 "--hidden",
                                 "--embed-dim",
                                 "--teacher-forcing",
                                 "--clip-norm",
                                 "--epochs",
                                 "--batch-size",
                                 "--lr",
                                 "--save-checkpoint",
                                 "--resume",
                                 "--seed",
                                 "--help"}) {
            AI_CHECK_MSG(usage.find(flag) != std::string::npos, flag);
        }
    }

    // Conflicts
    expect_cli_invalid({"ai_rnn", "--task", "file"}, "file task requires --data-file");
    expect_cli_invalid({"ai_rnn", "--task", "reverse", "--data-file", "x.tsv"},
                       "--data-file conflicts with non-file task");
    expect_cli_invalid({"ai_rnn", "--mode", "classify", "--attention", "bahdanau"},
                       "classify conflicts with bahdanau");
    expect_cli_invalid({"ai_rnn", "--attention", "luong", "--mode", "classify"},
                       "classify conflicts with luong regardless of order");
    expect_cli_invalid({"ai_rnn", "--mode", "classify", "--teacher-forcing", "0.5"},
                       "classify conflicts with explicit --teacher-forcing");
    expect_cli_invalid({"ai_rnn", "--teacher-forcing", "1.0", "--mode", "classify"},
                       "classify conflicts with explicit --teacher-forcing regardless of order");

    // Validation & malformed inputs
    expect_cli_invalid({"ai_rnn", "--teacher-forcing", "-0.1"}, "negative teacher forcing");
    expect_cli_invalid({"ai_rnn", "--teacher-forcing", "1.1"}, "teacher forcing > 1");
    expect_cli_invalid({"ai_rnn", "--teacher-forcing", "nan"}, "NaN teacher forcing");
    expect_cli_invalid({"ai_rnn", "--teacher-forcing", "0x1p-1"}, "hex float teacher forcing");
    expect_cli_invalid({"ai_rnn", "--teacher-forcing", " 0.5"}, "leading whitespace float");
    expect_cli_invalid({"ai_rnn", "--clip-norm", "0"}, "clip norm 0");
    expect_cli_invalid({"ai_rnn", "--clip-norm", "-1.0"}, "negative clip norm");
    expect_cli_invalid({"ai_rnn", "--hidden", "0"}, "hidden 0");
    expect_cli_invalid({"ai_rnn", "--embed-dim", "-4"}, "negative embed-dim");
    expect_cli_invalid({"ai_rnn", "--epochs", "0"}, "epochs 0");
    expect_cli_invalid({"ai_rnn", "--batch-size", "0"}, "batch-size 0");
    expect_cli_invalid({"ai_rnn", "--lr", "-0.01"}, "negative lr");
    expect_cli_invalid({"ai_rnn", "--seed", "-1"}, "negative seed");
    expect_cli_invalid({"ai_rnn", "--seed", "4294967296"}, "seed overflow uint32");
    expect_cli_invalid({"ai_rnn", "--task", "copy"}, "invalid task");
    expect_cli_invalid({"ai_rnn", "--mode", "lm"}, "invalid mode");
    expect_cli_invalid({"ai_rnn", "--cell", "mamba"}, "invalid cell");
    expect_cli_invalid({"ai_rnn", "--attention", "flash"}, "invalid attention");
    expect_cli_invalid({"ai_rnn", "--save-checkpoint", ""}, "empty save-checkpoint path");
    expect_cli_invalid({"ai_rnn", "--resume", ""}, "empty resume path");
    expect_cli_invalid({"ai_rnn", "--task", "file", "--data-file", ""}, "empty data-file path");
    expect_cli_invalid({"ai_rnn", "--unknown"}, "unknown flag");
    expect_cli_invalid({"ai_rnn", "positional"}, "positional arg");
    expect_cli_invalid({"ai_rnn", "--lr"}, "missing value");
    ai::test::expect_throws<std::invalid_argument>([]() { (void)ai::rnn::parse_args(0, nullptr); },
                                                   "argc == 0 rejected");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            char arg0[] = "ai_rnn";
            char* argv[2] = {arg0, nullptr};
            (void)ai::rnn::parse_args(2, argv);
        },
        "null argv entry rejected");
}

void test_rnn_data() {
    AI_CHECK(ai::rnn::to_string(ai::rnn::TaskType::Reverse) == "reverse");
    AI_CHECK(ai::rnn::to_string(ai::rnn::TaskType::Sort) == "sort");
    AI_CHECK(ai::rnn::to_string(ai::rnn::TaskType::Add) == "add");
    AI_CHECK(ai::rnn::to_string(ai::rnn::TaskType::File) == "file");
    AI_CHECK(ai::rnn::to_string(ai::rnn::ModelMode::Seq2Seq) == "seq2seq");
    AI_CHECK(ai::rnn::to_string(ai::rnn::ModelMode::Classify) == "classify");
    AI_CHECK(ai::rnn::to_string(ai::rnn::CellType::RNN) == "rnn");
    AI_CHECK(ai::rnn::to_string(ai::rnn::CellType::GRU) == "gru");
    AI_CHECK(ai::rnn::to_string(ai::rnn::CellType::LSTM) == "lstm");
    AI_CHECK(ai::rnn::to_string(ai::rnn::AttentionType::None) == "none");
    AI_CHECK(ai::rnn::to_string(ai::rnn::AttentionType::Bahdanau) == "bahdanau");
    AI_CHECK(ai::rnn::to_string(ai::rnn::AttentionType::Luong) == "luong");
    AI_CHECK(ai::rnn::to_string(static_cast<ai::rnn::TaskType>(99)) == "unknown");
    AI_CHECK(ai::rnn::to_string(static_cast<ai::rnn::ModelMode>(99)) == "unknown");
    AI_CHECK(ai::rnn::to_string(static_cast<ai::rnn::CellType>(99)) == "unknown");
    AI_CHECK(ai::rnn::to_string(static_cast<ai::rnn::AttentionType>(99)) == "unknown");

    // Seq2Seq algorithmic tasks: determinism, disjointness, exact mapping
    for (const auto task :
         {ai::rnn::TaskType::Reverse, ai::rnn::TaskType::Sort, ai::rnn::TaskType::Add}) {
        const auto s1 =
            ai::rnn::generate_task_data(task, ai::rnn::ModelMode::Seq2Seq, 40, 10, 10, 123U, 2, 6);
        const auto s2 =
            ai::rnn::generate_task_data(task, ai::rnn::ModelMode::Seq2Seq, 40, 10, 10, 123U, 2, 6);
        AI_CHECK(s1.train.size() == 40U && s1.val.size() == 10U && s1.test.size() == 10U);
        AI_CHECK(s1.num_classes == 0);
        AI_CHECK(ai::rnn::encode_vocab_bytes_hex(s1.tokenizer) ==
                 ai::rnn::encode_vocab_bytes_hex(s2.tokenizer));
        AI_CHECK(s1.train[0].input == s2.train[0].input);
        AI_CHECK(s1.train[0].target == s2.train[0].target);

        std::unordered_set<std::string> seen;
        auto verify_split = [&](const ai::SequenceDataset& ds) {
            for (std::size_t i = 0; i < ds.size(); ++i) {
                const auto& sample = ds[i];
                AI_CHECK(!sample.input.empty() && sample.input.back() == ai::kEosTokenId);
                AI_CHECK(sample.target.size() >= 2U && sample.target.front() == ai::kBosTokenId &&
                         sample.target.back() == ai::kEosTokenId);
                const std::string src = s1.tokenizer.decode(sample.input, true);
                const std::string tgt = s1.tokenizer.decode(sample.target, true);
                AI_CHECK_MSG(seen.insert(src).second, "splits must be disjoint by input");
                if (task == ai::rnn::TaskType::Reverse) {
                    std::string rev(src.rbegin(), src.rend());
                    AI_CHECK(tgt == rev);
                } else if (task == ai::rnn::TaskType::Sort) {
                    std::string sorted = src;
                    std::sort(sorted.begin(), sorted.end());
                    AI_CHECK(tgt == sorted);
                } else {
                    const std::size_t plus = src.find('+');
                    AI_CHECK(plus != std::string::npos);
                    const int a = std::stoi(src.substr(0, plus));
                    const int b = std::stoi(src.substr(plus + 1));
                    AI_CHECK(tgt == std::to_string(a + b));
                }
            }
        };
        verify_split(s1.train);
        verify_split(s1.val);
        verify_split(s1.test);
    }

    // Classify algorithmic tasks: balanced labels & disjointness
    for (const auto task :
         {ai::rnn::TaskType::Reverse, ai::rnn::TaskType::Sort, ai::rnn::TaskType::Add}) {
        const auto s =
            ai::rnn::generate_task_data(task, ai::rnn::ModelMode::Classify, 40, 10, 10, 77U, 2, 6);
        AI_CHECK(s.num_classes == 2);
        std::unordered_set<std::string> seen;
        auto verify_classify = [&](const ai::SequenceDataset& ds) {
            std::size_t c0 = 0;
            std::size_t c1 = 0;
            for (std::size_t i = 0; i < ds.size(); ++i) {
                const auto& sample = ds[i];
                AI_CHECK(sample.target.size() == 1U);
                const std::string src = s.tokenizer.decode(sample.input, true);
                AI_CHECK_MSG(seen.insert(src).second, "classify splits must be disjoint");
                const std::int32_t lbl = sample.target[0];
                AI_CHECK(lbl == 0 || lbl == 1);
                if (lbl == 0) {
                    ++c0;
                } else {
                    ++c1;
                }
                if (task == ai::rnn::TaskType::Reverse) {
                    std::string rev(src.rbegin(), src.rend());
                    AI_CHECK(lbl == (src == rev ? 1 : 0));
                } else if (task == ai::rnn::TaskType::Sort) {
                    AI_CHECK(lbl == (std::is_sorted(src.begin(), src.end()) ? 1 : 0));
                } else {
                    const std::size_t plus = src.find('+');
                    AI_CHECK(plus != std::string::npos);
                    const int sum =
                        std::stoi(src.substr(0, plus)) + std::stoi(src.substr(plus + 1));
                    AI_CHECK(lbl == (sum % 2));
                }
            }
            AI_CHECK(c0 == c1);
        };
        verify_classify(s.train);
        verify_classify(s.val);
        verify_classify(s.test);
    }

    // Invalid generator calls and domain exhaustion
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            (void)ai::rnn::generate_task_data(
                ai::rnn::TaskType::File, ai::rnn::ModelMode::Seq2Seq, 4, 2, 2, 1U);
        },
        "File rejected in generate_task_data");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            (void)ai::rnn::generate_task_data(
                ai::rnn::TaskType::Reverse, ai::rnn::ModelMode::Seq2Seq, 0, 2, 2, 1U);
        },
        "zero train size rejected");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            (void)ai::rnn::generate_task_data(
                ai::rnn::TaskType::Reverse, ai::rnn::ModelMode::Seq2Seq, 4, 2, 2, 1U, 5, 3);
        },
        "min_len > max_len rejected");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            (void)ai::rnn::generate_task_data(
                ai::rnn::TaskType::Reverse, ai::rnn::ModelMode::Seq2Seq, 90, 20, 20, 1U, 1, 1);
        },
        "domain exhaustion rejected instead of leaking duplicates");

    // TSV loader
    ai::test::TempDirGuard tmp("rnn_data");
    {
        const auto p = tmp.file("seq2seq.tsv");
        std::ofstream out(p);
        out << "ab\tba\n"
            << "cd\tdc\n"
            << "\n"
            << "ef\tfe\n"
            << "gh\thg\n"
            << "ij\tji\n";
        out.close();
        const auto splits = ai::rnn::load_tsv_task_data(p, ai::rnn::ModelMode::Seq2Seq, 7U);
        AI_CHECK(splits.train.size() >= 1U && splits.val.size() >= 1U && splits.test.size() >= 1U);
        AI_CHECK(splits.train.size() + splits.val.size() + splits.test.size() == 5U);
        AI_CHECK(!ai::rnn::encode_vocab_bytes_hex(splits.tokenizer).empty());
    }
    {
        const auto p = tmp.file("bad_no_tab.tsv");
        std::ofstream out(p);
        out << "ab ba\ncd\tdc\nef\tfe\n";
        out.close();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)ai::rnn::load_tsv_task_data(p, ai::rnn::ModelMode::Seq2Seq, 1U); },
            "missing tab rejected");
    }
    {
        const auto p = tmp.file("bad_too_few.tsv");
        std::ofstream out(p);
        out << "ab\tba\ncd\tdc\n";
        out.close();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)ai::rnn::load_tsv_task_data(p, ai::rnn::ModelMode::Seq2Seq, 1U); },
            "fewer than 3 lines rejected");
    }
    {
        const auto p = tmp.file("bad_label.tsv");
        std::ofstream out(p);
        out << "ab\t0\ncd\txyz\nef\t1\n";
        out.close();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)ai::rnn::load_tsv_task_data(p, ai::rnn::ModelMode::Classify, 1U); },
            "non-integer classify label rejected");
    }
    ai::test::expect_throws<std::runtime_error>(
        [&]() {
            (void)ai::rnn::load_tsv_task_data(
                tmp.file("missing.tsv"), ai::rnn::ModelMode::Seq2Seq, 1U);
        },
        "missing TSV file throws runtime_error");

    // split_decoder_targets
    {
        std::vector<ai::SequenceSample> samples = {
            {{4, 5, ai::kEosTokenId}, {ai::kBosTokenId, 5, 4, ai::kEosTokenId}},
            {{6, ai::kEosTokenId}, {ai::kBosTokenId, 6, ai::kEosTokenId}},
        };
        const ai::PaddedBatch batch = ai::pad_collate(samples, ai::kPadTokenId, ai::kPadTokenId);
        const ai::rnn::DecoderBatchTensors dec = ai::rnn::split_decoder_targets(batch);
        AI_CHECK(dec.dec_inputs.shape() == ai::TensorShape({2, 3}));
        AI_CHECK(dec.dec_labels.shape() == ai::TensorShape({2, 3}));
        AI_CHECK(dec.target_padding_mask.shape() == ai::TensorShape({2, 3}));
        AI_CHECK(dec.dec_inputs.data()[0] == ai::kBosTokenId);
        AI_CHECK(dec.dec_inputs.data()[1] == 5);
        AI_CHECK(dec.dec_inputs.data()[2] == 4);
        AI_CHECK(dec.dec_labels.data()[0] == 5);
        AI_CHECK(dec.dec_labels.data()[1] == 4);
        AI_CHECK(dec.dec_labels.data()[2] == ai::kEosTokenId);
        // Row 1: [<bos>, 6, <eos>, <pad>] -> inputs [<bos>, 6, <eos>], labels [6, <eos>, <pad>]
        AI_CHECK(dec.dec_labels.data()[5] == ai::kPadTokenId);
        AI_CHECK(dec.target_padding_mask.data()[5] == 1);
    }
}

void check_param_finite_diff(const std::string& name,
                             ai::Parameter& param,
                             auto&& eval_loss,
                             std::uint32_t seed,
                             const char* msg) {
    const bool is_embedding = (name == "embedding.weight" || name == "src_embedding.weight" ||
                               name == "tgt_embedding.weight");
    if (!is_embedding) {
        ai::test::check_directional_finite_diff(
            param.data, param.grad, eval_loss, seed, 3U, 1e-3f, 2e-3f, 5e-3f, msg);
        return;
    }

    // padding_idx = 0 is intentionally pinned to zero gradient; verify row 0 grad == 0 and run
    // directional finite differences strictly over trainable rows [1, V).
    const std::size_t vocab = param.data.dim(0);
    const std::size_t dim = param.data.dim(1);
    const float* g_ptr = param.grad.data();
    for (std::size_t c = 0; c < dim; ++c) {
        AI_CHECK_MSG(g_ptr[c] == 0.0f, "padding_idx embedding grad must remain strictly 0");
    }
    if (vocab <= 1U) {
        return;
    }
    const std::size_t n = param.data.numel();
    float* w_ptr = param.data.data();
    std::vector<float> orig(w_ptr, w_ptr + n);
    std::vector<double> dir(n, 0.0);
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    constexpr double kEps = 1e-3;
    for (std::size_t d = 0; d < 3U; ++d) {
        double norm_sq = 0.0;
        for (std::size_t i = dim; i < n; ++i) {
            dir[i] = normal(rng);
            norm_sq += dir[i] * dir[i];
        }
        const double inv_norm = 1.0 / std::sqrt(norm_sq);
        double analytic = 0.0;
        for (std::size_t i = dim; i < n; ++i) {
            dir[i] *= inv_norm;
            analytic += static_cast<double>(g_ptr[i]) * dir[i];
        }
        for (std::size_t i = dim; i < n; ++i) {
            w_ptr[i] = static_cast<float>(static_cast<double>(orig[i]) + kEps * dir[i]);
        }
        const double lp = static_cast<double>(eval_loss());
        for (std::size_t i = dim; i < n; ++i) {
            w_ptr[i] = static_cast<float>(static_cast<double>(orig[i]) - kEps * dir[i]);
        }
        const double lm = static_cast<double>(eval_loss());
        std::copy(orig.begin(), orig.end(), w_ptr);
        const float numeric = static_cast<float>((lp - lm) / (2.0 * kEps));
        AI_CHECK_MSG(ai::test::approx_equal(static_cast<float>(analytic), numeric, 2e-3f, 5e-3f),
                     msg);
    }
}

void test_sequence_classifier() {
    for (const auto cell :
         {ai::rnn::CellType::RNN, ai::rnn::CellType::GRU, ai::rnn::CellType::LSTM}) {
        for (const bool bidir : {false, true}) {
            ai::rnn::ClassifierConfig cfg;
            cfg.vocab_size = 10;
            cfg.embed_dim = 4;
            cfg.hidden_size = 6;
            cfg.num_classes = 3;
            cfg.cell = cell;
            cfg.bidirectional = bidir;
            cfg.seed = 42U;

            ai::rnn::SequenceClassifier model(cfg);
            ai::test::expect_throws<std::logic_error>(
                [&]() {
                    ai::Tensor dummy(ai::TensorShape({1, 2}));
                    (void)model.forward(dummy);
                },
                "SequenceClassifier::forward(Tensor) unsupported");
            ai::test::expect_throws<std::logic_error>(
                [&]() {
                    ai::Tensor dummy(ai::TensorShape({1, 3}));
                    (void)model.backward(dummy);
                },
                "SequenceClassifier::backward(Tensor) unsupported");

            const ai::IntTensor ids =
                make_int_tensor(ai::TensorShape({2, 4}), {4, 5, 6, 0, 7, 8, 0, 0});
            const std::vector<std::size_t> lengths = {3U, 2U};
            const ai::Tensor logits = model.forward_tokens(ids, lengths);
            AI_CHECK(logits.shape() == ai::TensorShape({2, 3}));
            model.zero_grad();
            const ai::Tensor grad = make_random_weights(logits.shape(), 11U);
            ai::test::expect_throws<std::logic_error>(
                [&]() {
                    ai::NoGradGuard guard;
                    model.backward_tokens(grad);
                },
                "backward_tokens must throw under NoGradGuard");
            model.backward_tokens(grad);
            AI_CHECK(has_nonzero_finite_grad(find_param(model, "embedding.weight")));
            AI_CHECK(has_nonzero_finite_grad(find_param(model, "head.weight")));

            // Strict <pad> invariance applies to unidirectional encoders only (bidirectional
            // backward branch traverses trailing <pad> timesteps with non-zero biases).
            if (!bidir) {
                const ai::IntTensor short_ids = make_int_tensor(ai::TensorShape({1, 2}), {7, 8});
                const ai::IntTensor padded_ids =
                    make_int_tensor(ai::TensorShape({1, 5}), {7, 8, 0, 0, 0});
                const ai::Tensor out_short = model.forward_tokens(short_ids, {2U});
                const ai::Tensor out_padded = model.forward_tokens(padded_ids, {2U});
                AI_CHECK_MSG(ai::test::tensors_approx_equal(out_short, out_padded, 1e-6f, 1e-6f),
                             "unidirectional classifier must be strictly <pad>-invariant");
            }
        }
    }

    // Finite-difference check on bidirectional LSTM classifier
    {
        ai::rnn::ClassifierConfig cfg;
        cfg.vocab_size = 7;
        cfg.embed_dim = 4;
        cfg.hidden_size = 4;
        cfg.num_classes = 3;
        cfg.cell = ai::rnn::CellType::LSTM;
        cfg.bidirectional = true;
        cfg.seed = 21U;
        ai::rnn::SequenceClassifier model(cfg);

        const ai::IntTensor ids = make_int_tensor(ai::TensorShape({2, 3}), {4, 5, 0, 6, 4, 5});
        const std::vector<std::size_t> lengths = {2U, 3U};
        const ai::Tensor out = model.forward_tokens(ids, lengths);
        const ai::Tensor w = make_random_weights(out.shape(), 33U);
        model.zero_grad();
        model.backward_tokens(w);

        auto eval_loss = [&]() {
            return ai::test::weighted_loss(model.forward_tokens(ids, lengths), w);
        };
        for (auto& [name, param] : model.named_parameters()) {
            check_param_finite_diff(name, *param, eval_loss, 99U, name.c_str());
        }
    }
}

void test_seq2seq_shapes_and_grad_flow() {
    for (const auto cell :
         {ai::rnn::CellType::RNN, ai::rnn::CellType::GRU, ai::rnn::CellType::LSTM}) {
        for (const auto attn : {ai::rnn::AttentionType::None,
                                ai::rnn::AttentionType::Bahdanau,
                                ai::rnn::AttentionType::Luong}) {
            for (const bool bidir : {false, true}) {
                ai::rnn::Seq2SeqConfig cfg;
                cfg.src_vocab_size = 8;
                cfg.tgt_vocab_size = 8;
                cfg.embed_dim = 4;
                cfg.hidden_size = 5;
                cfg.cell = cell;
                cfg.attention = attn;
                cfg.bidirectional = bidir;
                cfg.seed = 55U;

                ai::rnn::Seq2Seq model(cfg);
                const ai::IntTensor src =
                    make_int_tensor(ai::TensorShape({2, 3}), {4, 5, 2, 6, 2, 0});
                const ai::IntTensor mask =
                    make_int_tensor(ai::TensorShape({2, 3}), {0, 0, 0, 0, 0, 1});
                const ai::IntTensor dec_in =
                    make_int_tensor(ai::TensorShape({2, 3}), {1, 5, 4, 1, 6, 2});

                for (const float tf : {1.0f, 0.0f}) {
                    model.zero_grad();
                    const auto out = model.forward_seq2seq(src, mask, dec_in, tf, nullptr);
                    AI_CHECK(out.logits.shape() == ai::TensorShape({2, 3, 8}));
                    if (attn == ai::rnn::AttentionType::None) {
                        AI_CHECK(!out.attn_weights.has_value());
                    } else {
                        AI_CHECK(out.attn_weights.has_value());
                        AI_CHECK(out.attn_weights->shape() == ai::TensorShape({2, 3, 3}));
                        // Padded source position (row 1, col 2) must receive zero attention weight
                        const float* aw = out.attn_weights->data();
                        for (std::size_t t = 0; t < 3U; ++t) {
                            AI_CHECK(aw[(std::size_t{1} * 3U + t) * 3U + 2U] == 0.0f);
                        }
                    }

                    const ai::Tensor g = make_random_weights(out.logits.shape(), 77U);
                    model.backward_seq2seq(g);
                    AI_CHECK_MSG(has_nonzero_finite_grad(find_param(model, "src_embedding.weight")),
                                 "gradient must reach src_embedding for both tf=1.0 and tf=0.0");
                    AI_CHECK(has_nonzero_finite_grad(find_param(model, "tgt_embedding.weight")));
                    AI_CHECK(has_nonzero_finite_grad(find_param(model, "output_proj.weight")));
                    if (bidir) {
                        AI_CHECK(has_nonzero_finite_grad(find_param(model, "enc_to_dec_h.weight")));
                        if (cell == ai::rnn::CellType::LSTM) {
                            AI_CHECK(
                                has_nonzero_finite_grad(find_param(model, "enc_to_dec_c.weight")));
                        }
                    }
                    if (attn == ai::rnn::AttentionType::Bahdanau) {
                        AI_CHECK(has_nonzero_finite_grad(find_param(model, "attention.w_q")));
                        AI_CHECK(has_nonzero_finite_grad(find_param(model, "attention.w_k")));
                        AI_CHECK(has_nonzero_finite_grad(find_param(model, "attention.v")));
                    } else if (attn == ai::rnn::AttentionType::Luong) {
                        AI_CHECK(has_nonzero_finite_grad(find_param(model, "attention.w_a")));
                    }
                }
            }
        }
    }

    // Intermediate teacher forcing determinism and validation, plus NoGradGuard check
    {
        ai::rnn::Seq2SeqConfig cfg;
        cfg.src_vocab_size = 7;
        cfg.tgt_vocab_size = 7;
        cfg.embed_dim = 4;
        cfg.hidden_size = 4;
        cfg.cell = ai::rnn::CellType::GRU;
        cfg.attention = ai::rnn::AttentionType::Bahdanau;
        cfg.bidirectional = false;
        cfg.seed = 13U;
        ai::rnn::Seq2Seq model(cfg);

        const ai::IntTensor src = make_int_tensor(ai::TensorShape({2, 3}), {4, 5, 2, 6, 4, 2});
        const ai::IntTensor dec_in =
            make_int_tensor(ai::TensorShape({2, 4}), {1, 5, 4, 2, 1, 4, 6, 2});

        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)model.forward_seq2seq(src, std::nullopt, dec_in, 0.5f, nullptr); },
            "intermediate tf requires non-null rng");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { (void)model.forward_seq2seq(src, std::nullopt, dec_in, 1.5f, nullptr); },
            "tf > 1 rejected");
        ai::test::expect_throws<std::logic_error>(
            [&]() {
                ai::Tensor dummy(ai::TensorShape({1, 2}));
                (void)model.forward(dummy);
            },
            "Seq2Seq::forward(Tensor) unsupported");

        std::mt19937 r1(1234U);
        std::mt19937 r2(1234U);
        const auto o1 = model.forward_seq2seq(src, std::nullopt, dec_in, 0.5f, &r1);
        const auto o2 = model.forward_seq2seq(src, std::nullopt, dec_in, 0.5f, &r2);
        AI_CHECK(ai::test::tensors_approx_equal(o1.logits, o2.logits, 0.0f, 0.0f));

        // backward_seq2seq must throw when NoGradGuard is active
        const ai::Tensor g = make_random_weights(o2.logits.shape(), 9U);
        ai::test::expect_throws<std::logic_error>(
            [&]() {
                ai::NoGradGuard guard;
                model.backward_seq2seq(g);
            },
            "backward_seq2seq must throw under NoGradGuard");

        // decode_greedy under NoGradGuard must preserve active forward cache and exclude bos/eos
        const auto decoded =
            model.decode_greedy(src, std::nullopt, 5U, ai::kBosTokenId, ai::kEosTokenId);
        AI_CHECK(decoded.size() == 2U);
        for (const auto& seq : decoded) {
            AI_CHECK(seq.size() <= 5U);
            for (const std::int32_t tok : seq) {
                AI_CHECK(tok != ai::kBosTokenId && tok != ai::kEosTokenId);
            }
        }
        // Prior forward_seq2seq cache must still be intact for backward_seq2seq!
        model.zero_grad();
        model.backward_seq2seq(g);
        AI_CHECK(has_nonzero_finite_grad(find_param(model, "src_embedding.weight")));
    }
}

void check_seq2seq_grad(const ai::rnn::Seq2SeqConfig& cfg,
                        const ai::IntTensor& src,
                        const std::optional<ai::IntTensor>& mask,
                        const ai::IntTensor& dec_in,
                        const char* label) {
    ai::rnn::Seq2Seq model(cfg);
    const auto out = model.forward_seq2seq(src, mask, dec_in, 1.0f, nullptr);
    const ai::Tensor w = make_random_weights(out.logits.shape(), 4242U);
    model.zero_grad();
    model.backward_seq2seq(w);

    auto eval_loss = [&]() {
        return ai::test::weighted_loss(
            model.forward_seq2seq(src, mask, dec_in, 1.0f, nullptr).logits, w);
    };
    for (auto& [name, param] : model.named_parameters()) {
        std::string full_msg = std::string(label) + ": " + name;
        check_param_finite_diff(name, *param, eval_loss, 31337U, full_msg.c_str());
    }
}

void test_seq2seq_grad_check() {
    const ai::IntTensor src = make_int_tensor(ai::TensorShape({2, 3}), {4, 5, 2, 6, 2, 0});
    const ai::IntTensor mask = make_int_tensor(ai::TensorShape({2, 3}), {0, 0, 0, 0, 0, 1});
    const ai::IntTensor dec_in = make_int_tensor(ai::TensorShape({2, 3}), {1, 5, 4, 1, 6, 2});

    // 1. Unidirectional GRU + Bahdanau with padding mask
    check_seq2seq_grad(
        {7, 7, 4, 4, ai::rnn::CellType::GRU, ai::rnn::AttentionType::Bahdanau, false, 10U},
        src,
        mask,
        dec_in,
        "GRU+Bahdanau+mask");
    // 2. Unidirectional RNN + Luong (General) with padding mask
    check_seq2seq_grad(
        {7, 7, 4, 4, ai::rnn::CellType::RNN, ai::rnn::AttentionType::Luong, false, 20U},
        src,
        mask,
        dec_in,
        "RNN+Luong+mask");
    // 3. Bidirectional LSTM + Bahdanau with tanh enc_to_dec_h and linear enc_to_dec_c bridges
    check_seq2seq_grad(
        {7, 7, 4, 4, ai::rnn::CellType::LSTM, ai::rnn::AttentionType::Bahdanau, true, 30U},
        src,
        mask,
        dec_in,
        "BiLSTM+Bahdanau+mask");
    // 4. Unidirectional GRU + None with padding mask (tests last_valid[b] gather gradient routing)
    check_seq2seq_grad(
        {7, 7, 4, 4, ai::rnn::CellType::GRU, ai::rnn::AttentionType::None, false, 40U},
        src,
        mask,
        dec_in,
        "GRU+None+mask");
}

void test_seq2seq_convergence_and_checkpoint() {
    const auto splits = ai::rnn::generate_task_data(
        ai::rnn::TaskType::Reverse, ai::rnn::ModelMode::Seq2Seq, 256, 64, 64, 42U, 2, 4);
    const auto vocab_size = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());

    ai::rnn::Seq2SeqConfig cfg;
    cfg.src_vocab_size = vocab_size;
    cfg.tgt_vocab_size = vocab_size;
    cfg.embed_dim = 16;
    cfg.hidden_size = 32;
    cfg.cell = ai::rnn::CellType::GRU;
    cfg.attention = ai::rnn::AttentionType::Bahdanau;
    cfg.bidirectional = false;
    cfg.seed = 42U;

    ai::rnn::Seq2Seq model(cfg);
    ai::AdamW optimizer(model.parameters(), 0.01f);

    ai::test::TempDirGuard tmp("rnn_ckpt");
    const auto ckpt_path = tmp.file("best_seq2seq.aicp");

    ai::rnn::RNNTrainOptions opts;
    opts.epochs = 25;
    opts.batch_size = 32;
    opts.seed = 42U;
    opts.teacher_forcing = 0.8f;
    opts.clip_norm = 5.0;
    opts.max_decode_len = splits.max_target_len + 2U;
    opts.save_checkpoint_path = ckpt_path;
    opts.checkpoint_metadata = {
        {"task", "reverse"},
        {"vocab_bytes_hex", ai::rnn::encode_vocab_bytes_hex(splits.tokenizer)},
    };

    const auto result =
        ai::rnn::train_seq2seq(model, optimizer, splits.train, opts, &splits.val, &splits.test);
    AI_CHECK(result.saved_checkpoint);
    AI_CHECK(result.history.size() == 25U);
    AI_CHECK(result.history.back().train_loss < result.history.front().train_loss * 0.25f);
    const auto eval_orig = ai::rnn::evaluate_seq2seq(model, splits.val, 32, opts.max_decode_len);
    std::cout << "[test_rnn_model] reverse seq2seq val_loss=" << eval_orig.loss
              << " exact_match=" << eval_orig.metric << "\n";
    AI_CHECK_MSG(eval_orig.metric > 0.85f,
                 "seq2seq+attention reverse validation exact-match must exceed 85%");

    // Round-trip save -> load -> decode identical
    ai::rnn::Seq2Seq reloaded(cfg);
    ai::AdamW reloaded_opt(reloaded.parameters(), 0.01f);
    ai::io::Metadata loaded_meta;
    ai::io::load_checkpoint(ckpt_path, reloaded, &reloaded_opt, nullptr, &loaded_meta);
    AI_CHECK(loaded_meta.at("vocab_bytes_hex") ==
             ai::rnn::encode_vocab_bytes_hex(splits.tokenizer));

    // Evaluate original from checkpoint weights too so both compare the exact best checkpoint!
    ai::io::load_checkpoint(ckpt_path, model, &optimizer, nullptr, nullptr);
    const auto eval_reloaded =
        ai::rnn::evaluate_seq2seq(reloaded, splits.val, 32, opts.max_decode_len);
    const auto eval_best = ai::rnn::evaluate_seq2seq(model, splits.val, 32, opts.max_decode_len);
    AI_CHECK(eval_best.loss == eval_reloaded.loss);
    AI_CHECK(eval_best.metric == eval_reloaded.metric);

    std::vector<std::size_t> all_idx(splits.val.size());
    for (std::size_t i = 0; i < all_idx.size(); ++i) {
        all_idx[i] = i;
    }
    const ai::PaddedBatch val_batch = splits.val.get_batch(all_idx);
    const auto pred1 =
        model.decode_greedy(val_batch.inputs, val_batch.padding_mask, opts.max_decode_len);
    const auto pred2 =
        reloaded.decode_greedy(val_batch.inputs, val_batch.padding_mask, opts.max_decode_len);
    AI_CHECK(pred1 == pred2);

    // Quick classify convergence check
    const auto cls_splits = ai::rnn::generate_task_data(
        ai::rnn::TaskType::Sort, ai::rnn::ModelMode::Classify, 200, 60, 60, 17U, 2, 5);
    ai::rnn::ClassifierConfig ccfg;
    ccfg.vocab_size = static_cast<Eigen::Index>(cls_splits.tokenizer.vocab_size());
    ccfg.embed_dim = 12;
    ccfg.hidden_size = 24;
    ccfg.num_classes = cls_splits.num_classes;
    ccfg.cell = ai::rnn::CellType::GRU;
    ccfg.bidirectional = false;
    ccfg.seed = 17U;
    ai::rnn::SequenceClassifier cls_model(ccfg);
    ai::AdamW cls_opt(cls_model.parameters(), 0.01f);
    ai::rnn::RNNTrainOptions cls_opts;
    cls_opts.epochs = 15;
    cls_opts.batch_size = 32;
    cls_opts.seed = 17U;
    cls_opts.clip_norm = 5.0;
    const auto cls_res = ai::rnn::train_classifier(
        cls_model, cls_opt, cls_splits.train, cls_opts, &cls_splits.val, &cls_splits.test);
    const auto val_metric = cls_res.history.back().val_metric;
    AI_CHECK(val_metric.has_value());
    if (val_metric.has_value()) {
        AI_CHECK(*val_metric > 0.75f);
    }
    AI_CHECK(cls_res.history.back().tokens_per_sec > 0.0);
    AI_CHECK(result.history.back().tokens_per_sec > 0.0);
}

void test_rnn_trainer_hardening() {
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

    // Seq2Seq non-finite gradient skips optimizer.step()
    {
        const auto splits = ai::rnn::generate_task_data(
            ai::rnn::TaskType::Reverse, ai::rnn::ModelMode::Seq2Seq, 32, 8, 8, 42U, 2, 4);
        const auto vocab = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());
        ai::rnn::Seq2SeqConfig cfg;
        cfg.src_vocab_size = vocab;
        cfg.tgt_vocab_size = vocab;
        cfg.embed_dim = 8;
        cfg.hidden_size = 8;
        cfg.seed = 42U;
        ai::rnn::Seq2Seq model(cfg);
        for (const auto& [name, ptr] : model.named_parameters()) {
            if (name == "output_proj.weight") {
                std::fill_n(
                    ptr->data.data(), ptr->data.numel(), std::numeric_limits<float>::infinity());
            }
        }
        const auto before = snapshot_params(model);
        ai::AdamW opt(model.parameters(), 1e-3f);
        ai::rnn::RNNTrainOptions opts;
        opts.epochs = 1;
        opts.batch_size = 16;
        opts.clip_norm = 5.0;
        const auto res = ai::rnn::train_seq2seq(model, opt, splits.train, opts, &splits.val);
        AI_CHECK(res.history[0].skipped_steps == 2U);
        AI_CHECK(opt.step_count() == 0U);
        AI_CHECK(!res.saved_checkpoint);
        AI_CHECK(params_equal(model, before));
        for (const auto& [name, ptr] : model.named_parameters()) {
            if (name != "output_proj.weight") {
                const float* p = ptr->data.data();
                for (std::size_t i = 0; i < ptr->data.numel(); ++i) {
                    AI_CHECK(std::isfinite(p[i]));
                }
            }
        }
    }

    // SequenceClassifier non-finite gradient skips optimizer.step()
    {
        const auto splits = ai::rnn::generate_task_data(
            ai::rnn::TaskType::Sort, ai::rnn::ModelMode::Classify, 32, 8, 8, 17U, 2, 4);
        ai::rnn::ClassifierConfig cfg;
        cfg.vocab_size = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());
        cfg.embed_dim = 8;
        cfg.hidden_size = 8;
        cfg.num_classes = splits.num_classes;
        cfg.seed = 17U;
        ai::rnn::SequenceClassifier model(cfg);
        for (const auto& [name, ptr] : model.named_parameters()) {
            if (name == "head.weight") {
                std::fill_n(
                    ptr->data.data(), ptr->data.numel(), std::numeric_limits<float>::infinity());
            }
        }
        const auto before = snapshot_params(model);
        ai::AdamW opt(model.parameters(), 1e-3f);
        ai::rnn::RNNTrainOptions opts;
        opts.epochs = 1;
        opts.batch_size = 16;
        opts.clip_norm = 5.0;
        const auto res = ai::rnn::train_classifier(model, opt, splits.train, opts, nullptr);
        AI_CHECK(res.history[0].skipped_steps == 2U);
        AI_CHECK(opt.step_count() == 0U);
        AI_CHECK(!res.saved_checkpoint);
        AI_CHECK(params_equal(model, before));
        for (const auto& [name, ptr] : model.named_parameters()) {
            if (name != "head.weight") {
                const float* p = ptr->data.data();
                for (std::size_t i = 0; i < ptr->data.numel(); ++i) {
                    AI_CHECK(std::isfinite(p[i]));
                }
            }
        }
    }

    // Resume shuffle parity: continuous 2-epoch run matches 1-epoch + checkpoint + 1-epoch resume
    ai::test::TempDirGuard tmp("rnn_resume_parity");
    {
        const auto splits = ai::rnn::generate_task_data(
            ai::rnn::TaskType::Sort, ai::rnn::ModelMode::Classify, 64, 16, 16, 99U, 2, 4);
        ai::rnn::ClassifierConfig cfg;
        cfg.vocab_size = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());
        cfg.embed_dim = 8;
        cfg.hidden_size = 8;
        cfg.num_classes = splits.num_classes;
        cfg.seed = 99U;

        ai::rnn::SequenceClassifier cont(cfg);
        ai::AdamW opt_cont(cont.parameters(), 1e-2f);
        ai::rnn::RNNTrainOptions cont_opts;
        cont_opts.epochs = 2;
        cont_opts.batch_size = 16;
        cont_opts.seed = 123U;
        cont_opts.clip_norm = 5.0;
        const auto cont_res =
            ai::rnn::train_classifier(cont, opt_cont, splits.train, cont_opts, &splits.val);

        const auto ckpt = tmp.file("cls_epoch1.aicp");
        ai::rnn::SequenceClassifier split_m(cfg);
        ai::AdamW opt_split(split_m.parameters(), 1e-2f);
        ai::rnn::RNNTrainOptions e1_opts = cont_opts;
        e1_opts.epochs = 1;
        e1_opts.save_checkpoint_path = ckpt;
        const auto e1_res =
            ai::rnn::train_classifier(split_m, opt_split, splits.train, e1_opts, &splits.val);
        AI_CHECK(e1_res.saved_checkpoint);

        ai::rnn::SequenceClassifier resumed(cfg);
        ai::AdamW opt_res(resumed.parameters(), 1e-2f);
        ai::io::load_checkpoint(ckpt, resumed, &opt_res, nullptr, nullptr);
        ai::rnn::RNNTrainOptions e2_opts = cont_opts;
        e2_opts.epochs = 1;
        e2_opts.start_epoch = 1;
        const auto e2_res =
            ai::rnn::train_classifier(resumed, opt_res, splits.train, e2_opts, &splits.val);
        AI_CHECK(e2_res.history[0].train_loss == cont_res.history[1].train_loss);
        AI_CHECK(params_equal(resumed, snapshot_params(cont)));
    }
    {
        const auto splits = ai::rnn::generate_task_data(
            ai::rnn::TaskType::Reverse, ai::rnn::ModelMode::Seq2Seq, 64, 16, 16, 77U, 2, 4);
        const auto vocab = static_cast<Eigen::Index>(splits.tokenizer.vocab_size());
        ai::rnn::Seq2SeqConfig cfg;
        cfg.src_vocab_size = vocab;
        cfg.tgt_vocab_size = vocab;
        cfg.embed_dim = 8;
        cfg.hidden_size = 8;
        cfg.seed = 77U;

        ai::rnn::Seq2Seq cont(cfg);
        ai::AdamW opt_cont(cont.parameters(), 1e-2f);
        ai::rnn::RNNTrainOptions cont_opts;
        cont_opts.epochs = 2;
        cont_opts.batch_size = 16;
        cont_opts.seed = 321U;
        cont_opts.teacher_forcing = 1.0f;
        cont_opts.clip_norm = 5.0;
        cont_opts.max_decode_len = splits.max_target_len + 2U;
        const auto cont_res =
            ai::rnn::train_seq2seq(cont, opt_cont, splits.train, cont_opts, &splits.val);

        const auto ckpt = tmp.file("s2s_epoch1.aicp");
        ai::rnn::Seq2Seq split_m(cfg);
        ai::AdamW opt_split(split_m.parameters(), 1e-2f);
        ai::rnn::RNNTrainOptions e1_opts = cont_opts;
        e1_opts.epochs = 1;
        e1_opts.save_checkpoint_path = ckpt;
        const auto e1_res =
            ai::rnn::train_seq2seq(split_m, opt_split, splits.train, e1_opts, &splits.val);
        AI_CHECK(e1_res.saved_checkpoint);

        ai::rnn::Seq2Seq resumed(cfg);
        ai::AdamW opt_res(resumed.parameters(), 1e-2f);
        ai::io::load_checkpoint(ckpt, resumed, &opt_res, nullptr, nullptr);
        ai::rnn::RNNTrainOptions e2_opts = cont_opts;
        e2_opts.epochs = 1;
        e2_opts.start_epoch = 1;
        const auto e2_res =
            ai::rnn::train_seq2seq(resumed, opt_res, splits.train, e2_opts, &splits.val);
        AI_CHECK(e2_res.history[0].train_loss == cont_res.history[1].train_loss);
        AI_CHECK(params_equal(resumed, snapshot_params(cont)));
    }
}

}  // namespace

int main() {
    test_rnn_cli();
    test_rnn_data();
    test_sequence_classifier();
    test_seq2seq_shapes_and_grad_flow();
    test_seq2seq_grad_check();
    test_seq2seq_convergence_and_checkpoint();
    test_rnn_trainer_hardening();
    std::cout << "test_rnn_model: PASS\n";
    return 0;
}
