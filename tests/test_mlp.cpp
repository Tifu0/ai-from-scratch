#include "mlp_cli.hpp"
#include "mlp_model.hpp"
#include "mlp_trainer.hpp"

#include "ai/activations.hpp"
#include "ai/data.hpp"
#include "ai/linear.hpp"
#include "ai/optimizers.hpp"
#include "ai/regularization.hpp"
#include "ai/sequential.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

ai::mlp::CLIConfig parse_vector(const std::vector<std::string>& args) {
    std::vector<std::string> owned = args;
    std::vector<char*> argv;
    argv.reserve(owned.size());
    for (std::string& s : owned) {
        argv.push_back(s.data());
    }
    return ai::mlp::parse_args(static_cast<int>(argv.size()), argv.data());
}

// Generates a 3-class concentric-rings dataset in 2D (strictly non-linearly separable).
ai::TensorDataset make_concentric_rings_dataset(Eigen::Index samples_per_class,
                                                float phase_offset) {
    constexpr float kTwoPi = 6.28318530718f;
    const std::size_t spc = static_cast<std::size_t>(samples_per_class);
    const std::size_t total = spc * 3;
    ai::Tensor inputs(ai::TensorShape({total, 2}));
    ai::IntTensor targets(ai::TensorShape({total}));

    const float radii[3] = {0.45f, 1.35f, 2.25f};
    std::size_t row = 0;
    for (int cls = 0; cls < 3; ++cls) {
        for (std::size_t i = 0; i < spc; ++i) {
            const float angle =
                phase_offset + kTwoPi * static_cast<float>(i) / static_cast<float>(spc);
            const float radial_jitter =
                0.08f * std::sin(3.0f * angle + static_cast<float>(cls));
            const float r = radii[cls] + radial_jitter;
            inputs.data()[row * 2 + 0] = r * std::cos(angle);
            inputs.data()[row * 2 + 1] = r * std::sin(angle);
            targets.data()[row] = cls;
            ++row;
        }
    }
    return ai::TensorDataset(std::move(inputs), std::move(targets));
}

void test_cli_defaults_and_parsing() {
    // 1. Default configuration.
    {
        const ai::mlp::CLIConfig cfg = parse_vector({"ai_mlp"});
        AI_CHECK_MSG(!cfg.show_help, "Default show_help must be false");
        AI_CHECK_MSG(cfg.data_dir == std::filesystem::path("data"), "Default data_dir mismatch");
        AI_CHECK_MSG(!cfg.train_images_path.has_value(), "Default train_images_path must be empty");
        AI_CHECK_MSG(!cfg.train_labels_path.has_value(), "Default train_labels_path must be empty");
        AI_CHECK_MSG(!cfg.test_images_path.has_value(), "Default test_images_path must be empty");
        AI_CHECK_MSG(!cfg.test_labels_path.has_value(), "Default test_labels_path must be empty");

        AI_CHECK_MSG(cfg.mlp.input_dim == 784, "Default mlp.input_dim must be 784");
        AI_CHECK_MSG(cfg.mlp.num_classes == 10, "Default mlp.num_classes must be 10");
        AI_CHECK_MSG(cfg.mlp.hidden_dims == std::vector<Eigen::Index>({256, 128}),
                     "Default mlp.hidden_dims must be {256, 128}");
        AI_CHECK_MSG(cfg.mlp.activation == ai::mlp::ActivationType::ReLU,
                     "Default mlp.activation must be ReLU");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.mlp.dropout, 0.0f, 1e-6f, 0.0f),
                     "Default mlp.dropout must be 0.0f");
        AI_CHECK_MSG(cfg.mlp.seed == 42U, "Default mlp.seed must be 42");

        AI_CHECK_MSG(cfg.optimizer.type == ai::mlp::OptimizerType::AdamW,
                     "Default optimizer.type must be AdamW");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.optimizer.lr, 1e-3f, 1e-6f, 0.0f),
                     "Default optimizer.lr must be 1e-3f");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.optimizer.momentum, 0.0f, 1e-6f, 0.0f),
                     "Default momentum must be 0");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.optimizer.weight_decay, 0.0f, 1e-6f, 0.0f),
                     "Default weight_decay must be 0");
        AI_CHECK_MSG(!cfg.optimizer.nesterov, "Default nesterov must be false");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.optimizer.beta1, 0.9f, 1e-6f, 0.0f),
                     "Default beta1 must be 0.9");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.optimizer.beta2, 0.999f, 1e-6f, 0.0f),
                     "Default beta2 must be 0.999");
        AI_CHECK_MSG(ai::test::approx_equal(cfg.optimizer.eps, 1e-8f, 1e-12f, 0.0f),
                     "Default eps must be 1e-8");

        AI_CHECK_MSG(cfg.train.batch_size == 64, "Default batch_size must be 64");
        AI_CHECK_MSG(cfg.train.epochs == 10, "Default epochs must be 10");
        AI_CHECK_MSG(cfg.train.seed == 42U, "Default train.seed must be 42");
        AI_CHECK_MSG(cfg.train.shuffle, "Default shuffle must be true");
        AI_CHECK_MSG(!cfg.train.drop_last, "Default drop_last must be false");
        AI_CHECK_MSG(!cfg.max_train_samples.has_value(), "Default max_train_samples must be nullopt");
        AI_CHECK_MSG(!cfg.max_test_samples.has_value(), "Default max_test_samples must be nullopt");
        AI_CHECK_MSG(!cfg.num_classes.has_value(), "Default num_classes must be nullopt");

        const ai::mlp::DatasetPaths paths = ai::mlp::resolve_dataset_paths(cfg);
        AI_CHECK_MSG(paths.train_images == std::filesystem::path("data") / "train-images-idx3-ubyte",
                     "Resolved default train_images path mismatch");
        AI_CHECK_MSG(paths.train_labels == std::filesystem::path("data") / "train-labels-idx1-ubyte",
                     "Resolved default train_labels path mismatch");
        AI_CHECK_MSG(paths.test_images == std::filesystem::path("data") / "t10k-images-idx3-ubyte",
                     "Resolved default test_images path mismatch");
        AI_CHECK_MSG(paths.test_labels == std::filesystem::path("data") / "t10k-labels-idx1-ubyte",
                     "Resolved default test_labels path mismatch");
    }

    // 2. Smart SGD default lr and explicit --lr override in both orders.
    {
        const auto sgd_default = parse_vector({"ai_mlp", "--optimizer", "sgd"});
        AI_CHECK_MSG(sgd_default.optimizer.type == ai::mlp::OptimizerType::SGD,
                     "Optimizer should be SGD");
        AI_CHECK_MSG(ai::test::approx_equal(sgd_default.optimizer.lr, 0.05f, 1e-6f, 0.0f),
                     "SGD without explicit --lr must default to 0.05f");

        const auto sgd_explicit_after =
            parse_vector({"ai_mlp", "--optimizer", "sgd", "--lr", "0.01"});
        AI_CHECK_MSG(ai::test::approx_equal(sgd_explicit_after.optimizer.lr, 0.01f, 1e-6f, 0.0f),
                     "Explicit --lr after --optimizer sgd must override smart default");

        const auto sgd_explicit_before =
            parse_vector({"ai_mlp", "--lr", "0.02", "--optimizer", "sgd"});
        AI_CHECK_MSG(ai::test::approx_equal(sgd_explicit_before.optimizer.lr, 0.02f, 1e-6f, 0.0f),
                     "Explicit --lr before --optimizer sgd must override smart default");

        const auto adam_default = parse_vector({"ai_mlp", "--optimizer", "adam"});
        AI_CHECK_MSG(adam_default.optimizer.type == ai::mlp::OptimizerType::Adam,
                     "Optimizer should be Adam");
        AI_CHECK_MSG(ai::test::approx_equal(adam_default.optimizer.lr, 1e-3f, 1e-6f, 0.0f),
                     "Adam default lr must remain 1e-3f");
    }

    // 3. Parsing --hidden, all activations, full options, and --help.
    {
        const auto linear_cfg = parse_vector({"ai_mlp", "--hidden", "none"});
        AI_CHECK_MSG(linear_cfg.mlp.hidden_dims.empty(), "--hidden none must produce empty hidden_dims");

        const auto multi_cfg = parse_vector({
            "ai_mlp",
            "--data-dir", "custom_data",
            "--train-images", "tr_img.idx",
            "--test-labels", "te_lbl.idx",
            "--hidden", "128,64,32",
            "--activation", "gelu",
            "--dropout", "0.25",
            "--optimizer", "adamw",
            "--lr", "0.002",
            "--weight-decay", "0.01",
            "--beta1", "0.85",
            "--beta2", "0.99",
            "--eps", "1e-6",
            "--batch-size", "32",
            "--epochs", "7",
            "--seed", "777",
            "--max-train", "1000",
            "--max-test", "200",
            "--num-classes", "26",
            "--no-shuffle",
            "--drop-last"
        });
        AI_CHECK_MSG(multi_cfg.data_dir == std::filesystem::path("custom_data"), "data_dir mismatch");
        AI_CHECK_MSG(multi_cfg.mlp.hidden_dims == std::vector<Eigen::Index>({128, 64, 32}),
                     "hidden_dims 128,64,32 mismatch");
        AI_CHECK_MSG(multi_cfg.mlp.activation == ai::mlp::ActivationType::GELU, "activation gelu mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(multi_cfg.mlp.dropout, 0.25f, 1e-6f, 0.0f), "dropout mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(multi_cfg.optimizer.weight_decay, 0.01f, 1e-6f, 0.0f),
                     "weight_decay mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(multi_cfg.optimizer.beta1, 0.85f, 1e-6f, 0.0f), "beta1 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(multi_cfg.optimizer.beta2, 0.99f, 1e-6f, 0.0f), "beta2 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(multi_cfg.optimizer.eps, 1e-6f, 1e-10f, 0.0f), "eps mismatch");
        AI_CHECK_MSG(multi_cfg.train.batch_size == 32, "batch_size mismatch");
        AI_CHECK_MSG(multi_cfg.train.epochs == 7, "epochs mismatch");
        AI_CHECK_MSG(multi_cfg.mlp.seed == 777U && multi_cfg.train.seed == 777U,
                     "--seed must set both mlp.seed and train.seed");
        AI_CHECK_MSG(multi_cfg.max_train_samples == 1000, "max_train_samples mismatch");
        AI_CHECK_MSG(multi_cfg.max_test_samples == 200, "max_test_samples mismatch");
        AI_CHECK_MSG(multi_cfg.num_classes == 26 && multi_cfg.mlp.num_classes == 26,
                     "--num-classes must set both CLIConfig::num_classes and mlp.num_classes");
        AI_CHECK_MSG(!multi_cfg.train.shuffle, "--no-shuffle must disable shuffle");
        AI_CHECK_MSG(multi_cfg.train.drop_last, "--drop-last must enable drop_last");

        const auto sgd_opts_cfg = parse_vector({
            "ai_mlp", "--optimizer", "sgd", "--momentum", "0.9", "--nesterov", "--weight-decay", "1e-4"
        });
        AI_CHECK_MSG(sgd_opts_cfg.optimizer.type == ai::mlp::OptimizerType::SGD,
                     "sgd_opts_cfg optimizer mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(sgd_opts_cfg.optimizer.momentum, 0.9f, 1e-6f, 0.0f),
                     "SGD momentum mismatch");
        AI_CHECK_MSG(sgd_opts_cfg.optimizer.nesterov, "SGD nesterov mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(sgd_opts_cfg.optimizer.weight_decay, 1e-4f, 1e-6f, 0.0f),
                     "SGD weight_decay mismatch");

        const auto subnormal_cfg = parse_vector({"ai_mlp", "--lr", "1e-40"});
        AI_CHECK_MSG(std::isfinite(subnormal_cfg.optimizer.lr) && subnormal_cfg.optimizer.lr > 0.0f,
                     "Valid float32 subnormal --lr 1e-40 must be accepted");

        ai::test::expect_throws<std::invalid_argument>(
            []() { static_cast<void>(ai::mlp::parse_args(0, nullptr)); },
            "parse_args(0, nullptr) must throw std::invalid_argument");

        const ai::mlp::DatasetPaths resolved = ai::mlp::resolve_dataset_paths(multi_cfg);
        AI_CHECK_MSG(resolved.train_images == std::filesystem::path("tr_img.idx"),
                     "Explicit train_images path must override data_dir");
        AI_CHECK_MSG(resolved.train_labels ==
                         std::filesystem::path("custom_data") / "train-labels-idx1-ubyte",
                     "Omitted train_labels must resolve inside custom data_dir");
        AI_CHECK_MSG(resolved.test_images ==
                         std::filesystem::path("custom_data") / "t10k-images-idx3-ubyte",
                     "Omitted test_images must resolve inside custom data_dir");
        AI_CHECK_MSG(resolved.test_labels == std::filesystem::path("te_lbl.idx"),
                     "Explicit test_labels path must override data_dir");
    }

    // 4. All activation names and help flags.
    {
        const struct {
            const char* name;
            ai::mlp::ActivationType expected;
        } cases[] = {
            {"relu", ai::mlp::ActivationType::ReLU},
            {"leaky_relu", ai::mlp::ActivationType::LeakyReLU},
            {"elu", ai::mlp::ActivationType::ELU},
            {"sigmoid", ai::mlp::ActivationType::Sigmoid},
            {"tanh", ai::mlp::ActivationType::Tanh},
            {"silu", ai::mlp::ActivationType::SiLU},
            {"gelu", ai::mlp::ActivationType::GELU},
        };
        for (const auto& c : cases) {
            const auto cfg = parse_vector({"ai_mlp", "--activation", c.name});
            AI_CHECK_MSG(cfg.mlp.activation == c.expected, "Activation string parse mismatch");
        }

        const auto help_long = parse_vector({"ai_mlp", "--help"});
        const auto help_short = parse_vector({"ai_mlp", "-h"});
        AI_CHECK_MSG(help_long.show_help && help_short.show_help, "--help and -h must set show_help");
        const std::string usage = ai::mlp::usage_text("ai_mlp");
        AI_CHECK_MSG(usage.find("--hidden") != std::string::npos &&
                         usage.find("--optimizer") != std::string::npos,
                     "usage_text must document CLI flags");

        AI_CHECK_MSG(ai::mlp::to_string(ai::mlp::ActivationType::SiLU) == "silu",
                     "to_string(SiLU) mismatch");
        AI_CHECK_MSG(ai::mlp::to_string(static_cast<ai::mlp::ActivationType>(99)) == "unknown",
                     "to_string invalid ActivationType must return unknown");
        AI_CHECK_MSG(ai::mlp::to_string(ai::mlp::OptimizerType::AdamW) == "adamw",
                     "to_string(AdamW) mismatch");
        AI_CHECK_MSG(ai::mlp::to_string(static_cast<ai::mlp::OptimizerType>(99)) == "unknown",
                     "to_string invalid OptimizerType must return unknown");
    }
}

void test_cli_validation_errors() {
    const std::vector<std::vector<std::string>> invalid_invocations = {
        {"ai_mlp", "--unknown-flag"},
        {"ai_mlp", "unexpected_positional"},
        {"ai_mlp", "--data-dir", ""},
        {"ai_mlp", "--train-images", ""},
        {"ai_mlp", "--train-labels", ""},
        {"ai_mlp", "--test-images", ""},
        {"ai_mlp", "--test-labels", ""},
        {"ai_mlp", "--epochs"},
        {"ai_mlp", "--lr"},
        {"ai_mlp", "--hidden"},
        {"ai_mlp", "--hidden", ""},
        {"ai_mlp", "--hidden", "128,"},
        {"ai_mlp", "--hidden", ",128"},
        {"ai_mlp", "--hidden", "128,,64"},
        {"ai_mlp", "--hidden", "0"},
        {"ai_mlp", "--hidden", "128,-4"},
        {"ai_mlp", "--hidden", "128,abc"},
        {"ai_mlp", "--activation", "swish"},
        {"ai_mlp", "--optimizer", "rmsprop"},
        {"ai_mlp", "--dropout", "-0.1"},
        {"ai_mlp", "--dropout", "1.0"},
        {"ai_mlp", "--dropout", "nan"},
        {"ai_mlp", "--lr", "-0.01"},
        {"ai_mlp", "--lr", "inf"},
        {"ai_mlp", "--momentum", "-0.5"},
        {"ai_mlp", "--weight-decay", "-1e-4"},
        {"ai_mlp", "--beta1", "-0.1"},
        {"ai_mlp", "--beta1", "1.0"},
        {"ai_mlp", "--beta2", "1.0"},
        {"ai_mlp", "--eps", "0.0"},
        {"ai_mlp", "--eps", "-1e-8"},
        {"ai_mlp", "--batch-size", "0"},
        {"ai_mlp", "--batch-size", "-16"},
        {"ai_mlp", "--epochs", "0"},
        {"ai_mlp", "--epochs", "-3"},
        {"ai_mlp", "--seed", "-1"},
        {"ai_mlp", "--seed", "not_a_number"},
        {"ai_mlp", "--max-train", "0"},
        {"ai_mlp", "--max-test", "-1"},
        {"ai_mlp", "--num-classes", "0"},
        {"ai_mlp", "--lr", "  0.01"},
        {"ai_mlp", "--lr", "\t0.01"},
        {"ai_mlp", "--lr", "0x1p-2"},
        {"ai_mlp", "--lr", "1e-50"},
        {"ai_mlp", "--lr", "0.01abc"},
        {"ai_mlp", "--optimizer", "adamw", "--momentum", "0.9"},
        {"ai_mlp", "--momentum", "0.9", "--optimizer", "adamw"},
        {"ai_mlp", "--optimizer", "adam", "--nesterov"},
        {"ai_mlp", "--nesterov", "--optimizer", "adamw"},
        {"ai_mlp", "--optimizer", "sgd", "--beta1", "0.8"},
        {"ai_mlp", "--beta2", "0.99", "--optimizer", "sgd"},
        {"ai_mlp", "--optimizer", "sgd", "--eps", "1e-7"},
    };

    for (const auto& args : invalid_invocations) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(parse_vector(args)); },
            "Invalid CLI argument must throw std::invalid_argument");
    }

    char prog[] = "ai_mlp";
    char* bad_argv[] = {prog, nullptr};
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::mlp::parse_args(2, bad_argv)); },
        "Null argv entry must throw std::invalid_argument");
}

void test_model_and_optimizer_factories() {
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::ReLU) == ai::InitStrategy::He,
                 "ReLU must recommend He");
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::LeakyReLU) == ai::InitStrategy::He,
                 "LeakyReLU must recommend He");
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::ELU) == ai::InitStrategy::He,
                 "ELU must recommend He");
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::SiLU) == ai::InitStrategy::He,
                 "SiLU must recommend He");
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::GELU) == ai::InitStrategy::He,
                 "GELU must recommend He");
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::Sigmoid) == ai::InitStrategy::Xavier,
                 "Sigmoid must recommend Xavier");
    AI_CHECK_MSG(ai::mlp::recommended_init(ai::mlp::ActivationType::Tanh) == ai::InitStrategy::Xavier,
                 "Tanh must recommend Xavier");

    // 2. Linear baseline (0 hidden layers)
    {
        ai::mlp::MLPConfig cfg;
        cfg.input_dim = 8;
        cfg.num_classes = 4;
        cfg.hidden_dims = {};
        cfg.dropout = 0.3f;
        const auto model = ai::mlp::build_mlp(cfg);
        AI_CHECK_MSG(model->size() == 1, "Linear baseline must contain only 1 Linear layer");
        const auto* out_lin = dynamic_cast<const ai::Linear*>(&model->at(0));
        AI_CHECK_MSG(out_lin != nullptr, "Layer 0 must be Linear");
        AI_CHECK_MSG(out_lin->in_features() == 8 && out_lin->out_features() == 4,
                     "Linear baseline dimensions mismatch");
    }

    // 3. Single hidden layer with dropout == 0.0f
    {
        ai::mlp::MLPConfig cfg;
        cfg.input_dim = 6;
        cfg.num_classes = 3;
        cfg.hidden_dims = {12};
        cfg.activation = ai::mlp::ActivationType::GELU;
        cfg.dropout = 0.0f;
        const auto model = ai::mlp::build_mlp(cfg);
        AI_CHECK_MSG(model->size() == 3, "1-hidden MLP without dropout must have 3 modules");
        AI_CHECK_MSG(dynamic_cast<const ai::Linear*>(&model->at(0)) != nullptr, "Expected Linear at 0");
        const auto* gelu = dynamic_cast<const ai::GELU*>(&model->at(1));
        AI_CHECK_MSG(gelu != nullptr && gelu->approximation() == ai::GeluApproximation::Exact,
                     "Expected exact GELU at 1");
        AI_CHECK_MSG(dynamic_cast<const ai::Linear*>(&model->at(2)) != nullptr, "Expected Linear at 2");
    }

    // 4. Multi-hidden with dropout > 0.0f and distinct layer seeds
    {
        ai::mlp::MLPConfig cfg;
        cfg.input_dim = 10;
        cfg.num_classes = 5;
        cfg.hidden_dims = {16, 16, 16};
        cfg.activation = ai::mlp::ActivationType::SiLU;
        cfg.dropout = 0.2f;
        cfg.seed = 99U;

        const auto m1 = ai::mlp::build_mlp(cfg);
        const auto m2 = ai::mlp::build_mlp(cfg);
        AI_CHECK_MSG(m1->size() == 10, "3-hidden MLP with dropout must have 10 modules");
        AI_CHECK_MSG(dynamic_cast<const ai::Linear*>(&m1->at(0)) != nullptr, "Expected Linear at 0");
        AI_CHECK_MSG(dynamic_cast<const ai::SiLU*>(&m1->at(1)) != nullptr, "Expected SiLU at 1");
        const auto* d1 = dynamic_cast<const ai::Dropout*>(&m1->at(2));
        AI_CHECK_MSG(d1 != nullptr && ai::test::approx_equal(d1->p(), 0.2f, 1e-6f, 0.0f),
                     "Expected Dropout(0.2) at 2");
        AI_CHECK_MSG(dynamic_cast<const ai::Linear*>(&m1->at(3)) != nullptr, "Expected Linear at 3");
        AI_CHECK_MSG(dynamic_cast<const ai::SiLU*>(&m1->at(4)) != nullptr, "Expected SiLU at 4");
        const auto* d2 = dynamic_cast<const ai::Dropout*>(&m1->at(5));
        AI_CHECK_MSG(d2 != nullptr && ai::test::approx_equal(d2->p(), 0.2f, 1e-6f, 0.0f),
                     "Expected Dropout(0.2) at 5");
        AI_CHECK_MSG(dynamic_cast<const ai::Linear*>(&m1->at(6)) != nullptr, "Expected Linear at 6");
        AI_CHECK_MSG(dynamic_cast<const ai::SiLU*>(&m1->at(7)) != nullptr, "Expected SiLU at 7");
        const auto* d3 = dynamic_cast<const ai::Dropout*>(&m1->at(8));
        AI_CHECK_MSG(d3 != nullptr && ai::test::approx_equal(d3->p(), 0.2f, 1e-6f, 0.0f),
                     "Expected Dropout(0.2) at 8");
        AI_CHECK_MSG(dynamic_cast<const ai::Linear*>(&m1->at(9)) != nullptr,
                     "Expected output Linear at 9");

        const auto* l3 = dynamic_cast<const ai::Linear*>(&m1->at(3));
        const auto* l6 = dynamic_cast<const ai::Linear*>(&m1->at(6));
        AI_CHECK_MSG(l3 != nullptr && l6 != nullptr, "Expected Linear layers at 3 and 6");
        AI_CHECK_MSG(l3->weight().shape() == l6->weight().shape(),
                     "Same-shape hidden layers must share identical weight dimensions");
        AI_CHECK_MSG(l3->weight().shape() == ai::TensorShape({16, 16}),
                     "Hidden layers at 3 and 6 must have (16, 16) weight matrices");
        AI_CHECK_MSG(!ai::test::tensors_approx_equal(l3->weight().data, l6->weight().data, 1e-6f, 0.0f),
                     "Different layers must receive distinct deterministic seeds");

        const ai::Tensor x(ai::TensorShape({4, 10}), 1.0f);
        const ai::Tensor y1_train = m1->forward(x);
        const ai::Tensor y2_train = m2->forward(x);
        AI_CHECK_MSG(y1_train.shape() == y2_train.shape(),
                     "Identical MLPConfig forward outputs must have matching dimensions");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y1_train, y2_train, 0.0f, 0.0f),
                     "Identical MLPConfig must produce bitwise reproducible forward passes");

        cfg.seed = 100U;
        const auto m3 = ai::mlp::build_mlp(cfg);
        m1->set_training(false);
        m3->set_training(false);
        const ai::Tensor y1_eval = m1->forward(x);
        const ai::Tensor y3_eval = m3->forward(x);
        AI_CHECK_MSG(y1_eval.shape() == y3_eval.shape(),
                     "Different-seed MLP forward outputs must have matching dimensions");
        AI_CHECK_MSG(!ai::test::tensors_approx_equal(y1_eval, y3_eval, 1e-6f, 0.0f),
                     "Different seeds must yield distinct initializations");
    }

    // 5. All activation types build cleanly
    {
        auto verify_act = [](ai::mlp::ActivationType act, auto check_fn) {
            ai::mlp::MLPConfig cfg;
            cfg.input_dim = 4;
            cfg.num_classes = 2;
            cfg.hidden_dims = {8};
            cfg.activation = act;
            const auto model = ai::mlp::build_mlp(cfg);
            AI_CHECK_MSG(model->size() == 3, "1-hidden MLP must have 3 modules");
            AI_CHECK_MSG(check_fn(&model->at(1)), "Built MLP concrete activation module mismatch");
            AI_CHECK_MSG(model->forward(ai::Tensor(ai::TensorShape({3, 4}), 1.0f)).shape() ==
                             ai::TensorShape({3, 2}),
                         "Built MLP forward output shape mismatch");
        };
        verify_act(ai::mlp::ActivationType::ReLU,
                   [](const ai::Module* m) { return dynamic_cast<const ai::ReLU*>(m) != nullptr; });
        verify_act(ai::mlp::ActivationType::LeakyReLU,
                   [](const ai::Module* m) { return dynamic_cast<const ai::LeakyReLU*>(m) != nullptr; });
        verify_act(ai::mlp::ActivationType::ELU,
                   [](const ai::Module* m) { return dynamic_cast<const ai::ELU*>(m) != nullptr; });
        verify_act(ai::mlp::ActivationType::Sigmoid,
                   [](const ai::Module* m) { return dynamic_cast<const ai::Sigmoid*>(m) != nullptr; });
        verify_act(ai::mlp::ActivationType::Tanh,
                   [](const ai::Module* m) { return dynamic_cast<const ai::Tanh*>(m) != nullptr; });
        verify_act(ai::mlp::ActivationType::SiLU,
                   [](const ai::Module* m) { return dynamic_cast<const ai::SiLU*>(m) != nullptr; });
        verify_act(ai::mlp::ActivationType::GELU,
                   [](const ai::Module* m) { return dynamic_cast<const ai::GELU*>(m) != nullptr; });
    }

    // 6. Invalid MLPConfig
    {
        ai::mlp::MLPConfig bad;
        bad.input_dim = 0;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); }, "input_dim <= 0 must throw");

        bad = {};
        bad.num_classes = 0;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); }, "num_classes <= 0 must throw");

        bad = {};
        bad.hidden_dims = {32, 0};
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); }, "hidden_dim <= 0 must throw");

        bad = {};
        bad.dropout = -0.05f;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); }, "dropout < 0 must throw");

        bad = {};
        bad.dropout = 1.0f;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); }, "dropout >= 1 must throw");

        bad = {};
        bad.dropout = std::numeric_limits<float>::quiet_NaN();
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); }, "NaN dropout must throw");

        bad = {};
        bad.activation = static_cast<ai::mlp::ActivationType>(99);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_mlp(bad)); },
            "Invalid ActivationType must throw");
    }

    // 7. build_optimizer factory and validations
    {
        ai::mlp::MLPConfig mlp_cfg;
        mlp_cfg.input_dim = 4;
        mlp_cfg.num_classes = 2;
        mlp_cfg.hidden_dims = {8};
        const auto model = ai::mlp::build_mlp(mlp_cfg);

        ai::mlp::OptimizerConfig sgd_cfg;
        sgd_cfg.type = ai::mlp::OptimizerType::SGD;
        sgd_cfg.lr = 0.05f;
        sgd_cfg.momentum = 0.9f;
        sgd_cfg.weight_decay = 1e-4f;
        sgd_cfg.nesterov = true;
        const auto sgd_opt = ai::mlp::build_optimizer(sgd_cfg, model->parameters());
        const auto* sgd = dynamic_cast<const ai::SGD*>(sgd_opt.get());
        AI_CHECK_MSG(sgd != nullptr && ai::test::approx_equal(sgd->lr(), 0.05f, 1e-6f, 0.0f) &&
                         ai::test::approx_equal(sgd->momentum(), 0.9f, 1e-6f, 0.0f) && sgd->nesterov(),
                     "build_optimizer SGD mismatch");

        ai::mlp::OptimizerConfig adam_cfg;
        adam_cfg.type = ai::mlp::OptimizerType::Adam;
        adam_cfg.lr = 2e-3f;
        adam_cfg.beta1 = 0.8f;
        adam_cfg.beta2 = 0.95f;
        adam_cfg.eps = 1e-6f;
        adam_cfg.weight_decay = 1e-3f;
        const auto adam_opt = ai::mlp::build_optimizer(adam_cfg, model->parameters());
        const auto* adam = dynamic_cast<const ai::Adam*>(adam_opt.get());
        AI_CHECK_MSG(adam != nullptr && ai::test::approx_equal(adam->lr(), 2e-3f, 1e-6f, 0.0f) &&
                         ai::test::approx_equal(adam->beta1(), 0.8f, 1e-6f, 0.0f),
                     "build_optimizer Adam mismatch");

        ai::mlp::OptimizerConfig adamw_cfg;
        adamw_cfg.type = ai::mlp::OptimizerType::AdamW;
        const auto adamw_opt = ai::mlp::build_optimizer(adamw_cfg, model->parameters());
        AI_CHECK_MSG(dynamic_cast<const ai::AdamW*>(adamw_opt.get()) != nullptr,
                     "build_optimizer AdamW mismatch");

        ai::mlp::OptimizerConfig bad_opt;
        bad_opt.type = static_cast<ai::mlp::OptimizerType>(99);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_optimizer(bad_opt, model->parameters())); },
            "Invalid OptimizerType must throw");

        ai::mlp::OptimizerConfig bad_nesterov;
        bad_nesterov.type = ai::mlp::OptimizerType::SGD;
        bad_nesterov.momentum = 0.0f;
        bad_nesterov.nesterov = true;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_optimizer(bad_nesterov, model->parameters())); },
            "SGD with nesterov=true and momentum=0 must throw");

        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::build_optimizer(adamw_cfg, {nullptr})); },
            "Null Parameter* must throw");
    }
}

void test_trainer_validation_and_lifecycle() {
    const ai::TensorDataset train_ds = make_concentric_rings_dataset(10, 0.0f);
    const ai::TensorDataset val_ds = make_concentric_rings_dataset(4, 0.1f);
    const ai::TensorDataset wrong_dim_ds(
        ai::Tensor(ai::TensorShape({6, 5}), 1.0f),
        ai::IntTensor(ai::TensorShape({6}), std::int32_t{0}));

    ai::mlp::MLPConfig mlp_cfg;
    mlp_cfg.input_dim = 2;
    mlp_cfg.num_classes = 3;
    mlp_cfg.hidden_dims = {16};
    mlp_cfg.dropout = 0.1f;

    auto model = ai::mlp::build_mlp(mlp_cfg);
    auto opt = ai::mlp::build_optimizer(ai::mlp::OptimizerConfig{}, model->parameters());

    // 1. Validation failures
    {
        ai::Sequential empty_model;
        ai::SGD empty_opt({}, 0.01f);
        ai::mlp::TrainConfig cfg;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::train_mlp(empty_model, empty_opt, train_ds, cfg)); },
            "Empty model must throw std::invalid_argument");

        ai::mlp::TrainConfig bad_batch = cfg;
        bad_batch.batch_size = 0;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::train_mlp(*model, *opt, train_ds, bad_batch)); },
            "batch_size <= 0 must throw");

        ai::mlp::TrainConfig bad_epochs = cfg;
        bad_epochs.epochs = 0;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::train_mlp(*model, *opt, train_ds, bad_epochs)); },
            "epochs <= 0 must throw");

        ai::mlp::TrainConfig zero_batches = cfg;
        zero_batches.batch_size = train_ds.size() + 1;
        zero_batches.drop_last = true;
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::train_mlp(*model, *opt, train_ds, zero_batches)); },
            "drop_last with batch_size > dataset size must throw");

        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::mlp::train_mlp(*model, *opt, train_ds, cfg, &wrong_dim_ds)); },
            "val_dataset sample_shape mismatch must throw");

        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(
                    ai::mlp::train_mlp(*model, *opt, train_ds, cfg, nullptr, &wrong_dim_ds));
            },
            "test_dataset sample_shape mismatch must throw");
    }

    // 2. Callback invocation, optional val/test absence, and training mode preservation
    {
        ai::mlp::TrainConfig cfg;
        cfg.batch_size = 10;
        cfg.epochs = 3;
        cfg.seed = 11U;

        std::vector<int> seen_epochs;
        model->set_training(false);
        const ai::mlp::TrainSummary summary = ai::mlp::train_mlp(
            *model, *opt, train_ds, cfg, &val_ds, nullptr,
            [&](const ai::mlp::EpochMetrics& m) {
                seen_epochs.push_back(m.epoch);
                AI_CHECK_MSG(model->is_training(),
                             "Model training mode must be restored to true after val evaluation");
                AI_CHECK_MSG(m.val_metrics.has_value(),
                             "val_metrics must be populated when val_ds != null");
                AI_CHECK_MSG(m.elapsed_seconds >= 0.0, "elapsed_seconds must be non-negative");
            });

        AI_CHECK_MSG(seen_epochs == std::vector<int>({1, 2, 3}),
                     "EpochCallback must be invoked once per epoch with 1-based indices");
        AI_CHECK_MSG(summary.history.size() == 3, "history size must equal epochs");
        AI_CHECK_MSG(!summary.test_metrics.has_value(),
                     "test_metrics must be nullopt when test_dataset == nullptr");
        AI_CHECK_MSG(model->is_training(), "Model must remain in training mode after train_mlp");

        const ai::mlp::TrainSummary no_val_summary =
            ai::mlp::train_mlp(*model, *opt, train_ds, cfg);
        AI_CHECK_MSG(!no_val_summary.history[0].val_metrics.has_value(),
                     "val_metrics must be nullopt when val_dataset == nullptr");
    }
}

void test_trainer_convergence_and_determinism() {
    const ai::TensorDataset train_ds = make_concentric_rings_dataset(60, 0.0f);
    const ai::TensorDataset val_ds = make_concentric_rings_dataset(20, 0.15f);
    const ai::TensorDataset test_ds = make_concentric_rings_dataset(20, 0.30f);

    // 1. AdamW convergence and bitwise determinism
    {
        ai::mlp::MLPConfig mlp_cfg;
        mlp_cfg.input_dim = 2;
        mlp_cfg.num_classes = 3;
        mlp_cfg.hidden_dims = {32, 32};
        mlp_cfg.activation = ai::mlp::ActivationType::ReLU;
        mlp_cfg.dropout = 0.0f;
        mlp_cfg.seed = 42U;

        ai::mlp::OptimizerConfig opt_cfg;
        opt_cfg.type = ai::mlp::OptimizerType::AdamW;
        opt_cfg.lr = 1e-2f;
        opt_cfg.weight_decay = 1e-4f;

        ai::mlp::TrainConfig train_cfg;
        train_cfg.batch_size = 32;
        train_cfg.epochs = 45;
        train_cfg.seed = 42U;

        auto m1 = ai::mlp::build_mlp(mlp_cfg);
        auto o1 = ai::mlp::build_optimizer(opt_cfg, m1->parameters());
        const ai::mlp::TrainSummary s1 =
            ai::mlp::train_mlp(*m1, *o1, train_ds, train_cfg, &val_ds, &test_ds);

        AI_CHECK_MSG(s1.history.size() == 45, "Expected 45 history entries");
        AI_CHECK_MSG(std::isfinite(s1.history.back().train_loss), "Final train_loss must be finite");
        AI_CHECK_MSG(s1.history.back().train_loss < s1.history.front().train_loss * 0.3f,
                     "AdamW train_loss must drop substantially on concentric rings");
        const auto& final_val = s1.history.back().val_metrics;
        AI_CHECK_MSG(final_val.has_value(), "AdamW validation metrics must be present");
        if (final_val.has_value()) {
            AI_CHECK_MSG(final_val->accuracy > 0.90f, "AdamW validation accuracy must exceed 0.90");
        }
        AI_CHECK_MSG(s1.test_metrics.has_value(), "AdamW test metrics must be present");
        if (s1.test_metrics.has_value()) {
            AI_CHECK_MSG(s1.test_metrics->accuracy > 0.90f, "AdamW test accuracy must exceed 0.90");
            AI_CHECK_MSG(s1.test_metrics->total_samples == test_ds.size(),
                         "test_metrics total_samples mismatch");
        }

        auto m2 = ai::mlp::build_mlp(mlp_cfg);
        auto o2 = ai::mlp::build_optimizer(opt_cfg, m2->parameters());
        const ai::mlp::TrainSummary s2 =
            ai::mlp::train_mlp(*m2, *o2, train_ds, train_cfg, &val_ds, &test_ds);

        AI_CHECK_MSG(s1.test_metrics.has_value() && s2.test_metrics.has_value(),
                     "Test metrics must be present for determinism check");
        if (s1.test_metrics.has_value() && s2.test_metrics.has_value()) {
            AI_CHECK_MSG(s1.history.back().train_loss == s2.history.back().train_loss &&
                             s1.test_metrics->loss == s2.test_metrics->loss &&
                             s1.test_metrics->correct_samples == s2.test_metrics->correct_samples,
                         "Training with identical seeds must be bitwise deterministic");
        }
    }

    // 2. SGD + Momentum + Nesterov + Dropout convergence
    {
        ai::mlp::MLPConfig mlp_cfg;
        mlp_cfg.input_dim = 2;
        mlp_cfg.num_classes = 3;
        mlp_cfg.hidden_dims = {48, 48};
        mlp_cfg.activation = ai::mlp::ActivationType::GELU;
        mlp_cfg.dropout = 0.1f;
        mlp_cfg.seed = 123U;

        ai::mlp::OptimizerConfig opt_cfg;
        opt_cfg.type = ai::mlp::OptimizerType::SGD;
        opt_cfg.lr = 0.05f;
        opt_cfg.momentum = 0.9f;
        opt_cfg.nesterov = true;

        ai::mlp::TrainConfig train_cfg;
        train_cfg.batch_size = 30;
        train_cfg.epochs = 70;
        train_cfg.seed = 123U;

        auto model = ai::mlp::build_mlp(mlp_cfg);
        auto opt = ai::mlp::build_optimizer(opt_cfg, model->parameters());
        const ai::mlp::TrainSummary summary =
            ai::mlp::train_mlp(*model, *opt, train_ds, train_cfg, &val_ds, &test_ds);

        AI_CHECK_MSG(summary.history.back().train_loss < summary.history.front().train_loss * 0.4f,
                     "SGD+Nesterov+Dropout train_loss must drop substantially");
        AI_CHECK_MSG(summary.test_metrics.has_value() && summary.test_metrics->accuracy > 0.90f,
                     "SGD+Nesterov+Dropout test accuracy must exceed 0.90");
        AI_CHECK_MSG(model->is_training(), "Training mode must be preserved after test evaluation");
    }

    // 3. train_mlp with shuffle=false and drop_last=true
    {
        ai::mlp::MLPConfig mlp_cfg;
        mlp_cfg.input_dim = 2;
        mlp_cfg.num_classes = 3;
        mlp_cfg.hidden_dims = {16};
        mlp_cfg.activation = ai::mlp::ActivationType::SiLU;
        mlp_cfg.seed = 55U;

        ai::mlp::OptimizerConfig opt_cfg;
        opt_cfg.type = ai::mlp::OptimizerType::AdamW;
        opt_cfg.lr = 1e-2f;

        ai::mlp::TrainConfig train_cfg;
        train_cfg.batch_size = 12;
        train_cfg.epochs = 10;
        train_cfg.shuffle = false;
        train_cfg.drop_last = true;
        train_cfg.seed = 999U;

        auto m1 = ai::mlp::build_mlp(mlp_cfg);
        auto o1 = ai::mlp::build_optimizer(opt_cfg, m1->parameters());
        const ai::mlp::TrainSummary s1 =
            ai::mlp::train_mlp(*m1, *o1, train_ds, train_cfg, nullptr, &test_ds);

        train_cfg.seed = 111U;
        auto m2 = ai::mlp::build_mlp(mlp_cfg);
        auto o2 = ai::mlp::build_optimizer(opt_cfg, m2->parameters());
        const ai::mlp::TrainSummary s2 =
            ai::mlp::train_mlp(*m2, *o2, train_ds, train_cfg, nullptr, &test_ds);

        AI_CHECK_MSG(s1.history.size() == 10, "drop_last training must complete 10 epochs");
        AI_CHECK_MSG(s1.history.back().train_loss < s1.history.front().train_loss,
                     "train_mlp with shuffle=false and drop_last=true must decrease loss");
        AI_CHECK_MSG(s1.history.back().train_loss == s2.history.back().train_loss,
                     "shuffle=false training must ignore train_cfg.seed");
    }
}

}  // namespace

int main() {
    test_cli_defaults_and_parsing();
    test_cli_validation_errors();
    test_model_and_optimizer_factories();
    test_trainer_validation_and_lifecycle();
    test_trainer_convergence_and_determinism();

    std::cout << "All MLP tests passed!\n";
    return 0;
}
