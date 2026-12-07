#include "mlp_cli.hpp"
#include "mlp_model.hpp"
#include "mlp_trainer.hpp"

#include "ai/activations.hpp"
#include "ai/data.hpp"
#include "ai/linear.hpp"
#include "ai/optimizers.hpp"
#include "ai/regularization.hpp"
#include "ai/sequential.hpp"

#include <Eigen/Dense>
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

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "Test assertion failed: " << message << '\n';
        std::abort();
    }
}

template <typename ExceptionType, typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        threw = true;
    }
    check(threw, message);
}

bool approx_equal(float a, float b, float abs_tol = 1e-6f) {
    return std::abs(a - b) <= abs_tol;
}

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
    const Eigen::Index total = samples_per_class * 3;
    Eigen::MatrixXf inputs(total, 2);
    Eigen::VectorXi targets(total);

    const float radii[3] = {0.45f, 1.35f, 2.25f};
    Eigen::Index row = 0;
    for (int cls = 0; cls < 3; ++cls) {
        for (Eigen::Index i = 0; i < samples_per_class; ++i) {
            const float angle =
                phase_offset +
                kTwoPi * static_cast<float>(i) / static_cast<float>(samples_per_class);
            const float radial_jitter =
                0.08f * std::sin(3.0f * angle + static_cast<float>(cls));
            const float r = radii[cls] + radial_jitter;
            inputs(row, 0) = r * std::cos(angle);
            inputs(row, 1) = r * std::sin(angle);
            targets(row) = cls;
            ++row;
        }
    }
    return ai::TensorDataset(std::move(inputs), std::move(targets));
}

void test_cli_defaults_and_parsing() {
    // 1. Default configuration.
    {
        const ai::mlp::CLIConfig cfg = parse_vector({"ai_mlp"});
        check(!cfg.show_help, "Default show_help must be false");
        check(cfg.data_dir == std::filesystem::path("data"), "Default data_dir mismatch");
        check(!cfg.train_images_path.has_value(), "Default train_images_path must be empty");
        check(!cfg.train_labels_path.has_value(), "Default train_labels_path must be empty");
        check(!cfg.test_images_path.has_value(), "Default test_images_path must be empty");
        check(!cfg.test_labels_path.has_value(), "Default test_labels_path must be empty");

        check(cfg.mlp.input_dim == 784, "Default mlp.input_dim must be 784");
        check(cfg.mlp.num_classes == 10, "Default mlp.num_classes must be 10");
        check(cfg.mlp.hidden_dims == std::vector<Eigen::Index>({256, 128}),
              "Default mlp.hidden_dims must be {256, 128}");
        check(cfg.mlp.activation == ai::mlp::ActivationType::ReLU,
              "Default mlp.activation must be ReLU");
        check(approx_equal(cfg.mlp.dropout, 0.0f), "Default mlp.dropout must be 0.0f");
        check(cfg.mlp.seed == 42U, "Default mlp.seed must be 42");

        check(cfg.optimizer.type == ai::mlp::OptimizerType::AdamW,
              "Default optimizer.type must be AdamW");
        check(approx_equal(cfg.optimizer.lr, 1e-3f), "Default optimizer.lr must be 1e-3f");
        check(approx_equal(cfg.optimizer.momentum, 0.0f), "Default momentum must be 0");
        check(approx_equal(cfg.optimizer.weight_decay, 0.0f), "Default weight_decay must be 0");
        check(!cfg.optimizer.nesterov, "Default nesterov must be false");
        check(approx_equal(cfg.optimizer.beta1, 0.9f), "Default beta1 must be 0.9");
        check(approx_equal(cfg.optimizer.beta2, 0.999f), "Default beta2 must be 0.999");
        check(approx_equal(cfg.optimizer.eps, 1e-8f, 1e-12f), "Default eps must be 1e-8");

        check(cfg.train.batch_size == 64, "Default batch_size must be 64");
        check(cfg.train.epochs == 10, "Default epochs must be 10");
        check(cfg.train.seed == 42U, "Default train.seed must be 42");
        check(cfg.train.shuffle, "Default shuffle must be true");
        check(!cfg.train.drop_last, "Default drop_last must be false");
        check(!cfg.max_train_samples.has_value(), "Default max_train_samples must be nullopt");
        check(!cfg.max_test_samples.has_value(), "Default max_test_samples must be nullopt");
        check(!cfg.num_classes.has_value(), "Default num_classes must be nullopt");

        const ai::mlp::DatasetPaths paths = ai::mlp::resolve_dataset_paths(cfg);
        check(paths.train_images == std::filesystem::path("data") / "train-images-idx3-ubyte",
              "Resolved default train_images path mismatch");
        check(paths.train_labels == std::filesystem::path("data") / "train-labels-idx1-ubyte",
              "Resolved default train_labels path mismatch");
        check(paths.test_images == std::filesystem::path("data") / "t10k-images-idx3-ubyte",
              "Resolved default test_images path mismatch");
        check(paths.test_labels == std::filesystem::path("data") / "t10k-labels-idx1-ubyte",
              "Resolved default test_labels path mismatch");
    }

    // 2. Smart SGD default lr and explicit --lr override in both orders.
    {
        const auto sgd_default = parse_vector({"ai_mlp", "--optimizer", "sgd"});
        check(sgd_default.optimizer.type == ai::mlp::OptimizerType::SGD,
              "Optimizer should be SGD");
        check(approx_equal(sgd_default.optimizer.lr, 0.05f),
              "SGD without explicit --lr must default to 0.05f");

        const auto sgd_explicit_after =
            parse_vector({"ai_mlp", "--optimizer", "sgd", "--lr", "0.01"});
        check(approx_equal(sgd_explicit_after.optimizer.lr, 0.01f),
              "Explicit --lr after --optimizer sgd must override smart default");

        const auto sgd_explicit_before =
            parse_vector({"ai_mlp", "--lr", "0.02", "--optimizer", "sgd"});
        check(approx_equal(sgd_explicit_before.optimizer.lr, 0.02f),
              "Explicit --lr before --optimizer sgd must override smart default");

        const auto adam_default = parse_vector({"ai_mlp", "--optimizer", "adam"});
        check(adam_default.optimizer.type == ai::mlp::OptimizerType::Adam,
              "Optimizer should be Adam");
        check(approx_equal(adam_default.optimizer.lr, 1e-3f),
              "Adam default lr must remain 1e-3f");
    }

    // 3. Parsing --hidden, all activations, full options, and --help.
    {
        const auto linear_cfg = parse_vector({"ai_mlp", "--hidden", "none"});
        check(linear_cfg.mlp.hidden_dims.empty(), "--hidden none must produce empty hidden_dims");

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
            "--momentum", "0.9",
            "--nesterov",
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
        check(multi_cfg.data_dir == std::filesystem::path("custom_data"), "data_dir mismatch");
        check(multi_cfg.mlp.hidden_dims == std::vector<Eigen::Index>({128, 64, 32}),
              "hidden_dims 128,64,32 mismatch");
        check(multi_cfg.mlp.activation == ai::mlp::ActivationType::GELU, "activation gelu mismatch");
        check(approx_equal(multi_cfg.mlp.dropout, 0.25f), "dropout mismatch");
        check(multi_cfg.optimizer.nesterov, "nesterov mismatch");
        check(approx_equal(multi_cfg.optimizer.weight_decay, 0.01f), "weight_decay mismatch");
        check(approx_equal(multi_cfg.optimizer.beta1, 0.85f), "beta1 mismatch");
        check(approx_equal(multi_cfg.optimizer.beta2, 0.99f), "beta2 mismatch");
        check(approx_equal(multi_cfg.optimizer.eps, 1e-6f, 1e-10f), "eps mismatch");
        check(multi_cfg.train.batch_size == 32, "batch_size mismatch");
        check(multi_cfg.train.epochs == 7, "epochs mismatch");
        check(multi_cfg.mlp.seed == 777U && multi_cfg.train.seed == 777U,
              "--seed must set both mlp.seed and train.seed");
        check(multi_cfg.max_train_samples == 1000, "max_train_samples mismatch");
        check(multi_cfg.max_test_samples == 200, "max_test_samples mismatch");
        check(multi_cfg.num_classes == 26 && multi_cfg.mlp.num_classes == 26,
              "--num-classes must set both CLIConfig::num_classes and mlp.num_classes");
        check(!multi_cfg.train.shuffle, "--no-shuffle must disable shuffle");
        check(multi_cfg.train.drop_last, "--drop-last must enable drop_last");

        const ai::mlp::DatasetPaths resolved = ai::mlp::resolve_dataset_paths(multi_cfg);
        check(resolved.train_images == std::filesystem::path("tr_img.idx"),
              "Explicit train_images path must override data_dir");
        check(resolved.train_labels ==
                  std::filesystem::path("custom_data") / "train-labels-idx1-ubyte",
              "Omitted train_labels must resolve inside custom data_dir");
        check(resolved.test_images ==
                  std::filesystem::path("custom_data") / "t10k-images-idx3-ubyte",
              "Omitted test_images must resolve inside custom data_dir");
        check(resolved.test_labels == std::filesystem::path("te_lbl.idx"),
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
            check(cfg.mlp.activation == c.expected, "Activation string parse mismatch");
        }

        const auto help_long = parse_vector({"ai_mlp", "--help"});
        const auto help_short = parse_vector({"ai_mlp", "-h"});
        check(help_long.show_help && help_short.show_help, "--help and -h must set show_help");
        const std::string usage = ai::mlp::usage_text("ai_mlp");
        check(usage.find("--hidden") != std::string::npos &&
                  usage.find("--optimizer") != std::string::npos,
              "usage_text must document CLI flags");
    }
}

void test_cli_validation_errors() {
    const std::vector<std::vector<std::string>> invalid_invocations = {
        {"ai_mlp", "--unknown-flag"},
        {"ai_mlp", "unexpected_positional"},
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
    };

    for (const auto& args : invalid_invocations) {
        expect_throws<std::invalid_argument>(
            [&]() { (void)parse_vector(args); },
            "Invalid CLI argument must throw std::invalid_argument");
    }
}

void test_model_and_optimizer_factories() {
    // 1. recommended_init mapping.
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::ReLU) == ai::InitStrategy::He,
          "ReLU must recommend He");
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::LeakyReLU) == ai::InitStrategy::He,
          "LeakyReLU must recommend He");
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::ELU) == ai::InitStrategy::He,
          "ELU must recommend He");
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::SiLU) == ai::InitStrategy::He,
          "SiLU must recommend He");
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::GELU) == ai::InitStrategy::He,
          "GELU must recommend He");
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::Sigmoid) == ai::InitStrategy::Xavier,
          "Sigmoid must recommend Xavier");
    check(ai::mlp::recommended_init(ai::mlp::ActivationType::Tanh) == ai::InitStrategy::Xavier,
          "Tanh must recommend Xavier");

    // 2. Linear baseline (0 hidden layers): no Dropout added even if dropout > 0.
    {
        ai::mlp::MLPConfig cfg;
        cfg.input_dim = 8;
        cfg.num_classes = 4;
        cfg.hidden_dims = {};
        cfg.dropout = 0.3f;
        const auto model = ai::mlp::build_mlp(cfg);
        check(model->size() == 1, "Linear baseline must contain only 1 Linear layer");
        const auto* out_lin = dynamic_cast<const ai::Linear*>(&model->at(0));
        check(out_lin != nullptr, "Layer 0 must be Linear");
        check(out_lin->in_features() == 8 && out_lin->out_features() == 4,
              "Linear baseline dimensions mismatch");
    }

    // 3. Single hidden layer with dropout == 0.0f: Linear -> Act -> Linear (no Dropout).
    {
        ai::mlp::MLPConfig cfg;
        cfg.input_dim = 6;
        cfg.num_classes = 3;
        cfg.hidden_dims = {12};
        cfg.activation = ai::mlp::ActivationType::GELU;
        cfg.dropout = 0.0f;
        const auto model = ai::mlp::build_mlp(cfg);
        check(model->size() == 3, "1-hidden MLP without dropout must have 3 modules");
        check(dynamic_cast<const ai::Linear*>(&model->at(0)) != nullptr, "Expected Linear at 0");
        const auto* gelu = dynamic_cast<const ai::GELU*>(&model->at(1));
        check(gelu != nullptr && gelu->approximation() == ai::GeluApproximation::Exact,
              "Expected exact GELU at 1");
        check(dynamic_cast<const ai::Linear*>(&model->at(2)) != nullptr, "Expected Linear at 2");
    }

    // 4. Multi-hidden with dropout > 0.0f and distinct layer seeds.
    {
        ai::mlp::MLPConfig cfg;
        cfg.input_dim = 10;
        cfg.num_classes = 5;
        cfg.hidden_dims = {16, 16};
        cfg.activation = ai::mlp::ActivationType::SiLU;
        cfg.dropout = 0.2f;
        cfg.seed = 99U;

        const auto m1 = ai::mlp::build_mlp(cfg);
        const auto m2 = ai::mlp::build_mlp(cfg);
        check(m1->size() == 7, "2-hidden MLP with dropout must have 7 modules");
        check(dynamic_cast<const ai::Linear*>(&m1->at(0)) != nullptr, "Expected Linear at 0");
        check(dynamic_cast<const ai::SiLU*>(&m1->at(1)) != nullptr, "Expected SiLU at 1");
        const auto* d1 = dynamic_cast<const ai::Dropout*>(&m1->at(2));
        check(d1 != nullptr && approx_equal(d1->p(), 0.2f), "Expected Dropout(0.2) at 2");
        check(dynamic_cast<const ai::Linear*>(&m1->at(3)) != nullptr, "Expected Linear at 3");
        check(dynamic_cast<const ai::SiLU*>(&m1->at(4)) != nullptr, "Expected SiLU at 4");
        const auto* d2 = dynamic_cast<const ai::Dropout*>(&m1->at(5));
        check(d2 != nullptr && approx_equal(d2->p(), 0.2f), "Expected Dropout(0.2) at 5");
        check(dynamic_cast<const ai::Linear*>(&m1->at(6)) != nullptr, "Expected output Linear at 6");

        // Distinct seeds across same-shape hidden layers.
        const auto* l0 = dynamic_cast<const ai::Linear*>(&m1->at(0));
        const auto* l3 = dynamic_cast<const ai::Linear*>(&m1->at(3));
        check(!l0->weight().data.isApprox(l3->weight().data),
              "Different layers must receive distinct deterministic seeds");

        // Exact reproducibility for identical seed.
        const Eigen::MatrixXf x = Eigen::MatrixXf::Ones(4, 10);
        check(m1->forward(x).isApprox(m2->forward(x), 0.0f),
              "Identical MLPConfig must produce bitwise reproducible forward passes");

        // Divergence for different seed.
        cfg.seed = 100U;
        const auto m3 = ai::mlp::build_mlp(cfg);
        m1->set_training(false);
        m3->set_training(false);
        check(!m1->forward(x).isApprox(m3->forward(x)),
              "Different seeds must yield distinct initializations");
    }

    // 5. All activation types build cleanly.
    {
        const ai::mlp::ActivationType acts[] = {
            ai::mlp::ActivationType::ReLU,
            ai::mlp::ActivationType::LeakyReLU,
            ai::mlp::ActivationType::ELU,
            ai::mlp::ActivationType::Sigmoid,
            ai::mlp::ActivationType::Tanh,
            ai::mlp::ActivationType::SiLU,
            ai::mlp::ActivationType::GELU,
        };
        for (const auto act : acts) {
            ai::mlp::MLPConfig cfg;
            cfg.input_dim = 4;
            cfg.num_classes = 2;
            cfg.hidden_dims = {8};
            cfg.activation = act;
            const auto model = ai::mlp::build_mlp(cfg);
            check(model->forward(Eigen::MatrixXf::Ones(3, 4)).cols() == 2,
                  "Built MLP forward output shape mismatch");
        }
    }

    // 6. Invalid MLPConfig throws std::invalid_argument.
    {
        ai::mlp::MLPConfig bad;
        bad.input_dim = 0;
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "input_dim <= 0 must throw");

        bad = {};
        bad.num_classes = 0;
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "num_classes <= 0 must throw");

        bad = {};
        bad.hidden_dims = {32, 0};
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "hidden_dim <= 0 must throw");

        bad = {};
        bad.dropout = -0.05f;
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "dropout < 0 must throw");

        bad = {};
        bad.dropout = 1.0f;
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "dropout >= 1 must throw");

        bad = {};
        bad.dropout = std::numeric_limits<float>::quiet_NaN();
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "NaN dropout must throw");

        bad = {};
        bad.activation = static_cast<ai::mlp::ActivationType>(99);
        expect_throws<std::invalid_argument>([&]() { (void)ai::mlp::build_mlp(bad); },
                                             "Invalid ActivationType must throw");
    }

    // 7. build_optimizer factory and validations.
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
        check(sgd != nullptr && approx_equal(sgd->lr(), 0.05f) &&
                  approx_equal(sgd->momentum(), 0.9f) && sgd->nesterov(),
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
        check(adam != nullptr && approx_equal(adam->lr(), 2e-3f) &&
                  approx_equal(adam->beta1(), 0.8f),
              "build_optimizer Adam mismatch");

        ai::mlp::OptimizerConfig adamw_cfg;
        adamw_cfg.type = ai::mlp::OptimizerType::AdamW;
        const auto adamw_opt = ai::mlp::build_optimizer(adamw_cfg, model->parameters());
        check(dynamic_cast<const ai::AdamW*>(adamw_opt.get()) != nullptr,
              "build_optimizer AdamW mismatch");

        ai::mlp::OptimizerConfig bad_opt;
        bad_opt.type = static_cast<ai::mlp::OptimizerType>(99);
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::build_optimizer(bad_opt, model->parameters()); },
            "Invalid OptimizerType must throw");

        ai::mlp::OptimizerConfig bad_nesterov;
        bad_nesterov.type = ai::mlp::OptimizerType::SGD;
        bad_nesterov.momentum = 0.0f;
        bad_nesterov.nesterov = true;
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::build_optimizer(bad_nesterov, model->parameters()); },
            "SGD with nesterov=true and momentum=0 must throw");

        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::build_optimizer(adamw_cfg, {nullptr}); },
            "Null Parameter* must throw");
    }
}

void test_trainer_validation_and_lifecycle() {
    const ai::TensorDataset train_ds = make_concentric_rings_dataset(10, 0.0f);
    const ai::TensorDataset val_ds = make_concentric_rings_dataset(4, 0.1f);
    const ai::TensorDataset wrong_dim_ds(Eigen::MatrixXf::Ones(6, 5),
                                         Eigen::VectorXi::Zero(6));

    ai::mlp::MLPConfig mlp_cfg;
    mlp_cfg.input_dim = 2;
    mlp_cfg.num_classes = 3;
    mlp_cfg.hidden_dims = {16};
    mlp_cfg.dropout = 0.1f;

    auto model = ai::mlp::build_mlp(mlp_cfg);
    auto opt = ai::mlp::build_optimizer(ai::mlp::OptimizerConfig{}, model->parameters());

    // 1. Validation failures.
    {
        ai::Sequential empty_model;
        ai::SGD empty_opt({}, 0.01f);
        ai::mlp::TrainConfig cfg;
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::train_mlp(empty_model, empty_opt, train_ds, cfg); },
            "Empty model must throw std::invalid_argument");

        ai::mlp::TrainConfig bad_batch = cfg;
        bad_batch.batch_size = 0;
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::train_mlp(*model, *opt, train_ds, bad_batch); },
            "batch_size <= 0 must throw");

        ai::mlp::TrainConfig bad_epochs = cfg;
        bad_epochs.epochs = 0;
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::train_mlp(*model, *opt, train_ds, bad_epochs); },
            "epochs <= 0 must throw");

        ai::mlp::TrainConfig zero_batches = cfg;
        zero_batches.batch_size = train_ds.size() + 1;
        zero_batches.drop_last = true;
        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::train_mlp(*model, *opt, train_ds, zero_batches); },
            "drop_last with batch_size > dataset size must throw");

        expect_throws<std::invalid_argument>(
            [&]() { (void)ai::mlp::train_mlp(*model, *opt, train_ds, cfg, &wrong_dim_ds); },
            "val_dataset feature_dim mismatch must throw");

        expect_throws<std::invalid_argument>(
            [&]() {
                (void)ai::mlp::train_mlp(*model, *opt, train_ds, cfg, nullptr, &wrong_dim_ds);
            },
            "test_dataset feature_dim mismatch must throw");
    }

    // 2. Callback invocation, optional val/test absence, and training mode preservation.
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
                check(model->is_training(),
                      "Model training mode must be restored to true after val evaluation");
                check(m.val_metrics.has_value(), "val_metrics must be populated when val_ds != null");
                check(m.elapsed_seconds >= 0.0, "elapsed_seconds must be non-negative");
            });

        check(seen_epochs == std::vector<int>({1, 2, 3}),
              "EpochCallback must be invoked once per epoch with 1-based indices");
        check(summary.history.size() == 3, "history size must equal epochs");
        check(!summary.test_metrics.has_value(),
              "test_metrics must be nullopt when test_dataset == nullptr");
        check(model->is_training(), "Model must remain in training mode after train_mlp");

        const ai::mlp::TrainSummary no_val_summary =
            ai::mlp::train_mlp(*model, *opt, train_ds, cfg);
        check(!no_val_summary.history[0].val_metrics.has_value(),
              "val_metrics must be nullopt when val_dataset == nullptr");
    }
}

void test_trainer_convergence_and_determinism() {
    const ai::TensorDataset train_ds = make_concentric_rings_dataset(60, 0.0f);
    const ai::TensorDataset val_ds = make_concentric_rings_dataset(20, 0.15f);
    const ai::TensorDataset test_ds = make_concentric_rings_dataset(20, 0.30f);

    // 1. AdamW convergence and bitwise determinism.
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

        check(s1.history.size() == 45, "Expected 45 history entries");
        check(std::isfinite(s1.history.back().train_loss), "Final train_loss must be finite");
        check(s1.history.back().train_loss < s1.history.front().train_loss * 0.3f,
              "AdamW train_loss must drop substantially on concentric rings");
        check(s1.history.back().val_metrics.has_value() &&
                  s1.history.back().val_metrics->accuracy > 0.90f,
              "AdamW validation accuracy must exceed 0.90");
        check(s1.test_metrics.has_value() && s1.test_metrics->accuracy > 0.90f,
              "AdamW test accuracy must exceed 0.90");
        check(s1.test_metrics->total_samples == test_ds.size(),
              "test_metrics total_samples mismatch");

        auto m2 = ai::mlp::build_mlp(mlp_cfg);
        auto o2 = ai::mlp::build_optimizer(opt_cfg, m2->parameters());
        const ai::mlp::TrainSummary s2 =
            ai::mlp::train_mlp(*m2, *o2, train_ds, train_cfg, &val_ds, &test_ds);

        check(s1.history.back().train_loss == s2.history.back().train_loss &&
                  s1.test_metrics->loss == s2.test_metrics->loss &&
                  s1.test_metrics->correct_samples == s2.test_metrics->correct_samples,
              "Training with identical seeds must be bitwise deterministic");
    }

    // 2. SGD + Momentum + Nesterov + Dropout convergence.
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

        check(summary.history.back().train_loss < summary.history.front().train_loss * 0.4f,
              "SGD+Nesterov+Dropout train_loss must drop substantially");
        check(summary.test_metrics.has_value() && summary.test_metrics->accuracy > 0.90f,
              "SGD+Nesterov+Dropout test accuracy must exceed 0.90");
        check(model->is_training(), "Training mode must be preserved after test evaluation");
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
