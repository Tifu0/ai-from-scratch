#include "cnn_cli.hpp"
#include "cnn_model.hpp"
#include "cnn_trainer.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include "ai/data.hpp"
#include "ai/losses.hpp"
#include "ai/metrics.hpp"
#include "ai/module.hpp"
#include "ai/schedulers.hpp"
#include "ai/serialization.hpp"
#include "ai/tensor.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ai::cnn::ActivationType;
using ai::cnn::CLIConfig;
using ai::cnn::CNNArch;
using ai::cnn::CNNConfig;
using ai::cnn::CNNTrainOptions;
using ai::cnn::CNNTrainResult;
using ai::cnn::DatasetType;
using ai::cnn::OptimizerConfig;
using ai::cnn::OptimizerType;
using ai::cnn::SchedulerType;

class ArgvBuilder {
public:
    explicit ArgvBuilder(std::vector<std::string> args) : storage_(std::move(args)) {
        ptrs_.reserve(storage_.size() + 1);
        for (std::string& s : storage_) {
            ptrs_.push_back(s.data());
        }
        ptrs_.push_back(nullptr);
    }

    int argc() const noexcept {
        return static_cast<int>(storage_.size());
    }

    char** argv() noexcept {
        return ptrs_.data();
    }

private:
    std::vector<std::string> storage_;
    std::vector<char*> ptrs_;
};

bool all_finite(const ai::Tensor& tensor) {
    const ai::Tensor contig = tensor.contiguous();
    const float* ptr = contig.data();
    for (std::size_t i = 0; i < contig.numel(); ++i) {
        if (!std::isfinite(ptr[i])) {
            return false;
        }
    }
    return true;
}

bool any_nonzero(const ai::Tensor& tensor) {
    const ai::Tensor contig = tensor.contiguous();
    const float* ptr = contig.data();
    for (std::size_t i = 0; i < contig.numel(); ++i) {
        if (ptr[i] != 0.0f) {
            return true;
        }
    }
    return false;
}

ai::Tensor make_deterministic_input(const ai::TensorShape& shape, std::uint32_t seed) {
    ai::Tensor t(shape);
    std::uint32_t state = seed;
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        state = state * 1664525U + 1013904223U;
        const float u = static_cast<float>(state >> 8U) * (1.0f / 16777216.0f);
        ptr[i] = u * 2.0f - 1.0f;
    }
    return t;
}

ai::TensorDataset make_structured_image_dataset(std::size_t count,
                                                std::size_t channels,
                                                std::size_t height,
                                                std::size_t width,
                                                std::uint32_t seed) {
    ai::Tensor inputs(ai::TensorShape({count, channels, height, width}), 0.05f);
    ai::IntTensor targets(ai::TensorShape({count}));
    std::uint32_t state = seed;

    for (std::size_t n = 0; n < count; ++n) {
        const std::int32_t cls = static_cast<std::int32_t>(n % 2U);
        targets.at({n}) = cls;
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t h = 0; h < height; ++h) {
                for (std::size_t w = 0; w < width; ++w) {
                    state = state * 1664525U + 1013904223U;
                    const float noise =
                        (static_cast<float>(state >> 8U) * (1.0f / 16777216.0f) - 0.5f) * 0.1f;
                    float val = 0.1f + noise;
                    if ((cls == 0 && h < height / 2U && w < width / 2U) ||
                        (cls == 1 && h >= height / 2U && w >= width / 2U)) {
                        val = 0.9f + noise;
                    }
                    inputs.at({n, c, h, w}) = val;
                }
            }
        }
    }

    return ai::TensorDataset(inputs, targets);
}

std::string read_binary_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    AI_CHECK_MSG(in.is_open(), "Failed to open file for binary read");
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

class NaNOutputModule final : public ai::Module {
public:
    NaNOutputModule() : param_(ai::Tensor(ai::TensorShape({1}), 1.0f)) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        const std::size_t batch = input.dim(0);
        return ai::Tensor(ai::TensorShape({batch, 2U}), std::numeric_limits<float>::quiet_NaN());
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return ai::Tensor(grad_output.shape(), 0.0f);
    }

    std::vector<ai::Parameter*> parameters() override {
        return {&param_};
    }

    std::vector<ai::NamedParameter> named_parameters() override {
        return {{"dummy", &param_}};
    }

private:
    ai::Parameter param_;
};

class InfOutputModule final : public ai::Module {
public:
    InfOutputModule() : param_(ai::Tensor(ai::TensorShape({1}), 1.0f)) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        const std::size_t batch = input.dim(0);
        return ai::Tensor(ai::TensorShape({batch, 2U}), std::numeric_limits<float>::infinity());
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return ai::Tensor(grad_output.shape(), 0.0f);
    }

    std::vector<ai::Parameter*> parameters() override {
        return {&param_};
    }

    std::vector<ai::NamedParameter> named_parameters() override {
        return {{"dummy", &param_}};
    }

private:
    ai::Parameter param_;
};

void test_enum_to_string() {
    AI_CHECK(ai::cnn::to_string(DatasetType::MNIST) == "mnist");
    AI_CHECK(ai::cnn::to_string(DatasetType::FashionMNIST) == "fashion_mnist");
    AI_CHECK(ai::cnn::to_string(DatasetType::CIFAR10) == "cifar10");
    AI_CHECK(ai::cnn::to_string(static_cast<DatasetType>(99)) == "unknown");

    AI_CHECK(ai::cnn::to_string(CNNArch::LeNet) == "lenet");
    AI_CHECK(ai::cnn::to_string(CNNArch::ConvNet) == "convnet");
    AI_CHECK(ai::cnn::to_string(CNNArch::MiniResNet) == "mini_resnet");
    AI_CHECK(ai::cnn::to_string(static_cast<CNNArch>(99)) == "unknown");

    AI_CHECK(ai::cnn::to_string(SchedulerType::None) == "none");
    AI_CHECK(ai::cnn::to_string(SchedulerType::Cosine) == "cosine");
    AI_CHECK(ai::cnn::to_string(SchedulerType::Step) == "step");
    AI_CHECK(ai::cnn::to_string(static_cast<SchedulerType>(99)) == "unknown");
}

void test_cli_defaults_and_parsing() {
    {
        const CLIConfig cfg = ai::cnn::parse_args(0, nullptr);
        AI_CHECK(cfg.dataset == DatasetType::MNIST);
        AI_CHECK(!cfg.data_dir.has_value());
        AI_CHECK(ai::cnn::resolve_dataset_dir(cfg) == std::filesystem::path("data") / "mnist");
        AI_CHECK(cfg.cnn.arch == CNNArch::ConvNet);
        AI_CHECK(cfg.cnn.activation == ActivationType::ReLU);
        AI_CHECK(cfg.optimizer.type == OptimizerType::AdamW);
        AI_CHECK(std::abs(cfg.optimizer.lr - 1e-3f) < 1e-7f);
        AI_CHECK(!cfg.lr_explicit);
        AI_CHECK(cfg.scheduler == SchedulerType::None);
        AI_CHECK(!cfg.augment);
        AI_CHECK(!cfg.save_checkpoint_path.has_value());
        AI_CHECK(!cfg.resume_path.has_value());
        AI_CHECK(cfg.cnn.seed == 42U);
        AI_CHECK(cfg.train.seed == 42U);
        AI_CHECK(!cfg.show_help);
    }

    {
        ArgvBuilder args({"ai_cnn", "--dataset", "fashion_mnist"});
        const CLIConfig cfg = ai::cnn::parse_args(args.argc(), args.argv());
        AI_CHECK(cfg.dataset == DatasetType::FashionMNIST);
        AI_CHECK(ai::cnn::resolve_dataset_dir(cfg) ==
                 std::filesystem::path("data") / "fashion_mnist");
    }

    {
        ArgvBuilder args({"ai_cnn", "--dataset", "cifar10"});
        const CLIConfig cfg = ai::cnn::parse_args(args.argc(), args.argv());
        AI_CHECK(cfg.dataset == DatasetType::CIFAR10);
        AI_CHECK(ai::cnn::resolve_dataset_dir(cfg) == std::filesystem::path("data") / "cifar10");
    }

    {
        ArgvBuilder args({"ai_cnn",
                          "--dataset",
                          "cifar10",
                          "--data-dir",
                          "custom/path",
                          "--arch",
                          "mini_resnet",
                          "--activation",
                          "gelu",
                          "--optimizer",
                          "sgd",
                          "--scheduler",
                          "cosine",
                          "--weight-decay",
                          "0.005",
                          "--batch-size",
                          "32",
                          "--epochs",
                          "7",
                          "--augment",
                          "--save-checkpoint",
                          "out.aicp",
                          "--resume",
                          "in.aicp",
                          "--seed",
                          "123",
                          "--max-train",
                          "500",
                          "--max-test",
                          "100"});
        const CLIConfig cfg = ai::cnn::parse_args(args.argc(), args.argv());
        AI_CHECK(ai::cnn::resolve_dataset_dir(cfg) == std::filesystem::path("custom/path"));
        AI_CHECK(cfg.cnn.arch == CNNArch::MiniResNet);
        AI_CHECK(cfg.cnn.activation == ActivationType::GELU);
        AI_CHECK(cfg.optimizer.type == OptimizerType::SGD);
        AI_CHECK(std::abs(cfg.optimizer.lr - 0.05f) < 1e-7f);
        AI_CHECK(!cfg.lr_explicit);
        AI_CHECK(cfg.scheduler == SchedulerType::Cosine);
        AI_CHECK(std::abs(cfg.optimizer.weight_decay - 0.005f) < 1e-7f);
        AI_CHECK(cfg.train.batch_size == 32);
        AI_CHECK(cfg.train.epochs == 7);
        AI_CHECK(cfg.augment);
        AI_CHECK(cfg.save_checkpoint_path.has_value() &&
                 cfg.save_checkpoint_path == std::filesystem::path("out.aicp"));
        AI_CHECK(cfg.resume_path.has_value() &&
                 cfg.resume_path == std::filesystem::path("in.aicp"));
        AI_CHECK(cfg.cnn.seed == 123U);
        AI_CHECK(cfg.train.seed == 123U);
        AI_CHECK(cfg.max_train_samples.has_value() && cfg.max_train_samples == Eigen::Index{500});
        AI_CHECK(cfg.max_test_samples.has_value() && cfg.max_test_samples == Eigen::Index{100});
    }

    // Explicit --lr before or after --optimizer sgd must override the 0.05f smart default.
    {
        ArgvBuilder args({"ai_cnn", "--lr", "0.02", "--optimizer", "sgd"});
        const CLIConfig cfg = ai::cnn::parse_args(args.argc(), args.argv());
        AI_CHECK(std::abs(cfg.optimizer.lr - 0.02f) < 1e-7f);
        AI_CHECK(cfg.lr_explicit);
    }
    {
        ArgvBuilder args({"ai_cnn", "--optimizer", "sgd", "--lr", "0.03"});
        const CLIConfig cfg = ai::cnn::parse_args(args.argc(), args.argv());
        AI_CHECK(std::abs(cfg.optimizer.lr - 0.03f) < 1e-7f);
        AI_CHECK(cfg.lr_explicit);
    }

    // Valid float32 subnormal accepted.
    {
        ArgvBuilder args({"ai_cnn", "--weight-decay", "1e-40"});
        const CLIConfig cfg = ai::cnn::parse_args(args.argc(), args.argv());
        AI_CHECK(cfg.optimizer.weight_decay > 0.0f);
    }

    // --help and -h flags and usage text.
    {
        ArgvBuilder args({"ai_cnn", "-h"});
        AI_CHECK(ai::cnn::parse_args(args.argc(), args.argv()).show_help);
        ArgvBuilder args2({"ai_cnn", "--help"});
        AI_CHECK(ai::cnn::parse_args(args2.argc(), args2.argv()).show_help);
        const std::string help = ai::cnn::usage_text("ai_cnn");
        AI_CHECK(help.find("--dataset") != std::string::npos);
        AI_CHECK(help.find("--arch") != std::string::npos);
        AI_CHECK(help.find("--scheduler") != std::string::npos);
        AI_CHECK(help.find("--augment") != std::string::npos);
        AI_CHECK(help.find("--save-checkpoint") != std::string::npos);
        AI_CHECK(help.find("--resume") != std::string::npos);
    }

    // Rejections.
    const std::vector<std::vector<std::string>> bad_cases = {
        {"ai_cnn", "--unknown"},
        {"ai_cnn", "positional"},
        {"ai_cnn", "--dataset"},
        {"ai_cnn", "--dataset", "imagenet"},
        {"ai_cnn", "--data-dir", ""},
        {"ai_cnn", "--arch", "vgg16"},
        {"ai_cnn", "--activation", "mish"},
        {"ai_cnn", "--optimizer", "rmsprop"},
        {"ai_cnn", "--scheduler", "plateau"},
        {"ai_cnn", "--lr", "  0.01"},
        {"ai_cnn", "--lr", "0x1p-2"},
        {"ai_cnn", "--lr", "1e-3abc"},
        {"ai_cnn", "--lr", "nan"},
        {"ai_cnn", "--lr", "inf"},
        {"ai_cnn", "--lr", "1e-100"},
        {"ai_cnn", "--lr", "1e100"},
        {"ai_cnn", "--lr", "-0.001"},
        {"ai_cnn", "--weight-decay", "-0.1"},
        {"ai_cnn", "--batch-size", "0"},
        {"ai_cnn", "--batch-size", "-8"},
        {"ai_cnn", "--epochs", "0"},
        {"ai_cnn", "--epochs", "-2"},
        {"ai_cnn", "--seed", "-1"},
        {"ai_cnn", "--seed", "1.5"},
        {"ai_cnn", "--max-train", "0"},
        {"ai_cnn", "--max-test", "-5"},
        {"ai_cnn", "--save-checkpoint", ""},
        {"ai_cnn", "--resume", ""},
        {"ai_cnn", "--save-checkpoint"},
        {"ai_cnn", "--resume"},
    };
    for (const auto& case_args : bad_cases) {
        ArgvBuilder args(case_args);
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(ai::cnn::parse_args(args.argc(), args.argv())); },
            "parse_args must reject invalid CLI input");
    }

    // Null argv entry rejection.
    {
        char prog[] = "ai_cnn";
        char* raw_argv[2] = {prog, nullptr};
        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(ai::cnn::parse_args(2, raw_argv)); },
            "parse_args must reject null argv entry");
    }
}

void test_cnn_model_topologies_and_gradients() {
    const std::vector<CNNArch> arches = {CNNArch::LeNet, CNNArch::ConvNet, CNNArch::MiniResNet};
    const std::vector<ai::TensorShape> shapes = {
        ai::TensorShape({2U, 1U, 28U, 28U}),
        ai::TensorShape({2U, 3U, 32U, 32U}),
    };

    for (const CNNArch arch : arches) {
        for (const ai::TensorShape& input_shape : shapes) {
            const CNNConfig cfg{
                .arch = arch,
                .in_channels = static_cast<Eigen::Index>(input_shape[1]),
                .image_h = static_cast<Eigen::Index>(input_shape[2]),
                .image_w = static_cast<Eigen::Index>(input_shape[3]),
                .num_classes = 10,
                .activation = ActivationType::ReLU,
                .seed = 42U,
            };

            auto model = ai::cnn::build_cnn(cfg);
            AI_CHECK(model != nullptr && !model->empty());

            if (arch == CNNArch::LeNet) {
                AI_CHECK_MSG(model->named_buffers().empty(),
                             "LeNet should not contain BatchNorm2D buffers");
            } else {
                AI_CHECK_MSG(!model->named_buffers().empty(),
                             "ConvNet and MiniResNet must expose BatchNorm2D buffers");
            }

            const ai::Tensor x = make_deterministic_input(input_shape, 77U);
            const ai::IntTensor y(ai::TensorShape({2U}), std::vector<std::int32_t>{1, 7});

            const ai::Tensor logits = model->forward(x);
            AI_CHECK(logits.shape() == ai::TensorShape({2U, 10U}));
            AI_CHECK_MSG(all_finite(logits), "CNN forward logits must be finite");

            ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
            const float loss = loss_fn.forward(logits, y);
            AI_CHECK(std::isfinite(loss));

            const ai::Tensor d_logits = loss_fn.backward();
            const ai::Tensor d_input = model->backward(d_logits);
            AI_CHECK(d_input.shape() == input_shape);
            AI_CHECK_MSG(all_finite(d_input), "CNN backward input gradients must be finite");

            bool found_nonzero_param_grad = false;
            for (ai::Parameter* param : model->parameters()) {
                AI_CHECK(param != nullptr);
                AI_CHECK(param->shapes_match());
                AI_CHECK_MSG(all_finite(param->grad), "Parameter gradient must be finite");
                if (any_nonzero(param->grad)) {
                    found_nonzero_param_grad = true;
                }
            }
            AI_CHECK_MSG(found_nonzero_param_grad,
                         "At least one parameter gradient must be nonzero");

            // Seed determinism check.
            auto model_same = ai::cnn::build_cnn(cfg);
            const ai::Tensor logits_same = model_same->forward(x);
            for (std::size_t i = 0; i < logits.numel(); ++i) {
                AI_CHECK(logits.data()[i] == logits_same.data()[i]);
            }

            CNNConfig cfg_diff = cfg;
            cfg_diff.seed = 99U;
            auto model_diff = ai::cnn::build_cnn(cfg_diff);
            const ai::Tensor logits_diff = model_diff->forward(x);
            bool differs = false;
            for (std::size_t i = 0; i < logits.numel(); ++i) {
                if (logits.data()[i] != logits_diff.data()[i]) {
                    differs = true;
                    break;
                }
            }
            AI_CHECK_MSG(differs, "Distinct seeds must produce distinct initial weights/logits");
        }
    }

    // Invalid configurations.
    ai::test::expect_throws<std::invalid_argument>(
        [] { static_cast<void>(ai::cnn::build_cnn(CNNConfig{.in_channels = 0})); },
        "build_cnn must reject in_channels <= 0");
    ai::test::expect_throws<std::invalid_argument>(
        [] { static_cast<void>(ai::cnn::build_cnn(CNNConfig{.image_h = 0})); },
        "build_cnn must reject image_h <= 0");
    ai::test::expect_throws<std::invalid_argument>(
        [] { static_cast<void>(ai::cnn::build_cnn(CNNConfig{.image_w = -4})); },
        "build_cnn must reject image_w <= 0");
    ai::test::expect_throws<std::invalid_argument>(
        [] { static_cast<void>(ai::cnn::build_cnn(CNNConfig{.num_classes = 0})); },
        "build_cnn must reject num_classes < 1");
    ai::test::expect_throws<std::invalid_argument>(
        [] { static_cast<void>(ai::cnn::build_cnn(CNNConfig{.arch = static_cast<CNNArch>(99)})); },
        "build_cnn must reject invalid CNNArch");
    ai::test::expect_throws<std::invalid_argument>(
        [] {
            static_cast<void>(
                ai::cnn::build_cnn(CNNConfig{.activation = static_cast<ActivationType>(99)}));
        },
        "build_cnn must reject invalid ActivationType");
    ai::test::expect_throws<std::invalid_argument>(
        [] {
            static_cast<void>(ai::cnn::build_cnn(
                CNNConfig{.arch = CNNArch::LeNet, .image_h = 11, .image_w = 28}));
        },
        "build_cnn LeNet must reject image_h < 12");
    ai::test::expect_throws<std::invalid_argument>(
        [] {
            static_cast<void>(ai::cnn::build_cnn(
                CNNConfig{.arch = CNNArch::ConvNet, .image_h = 3, .image_w = 28}));
        },
        "build_cnn ConvNet must reject image_h < 4");
}

void test_cnn_trainer_scheduler_and_checkpoints() {
    ai::test::TempDirGuard tmp("cnn_unit");

    // build_scheduler validation & policies.
    {
        auto dummy = ai::cnn::build_cnn(CNNConfig{.arch = CNNArch::ConvNet,
                                                  .in_channels = 1,
                                                  .image_h = 12,
                                                  .image_w = 12,
                                                  .num_classes = 2});
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::AdamW, .lr = 1e-2f}, dummy->parameters());

        AI_CHECK(ai::cnn::build_scheduler(SchedulerType::None, *opt, 5) == nullptr);

        auto cosine = ai::cnn::build_scheduler(SchedulerType::Cosine, *opt, 6);
        AI_CHECK(cosine != nullptr);
        AI_CHECK(dynamic_cast<ai::CosineAnnealingLR*>(cosine.get()) != nullptr);

        auto step = ai::cnn::build_scheduler(SchedulerType::Step, *opt, 6);
        AI_CHECK(step != nullptr);
        auto* step_ptr = dynamic_cast<ai::StepLR*>(step.get());
        AI_CHECK(step_ptr != nullptr);
        AI_CHECK(step_ptr->step_size() == 2U);

        auto step_short = ai::cnn::build_scheduler(SchedulerType::Step, *opt, 2);
        auto* step_short_ptr = dynamic_cast<ai::StepLR*>(step_short.get());
        AI_CHECK(step_short_ptr != nullptr && step_short_ptr->step_size() == 1U);

        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(ai::cnn::build_scheduler(SchedulerType::Cosine, *opt, 0)); },
            "build_scheduler must reject total_epochs <= 0");
        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                static_cast<void>(
                    ai::cnn::build_scheduler(static_cast<SchedulerType>(99), *opt, 4));
            },
            "build_scheduler must reject invalid SchedulerType");
    }

    const ai::TensorDataset train_ds = make_structured_image_dataset(16U, 1U, 12U, 12U, 17U);
    const ai::TensorDataset test_ds = make_structured_image_dataset(8U, 1U, 12U, 12U, 99U);

    // Invalid train_cnn options.
    {
        ai::Sequential empty_model;
        auto valid_model = ai::cnn::build_cnn(CNNConfig{.arch = CNNArch::ConvNet,
                                                        .in_channels = 1,
                                                        .image_h = 12,
                                                        .image_w = 12,
                                                        .num_classes = 2});
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::AdamW, .lr = 1e-2f}, valid_model->parameters());

        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                static_cast<void>(
                    ai::cnn::train_cnn(empty_model, *opt, train_ds, CNNTrainOptions{}));
            },
            "train_cnn must reject empty Sequential");

        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                CNNTrainOptions bad;
                bad.start_epoch = -1;
                static_cast<void>(ai::cnn::train_cnn(*valid_model, *opt, train_ds, bad));
            },
            "train_cnn must reject negative start_epoch");

        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                CNNTrainOptions bad;
                bad.initial_best_loss = std::numeric_limits<float>::quiet_NaN();
                static_cast<void>(ai::cnn::train_cnn(*valid_model, *opt, train_ds, bad));
            },
            "train_cnn must reject NaN initial_best_loss");

        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                CNNTrainOptions bad;
                bad.initial_best_loss = -std::numeric_limits<float>::infinity();
                static_cast<void>(ai::cnn::train_cnn(*valid_model, *opt, train_ds, bad));
            },
            "train_cnn must reject -inf initial_best_loss");

        ai::test::expect_throws<std::invalid_argument>(
            [&] {
                CNNTrainOptions bad;
                bad.save_checkpoint_path = std::filesystem::path{};
                static_cast<void>(ai::cnn::train_cnn(*valid_model, *opt, train_ds, bad));
            },
            "train_cnn must reject empty save_checkpoint_path");
    }

    // Train with StepLR, save best checkpoint, reload into fresh objects, verify bit-exact eval.
    const std::filesystem::path ckpt_path = tmp.file("best.aicp");
    const CNNConfig cfg{
        .arch = CNNArch::ConvNet,
        .in_channels = 1,
        .image_h = 12,
        .image_w = 12,
        .num_classes = 2,
        .activation = ActivationType::ReLU,
        .seed = 42U,
    };

    ai::EvaluationResult saved_eval{};
    {
        auto model = ai::cnn::build_cnn(cfg);
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::AdamW, .lr = 2e-2f}, model->parameters());
        auto sched = ai::cnn::build_scheduler(SchedulerType::Step, *opt, 4);

        CNNTrainOptions opts;
        opts.train.batch_size = 8;
        opts.train.epochs = 4;
        opts.train.seed = 42U;
        opts.save_checkpoint_path = ckpt_path;
        opts.checkpoint_metadata = {{"arch", "convnet"}};

        const CNNTrainResult res =
            ai::cnn::train_cnn(*model, *opt, train_ds, opts, sched.get(), nullptr, &test_ds);
        AI_CHECK(res.saved_checkpoint);
        AI_CHECK(std::filesystem::exists(ckpt_path));
        AI_CHECK(res.best_epoch >= 1 && res.best_epoch <= 4);
        AI_CHECK(std::isfinite(res.best_loss));
        AI_CHECK(model->is_training());
        AI_CHECK(res.summary.history.back().train_loss < res.summary.history.front().train_loss);

        // If best epoch was the final epoch, evaluate directly on test_ds for exact comparison.
        if (res.best_epoch == 4 && res.summary.test_metrics.has_value()) {
            saved_eval = *res.summary.test_metrics;
        } else {
            ai::DataLoader loader(test_ds, 8, false, 42U, false);
            ai::CrossEntropyLoss ce(ai::Reduction::Mean);
            ai::io::load_checkpoint(ckpt_path, *model, opt.get(), sched.get(), nullptr);
            saved_eval = ai::evaluate(*model, loader, ce);
        }
    }

    // Reload checkpoint and confirm metadata + bit-exact evaluation reproducibility.
    {
        auto model = ai::cnn::build_cnn(cfg);
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::AdamW, .lr = 1e-4f}, model->parameters());
        auto sched = ai::cnn::build_scheduler(SchedulerType::Step, *opt, 4);
        ai::io::Metadata meta;
        ai::io::load_checkpoint(ckpt_path, *model, opt.get(), sched.get(), &meta);

        AI_CHECK(meta.at("arch") == "convnet");
        AI_CHECK(meta.contains("epoch"));
        AI_CHECK(meta.contains("best_loss"));
        AI_CHECK(meta.at("best_metric") == "train_loss");

        ai::DataLoader loader(test_ds, 8, false, 42U, false);
        ai::CrossEntropyLoss ce(ai::Reduction::Mean);
        const ai::EvaluationResult loaded_eval = ai::evaluate(*model, loader, ce);
        AI_CHECK(loaded_eval.loss == saved_eval.loss);
        AI_CHECK(loaded_eval.accuracy == saved_eval.accuracy);
        AI_CHECK(loaded_eval.correct_samples == saved_eval.correct_samples);
    }

    // initial_best_loss safeguard: worse resumed epoch must NOT overwrite existing checkpoint.
    {
        const std::string before_bytes = read_binary_file(ckpt_path);
        auto model = ai::cnn::build_cnn(cfg);
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::AdamW, .lr = 1e-3f}, model->parameters());

        CNNTrainOptions opts;
        opts.train.batch_size = 8;
        opts.train.epochs = 1;
        opts.train.seed = 42U;
        opts.save_checkpoint_path = ckpt_path;
        opts.start_epoch = 4;
        opts.initial_best_loss = 1e-6f;

        const CNNTrainResult res = ai::cnn::train_cnn(*model, *opt, train_ds, opts);
        AI_CHECK_MSG(!res.saved_checkpoint,
                     "Worse epoch after resume must not overwrite better checkpoint");
        AI_CHECK(res.best_epoch == 0);
        AI_CHECK(res.best_loss == 1e-6f);
        AI_CHECK_MSG(read_binary_file(ckpt_path) == before_bytes,
                     "Existing checkpoint file bytes must stay untouched");
    }

    // Non-finite logits / loss safeguards: existing checkpoint must never be overwritten.
    {
        const std::string before_bytes = read_binary_file(ckpt_path);
        ai::Sequential nan_model;
        nan_model.add<NaNOutputModule>();
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::SGD, .lr = 0.01f}, nan_model.parameters());

        CNNTrainOptions opts;
        opts.train.batch_size = 8;
        opts.train.epochs = 1;
        opts.train.seed = 1U;
        opts.save_checkpoint_path = ckpt_path;

        ai::test::expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(ai::cnn::train_cnn(nan_model, *opt, train_ds, opts)); },
            "NaN logits must be rejected before checkpointing");
        AI_CHECK_MSG(read_binary_file(ckpt_path) == before_bytes,
                     "Checkpoint must remain intact when logits are NaN");
    }

    {
        const std::string before_bytes = read_binary_file(ckpt_path);
        ai::Sequential inf_model;
        inf_model.add<InfOutputModule>();
        auto opt = ai::cnn::build_optimizer(
            OptimizerConfig{.type = OptimizerType::SGD, .lr = 0.01f}, inf_model.parameters());

        CNNTrainOptions opts;
        opts.train.batch_size = 8;
        opts.train.epochs = 1;
        opts.train.seed = 1U;
        opts.save_checkpoint_path = ckpt_path;

        const CNNTrainResult res = ai::cnn::train_cnn(inf_model, *opt, train_ds, opts);
        AI_CHECK_MSG(!res.saved_checkpoint,
                     "Non-finite loss from +inf logits must never overwrite checkpoint");
        AI_CHECK(res.best_epoch == 0);
        AI_CHECK_MSG(read_binary_file(ckpt_path) == before_bytes,
                     "Checkpoint must remain intact when epoch loss is non-finite");
    }
}

}  // namespace

int main() {
    try {
        test_enum_to_string();
        test_cli_defaults_and_parsing();
        test_cnn_model_topologies_and_gradients();
        test_cnn_trainer_scheduler_and_checkpoints();
        std::cout << "CNN unit tests passed.\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "Unhandled exception in test_cnn: " << err.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Unknown unhandled exception in test_cnn\n";
        return 1;
    }
}
