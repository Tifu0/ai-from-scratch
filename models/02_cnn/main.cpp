#include "cnn_cli.hpp"
#include "cnn_model.hpp"
#include "cnn_trainer.hpp"

#include "ai/cifar10.hpp"
#include "ai/data.hpp"
#include "ai/schedulers.hpp"
#include "ai/serialization.hpp"
#include "ai/spatial.hpp"
#include "ai/transforms.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::uint32_t read_be_u32(const std::array<unsigned char, 4>& bytes) noexcept {
    return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
           (static_cast<std::uint32_t>(bytes[1]) << 16U) |
           (static_cast<std::uint32_t>(bytes[2]) << 8U) | static_cast<std::uint32_t>(bytes[3]);
}

std::pair<std::size_t, std::size_t> read_idx3_spatial_shape(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("IDX image path is not a regular file: '" + path.string() + "'");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open IDX image file: '" + path.string() + "'");
    }
    std::array<unsigned char, 16> header{};
    in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(header.size())) {
        throw std::runtime_error("Failed to read 16-byte IDX3 header from '" + path.string() + "'");
    }
    const std::uint32_t magic = read_be_u32({header[0], header[1], header[2], header[3]});
    if (magic != 0x00000803U) {
        throw std::runtime_error("Invalid IDX3 magic header in '" + path.string() + "'");
    }
    const std::uint32_t rows = read_be_u32({header[8], header[9], header[10], header[11]});
    const std::uint32_t cols = read_be_u32({header[12], header[13], header[14], header[15]});
    if (rows == 0U || cols == 0U) {
        throw std::runtime_error("IDX3 image dimensions must be positive in '" + path.string() +
                                 "'");
    }
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(rows) > max_sz / static_cast<std::size_t>(cols)) {
        throw std::runtime_error("IDX3 image dimensions overflow size_t in '" + path.string() +
                                 "'");
    }
    return {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)};
}

ai::TensorDataset load_idx_nchw(const std::filesystem::path& images_path,
                                const std::filesystem::path& labels_path,
                                std::optional<Eigen::Index> max_samples,
                                std::size_t& out_rows,
                                std::size_t& out_cols) {
    const auto [rows, cols] = read_idx3_spatial_shape(images_path);
    const ai::TensorDataset flat =
        ai::MNISTLoader::load(images_path, labels_path, /*normalize=*/true, max_samples);
    if (static_cast<std::size_t>(flat.feature_dim()) != rows * cols) {
        throw std::runtime_error("IDX3 feature_dim does not match rows * cols in '" +
                                 images_path.string() + "'");
    }

    const std::size_t n = static_cast<std::size_t>(flat.size());
    const ai::Tensor nchw = flat.inputs().reshape(ai::TensorShape({n, 1U, rows, cols}));
    out_rows = rows;
    out_cols = cols;
    return ai::TensorDataset(nchw, flat.targets().clone());
}

std::uint32_t derive_aug_seed(std::uint32_t base_seed) noexcept {
    std::uint32_t z = base_seed ^ 0xA5A5A5A5U;
    z = (z ^ (z >> 16U)) * 0x85EBCA6BU;
    z = (z ^ (z >> 13U)) * 0xC2B2AE35U;
    return z ^ (z >> 16U);
}

void require_metadata_match(const ai::io::Metadata& loaded,
                            const ai::io::Metadata& expected,
                            const std::string& key) {
    const auto it = loaded.find(key);
    if (it == loaded.end()) {
        throw std::invalid_argument("Resume checkpoint is missing required metadata key '" + key +
                                    "'");
    }
    const std::string& want = expected.at(key);
    if (it->second != want) {
        throw std::invalid_argument("Resume checkpoint metadata mismatch for '" + key +
                                    "' (checkpoint='" + it->second + "', cli='" + want + "')");
    }
}

int parse_metadata_epoch(const ai::io::Metadata& loaded) {
    const auto it = loaded.find("epoch");
    if (it == loaded.end()) {
        throw std::invalid_argument("Resume checkpoint is missing required metadata key 'epoch'");
    }
    int epoch = 0;
    const std::string_view sv(it->second);
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), epoch);
    if (ec != std::errc{} || ptr != sv.data() + sv.size() || epoch < 0) {
        throw std::invalid_argument("Resume checkpoint contains invalid 'epoch' metadata: '" +
                                    it->second + "'");
    }
    return epoch;
}

float parse_metadata_best_loss(const ai::io::Metadata& loaded) {
    const auto it = loaded.find("best_loss");
    if (it == loaded.end()) {
        return std::numeric_limits<float>::infinity();
    }
    float value = std::numeric_limits<float>::infinity();
    const std::string_view sv(it->second);
    const auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), value, std::chars_format::general);
    const bool valid_subnormal =
        (ec == std::errc::result_out_of_range && value != 0.0f && std::isfinite(value));
    if ((ec != std::errc{} && !valid_subnormal) || ptr != sv.data() + sv.size() ||
        std::isnan(value) || value == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("Resume checkpoint contains invalid 'best_loss' metadata: '" +
                                    it->second + "'");
    }
    return value;
}

std::unique_ptr<ai::ImageDataset> build_augmented_train_dataset(const ai::TensorDataset& base_train,
                                                                const ai::cnn::CLIConfig& config) {
    const Eigen::Index min_hw = std::min(config.cnn.image_h, config.cnn.image_w);
    const Eigen::Index pad = (min_hw >= 32) ? 4 : (min_hw >= 16 ? 2 : 1);

    std::vector<std::unique_ptr<ai::ImageTransform>> transforms;
    transforms.push_back(std::make_unique<ai::RandomCrop>(
        ai::Size2D(config.cnn.image_h, config.cnn.image_w), ai::Size2D(pad), 0.0f));
    if (config.dataset == ai::cnn::DatasetType::FashionMNIST ||
        config.dataset == ai::cnn::DatasetType::CIFAR10) {
        transforms.push_back(std::make_unique<ai::RandomHorizontalFlip>(0.5f));
    }

    return std::make_unique<ai::ImageDataset>(
        base_train, std::move(transforms), derive_aug_seed(config.train.seed));
}

float current_optimizer_lr(const ai::Optimizer& optimizer, const ai::LRScheduler* scheduler) {
    if (scheduler != nullptr) {
        const std::vector<float> lrs = scheduler->get_last_lr();
        if (!lrs.empty()) {
            return lrs.front();
        }
    }
    return optimizer.lr();
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        ai::cnn::CLIConfig config = ai::cnn::parse_args(argc, argv);
        if (config.show_help) {
            const std::string_view prog =
                (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "ai_cnn";
            std::cout << ai::cnn::usage_text(prog);
            return 0;
        }

        const std::filesystem::path data_dir = ai::cnn::resolve_dataset_dir(config);
        std::unique_ptr<ai::TensorDataset> train_ds;
        std::unique_ptr<ai::TensorDataset> test_ds;

        if (config.dataset == ai::cnn::DatasetType::MNIST ||
            config.dataset == ai::cnn::DatasetType::FashionMNIST) {
            std::size_t train_h = 0;
            std::size_t train_w = 0;
            std::size_t test_h = 0;
            std::size_t test_w = 0;

            train_ds = std::make_unique<ai::TensorDataset>(
                load_idx_nchw(data_dir / "train-images-idx3-ubyte",
                              data_dir / "train-labels-idx1-ubyte",
                              config.max_train_samples,
                              train_h,
                              train_w));
            test_ds = std::make_unique<ai::TensorDataset>(
                load_idx_nchw(data_dir / "t10k-images-idx3-ubyte",
                              data_dir / "t10k-labels-idx1-ubyte",
                              config.max_test_samples,
                              test_h,
                              test_w));

            if (train_h != test_h || train_w != test_w) {
                throw std::invalid_argument(
                    "Training and test IDX datasets have mismatched image dimensions");
            }

            const auto [train_min_it, train_max_it] =
                std::minmax_element(train_ds->targets().data(),
                                    train_ds->targets().data() + train_ds->targets().numel());
            if (*train_min_it < 0) {
                throw std::invalid_argument("Training dataset contains negative class label");
            }
            const Eigen::Index num_classes = static_cast<Eigen::Index>(*train_max_it) + 1;

            const auto [test_min_it, test_max_it] = std::minmax_element(
                test_ds->targets().data(), test_ds->targets().data() + test_ds->targets().numel());
            if (*test_min_it < 0 || static_cast<Eigen::Index>(*test_max_it) >= num_classes) {
                throw std::invalid_argument(
                    "Test dataset contains unseen or out-of-range class label outside [0, " +
                    std::to_string(num_classes - 1) + "]");
            }

            config.cnn.in_channels = 1;
            config.cnn.image_h = static_cast<Eigen::Index>(train_h);
            config.cnn.image_w = static_cast<Eigen::Index>(train_w);
            config.cnn.num_classes = num_classes;
        } else {
            train_ds = std::make_unique<ai::TensorDataset>(ai::CIFAR10Loader::load_train(
                data_dir, /*normalize=*/true, config.max_train_samples));
            test_ds = std::make_unique<ai::TensorDataset>(ai::CIFAR10Loader::load_test(
                data_dir, /*normalize=*/true, config.max_test_samples));

            config.cnn.in_channels = static_cast<Eigen::Index>(ai::CIFAR10Loader::kChannels);
            config.cnn.image_h = static_cast<Eigen::Index>(ai::CIFAR10Loader::kHeight);
            config.cnn.image_w = static_cast<Eigen::Index>(ai::CIFAR10Loader::kWidth);
            config.cnn.num_classes = static_cast<Eigen::Index>(ai::CIFAR10Loader::kNumClasses);
        }

        auto model = ai::cnn::build_cnn(config.cnn);
        auto optimizer = ai::cnn::build_optimizer(config.optimizer, model->parameters());
        auto scheduler =
            ai::cnn::build_scheduler(config.scheduler, *optimizer, config.train.epochs);

        const ai::io::Metadata expected_meta = {
            {"arch", std::string(ai::cnn::to_string(config.cnn.arch))},
            {"activation", std::string(ai::cnn::to_string(config.cnn.activation))},
            {"dataset", std::string(ai::cnn::to_string(config.dataset))},
            {"in_channels", std::to_string(config.cnn.in_channels)},
            {"image_h", std::to_string(config.cnn.image_h)},
            {"image_w", std::to_string(config.cnn.image_w)},
            {"num_classes", std::to_string(config.cnn.num_classes)},
            {"optimizer", std::string(ai::cnn::to_string(config.optimizer.type))},
            {"scheduler", std::string(ai::cnn::to_string(config.scheduler))},
        };

        ai::cnn::CNNTrainOptions train_opts;
        train_opts.train = config.train;
        train_opts.scheduler = config.scheduler;
        train_opts.save_checkpoint_path = config.save_checkpoint_path;
        train_opts.checkpoint_metadata = expected_meta;

        if (config.resume_path.has_value()) {
            ai::io::Metadata loaded_meta;
            ai::io::load_checkpoint(
                *config.resume_path, *model, optimizer.get(), scheduler.get(), &loaded_meta);

            for (const auto& [key, val] : expected_meta) {
                static_cast<void>(val);
                require_metadata_match(loaded_meta, expected_meta, key);
            }
            train_opts.start_epoch = parse_metadata_epoch(loaded_meta);
            train_opts.initial_best_loss = parse_metadata_best_loss(loaded_meta);

            if (train_opts.start_epoch > std::numeric_limits<int>::max() - config.train.epochs) {
                throw std::invalid_argument("Resumed epoch count + --epochs overflows int");
            }

            if (auto* cosine = dynamic_cast<ai::CosineAnnealingLR*>(scheduler.get())) {
                const float active_lr = current_optimizer_lr(*optimizer, scheduler.get());
                if (cosine->step_count() >= cosine->total_steps() && active_lr == 0.0f) {
                    std::cerr << "Warning: Resumed CosineAnnealingLR is already exhausted "
                              << "(step_count=" << cosine->step_count()
                              << ", total_steps=" << cosine->total_steps()
                              << ", lr=0.0); additional epochs will not update weights.\n";
                }
            }
        }

        std::unique_ptr<ai::ImageDataset> augmented_train;
        const ai::Dataset* active_train = train_ds.get();
        if (config.augment) {
            augmented_train = build_augmented_train_dataset(*train_ds, config);
            active_train = augmented_train.get();
        }

        const int total_display_epochs = train_opts.start_epoch + config.train.epochs;
        std::cout << "=== Stage 2: Configurable CNN ===\n"
                  << "Dataset       : " << ai::cnn::to_string(config.dataset) << " ("
                  << data_dir.string() << ")\n"
                  << "Train samples : " << train_ds->size() << '\n'
                  << "Test samples  : " << test_ds->size() << '\n'
                  << "Input shape   : (" << config.cnn.in_channels << ", " << config.cnn.image_h
                  << ", " << config.cnn.image_w << ")\n"
                  << "Num classes   : " << config.cnn.num_classes << '\n'
                  << "Architecture  : " << ai::cnn::to_string(config.cnn.arch) << '\n'
                  << "Activation    : " << ai::cnn::to_string(config.cnn.activation) << '\n'
                  << "Optimizer     : " << ai::cnn::to_string(config.optimizer.type)
                  << " (lr=" << current_optimizer_lr(*optimizer, scheduler.get())
                  << ", wd=" << config.optimizer.weight_decay << ")\n"
                  << "Scheduler     : " << ai::cnn::to_string(config.scheduler) << '\n'
                  << "Augmentation  : " << (config.augment ? "enabled" : "disabled") << '\n'
                  << "Batch size    : " << config.train.batch_size
                  << " | Epochs: " << config.train.epochs << " | Seed: " << config.train.seed
                  << '\n';
        if (config.resume_path.has_value()) {
            std::cout << "Resumed from  : " << config.resume_path->string()
                      << " (epoch=" << train_opts.start_epoch;
            if (std::isfinite(train_opts.initial_best_loss)) {
                std::cout << std::fixed << std::setprecision(4)
                          << ", best_loss=" << train_opts.initial_best_loss;
            }
            std::cout << ")\n";
        }
        std::cout << '\n';

        float epoch_lr = current_optimizer_lr(*optimizer, scheduler.get());
        const ai::cnn::CNNTrainResult result = ai::cnn::train_cnn(
            *model,
            *optimizer,
            *active_train,
            train_opts,
            scheduler.get(),
            nullptr,
            test_ds.get(),
            [total_display_epochs,
             start_epoch = train_opts.start_epoch,
             opt_ptr = optimizer.get(),
             sched_ptr = scheduler.get(),
             &epoch_lr](const ai::cnn::EpochMetrics& m) {
                std::cout << std::fixed << std::setprecision(4) << "Epoch " << std::setw(2)
                          << (start_epoch + m.epoch) << '/' << total_display_epochs
                          << " | Train Loss: " << m.train_loss
                          << " | Train Acc: " << std::setprecision(2) << (m.train_accuracy * 100.0f)
                          << '%' << " | LR: " << std::setprecision(6) << epoch_lr
                          << " | Time: " << std::setprecision(2) << m.elapsed_seconds << "s\n";
                epoch_lr = current_optimizer_lr(*opt_ptr, sched_ptr);
            });

        if (config.save_checkpoint_path.has_value()) {
            if (result.saved_checkpoint) {
                std::cout << std::fixed << std::setprecision(4)
                          << "\nCheckpoint    : saved best epoch " << result.best_epoch
                          << " (loss=" << result.best_loss << ") to "
                          << config.save_checkpoint_path->string() << '\n';
            } else {
                std::cout << "\nCheckpoint    : skipped (no finite improvement over baseline)\n";
            }
        }

        if (result.summary.test_metrics.has_value()) {
            const ai::EvaluationResult& test = *result.summary.test_metrics;
            std::cout << std::fixed << std::setprecision(4) << "\n--- Final Test Evaluation ---\n"
                      << "Test Loss     : " << test.loss << '\n'
                      << "Test Accuracy : " << std::setprecision(2) << (test.accuracy * 100.0f)
                      << "% (" << test.correct_samples << '/' << test.total_samples << ")\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
