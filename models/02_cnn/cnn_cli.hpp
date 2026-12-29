/**
 * @file cnn_cli.hpp
 * @brief Command-line configuration, strict argument parsing, and dataset directory resolution.
 */

#pragma once

#include "cnn_model.hpp"
#include "cnn_trainer.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace ai::cnn {

/**
 * @brief Supported Stage 2 image classification dataset formats.
 */
enum class DatasetType : std::uint8_t {
    MNIST,         ///< Grayscale 1-channel IDX binary dataset (default dir: data/mnist).
    FashionMNIST,  ///< Grayscale 1-channel IDX binary dataset (default dir: data/fashion_mnist).
    CIFAR10        ///< RGB 3-channel 32x32 binary batch dataset (default dir: data/cifar10).
};

/**
 * @brief Returns a canonical lowercase name for a DatasetType enumerator.
 * @param dataset Dataset enumerator to format.
 * @return String view naming the dataset, or "unknown" if unrecognized.
 */
[[nodiscard]] std::string_view to_string(DatasetType dataset) noexcept;

/**
 * @brief Complete configuration parsed from Stage 2 CNN CLI arguments.
 */
struct CLIConfig {
    DatasetType dataset{DatasetType::MNIST};        ///< Dataset format selector.
    std::optional<std::filesystem::path> data_dir;  ///< Explicit dataset dir override.
    CNNConfig cnn;                                  ///< Model architecture and seed config.
    OptimizerConfig optimizer;                      ///< Optimizer selection and hyperparameters.
    bool lr_explicit{false};  ///< True when --lr was explicitly provided on the command line.
    TrainConfig train;        ///< Batching, epoch count, and shuffle seed.
    SchedulerType scheduler{SchedulerType::None};  ///< Optional per-epoch LR scheduler policy.
    bool augment{false};  ///< Enables training-only ImageDataset augmentation.
    std::optional<std::filesystem::path>
        save_checkpoint_path;  ///< Optional destination AICP v1 checkpoint path.
    std::optional<std::filesystem::path> resume_path;  ///< Optional source AICP v1 checkpoint path.
    std::optional<Eigen::Index> max_train_samples;     ///< Optional cap on loaded training samples.
    std::optional<Eigen::Index> max_test_samples;      ///< Optional cap on loaded test samples.
    bool show_help{false};                             ///< True when -h or --help was requested.
};

/**
 * @brief Resolves the dataset directory from an explicit --data-dir override or `data/<dataset>`.
 * @param config Parsed CLI configuration.
 * @return Concrete filesystem path to the dataset directory.
 */
[[nodiscard]] std::filesystem::path resolve_dataset_dir(const CLIConfig& config);

/**
 * @brief Parses and strictly validates Stage 2 CNN command-line arguments.
 *
 * Applies an optimizer-aware default learning rate: if --optimizer sgd is selected and --lr
 * is not explicitly supplied, optimizer.lr defaults to 0.05f; otherwise it remains 1e-3f.
 * Propagates --seed deterministically to both cnn.seed and train.seed.
 *
 * @param argc Argument count passed from main().
 * @param argv Argument vector passed from main().
 * @return Populated and validated CLIConfig.
 * @throws std::invalid_argument On unknown flags, unexpected positional arguments, missing values,
 *         empty paths, invalid enum names, malformed/leading-whitespace/hex/non-finite numbers,
 *         out-of-range hyperparameters, or null argv entries.
 */
[[nodiscard]] CLIConfig parse_args(int argc, char* argv[]);

/**
 * @brief Formats concise CLI help and option reference text.
 * @param program_name Executable invocation name displayed in the usage line.
 * @return Multi-line help string suitable for console output.
 */
[[nodiscard]] std::string usage_text(std::string_view program_name);

}  // namespace ai::cnn
