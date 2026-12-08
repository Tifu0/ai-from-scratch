/**
 * @file mlp_cli.hpp
 * @brief Command-line configuration, strict argument parsing, and IDX path resolution.
 */

#pragma once

#include "mlp_model.hpp"
#include "mlp_trainer.hpp"

#include <Eigen/Core>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace ai::mlp {

/**
 * @brief Complete configuration parsed from Stage 1 MLP CLI arguments.
 */
struct CLIConfig {
    std::filesystem::path data_dir{"data"};                   ///< Base directory for default IDX files.
    std::optional<std::filesystem::path> train_images_path;   ///< Optional explicit training idx3-ubyte path.
    std::optional<std::filesystem::path> train_labels_path;   ///< Optional explicit training idx1-ubyte path.
    std::optional<std::filesystem::path> test_images_path;    ///< Optional explicit test idx3-ubyte path.
    std::optional<std::filesystem::path> test_labels_path;    ///< Optional explicit test idx1-ubyte path.
    MLPConfig mlp;                                            ///< Model topology, activation, and dropout config.
    OptimizerConfig optimizer;                                ///< Optimizer selection and hyperparameters.
    TrainConfig train;                                        ///< Batching, epoch count, and RNG seed config.
    std::optional<Eigen::Index> max_train_samples;            ///< Optional cap on loaded training samples.
    std::optional<Eigen::Index> max_test_samples;             ///< Optional cap on loaded test samples.
    std::optional<Eigen::Index> num_classes;                  ///< Explicit class count; inferred if nullopt.
    bool show_help{false};                                    ///< True when -h or --help was requested.
};

/**
 * @brief Concrete IDX binary paths resolved from a CLIConfig.
 */
struct DatasetPaths {
    std::filesystem::path train_images;  ///< Resolved training idx3-ubyte path.
    std::filesystem::path train_labels;  ///< Resolved training idx1-ubyte path.
    std::filesystem::path test_images;   ///< Resolved test idx3-ubyte path.
    std::filesystem::path test_labels;   ///< Resolved test idx1-ubyte path.
};

/**
 * @brief Resolves explicit IDX overrides or falls back to standard MNIST filenames under data_dir.
 * @param config Parsed CLI configuration.
 * @return DatasetPaths containing all four concrete IDX file paths.
 */
[[nodiscard]] DatasetPaths resolve_dataset_paths(const CLIConfig& config);

/**
 * @brief Parses and strictly validates Stage 1 MLP command-line arguments.
 *
 * Applies an optimizer-aware default learning rate: if --optimizer sgd is selected and --lr
 * is not explicitly specified, optimizer.lr defaults to 0.05f; otherwise it remains 1e-3f.
 *
 * @param argc Argument count passed from main().
 * @param argv Argument vector passed from main().
 * @return Populated and validated CLIConfig.
 * @throws std::invalid_argument On unknown flags, unexpected positional arguments, missing option
 *         values, malformed or leading-whitespace/hex numbers, out-of-range hyperparameters,
 *         null argv entries, or optimizer-incompatible hyperparameter flags.
 */
[[nodiscard]] CLIConfig parse_args(int argc, char* argv[]);

/**
 * @brief Formats concise CLI help and option reference text.
 * @param program_name Executable invocation name displayed in the usage line.
 * @return Multi-line help string suitable for console output.
 */
[[nodiscard]] std::string usage_text(std::string_view program_name);

}  // namespace ai::mlp
