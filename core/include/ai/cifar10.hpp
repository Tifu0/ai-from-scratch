/**
 * @file cifar10.hpp
 * @brief Portable static loader for CIFAR-10 binary batch files yielding NCHW TensorDatasets.
 */

#pragma once

#include "ai/data.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>

namespace ai {

/**
 * @brief Non-instantiable static loader for CIFAR-10 fixed-record binary batch files.
 *
 * Parses 3073-byte records (1-byte class label in [0, 9] followed by 3072 planar RGB bytes
 * arranged as 3 x 32 x 32 CHW) into contiguous Row-Major NCHW float32 inputs and int32 targets.
 * Performs full file and label integrity validation across every listed batch even when
 * max_samples caps the returned dataset size.
 */
class CIFAR10Loader {
public:
    /// Number of color channels per CIFAR-10 image (RGB).
    static constexpr std::size_t kChannels = 3;
    /// Image height in pixels.
    static constexpr std::size_t kHeight = 32;
    /// Image width in pixels.
    static constexpr std::size_t kWidth = 32;
    /// Total pixel bytes per image (kChannels * kHeight * kWidth).
    static constexpr std::size_t kImageBytes = kChannels * kHeight * kWidth;
    /// Total bytes per binary record (1 label byte + kImageBytes pixel bytes).
    static constexpr std::size_t kRecordBytes = 1 + kImageBytes;
    /// Total number of valid CIFAR-10 class labels (0 through 9).
    static constexpr std::size_t kNumClasses = 10;

    CIFAR10Loader() = delete;

    /**
     * @brief Loads a single CIFAR-10 binary batch file into a TensorDataset.
     * @param batch_path Path to a binary batch file (e.g., data_batch_1.bin or test_batch.bin).
     * @param normalize If true, scales pixel bytes by 1.0f / 255.0f into [0.0f, 1.0f];
     *        otherwise casts raw uint8 values to [0.0f, 255.0f].
     * @param max_samples Optional cap limiting returned samples to min(total, *max_samples)
     *        after validating the entire file.
     * @return TensorDataset with inputs (N_out, 3, 32, 32) and int32 targets (N_out).
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If the file is missing, not a regular file, unreadable, empty,
     *         not divisible by kRecordBytes, exceeds platform limits, or has any label >= 10.
     */
    [[nodiscard]] static TensorDataset load_batch(
        const std::filesystem::path& batch_path,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Loads an ordered non-empty span of CIFAR-10 binary batch files into one TensorDataset.
     * @param batch_paths Ordered non-empty span of binary batch file paths.
     * @param normalize If true, scales pixel bytes by 1.0f / 255.0f into [0.0f, 1.0f];
     *        otherwise casts raw uint8 values to [0.0f, 255.0f].
     * @param max_samples Optional cap limiting total returned samples across all files after
     *        validating full integrity and labels of every listed file.
     * @return TensorDataset with inputs (N_out, 3, 32, 32) and int32 targets (N_out).
     * @throws std::invalid_argument If batch_paths is empty or max_samples has a value <= 0.
     * @throws std::runtime_error If any file is missing, not a regular file, unreadable, empty,
     *         not divisible by kRecordBytes, overflows bounds, or contains any label >= 10.
     */
    [[nodiscard]] static TensorDataset load_batches(
        std::span<const std::filesystem::path> batch_paths,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Loads the five standard CIFAR-10 training batches (data_batch_1..5.bin).
     * @param dataset_dir Directory containing data_batch_1.bin through data_batch_5.bin.
     * @param normalize If true, scales pixel bytes by 1.0f / 255.0f into [0.0f, 1.0f];
     *        otherwise casts raw uint8 values to [0.0f, 255.0f].
     * @param max_samples Optional cap limiting total returned samples after full validation of
     *        all five training batch files.
     * @return TensorDataset with inputs (N_out, 3, 32, 32) and int32 targets (N_out).
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If any training batch file fails I/O, size, or label validation.
     */
    [[nodiscard]] static TensorDataset load_train(
        const std::filesystem::path& dataset_dir,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Loads the standard CIFAR-10 test batch (test_batch.bin).
     * @param dataset_dir Directory containing test_batch.bin.
     * @param normalize If true, scales pixel bytes by 1.0f / 255.0f into [0.0f, 1.0f];
     *        otherwise casts raw uint8 values to [0.0f, 255.0f].
     * @param max_samples Optional cap limiting returned samples after full validation of
     *        test_batch.bin.
     * @return TensorDataset with inputs (N_out, 3, 32, 32) and int32 targets (N_out).
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If test_batch.bin fails I/O, size, or label validation.
     */
    [[nodiscard]] static TensorDataset load_test(
        const std::filesystem::path& dataset_dir,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);
};

}  // namespace ai
