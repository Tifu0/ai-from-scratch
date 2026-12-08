/**
 * @file data.hpp
 * @brief Dataset-agnostic mini-batching abstractions and portable binary IDX data loaders.
 */

#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace ai {

/// Row-major float32 matrix type used for sample-contiguous dataset storage.
using RowMajorMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/**
 * @brief Mini-batch pair holding batched feature rows and integer class targets.
 */
struct Batch {
    Eigen::MatrixXf inputs;   ///< Input feature matrix of shape (B, D).
    Eigen::VectorXi targets;  ///< Ground-truth integer class indices of length B.
};

/**
 * @brief Abstract base interface for indexable datasets yielding mini-batches.
 *
 * Copying and moving are deleted on the base interface to prevent object slicing
 * when datasets are referenced polymorphically by DataLoader.
 */
class Dataset {
public:
    /**
     * @brief Virtual destructor enabling safe polymorphic destruction.
     */
    virtual ~Dataset() = default;

    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;
    Dataset(Dataset&&) = delete;
    Dataset& operator=(Dataset&&) = delete;

    /**
     * @brief Returns the total number of samples in the dataset.
     * @return Total sample count N.
     */
    [[nodiscard]] virtual Eigen::Index size() const noexcept = 0;

    /**
     * @brief Returns the feature dimensionality of each sample.
     * @return Feature width D per sample.
     */
    [[nodiscard]] virtual Eigen::Index feature_dim() const noexcept = 0;

    /**
     * @brief Extracts a mini-batch corresponding to the requested sample indices.
     * @param indices Non-empty span of zero-based sample indices in [0, size() - 1].
     * @return Batch with inputs of shape (indices.size(), feature_dim()) and matching targets.
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index lies outside [0, size() - 1].
     */
    [[nodiscard]] virtual Batch get_batch(std::span<const Eigen::Index> indices) const = 0;

    /**
     * @brief Convenience overload forwarding a braced index list to get_batch(std::span).
     * @param indices Braced list of zero-based sample indices in [0, size() - 1].
     * @return Batch with inputs of shape (indices.size(), feature_dim()) and matching targets.
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index lies outside [0, size() - 1].
     */
    [[nodiscard]] Batch get_batch(std::initializer_list<Eigen::Index> indices) const {
        return get_batch(std::span<const Eigen::Index>(indices.begin(), indices.size()));
    }

protected:
    /**
     * @brief Default constructor restricted to concrete Dataset implementations.
     */
    Dataset() = default;
};

/**
 * @brief In-memory Eigen-backed Dataset owning an (N, D) feature matrix and length-N target vector.
 *
 * Non-copyable to avoid accidental deep copies of large datasets, while supporting
 * efficient noexcept move construction and move assignment so loaders can return
 * instances by value.
 */
class TensorDataset final : public Dataset {
public:
    /**
     * @brief Constructs a TensorDataset taking ownership of inputs and targets.
     * @param inputs Row-major feature matrix of shape (N, D) with N > 0 and D > 0.
     * @param targets Integer target vector of length N.
     * @throws std::invalid_argument If inputs has zero rows or columns, or targets.size() != inputs.rows().
     */
    TensorDataset(RowMajorMatrixXf inputs, Eigen::VectorXi targets);

    TensorDataset(const TensorDataset&) = delete;
    TensorDataset& operator=(const TensorDataset&) = delete;

    /**
     * @brief Move-constructs a TensorDataset in O(1), leaving the source empty.
     * @param other Source TensorDataset whose storage is transferred.
     */
    TensorDataset(TensorDataset&& other) noexcept;

    /**
     * @brief Move-assigns a TensorDataset in O(1), leaving the source empty.
     * @param other Source TensorDataset whose storage is transferred.
     * @return Reference to *this.
     */
    TensorDataset& operator=(TensorDataset&& other) noexcept;

    /**
     * @brief Destroys the TensorDataset and its owned matrices.
     */
    ~TensorDataset() override = default;

    /**
     * @brief Returns the number of stored samples N.
     * @return Row count of inputs() (0 if moved-from).
     */
    [[nodiscard]] Eigen::Index size() const noexcept override;

    /**
     * @brief Returns the feature dimensionality D per sample.
     * @return Column count of inputs() (0 if moved-from).
     */
    [[nodiscard]] Eigen::Index feature_dim() const noexcept override;

    using Dataset::get_batch;

    /**
     * @brief Gathers a mini-batch of rows and targets for the specified sample indices.
     * @param indices Non-empty sample index span with entries in [0, size() - 1].
     * @return Batch containing copied rows (B, D) and targets (B).
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index is negative or >= size().
     */
    [[nodiscard]] Batch get_batch(std::span<const Eigen::Index> indices) const override;

    /**
     * @brief Returns read-only access to the underlying row-major (N, D) feature matrix.
     * @return Const reference to the stored row-major inputs matrix.
     */
    [[nodiscard]] const RowMajorMatrixXf& inputs() const noexcept;

    /**
     * @brief Returns read-only access to the underlying length-N target vector.
     * @return Const reference to the stored targets vector.
     */
    [[nodiscard]] const Eigen::VectorXi& targets() const noexcept;

private:
    RowMajorMatrixXf inputs_;
    Eigen::VectorXi targets_;
};

/**
 * @brief Deterministic epoch-based mini-batch iterator over any ai::Dataset.
 *
 * Non-copyable and non-movable because it holds a non-owning reference to the
 * underlying Dataset (which must outlive the DataLoader) alongside persistent
 * std::mt19937 PRNG state across epochs.
 */
class DataLoader {
public:
    /**
     * @brief Constructs a DataLoader and initializes epoch 0.
     * @param dataset Referenced Dataset instance (must have size() > 0 and feature_dim() > 0,
     *        and must outlive this DataLoader).
     * @param batch_size Maximum number of samples per batch (must be > 0).
     * @param shuffle Whether to shuffle sample order deterministically at each epoch start.
     * @param seed Explicit RNG seed initializing the persistent std::mt19937 generator.
     * @param drop_last Whether to omit a trailing partial batch when N is not divisible by batch_size.
     * @throws std::invalid_argument If dataset is empty, feature_dim() <= 0, or batch_size <= 0.
     */
    DataLoader(const Dataset& dataset,
               Eigen::Index batch_size,
               bool shuffle,
               std::uint32_t seed,
               bool drop_last = false);

    /**
     * @brief Deleted overload rejecting const Dataset rvalue temporaries to prevent dangling references.
     */
    DataLoader(const Dataset&&,
               Eigen::Index,
               bool,
               std::uint32_t,
               bool = false) = delete;

    /**
     * @brief Deleted overload rejecting Dataset rvalue temporaries to prevent dangling references.
     */
    DataLoader(Dataset&&,
               Eigen::Index,
               bool,
               std::uint32_t,
               bool = false) = delete;

    DataLoader(const DataLoader&) = delete;
    DataLoader& operator=(const DataLoader&) = delete;
    DataLoader(DataLoader&&) = delete;
    DataLoader& operator=(DataLoader&&) = delete;

    /**
     * @brief Resets the batch cursor to the beginning of a new epoch and reshuffles if enabled.
     */
    void reset();

    /**
     * @brief Reports whether at least one batch remains in the current epoch.
     * @return True if next() can yield another Batch; false otherwise.
     */
    [[nodiscard]] bool has_next() const noexcept;

    /**
     * @brief Returns the next mini-batch in the current epoch and advances the cursor.
     * @return Batch of shape (B_actual, D) and length B_actual.
     * @throws std::out_of_range If !has_next().
     */
    Batch next();

    /**
     * @brief Returns the total number of batches yielded per epoch.
     * @return Batch count (floor(N / B) when drop_last() is true; ceil(N / B) otherwise).
     */
    [[nodiscard]] Eigen::Index num_batches() const noexcept;

    /**
     * @brief Returns the configured nominal mini-batch size.
     * @return Positive batch size B.
     */
    [[nodiscard]] Eigen::Index batch_size() const noexcept;

    /**
     * @brief Returns the total number of samples in the referenced Dataset.
     * @return Dataset sample count N.
     */
    [[nodiscard]] Eigen::Index dataset_size() const noexcept;

    /**
     * @brief Reports whether per-epoch shuffling is enabled.
     * @return True if sample indices are shuffled on initialization and reset().
     */
    [[nodiscard]] bool shuffle() const noexcept;

    /**
     * @brief Reports whether trailing partial batches are dropped.
     * @return True if incomplete trailing batches are omitted; false otherwise.
     */
    [[nodiscard]] bool drop_last() const noexcept;

private:
    const Dataset& dataset_;
    Eigen::Index batch_size_;
    bool shuffle_;
    bool drop_last_;
    std::mt19937 rng_;
    std::vector<Eigen::Index> indices_;
    Eigen::Index cursor_;
    Eigen::Index num_batches_;
};

/**
 * @brief Portable static loader for big-endian IDX binary datasets (idx3-ubyte / idx1-ubyte).
 *
 * Supports arbitrary 2D image resolutions (rows x cols) and arbitrary uint8 class labels
 * (0..255), covering MNIST, Fashion-MNIST, KMNIST, EMNIST, and custom IDX files without
 * coupling to any neural network module or optimizer.
 */
class MNISTLoader {
public:
    MNISTLoader() = delete;

    /**
     * @brief Reads an idx3-ubyte binary image file into a row-flattened (N_out, rows * cols) matrix.
     * @param images_path Path to the idx3-ubyte binary file.
     * @param normalize If true, scales pixel values by 1.0f / 255.0f to [0.0f, 1.0f];
     *        otherwise converts uint8 values directly to [0.0f, 255.0f].
     * @param max_samples Optional cap limiting loaded samples to min(count, *max_samples)
     *        after validating complete file integrity.
     * @return Float32 matrix of shape (N_out, rows * cols) in row-major pixel flattening order.
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If the file cannot be opened or fails IDX header/payload validation.
     */
    [[nodiscard]] static Eigen::MatrixXf load_images(
        const std::filesystem::path& images_path,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Reads an idx1-ubyte binary label file into an Eigen::VectorXi of length N_out.
     * @param labels_path Path to the idx1-ubyte binary file.
     * @param max_samples Optional cap limiting loaded labels to min(count, *max_samples)
     *        after validating complete file integrity.
     * @return Integer vector of length N_out preserving raw uint8 labels in [0, 255].
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If the file cannot be opened or fails IDX header/payload validation.
     */
    [[nodiscard]] static Eigen::VectorXi load_labels(
        const std::filesystem::path& labels_path,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Loads paired idx3-ubyte images and idx1-ubyte labels into a TensorDataset.
     * @param images_path Path to the idx3-ubyte binary image file.
     * @param labels_path Path to the idx1-ubyte binary label file.
     * @param normalize If true, scales pixels by 1.0f / 255.0f to [0.0f, 1.0f];
     *        otherwise preserves [0.0f, 255.0f].
     * @param max_samples Optional cap limiting loaded samples after validating both files
     *        and verifying total image count == total label count.
     * @return TensorDataset owning the loaded (N_out, rows * cols) inputs and length-N_out targets.
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If either file fails I/O or IDX validation, or if total counts differ.
     */
    [[nodiscard]] static TensorDataset load(
        const std::filesystem::path& images_path,
        const std::filesystem::path& labels_path,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);
};

}  // namespace ai
