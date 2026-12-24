/**
 * @file data.hpp
 * @brief Dataset-agnostic Row-Major mini-batching abstractions and portable binary IDX loaders.
 */

#pragma once

#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace ai {

/**
 * @brief Mini-batch pair holding Row-Major N-D input Tensors and type-safe IntTensor targets.
 */
struct Batch {
    Tensor inputs;      ///< Contiguous Row-Major input batch Tensor of shape (B, ...sample_shape).
    IntTensor targets;  ///< Contiguous integer targets IntTensor of shape (B, ...).
};

/**
 * @brief Abstract base interface for indexable datasets yielding N-D mini-batches.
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
     * @brief Returns the flattened scalar feature width of each sample.
     * @return Total scalar feature elements D per sample.
     */
    [[nodiscard]] virtual Eigen::Index feature_dim() const noexcept = 0;

    /**
     * @brief Returns the per-sample logical shape excluding the leading sample axis.
     * @return TensorShape of one sample (defaults to {feature_dim()} when feature_dim() > 0).
     */
    [[nodiscard]] virtual TensorShape sample_shape() const;

    /**
     * @brief Extracts a mini-batch corresponding to the requested sample indices.
     * @param indices Non-empty span of zero-based sample indices in [0, size() - 1].
     * @return Batch with inputs of shape (indices.size(), ...sample_shape) and matching targets.
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index lies outside [0, size() - 1].
     */
    [[nodiscard]] virtual Batch get_batch(std::span<const Eigen::Index> indices) const = 0;

    /**
     * @brief Populates an existing Batch for the requested indices, reusing its buffer capacity.
     * @param indices Non-empty span of zero-based sample indices in [0, size() - 1].
     * @param out Destination Batch whose Tensor buffers are resized in place and overwritten.
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index lies outside [0, size() - 1].
     */
    virtual void get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const;

    /**
     * @brief Convenience overload forwarding a braced index list to get_batch(std::span).
     * @param indices Braced list of zero-based sample indices in [0, size() - 1].
     * @return Batch with inputs of shape (indices.size(), ...sample_shape) and matching targets.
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
 * @brief In-memory Row-Major Tensor-backed Dataset owning N-D inputs and IntTensor targets.
 *
 * Copies contiguous sample slices directly into Batch buffers via std::memcpy without
 * column-major transposition, and reuses Batch storage capacity across get_batch_into() calls.
 * Non-copyable to avoid accidental deep copies of large datasets, while supporting noexcept moves.
 */
class TensorDataset final : public Dataset {
public:
    /**
     * @brief Constructs a TensorDataset taking ownership of inputs and targets.
     * @param inputs Non-empty Row-Major Tensor of rank >= 2 with shape (N, ...sample_shape).
     * @param targets Non-empty IntTensor of rank >= 1 with leading extent == N.
     * @throws std::invalid_argument If inputs is empty or rank < 2, targets is empty,
     *         or targets.dim(0) != inputs.dim(0).
     */
    TensorDataset(Tensor inputs, IntTensor targets);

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
     * @brief Destroys the TensorDataset and its owned Tensors.
     */
    ~TensorDataset() override = default;

    /**
     * @brief Returns the number of stored samples N.
     * @return Leading dimension of inputs() (0 if moved-from).
     */
    [[nodiscard]] Eigen::Index size() const noexcept override;

    /**
     * @brief Returns the flattened scalar feature width D per sample.
     * @return Product of sample_shape() extents (0 if moved-from).
     */
    [[nodiscard]] Eigen::Index feature_dim() const noexcept override;

    /**
     * @brief Returns the N-D per-sample shape (excluding the leading sample count axis).
     * @return TensorShape of each sample (empty if moved-from).
     */
    [[nodiscard]] TensorShape sample_shape() const override;

    using Dataset::get_batch;

    /**
     * @brief Gathers a mini-batch of inputs and targets into a newly constructed Batch.
     * @param indices Non-empty sample index span with entries in [0, size() - 1].
     * @return Batch containing copied sample slices (B, ...sample_shape) and targets (B, ...).
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index is negative or >= size().
     */
    [[nodiscard]] Batch get_batch(std::span<const Eigen::Index> indices) const override;

    /**
     * @brief Gathers a mini-batch into out via std::memcpy, reusing existing Batch capacity.
     * @param indices Non-empty sample index span with entries in [0, size() - 1].
     * @param out Destination Batch whose Tensor buffers are resized in place and overwritten.
     * @throws std::invalid_argument If indices is empty.
     * @throws std::out_of_range If any index is negative or >= size().
     */
    void get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const override;

    /**
     * @brief Returns read-only access to the underlying contiguous Row-Major inputs Tensor.
     * @return Const reference to the stored inputs Tensor.
     */
    [[nodiscard]] const Tensor& inputs() const noexcept;

    /**
     * @brief Returns read-only access to the underlying contiguous IntTensor targets.
     * @return Const reference to the stored targets IntTensor.
     */
    [[nodiscard]] const IntTensor& targets() const noexcept;

private:
    Tensor inputs_;
    IntTensor targets_;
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
     * @brief Populates out with the next mini-batch, reusing its buffers, and advances the cursor.
     * @param out Destination Batch populated via Dataset::get_batch_into().
     * @throws std::out_of_range If !has_next().
     */
    void next(Batch& out);

    /**
     * @brief Returns the next mini-batch in the current epoch and advances the cursor.
     * @return Batch of shape (B_actual, ...sample_shape) and targets (B_actual, ...).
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
     * @brief Reads an idx3-ubyte binary image file into a Row-Major Tensor (N_out, rows * cols).
     * @param images_path Path to the idx3-ubyte binary file.
     * @param normalize If true, scales pixel values by 1.0f / 255.0f to [0.0f, 1.0f];
     *        otherwise converts uint8 values directly to [0.0f, 255.0f].
     * @param max_samples Optional cap limiting loaded samples to min(count, *max_samples)
     *        after validating complete file integrity.
     * @return Row-Major float32 Tensor of shape (N_out, rows * cols).
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If the file cannot be opened or fails IDX header/payload validation.
     */
    [[nodiscard]] static Tensor load_images(
        const std::filesystem::path& images_path,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Reads an idx1-ubyte binary label file into a 1D IntTensor of shape (N_out).
     * @param labels_path Path to the idx1-ubyte binary file.
     * @param max_samples Optional cap limiting loaded labels to min(count, *max_samples)
     *        after validating complete file integrity.
     * @return Contiguous 1D IntTensor of shape (N_out) preserving uint8 labels in [0, 255].
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If the file cannot be opened or fails IDX header/payload validation.
     */
    [[nodiscard]] static IntTensor load_labels(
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
     * @return TensorDataset owning the loaded (N_out, rows * cols) inputs and (N_out) targets.
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If either file fails I/O or IDX validation, or if total counts differ.
     */
    [[nodiscard]] static TensorDataset load(
        const std::filesystem::path& images_path,
        const std::filesystem::path& labels_path,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);

    /**
     * @brief Loads paired idx3-ubyte images and idx1-ubyte labels as an NCHW TensorDataset.
     *
     * Opens and validates each file exactly once (using std::error_code filesystem status checks)
     * and decodes images directly into contiguous Row-Major shape (N_out, 1, rows, cols) without
     * an intermediate flatten/reshape pass or target copy.
     *
     * @param images_path Path to the idx3-ubyte binary image file.
     * @param labels_path Path to the idx1-ubyte binary label file.
     * @param normalize If true, scales pixels by 1.0f / 255.0f to [0.0f, 1.0f];
     *        otherwise preserves [0.0f, 255.0f].
     * @param max_samples Optional cap limiting loaded samples after validating both files
     *        and verifying total image count == total label count.
     * @return TensorDataset owning the loaded (N_out, 1, rows, cols) inputs and (N_out) targets.
     * @throws std::invalid_argument If max_samples has a value <= 0.
     * @throws std::runtime_error If either file fails I/O or IDX validation, or if total counts differ.
     */
    [[nodiscard]] static TensorDataset load_nchw(
        const std::filesystem::path& images_path,
        const std::filesystem::path& labels_path,
        bool normalize = true,
        std::optional<Eigen::Index> max_samples = std::nullopt);
};

}  // namespace ai
