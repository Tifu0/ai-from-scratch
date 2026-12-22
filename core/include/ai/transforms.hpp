/**
 * @file transforms.hpp
 * @brief Deterministic NCHW image transform primitives and wrapper Dataset pipeline.
 */

#pragma once

#include "ai/data.hpp"
#include "ai/spatial.hpp"
#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <vector>

namespace ai {

/**
 * @brief Abstract base interface for in-place transforms over contiguous NCHW image batches.
 *
 * Non-copyable and non-movable to prevent slicing when owned polymorphically by ImageDataset.
 */
class ImageTransform {
public:
    /**
     * @brief Virtual destructor enabling safe polymorphic destruction.
     */
    virtual ~ImageTransform() = default;

    ImageTransform(const ImageTransform&) = delete;
    ImageTransform& operator=(const ImageTransform&) = delete;
    ImageTransform(ImageTransform&&) = delete;
    ImageTransform& operator=(ImageTransform&&) = delete;

    /**
     * @brief Computes the output batch shape produced for a given input batch shape.
     * @param batch_shape Input batch shape (B, C, H, W).
     * @return Transformed batch shape (defaults to returning batch_shape unchanged).
     * @throws std::invalid_argument If a shape-changing subclass rejects batch_shape.
     */
    [[nodiscard]] virtual TensorShape output_shape(const TensorShape& batch_shape) const;

    /**
     * @brief Applies the transform in place to a contiguous 4D NCHW batch tensor.
     * @param images Contiguous non-empty Row-Major tensor of shape (B, C, H, W).
     * @param rng Caller-owned PRNG driving any stochastic behavior deterministically.
     * @throws std::invalid_argument If images violates layout, rank, or parameter contracts.
     */
    virtual void apply(Tensor& images, std::mt19937& rng) const = 0;

protected:
    /**
     * @brief Default constructor restricted to concrete ImageTransform subclasses.
     */
    ImageTransform() = default;
};

/**
 * @brief Per-channel standardization transform computing (x - mean[c]) / std[c].
 */
class Normalize final : public ImageTransform {
public:
    /**
     * @brief Constructs a channel-wise Normalize transform.
     * @param mean Non-empty vector of finite per-channel mean values.
     * @param std Non-empty vector of finite strictly positive per-channel standard deviations
     *        matching mean.size().
     * @throws std::invalid_argument If mean or std is empty, lengths differ, any mean entry is
     *         non-finite, or any std entry is non-finite or <= 0.
     */
    Normalize(std::vector<float> mean, std::vector<float> std);

    /**
     * @brief Standardizes each (b, c) spatial plane in place; leaves rng untouched.
     * @param images Contiguous non-empty Row-Major tensor of shape (B, C, H, W) with
     *        C == mean.size().
     * @param rng Unused PRNG parameter preserved for interface uniformity.
     * @throws std::invalid_argument If images is empty, non-contiguous, rank != 4, or has a
     *         channel count mismatch.
     */
    void apply(Tensor& images, std::mt19937& rng) const override;

private:
    std::vector<float> mean_;
    std::vector<float> std_;
};

/**
 * @brief Stochastic per-sample horizontal flip across the width axis of NCHW images.
 */
class RandomHorizontalFlip final : public ImageTransform {
public:
    /**
     * @brief Constructs a RandomHorizontalFlip transform with flip probability p.
     * @param p Probability in [0.0f, 1.0f] of flipping each sample independently (default 0.5f).
     * @throws std::invalid_argument If p is non-finite, < 0.0f, or > 1.0f.
     */
    explicit RandomHorizontalFlip(float p = 0.5f);

    /**
     * @brief Mirrors columns w <-> W - 1 - w independently per sample with probability p.
     *
     * When p == 0.0f, returns immediately without drawing from rng. When p == 1.0f, flips every
     * sample without drawing from rng.
     *
     * @param images Contiguous non-empty Row-Major tensor of shape (B, C, H, W).
     * @param rng Caller-owned PRNG sampled once per image when 0.0f < p < 1.0f.
     * @throws std::invalid_argument If images is empty, non-contiguous, or rank != 4.
     */
    void apply(Tensor& images, std::mt19937& rng) const override;

private:
    float p_;
};

/**
 * @brief Per-sample random spatial crop with optional constant border padding.
 */
class RandomCrop final : public ImageTransform {
public:
    /**
     * @brief Constructs a RandomCrop transform.
     * @param crop_size Target output spatial dimensions (crop_h, crop_w), both > 0.
     * @param padding Symmetric zero-or-positive border padding (pad_h, pad_w) applied virtually
     *        around each input frame before cropping.
     * @param pad_value Finite constant fill value used for padded border regions.
     * @throws std::invalid_argument If crop_size dimensions are <= 0, padding dimensions are < 0,
     *         or pad_value is non-finite.
     */
    explicit RandomCrop(Size2D crop_size, Size2D padding = 0, float pad_value = 0.0f);

    /**
     * @brief Computes the post-crop batch shape (B, C, crop_size.h, crop_size.w).
     * @param batch_shape Input 4D batch shape (B, C, H, W).
     * @return Output TensorShape (B, C, crop_size.h, crop_size.w).
     * @throws std::invalid_argument If batch_shape is empty, rank != 4, or padded input dimensions
     *         overflow or are smaller than crop_size.
     */
    [[nodiscard]] TensorShape output_shape(const TensorShape& batch_shape) const override;

    /**
     * @brief Randomly crops each sample from its virtually padded frame (H + 2*pad_h, W + 2*pad_w).
     *
     * Acts as a no-op without consuming rng when padding == {0, 0} and crop_size == {H, W}.
     *
     * @param images Contiguous non-empty Row-Major tensor of shape (B, C, H, W), replaced with
     *        the cropped (B, C, crop_size.h, crop_size.w) tensor on completion.
     * @param rng Caller-owned PRNG sampled uniformly over valid crop origins.
     * @throws std::invalid_argument If images is empty, non-contiguous, rank != 4, or padded
     *         input dimensions overflow or are smaller than crop_size.
     */
    void apply(Tensor& images, std::mt19937& rng) const override;

private:
    Size2D crop_size_;
    Size2D padding_;
    float pad_value_;
};

/**
 * @brief Dataset decorator applying an ordered sequence of ImageTransforms deterministically.
 *
 * Holds a non-owning reference to the base Dataset (which must outlive this ImageDataset) and
 * owns a single mutable std::mt19937 seeded explicitly at construction for reproducible
 * single-threaded batch generation without mutating the base Dataset.
 */
class ImageDataset final : public Dataset {
public:
    /**
     * @brief Constructs an ImageDataset wrapping base with an ordered transform pipeline.
     * @param base Referenced 3D-sample Dataset (must have size() > 0, sample_shape().rank() == 3,
     *        and must outlive this ImageDataset).
     * @param transforms Ordered list of non-null ImageTransform pointers owned by this dataset.
     * @param seed Explicit RNG seed initializing the internal std::mt19937 generator.
     * @throws std::invalid_argument If base is empty, base.sample_shape() is not non-empty 3D,
     *         any transform pointer is null, or chained output_shape validation fails.
     */
    ImageDataset(const Dataset& base,
                 std::vector<std::unique_ptr<ImageTransform>> transforms,
                 std::uint32_t seed);

    /**
     * @brief Deleted overload rejecting const Dataset rvalue temporaries to prevent dangling references.
     */
    ImageDataset(const Dataset&&,
                 std::vector<std::unique_ptr<ImageTransform>>,
                 std::uint32_t) = delete;

    /**
     * @brief Deleted overload rejecting Dataset rvalue temporaries to prevent dangling references.
     */
    ImageDataset(Dataset&&, std::vector<std::unique_ptr<ImageTransform>>, std::uint32_t) = delete;

    ImageDataset(const ImageDataset&) = delete;
    ImageDataset& operator=(const ImageDataset&) = delete;
    ImageDataset(ImageDataset&&) = delete;
    ImageDataset& operator=(ImageDataset&&) = delete;

    /**
     * @brief Destroys the ImageDataset and its owned transforms.
     */
    ~ImageDataset() override = default;

    /**
     * @brief Returns the total number of samples in the base Dataset.
     * @return Sample count N.
     */
    [[nodiscard]] Eigen::Index size() const noexcept override;

    /**
     * @brief Returns the flattened post-transform scalar feature width per sample.
     * @return Product C_out * H_out * W_out.
     */
    [[nodiscard]] Eigen::Index feature_dim() const noexcept override;

    /**
     * @brief Returns the post-transform 3D per-sample shape (C, H_out, W_out).
     * @return Precomputed transformed sample TensorShape.
     */
    [[nodiscard]] TensorShape sample_shape() const override;

    using Dataset::get_batch;

    /**
     * @brief Gathers a mini-batch from base and applies all transforms in order.
     * @param indices Non-empty span of zero-based sample indices in [0, size() - 1].
     * @return Transformed Batch without modifying the base Dataset.
     * @throws std::invalid_argument If indices is empty or any transform rejects the batch.
     * @throws std::out_of_range If any index lies outside [0, size() - 1].
     */
    [[nodiscard]] Batch get_batch(std::span<const Eigen::Index> indices) const override;

    /**
     * @brief Gathers a mini-batch from base into out and applies all transforms in order.
     * @param indices Non-empty span of zero-based sample indices in [0, size() - 1].
     * @param out Destination Batch populated from base and transformed in place.
     * @throws std::invalid_argument If indices is empty or any transform rejects the batch.
     * @throws std::out_of_range If any index lies outside [0, size() - 1].
     */
    void get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const override;

private:
    const Dataset& base_;
    std::vector<std::unique_ptr<ImageTransform>> transforms_;
    mutable std::mt19937 rng_;
    TensorShape sample_shape_;
    Eigen::Index feature_dim_{0};
};

}  // namespace ai
