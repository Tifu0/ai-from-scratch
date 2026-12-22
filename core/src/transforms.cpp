#include "ai/transforms.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ai {

namespace {

void validate_nchw_batch(const Tensor& images, const char* caller) {
    if (images.empty()) {
        throw std::invalid_argument(std::string(caller) + " input tensor must be non-empty");
    }
    if (!images.is_contiguous()) {
        throw std::invalid_argument(std::string(caller) + " input tensor must be contiguous");
    }
    if (images.rank() != 4) {
        throw std::invalid_argument(std::string(caller) +
                                    " input tensor must have rank 4 (B, C, H, W)");
    }
}

std::size_t compute_max_crop_origin(std::size_t input_extent,
                                    Eigen::Index padding,
                                    Eigen::Index crop_extent) {
    const std::size_t pad_u = static_cast<std::size_t>(padding);
    const std::size_t crop_u = static_cast<std::size_t>(crop_extent);
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

    if (pad_u > (kMaxSize / 2u)) {
        throw std::invalid_argument("RandomCrop padded dimension overflows std::size_t");
    }
    const std::size_t two_pad = 2u * pad_u;
    if (input_extent > (kMaxSize - two_pad)) {
        throw std::invalid_argument("RandomCrop padded dimension overflows std::size_t");
    }
    const std::size_t padded_extent = input_extent + two_pad;
    if (padded_extent < crop_u) {
        throw std::invalid_argument("RandomCrop crop_size exceeds padded input spatial dimensions");
    }
    return padded_extent - crop_u;
}

}  // namespace

TensorShape ImageTransform::output_shape(const TensorShape& batch_shape) const {
    return batch_shape;
}

Normalize::Normalize(std::vector<float> mean, std::vector<float> std)
    : mean_(std::move(mean)), std_(std::move(std)) {
    if (mean_.empty() || std_.empty()) {
        throw std::invalid_argument("Normalize mean and std must not be empty");
    }
    if (mean_.size() != std_.size()) {
        throw std::invalid_argument("Normalize mean and std must have equal length");
    }
    for (std::size_t c = 0; c < mean_.size(); ++c) {
        if (!std::isfinite(mean_[c])) {
            throw std::invalid_argument("Normalize mean entries must be finite");
        }
        if (!std::isfinite(std_[c]) || std_[c] <= 0.0f) {
            throw std::invalid_argument(
                "Normalize std entries must be finite and strictly positive");
        }
    }
}

void Normalize::apply(Tensor& images, std::mt19937& rng) const {
    static_cast<void>(rng);
    validate_nchw_batch(images, "Normalize::apply");

    const std::size_t batch = images.dim(0);
    const std::size_t channels = images.dim(1);
    const std::size_t height = images.dim(2);
    const std::size_t width = images.dim(3);

    if (channels != mean_.size()) {
        throw std::invalid_argument(
            "Normalize::apply input channel count does not match mean/std length");
    }

    const std::size_t plane_elems = height * width;
    if (plane_elems > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())) {
        throw std::overflow_error("Normalize::apply spatial plane size exceeds Eigen::Index");
    }
    const Eigen::Index plane_idx = static_cast<Eigen::Index>(plane_elems);
    float* base = images.data();

    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t batch_offset = b * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            const float mean_c = mean_[c];
            const float std_c = std_[c];
            Eigen::Map<Eigen::ArrayXf> plane(base + (batch_offset + c) * plane_elems, plane_idx);
            plane = (plane - mean_c) / std_c;
        }
    }
}

RandomHorizontalFlip::RandomHorizontalFlip(float p) : p_(p) {
    if (!std::isfinite(p_) || p_ < 0.0f || p_ > 1.0f) {
        throw std::invalid_argument(
            "RandomHorizontalFlip probability p must be finite and in [0, 1]");
    }
}

void RandomHorizontalFlip::apply(Tensor& images, std::mt19937& rng) const {
    validate_nchw_batch(images, "RandomHorizontalFlip::apply");

    if (p_ == 0.0f) {
        return;
    }

    const std::size_t batch = images.dim(0);
    const std::size_t channels = images.dim(1);
    const std::size_t height = images.dim(2);
    const std::size_t width = images.dim(3);
    const std::size_t plane_elems = height * width;
    float* base = images.data();

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t b = 0; b < batch; ++b) {
        const bool do_flip = (p_ == 1.0f) || (dist(rng) < p_);
        if (!do_flip || width <= 1) {
            continue;
        }
        float* sample_ptr = base + (b * channels) * plane_elems;
        for (std::size_t c = 0; c < channels; ++c) {
            float* plane_ptr = sample_ptr + c * plane_elems;
            for (std::size_t h = 0; h < height; ++h) {
                float* row_ptr = plane_ptr + h * width;
                std::reverse(row_ptr, row_ptr + width);
            }
        }
    }
}

RandomCrop::RandomCrop(Size2D crop_size, Size2D padding, float pad_value)
    : crop_size_(crop_size), padding_(padding), pad_value_(pad_value) {
    if (crop_size_.h <= 0 || crop_size_.w <= 0) {
        throw std::invalid_argument("RandomCrop crop_size dimensions must be strictly positive");
    }
    if (padding_.h < 0 || padding_.w < 0) {
        throw std::invalid_argument("RandomCrop padding dimensions must be non-negative");
    }
    if (!std::isfinite(pad_value_)) {
        throw std::invalid_argument("RandomCrop pad_value must be finite");
    }
}

TensorShape RandomCrop::output_shape(const TensorShape& batch_shape) const {
    if (batch_shape.empty() || batch_shape.rank() != 4) {
        throw std::invalid_argument(
            "RandomCrop::output_shape batch_shape must be non-empty rank 4 (B, C, H, W)");
    }
    static_cast<void>(compute_max_crop_origin(batch_shape[2], padding_.h, crop_size_.h));
    static_cast<void>(compute_max_crop_origin(batch_shape[3], padding_.w, crop_size_.w));
    return TensorShape({batch_shape[0],
                        batch_shape[1],
                        static_cast<std::size_t>(crop_size_.h),
                        static_cast<std::size_t>(crop_size_.w)});
}

void RandomCrop::apply(Tensor& images, std::mt19937& rng) const {
    validate_nchw_batch(images, "RandomCrop::apply");

    const std::size_t batch = images.dim(0);
    const std::size_t channels = images.dim(1);
    const std::size_t in_h = images.dim(2);
    const std::size_t in_w = images.dim(3);

    const std::size_t max_top = compute_max_crop_origin(in_h, padding_.h, crop_size_.h);
    const std::size_t max_left = compute_max_crop_origin(in_w, padding_.w, crop_size_.w);

    const std::size_t crop_h = static_cast<std::size_t>(crop_size_.h);
    const std::size_t crop_w = static_cast<std::size_t>(crop_size_.w);
    const std::size_t pad_h = static_cast<std::size_t>(padding_.h);
    const std::size_t pad_w = static_cast<std::size_t>(padding_.w);

    if (pad_h == 0 && pad_w == 0 && crop_h == in_h && crop_w == in_w) {
        return;
    }

    Tensor output(TensorShape({batch, channels, crop_h, crop_w}));
    const std::size_t in_plane = in_h * in_w;
    const std::size_t out_plane = crop_h * crop_w;
    const std::size_t in_sample_stride = channels * in_plane;
    const std::size_t out_sample_stride = channels * out_plane;

    const float* src_base = images.data();
    float* dst_base = output.data();

    std::uniform_int_distribution<std::size_t> top_dist(0, max_top);
    std::uniform_int_distribution<std::size_t> left_dist(0, max_left);

    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t top = (max_top == 0) ? 0 : top_dist(rng);
        const std::size_t left = (max_left == 0) ? 0 : left_dist(rng);

        const std::size_t src_h_start = (top < pad_h) ? 0 : (top - pad_h);
        const std::size_t src_h_end =
            std::min(in_h, ((top + crop_h) > pad_h) ? (top + crop_h - pad_h) : 0);
        const std::size_t valid_rows = (src_h_end > src_h_start) ? (src_h_end - src_h_start) : 0;

        const std::size_t src_w_start = (left < pad_w) ? 0 : (left - pad_w);
        const std::size_t src_w_end =
            std::min(in_w, ((left + crop_w) > pad_w) ? (left + crop_w - pad_w) : 0);
        const std::size_t valid_cols = (src_w_end > src_w_start) ? (src_w_end - src_w_start) : 0;

        float* dst_sample = dst_base + b * out_sample_stride;
        if (valid_rows == 0 || valid_cols == 0) {
            std::fill_n(dst_sample, out_sample_stride, pad_value_);
            continue;
        }

        const std::size_t valid_oh_start = (top < pad_h) ? (pad_h - top) : 0;
        const std::size_t valid_oh_end = valid_oh_start + valid_rows;
        const std::size_t bottom_pad_rows = crop_h - valid_oh_end;

        const std::size_t valid_ow_start = (left < pad_w) ? (pad_w - left) : 0;
        const std::size_t valid_ow_end = valid_ow_start + valid_cols;
        const std::size_t right_pad_cols = crop_w - valid_ow_end;
        const std::size_t copy_bytes = valid_cols * sizeof(float);

        const float* src_sample = src_base + b * in_sample_stride;
        for (std::size_t c = 0; c < channels; ++c) {
            const float* src_plane = src_sample + c * in_plane;
            float* dst_plane = dst_sample + c * out_plane;

            if (valid_oh_start > 0) {
                std::fill_n(dst_plane, valid_oh_start * crop_w, pad_value_);
            }
            for (std::size_t r = 0; r < valid_rows; ++r) {
                const float* src_row = src_plane + (src_h_start + r) * in_w + src_w_start;
                float* dst_row = dst_plane + (valid_oh_start + r) * crop_w;
                if (valid_ow_start > 0) {
                    std::fill_n(dst_row, valid_ow_start, pad_value_);
                }
                std::memcpy(dst_row + valid_ow_start, src_row, copy_bytes);
                if (right_pad_cols > 0) {
                    std::fill_n(dst_row + valid_ow_end, right_pad_cols, pad_value_);
                }
            }
            if (bottom_pad_rows > 0) {
                std::fill_n(
                    dst_plane + valid_oh_end * crop_w, bottom_pad_rows * crop_w, pad_value_);
            }
        }
    }

    images = std::move(output);
}

ImageDataset::ImageDataset(const Dataset& base,
                           std::vector<std::unique_ptr<ImageTransform>> transforms,
                           std::uint32_t seed)
    : base_(base), transforms_(std::move(transforms)), rng_(seed) {
    if (base_.size() <= 0) {
        throw std::invalid_argument("ImageDataset base dataset size must be strictly positive");
    }
    const TensorShape base_sample_shape = base_.sample_shape();
    if (base_sample_shape.empty() || base_sample_shape.rank() != 3) {
        throw std::invalid_argument(
            "ImageDataset base dataset sample_shape must be non-empty 3D (C, H, W)");
    }

    TensorShape batch_shape({1, base_sample_shape[0], base_sample_shape[1], base_sample_shape[2]});
    for (const auto& op : transforms_) {
        if (op == nullptr) {
            throw std::invalid_argument("ImageDataset transform pointer must not be null");
        }
        batch_shape = op->output_shape(batch_shape);
        if (batch_shape.empty() || batch_shape.rank() != 4) {
            throw std::invalid_argument(
                "ImageDataset transform output_shape must remain non-empty 4D (B, C, H, W)");
        }
    }

    sample_shape_ = TensorShape(batch_shape.dims().subspan(1));
    if (sample_shape_.numel() >
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())) {
        throw std::overflow_error("ImageDataset sample feature_dim exceeds Eigen::Index");
    }
    feature_dim_ = static_cast<Eigen::Index>(sample_shape_.numel());
}

Eigen::Index ImageDataset::size() const noexcept {
    return base_.size();
}

Eigen::Index ImageDataset::feature_dim() const noexcept {
    return feature_dim_;
}

TensorShape ImageDataset::sample_shape() const {
    return sample_shape_;
}

Batch ImageDataset::get_batch(std::span<const Eigen::Index> indices) const {
    Batch batch;
    get_batch_into(indices, batch);
    return batch;
}

void ImageDataset::get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const {
    base_.get_batch_into(indices, out);
    for (const auto& op : transforms_) {
        op->apply(out.inputs, rng_);
    }
}

}  // namespace ai
