#include "ai/data.hpp"
#include "validation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace ai {

namespace {

constexpr std::uint32_t kIdxImageMagic = 0x00000803u;
constexpr std::uint32_t kIdxLabelMagic = 0x00000801u;
constexpr std::uint64_t kImageHeaderBytes = 16u;
constexpr std::uint64_t kLabelHeaderBytes = 8u;

void validate_max_samples(std::optional<Eigen::Index> max_samples) {
    if (max_samples.has_value() && *max_samples <= 0) {
        throw std::invalid_argument("MNISTLoader max_samples must be strictly positive");
    }
}

std::uint32_t decode_be_u32(const unsigned char* bytes) noexcept {
    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) |
           static_cast<std::uint32_t>(bytes[3]);
}

TensorShape replace_leading_dim(const TensorShape& full_shape, std::size_t new_leading) {
    std::array<std::size_t, kMaxTensorRank> dims{};
    dims[0] = new_leading;
    for (std::size_t i = 1; i < full_shape.rank(); ++i) {
        dims[i] = full_shape[i];
    }
    return TensorShape(std::span<const std::size_t>(dims.data(), full_shape.rank()));
}

struct IdxFileHandle {
    std::ifstream stream;
    Eigen::Index count{0};
    Eigen::Index rows{1};
    Eigen::Index cols{1};
    Eigen::Index item_bytes{1};
};

IdxFileHandle open_and_validate_idx(const std::filesystem::path& path,
                                    std::uint32_t expected_magic,
                                    bool has_2d_dims) {
    std::error_code ec;
    const std::filesystem::file_status file_stat = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(file_stat)) {
        throw std::runtime_error(
            "MNISTLoader failed to open file '" + path.string() + "'");
    }
    if (!std::filesystem::is_regular_file(file_stat)) {
        throw std::runtime_error(
            "MNISTLoader path is not a regular file, expected IDX file '" + path.string() + "'");
    }

    std::ifstream stream(path, std::ios::binary);
    if (!stream.is_open()) {
        throw std::runtime_error(
            "MNISTLoader failed to open file '" + path.string() + "'");
    }

    stream.seekg(0, std::ios::end);
    const std::streamoff end_pos = stream.tellg();
    if (end_pos < 0) {
        throw std::runtime_error(
            "MNISTLoader failed to determine size of file '" + path.string() + "'");
    }
    const std::uint64_t file_bytes = static_cast<std::uint64_t>(end_pos);
    stream.seekg(0, std::ios::beg);

    const std::uint64_t header_bytes = has_2d_dims ? kImageHeaderBytes : kLabelHeaderBytes;
    if (file_bytes < header_bytes) {
        throw std::runtime_error(
            "MNISTLoader truncated IDX header in '" + path.string() + "'");
    }

    std::array<unsigned char, kImageHeaderBytes> header{};
    stream.read(reinterpret_cast<char*>(header.data()),
                static_cast<std::streamsize>(header_bytes));
    if (!stream || stream.gcount() != static_cast<std::streamsize>(header_bytes)) {
        throw std::runtime_error(
            "MNISTLoader failed to read IDX header in '" + path.string() + "'");
    }

    const std::uint32_t magic = decode_be_u32(header.data());
    if (magic != expected_magic) {
        throw std::runtime_error(
            "MNISTLoader invalid IDX magic number in '" + path.string() + "'");
    }

    const std::uint32_t count_u32 = decode_be_u32(header.data() + 4);
    if (count_u32 == 0u) {
        throw std::runtime_error(
            "MNISTLoader IDX sample count must be positive in '" + path.string() + "'");
    }

    std::uint32_t rows_u32 = 1u;
    std::uint32_t cols_u32 = 1u;
    if (has_2d_dims) {
        rows_u32 = decode_be_u32(header.data() + 8);
        cols_u32 = decode_be_u32(header.data() + 12);
        if (rows_u32 == 0u || cols_u32 == 0u) {
            throw std::runtime_error(
                "MNISTLoader IDX image dimensions must be positive in '" + path.string() + "'");
        }
    }

    const std::uint64_t count_u64 = static_cast<std::uint64_t>(count_u32);
    const std::uint64_t item_bytes_u64 =
        static_cast<std::uint64_t>(rows_u32) * static_cast<std::uint64_t>(cols_u32);
    if (count_u64 > (std::numeric_limits<std::uint64_t>::max() - header_bytes) / item_bytes_u64) {
        throw std::runtime_error(
            "MNISTLoader IDX payload byte count overflows in '" + path.string() + "'");
    }

    const std::uint64_t total_payload_bytes = count_u64 * item_bytes_u64;
    const std::uint64_t decoded_element_bytes =
        has_2d_dims ? static_cast<std::uint64_t>(sizeof(float))
                    : static_cast<std::uint64_t>(sizeof(std::int32_t));
    const std::uint64_t max_index =
        static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max());
    const std::uint64_t max_size =
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    const std::uint64_t max_stream =
        static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
    if (count_u64 > max_index || item_bytes_u64 > max_index ||
        total_payload_bytes > max_size / decoded_element_bytes ||
        total_payload_bytes > max_stream) {
        throw std::runtime_error(
            "MNISTLoader IDX dimensions exceed platform limits in '" + path.string() + "'");
    }

    const std::uint64_t expected_file_bytes = header_bytes + total_payload_bytes;
    if (file_bytes < expected_file_bytes) {
        throw std::runtime_error(
            "MNISTLoader truncated IDX payload in '" + path.string() + "'");
    }
    if (file_bytes > expected_file_bytes) {
        throw std::runtime_error(
            "MNISTLoader unexpected trailing bytes in IDX file '" + path.string() + "'");
    }

    IdxFileHandle handle;
    handle.stream = std::move(stream);
    handle.count = static_cast<Eigen::Index>(count_u64);
    handle.rows = static_cast<Eigen::Index>(rows_u32);
    handle.cols = static_cast<Eigen::Index>(cols_u32);
    handle.item_bytes = static_cast<Eigen::Index>(item_bytes_u64);
    return handle;
}

std::vector<std::uint8_t> read_raw_payload(IdxFileHandle& handle,
                                           const std::filesystem::path& path,
                                           std::optional<Eigen::Index> max_samples,
                                           Eigen::Index& out_count) {
    out_count = max_samples.has_value() ? std::min(handle.count, *max_samples) : handle.count;
    const std::size_t byte_count =
        static_cast<std::size_t>(out_count) * static_cast<std::size_t>(handle.item_bytes);
    std::vector<std::uint8_t> raw(byte_count);
    handle.stream.read(reinterpret_cast<char*>(raw.data()),
                       static_cast<std::streamsize>(byte_count));
    if (!handle.stream || handle.stream.gcount() != static_cast<std::streamsize>(byte_count)) {
        throw std::runtime_error(
            "MNISTLoader failed while reading IDX payload from '" + path.string() + "'");
    }
    return raw;
}

Tensor decode_images_payload(IdxFileHandle& handle,
                             const std::filesystem::path& path,
                             bool normalize,
                             std::optional<Eigen::Index> max_samples,
                             bool as_nchw) {
    Eigen::Index out_count = 0;
    const std::vector<std::uint8_t> raw =
        read_raw_payload(handle, path, max_samples, out_count);

    const TensorShape shape = as_nchw ? TensorShape({static_cast<std::size_t>(out_count),
                                                     std::size_t{1},
                                                     static_cast<std::size_t>(handle.rows),
                                                     static_cast<std::size_t>(handle.cols)})
                                      : TensorShape({static_cast<std::size_t>(out_count),
                                                     static_cast<std::size_t>(handle.item_bytes)});
    Tensor images(shape);
    using RowMajorMatrixU8 =
        Eigen::Matrix<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Map<const RowMajorMatrixU8> mapped(
        raw.data(), out_count, handle.item_bytes);
    auto dst = images.as_row_major_matrix(out_count, handle.item_bytes);
    if (normalize) {
        dst = (mapped.cast<float>().array() * (1.0f / 255.0f)).matrix();
    } else {
        dst = mapped.cast<float>();
    }
    return images;
}

IntTensor decode_labels_payload(IdxFileHandle& handle,
                                const std::filesystem::path& path,
                                std::optional<Eigen::Index> max_samples) {
    Eigen::Index out_count = 0;
    const std::vector<std::uint8_t> raw =
        read_raw_payload(handle, path, max_samples, out_count);

    IntTensor labels(TensorShape({static_cast<std::size_t>(out_count)}));
    const Eigen::Map<const Eigen::Matrix<std::uint8_t, Eigen::Dynamic, 1>> mapped(
        raw.data(), out_count);
    labels.as_vector() = mapped.cast<std::int32_t>();
    return labels;
}

TensorDataset load_dataset_impl(const std::filesystem::path& images_path,
                                const std::filesystem::path& labels_path,
                                bool normalize,
                                std::optional<Eigen::Index> max_samples,
                                bool as_nchw) {
    validate_max_samples(max_samples);
    IdxFileHandle image_handle = open_and_validate_idx(images_path, kIdxImageMagic, true);
    IdxFileHandle label_handle = open_and_validate_idx(labels_path, kIdxLabelMagic, false);

    if (image_handle.count != label_handle.count) {
        throw std::runtime_error("MNISTLoader sample count mismatch between images ('" +
                                 images_path.string() + "') and labels ('" + labels_path.string() +
                                 "')");
    }

    Tensor images =
        decode_images_payload(image_handle, images_path, normalize, max_samples, as_nchw);
    IntTensor labels = decode_labels_payload(label_handle, labels_path, max_samples);
    return TensorDataset(std::move(images), std::move(labels));
}

}  // namespace

TensorShape Dataset::sample_shape() const {
    const Eigen::Index dim = feature_dim();
    if (dim <= 0) {
        return TensorShape{};
    }
    return TensorShape({static_cast<std::size_t>(dim)});
}

void Dataset::get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const {
    out = get_batch(indices);
}

TensorDataset::TensorDataset(Tensor inputs, IntTensor targets) {
    if (inputs.empty() || inputs.rank() < 2) {
        throw std::invalid_argument(
            "TensorDataset inputs must be non-empty with rank >= 2");
    }
    if (targets.empty() || targets.rank() < 1) {
        throw std::invalid_argument(
            "TensorDataset targets must be non-empty with rank >= 1");
    }
    if (targets.dim(0) != inputs.dim(0)) {
        throw std::invalid_argument(
            "TensorDataset targets leading extent must match inputs sample count");
    }
    inputs_ = inputs.is_contiguous() ? std::move(inputs) : inputs.contiguous();
    targets_ = targets.is_contiguous() ? std::move(targets) : targets.contiguous();
}

TensorDataset::TensorDataset(TensorDataset&& other) noexcept
    : inputs_(std::move(other.inputs_)),
      targets_(std::move(other.targets_)) {
    other.inputs_ = Tensor{};
    other.targets_ = IntTensor{};
}

TensorDataset& TensorDataset::operator=(TensorDataset&& other) noexcept {
    if (this != &other) {
        inputs_ = std::move(other.inputs_);
        targets_ = std::move(other.targets_);
        other.inputs_ = Tensor{};
        other.targets_ = IntTensor{};
    }
    return *this;
}

Eigen::Index TensorDataset::size() const noexcept {
    return inputs_.empty() ? 0 : static_cast<Eigen::Index>(inputs_.dim(0));
}

TensorShape TensorDataset::sample_shape() const {
    if (inputs_.empty()) {
        return TensorShape{};
    }
    return TensorShape(inputs_.shape().dims().subspan(1));
}

Eigen::Index TensorDataset::feature_dim() const noexcept {
    if (inputs_.empty()) {
        return 0;
    }
    return static_cast<Eigen::Index>(inputs_.numel() / inputs_.dim(0));
}

Batch TensorDataset::get_batch(std::span<const Eigen::Index> indices) const {
    Batch batch;
    get_batch_into(indices, batch);
    return batch;
}

void TensorDataset::get_batch_into(std::span<const Eigen::Index> indices, Batch& out) const {
    if (indices.empty()) {
        throw std::invalid_argument("TensorDataset::get_batch indices must not be empty");
    }
    const Eigen::Index n = size();
    for (const Eigen::Index idx : indices) {
        if (idx < 0 || idx >= n) {
            throw std::out_of_range("TensorDataset::get_batch sample index out of range");
        }
    }

    const std::size_t batch_size = indices.size();
    const TensorShape batch_in_shape = replace_leading_dim(inputs_.shape(), batch_size);
    const TensorShape batch_tgt_shape = replace_leading_dim(targets_.shape(), batch_size);

    out.inputs.resize_in_place(batch_in_shape);
    out.targets.resize_in_place(batch_tgt_shape);

    const std::size_t sample_in_elems = inputs_.numel() / inputs_.dim(0);
    const std::size_t sample_in_bytes = sample_in_elems * sizeof(float);
    const std::size_t sample_tgt_elems = targets_.numel() / targets_.dim(0);
    const std::size_t sample_tgt_bytes = sample_tgt_elems * sizeof(std::int32_t);

    const float* src_in = inputs_.data();
    float* dst_in = out.inputs.data();
    const std::int32_t* src_tgt = targets_.data();
    std::int32_t* dst_tgt = out.targets.data();

    for (std::size_t r = 0; r < batch_size; ++r) {
        const std::size_t src_idx = static_cast<std::size_t>(indices[r]);
        std::memcpy(dst_in + r * sample_in_elems,
                    src_in + src_idx * sample_in_elems,
                    sample_in_bytes);
        if (sample_tgt_elems == 1) {
            dst_tgt[r] = src_tgt[src_idx];
        } else {
            std::memcpy(dst_tgt + r * sample_tgt_elems,
                        src_tgt + src_idx * sample_tgt_elems,
                        sample_tgt_bytes);
        }
    }
}

const Tensor& TensorDataset::inputs() const noexcept {
    return inputs_;
}

const IntTensor& TensorDataset::targets() const noexcept {
    return targets_;
}

DataLoader::DataLoader(const Dataset& dataset,
                       Eigen::Index batch_size,
                       bool shuffle,
                       std::uint32_t seed,
                       bool drop_last)
    : dataset_(dataset),
      batch_size_(detail::require_positive_dim(batch_size, "DataLoader batch_size must be positive")),
      shuffle_(shuffle),
      drop_last_(drop_last),
      rng_(seed),
      indices_(static_cast<std::size_t>(
          detail::require_positive_dim(dataset.size(), "DataLoader dataset size must be positive"))),
      cursor_(0),
      num_batches_(0) {
    if (dataset_.feature_dim() <= 0) {
        throw std::invalid_argument("DataLoader dataset feature_dim must be positive");
    }
    const Eigen::Index n = dataset_.size();
    num_batches_ = drop_last_ ? (n / batch_size_) : ((n - 1) / batch_size_ + 1);
    std::iota(indices_.begin(), indices_.end(), Eigen::Index{0});
    reset();
}

void DataLoader::reset() {
    cursor_ = 0;
    if (shuffle_) {
        std::shuffle(indices_.begin(), indices_.end(), rng_);
    }
}

bool DataLoader::has_next() const noexcept {
    const Eigen::Index n = static_cast<Eigen::Index>(indices_.size());
    if (drop_last_) {
        return (n - cursor_) >= batch_size_;
    }
    return cursor_ < n;
}

void DataLoader::next(Batch& out) {
    if (!has_next()) {
        throw std::out_of_range("DataLoader::next called when no batches remain in epoch");
    }
    const Eigen::Index n = static_cast<Eigen::Index>(indices_.size());
    const Eigen::Index take = std::min(batch_size_, n - cursor_);
    const std::span<const Eigen::Index> batch_indices(
        indices_.data() + static_cast<std::size_t>(cursor_),
        static_cast<std::size_t>(take));

    dataset_.get_batch_into(batch_indices, out);
    cursor_ += take;
}

Batch DataLoader::next() {
    Batch batch;
    next(batch);
    return batch;
}

Eigen::Index DataLoader::num_batches() const noexcept {
    return num_batches_;
}

Eigen::Index DataLoader::batch_size() const noexcept {
    return batch_size_;
}

Eigen::Index DataLoader::dataset_size() const noexcept {
    return dataset_.size();
}

bool DataLoader::shuffle() const noexcept {
    return shuffle_;
}

bool DataLoader::drop_last() const noexcept {
    return drop_last_;
}

Tensor MNISTLoader::load_images(const std::filesystem::path& images_path,
                                bool normalize,
                                std::optional<Eigen::Index> max_samples) {
    validate_max_samples(max_samples);
    IdxFileHandle handle = open_and_validate_idx(images_path, kIdxImageMagic, true);
    return decode_images_payload(handle, images_path, normalize, max_samples, false);
}

IntTensor MNISTLoader::load_labels(const std::filesystem::path& labels_path,
                                   std::optional<Eigen::Index> max_samples) {
    validate_max_samples(max_samples);
    IdxFileHandle handle = open_and_validate_idx(labels_path, kIdxLabelMagic, false);
    return decode_labels_payload(handle, labels_path, max_samples);
}

TensorDataset MNISTLoader::load(const std::filesystem::path& images_path,
                                const std::filesystem::path& labels_path,
                                bool normalize,
                                std::optional<Eigen::Index> max_samples) {
    return load_dataset_impl(images_path, labels_path, normalize, max_samples, false);
}

TensorDataset MNISTLoader::load_nchw(const std::filesystem::path& images_path,
                                     const std::filesystem::path& labels_path,
                                     bool normalize,
                                     std::optional<Eigen::Index> max_samples) {
    return load_dataset_impl(images_path, labels_path, normalize, max_samples, true);
}

}  // namespace ai
