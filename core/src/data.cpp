#include "ai/data.hpp"
#include "validation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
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
                    : static_cast<std::uint64_t>(sizeof(int));
    const std::uint64_t max_index = static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max());
    const std::uint64_t max_size = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    const std::uint64_t max_stream = static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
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

RowMajorMatrixXf decode_images_payload(IdxFileHandle& handle,
                                         const std::filesystem::path& path,
                                         bool normalize,
                                         std::optional<Eigen::Index> max_samples) {
    Eigen::Index out_count = 0;
    const std::vector<std::uint8_t> raw =
        read_raw_payload(handle, path, max_samples, out_count);

    using RowMajorMatrixU8 =
        Eigen::Matrix<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Map<const RowMajorMatrixU8> mapped(
        raw.data(), out_count, handle.item_bytes);
    if (normalize) {
        return (mapped.cast<float>().array() * (1.0f / 255.0f)).matrix();
    }
    return mapped.cast<float>();
}

Eigen::VectorXi decode_labels_payload(IdxFileHandle& handle,
                                      const std::filesystem::path& path,
                                      std::optional<Eigen::Index> max_samples) {
    Eigen::Index out_count = 0;
    const std::vector<std::uint8_t> raw =
        read_raw_payload(handle, path, max_samples, out_count);

    const Eigen::Map<const Eigen::Matrix<std::uint8_t, Eigen::Dynamic, 1>> mapped(
        raw.data(), out_count);
    return mapped.cast<int>();
}

}  // namespace

TensorDataset::TensorDataset(RowMajorMatrixXf inputs, Eigen::VectorXi targets) {
    if (inputs.rows() <= 0 || inputs.cols() <= 0) {
        throw std::invalid_argument("TensorDataset inputs must have positive rows and columns");
    }
    if (targets.size() != inputs.rows()) {
        throw std::invalid_argument(
            "TensorDataset targets length must match inputs row count");
    }
    inputs_ = std::move(inputs);
    targets_ = std::move(targets);
}

TensorDataset::TensorDataset(TensorDataset&& other) noexcept
    : inputs_(std::move(other.inputs_)),
      targets_(std::move(other.targets_)) {
    other.inputs_.resize(0, 0);
    other.targets_.resize(0);
}

TensorDataset& TensorDataset::operator=(TensorDataset&& other) noexcept {
    if (this != &other) {
        inputs_ = std::move(other.inputs_);
        targets_ = std::move(other.targets_);
        other.inputs_.resize(0, 0);
        other.targets_.resize(0);
    }
    return *this;
}

Eigen::Index TensorDataset::size() const noexcept {
    return inputs_.rows();
}

Eigen::Index TensorDataset::feature_dim() const noexcept {
    return inputs_.cols();
}

Batch TensorDataset::get_batch(std::span<const Eigen::Index> indices) const {
    if (indices.empty()) {
        throw std::invalid_argument("TensorDataset::get_batch indices must not be empty");
    }
    const Eigen::Index n = size();
    for (const Eigen::Index idx : indices) {
        if (idx < 0 || idx >= n) {
            throw std::out_of_range("TensorDataset::get_batch sample index out of range");
        }
    }

    const Eigen::Index batch_size = static_cast<Eigen::Index>(indices.size());
    const Eigen::Index cols = inputs_.cols();
    Batch batch;
    batch.inputs.resize(batch_size, cols);
    batch.targets.resize(batch_size);
    for (Eigen::Index r = 0; r < batch_size; ++r) {
        const Eigen::Index src_idx = indices[static_cast<std::size_t>(r)];
        batch.inputs.row(r) = inputs_.row(src_idx);
        batch.targets(r) = targets_(src_idx);
    }
    return batch;
}

const RowMajorMatrixXf& TensorDataset::inputs() const noexcept {
    return inputs_;
}

const Eigen::VectorXi& TensorDataset::targets() const noexcept {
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

Batch DataLoader::next() {
    if (!has_next()) {
        throw std::out_of_range("DataLoader::next called when no batches remain in epoch");
    }
    const Eigen::Index n = static_cast<Eigen::Index>(indices_.size());
    const Eigen::Index take = std::min(batch_size_, n - cursor_);
    const std::span<const Eigen::Index> batch_indices(
        indices_.data() + static_cast<std::size_t>(cursor_),
        static_cast<std::size_t>(take));

    Batch batch = dataset_.get_batch(batch_indices);
    cursor_ += take;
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

Eigen::MatrixXf MNISTLoader::load_images(const std::filesystem::path& images_path,
                                         bool normalize,
                                         std::optional<Eigen::Index> max_samples) {
    validate_max_samples(max_samples);
    IdxFileHandle handle = open_and_validate_idx(images_path, kIdxImageMagic, true);
    return decode_images_payload(handle, images_path, normalize, max_samples);
}

Eigen::VectorXi MNISTLoader::load_labels(const std::filesystem::path& labels_path,
                                         std::optional<Eigen::Index> max_samples) {
    validate_max_samples(max_samples);
    IdxFileHandle handle = open_and_validate_idx(labels_path, kIdxLabelMagic, false);
    return decode_labels_payload(handle, labels_path, max_samples);
}

TensorDataset MNISTLoader::load(const std::filesystem::path& images_path,
                                const std::filesystem::path& labels_path,
                                bool normalize,
                                std::optional<Eigen::Index> max_samples) {
    validate_max_samples(max_samples);
    IdxFileHandle image_handle = open_and_validate_idx(images_path, kIdxImageMagic, true);
    IdxFileHandle label_handle = open_and_validate_idx(labels_path, kIdxLabelMagic, false);

    if (image_handle.count != label_handle.count) {
        throw std::runtime_error(
            "MNISTLoader sample count mismatch between images ('" + images_path.string() +
            "') and labels ('" + labels_path.string() + "')");
    }

    RowMajorMatrixXf images =
        decode_images_payload(image_handle, images_path, normalize, max_samples);
    Eigen::VectorXi labels =
        decode_labels_payload(label_handle, labels_path, max_samples);
    return TensorDataset(std::move(images), std::move(labels));
}

}  // namespace ai
