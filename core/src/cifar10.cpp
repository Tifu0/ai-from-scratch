#include "ai/cifar10.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ai {

namespace {

constexpr std::uint64_t kChunkRecords = 256u;
constexpr float kByteScale = 1.0f / 255.0f;

struct BatchFileMetadata {
    std::filesystem::path path;
    std::uint64_t record_count{0};
};

void validate_max_samples(std::optional<Eigen::Index> max_samples) {
    if (max_samples.has_value() && *max_samples <= 0) {
        throw std::invalid_argument("CIFAR10Loader max_samples must be strictly positive");
    }
}

BatchFileMetadata validate_batch_file_metadata(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::file_status file_stat = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(file_stat)) {
        throw std::runtime_error("CIFAR10Loader failed to open file '" + path.string() + "'");
    }
    if (!std::filesystem::is_regular_file(file_stat)) {
        throw std::runtime_error(
            "CIFAR10Loader path is not a regular file, expected CIFAR-10 "
            "binary batch '" +
            path.string() + "'");
    }

    const std::uintmax_t raw_file_bytes = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("CIFAR10Loader failed to determine size of file '" +
                                 path.string() + "'");
    }
    if (raw_file_bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::uint64_t>::max())) {
        throw std::runtime_error("CIFAR10Loader batch file size exceeds uint64_t: '" +
                                 path.string() + "'");
    }
    const std::uint64_t file_bytes = static_cast<std::uint64_t>(raw_file_bytes);

    constexpr std::uint64_t kRecordBytesU64 =
        static_cast<std::uint64_t>(CIFAR10Loader::kRecordBytes);
    if (file_bytes == 0u) {
        throw std::runtime_error("CIFAR10Loader batch file is empty: '" + path.string() + "'");
    }
    if ((file_bytes % kRecordBytesU64) != 0u) {
        throw std::runtime_error("CIFAR10Loader batch file size is not divisible by 3073 bytes: '" +
                                 path.string() + "'");
    }

    return BatchFileMetadata{.path = path, .record_count = file_bytes / kRecordBytesU64};
}

void validate_output_bounds(std::uint64_t out_count) {
    constexpr std::uint64_t kImageBytesU64 = static_cast<std::uint64_t>(CIFAR10Loader::kImageBytes);
    constexpr std::uint64_t kMaxIndex =
        static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max());
    constexpr std::uint64_t kMaxSize =
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());

    if (out_count > kMaxIndex || out_count > (kMaxSize / kImageBytesU64) ||
        out_count > (kMaxSize / sizeof(std::int32_t))) {
        throw std::runtime_error("CIFAR10Loader sample count exceeds platform allocation limits");
    }

    const std::uint64_t total_floats = out_count * kImageBytesU64;
    if (total_floats > kMaxIndex || total_floats > (kMaxSize / sizeof(float))) {
        throw std::runtime_error("CIFAR10Loader image buffer size exceeds platform limits");
    }
}

void stream_and_validate_batch(const BatchFileMetadata& meta,
                               std::vector<std::uint8_t>& chunk_buffer,
                               float* images_ptr,
                               std::int32_t* labels_ptr,
                               std::size_t out_count,
                               std::size_t& written,
                               bool normalize) {
    using VectorU8 = Eigen::Matrix<std::uint8_t, Eigen::Dynamic, 1>;
    using VectorXf = Eigen::Matrix<float, Eigen::Dynamic, 1>;

    std::ifstream stream(meta.path, std::ios::binary);
    if (!stream.is_open()) {
        throw std::runtime_error("CIFAR10Loader failed to open file '" + meta.path.string() + "'");
    }

    std::uint64_t remaining = meta.record_count;
    while (remaining > 0u) {
        const std::size_t records_to_read =
            static_cast<std::size_t>(std::min<std::uint64_t>(remaining, kChunkRecords));
        const std::size_t bytes_to_read = records_to_read * CIFAR10Loader::kRecordBytes;

        stream.read(reinterpret_cast<char*>(chunk_buffer.data()),
                    static_cast<std::streamsize>(bytes_to_read));
        if (!stream || stream.gcount() != static_cast<std::streamsize>(bytes_to_read)) {
            throw std::runtime_error("CIFAR10Loader failed while reading records from '" +
                                     meta.path.string() + "'");
        }

        for (std::size_t r = 0; r < records_to_read; ++r) {
            const std::uint8_t* rec = chunk_buffer.data() + r * CIFAR10Loader::kRecordBytes;
            const std::uint8_t label = rec[0];
            if (static_cast<std::size_t>(label) >= CIFAR10Loader::kNumClasses) {
                throw std::runtime_error("CIFAR10Loader invalid class label " +
                                         std::to_string(static_cast<unsigned int>(label)) +
                                         " in '" + meta.path.string() + "'");
            }

            if (written < out_count) {
                labels_ptr[written] = static_cast<std::int32_t>(label);
                const Eigen::Map<const VectorU8> src(
                    rec + 1, static_cast<Eigen::Index>(CIFAR10Loader::kImageBytes));
                Eigen::Map<VectorXf> dst(images_ptr + written * CIFAR10Loader::kImageBytes,
                                         static_cast<Eigen::Index>(CIFAR10Loader::kImageBytes));
                if (normalize) {
                    dst.array() = src.cast<float>().array() * kByteScale;
                } else {
                    dst = src.cast<float>();
                }
                ++written;
            }
        }

        remaining -= static_cast<std::uint64_t>(records_to_read);
    }

    char trailing_byte = '\0';
    stream.read(&trailing_byte, 1);
    if (stream.gcount() != 0 || !stream.eof()) {
        throw std::runtime_error("CIFAR10Loader batch file size changed while reading: '" +
                                 meta.path.string() + "'");
    }
}

}  // namespace

TensorDataset CIFAR10Loader::load_batch(const std::filesystem::path& batch_path,
                                        bool normalize,
                                        std::optional<Eigen::Index> max_samples) {
    return load_batches(
        std::span<const std::filesystem::path>(&batch_path, 1), normalize, max_samples);
}

TensorDataset CIFAR10Loader::load_batches(std::span<const std::filesystem::path> batch_paths,
                                          bool normalize,
                                          std::optional<Eigen::Index> max_samples) {
    validate_max_samples(max_samples);
    if (batch_paths.empty()) {
        throw std::invalid_argument("CIFAR10Loader batch_paths must not be empty");
    }

    std::vector<BatchFileMetadata> batches;
    batches.reserve(batch_paths.size());
    std::uint64_t total_records = 0u;
    for (const auto& path : batch_paths) {
        BatchFileMetadata meta = validate_batch_file_metadata(path);
        if (meta.record_count > (std::numeric_limits<std::uint64_t>::max() - total_records)) {
            throw std::runtime_error("CIFAR10Loader total record count overflows uint64_t");
        }
        total_records += meta.record_count;
        batches.push_back(std::move(meta));
    }

    const std::uint64_t out_count_u64 =
        max_samples.has_value() ? std::min(total_records, static_cast<std::uint64_t>(*max_samples))
                                : total_records;
    validate_output_bounds(out_count_u64);

    const std::size_t out_count = static_cast<std::size_t>(out_count_u64);
    Tensor images = Tensor::uninitialized(TensorShape({out_count, kChannels, kHeight, kWidth}));
    IntTensor labels = IntTensor::uninitialized(TensorShape({out_count}));

    const std::size_t max_chunk_records =
        static_cast<std::size_t>(std::min<std::uint64_t>(total_records, kChunkRecords));
    std::vector<std::uint8_t> chunk_buffer(max_chunk_records * kRecordBytes);

    float* images_ptr = images.data();
    std::int32_t* labels_ptr = labels.data();
    std::size_t written = 0;

    for (const auto& meta : batches) {
        stream_and_validate_batch(
            meta, chunk_buffer, images_ptr, labels_ptr, out_count, written, normalize);
    }

    return TensorDataset(std::move(images), std::move(labels));
}

TensorDataset CIFAR10Loader::load_train(const std::filesystem::path& dataset_dir,
                                        bool normalize,
                                        std::optional<Eigen::Index> max_samples) {
    const std::array<std::filesystem::path, 5> batch_paths{
        dataset_dir / "data_batch_1.bin",
        dataset_dir / "data_batch_2.bin",
        dataset_dir / "data_batch_3.bin",
        dataset_dir / "data_batch_4.bin",
        dataset_dir / "data_batch_5.bin",
    };
    return load_batches(batch_paths, normalize, max_samples);
}

TensorDataset CIFAR10Loader::load_test(const std::filesystem::path& dataset_dir,
                                       bool normalize,
                                       std::optional<Eigen::Index> max_samples) {
    return load_batch(dataset_dir / "test_batch.bin", normalize, max_samples);
}

}  // namespace ai
