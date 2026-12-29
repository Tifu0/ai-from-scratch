#include "ai/serialization.hpp"

#include "checkpoint_access.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ai::io {

namespace {

constexpr std::array<std::uint8_t, 4> kMagic = {'A', 'I', 'C', 'P'};
constexpr std::uint32_t kFormatVersion = 1U;
constexpr std::uint32_t kFlagHasCrc32 = 1U << 1U;
constexpr std::uint32_t kAllowedFlags = kFlagHasCrc32;

constexpr std::uint32_t kSecParams = 1U << 0U;
constexpr std::uint32_t kSecBuffers = 1U << 1U;
constexpr std::uint32_t kSecOptimizer = 1U << 2U;
constexpr std::uint32_t kSecScheduler = 1U << 3U;
constexpr std::uint32_t kSecMetadata = 1U << 4U;
constexpr std::uint32_t kAllowedSections =
    kSecParams | kSecBuffers | kSecOptimizer | kSecScheduler | kSecMetadata;

constexpr std::size_t kHeaderSize = 24;
constexpr std::size_t kTrailerSize = 4;

constexpr std::uint8_t kDtypeFloat32 = 1U;

constexpr std::array<std::uint32_t, 256> make_crc32_table() noexcept {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256U; ++i) {
        std::uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            if ((c & 1U) != 0U) {
                c = 0xEDB88320U ^ (c >> 1U);
            } else {
                c >>= 1U;
            }
        }
        table[i] = c;
    }
    return table;
}

constexpr auto kCrc32Table = make_crc32_table();

std::uint32_t update_crc32(std::uint32_t crc, std::span<const std::uint8_t> bytes) noexcept {
    for (const std::uint8_t b : bytes) {
        crc = kCrc32Table[(crc ^ b) & 0xFFU] ^ (crc >> 8U);
    }
    return crc;
}

std::uint32_t compute_crc32(std::span<const std::uint8_t> bytes) noexcept {
    return ~update_crc32(0xFFFFFFFFU, bytes);
}

void write_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

void write_u64_le(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
    }
}

void write_f32_le(std::vector<std::uint8_t>& out, float value) {
    write_u32_le(out, std::bit_cast<std::uint32_t>(value));
}

void write_string(std::vector<std::uint8_t>& out, std::string_view value) {
    if (value.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Checkpoint string exceeds uint32_t length limit");
    }
    write_u32_le(out, static_cast<std::uint32_t>(value.size()));
    const auto* ptr = reinterpret_cast<const std::uint8_t*>(value.data());
    out.insert(out.end(), ptr, ptr + value.size());
}

void write_tensor_body(std::vector<std::uint8_t>& out, const Tensor& tensor, const char* label) {
    if (tensor.empty()) {
        throw std::invalid_argument(std::string("Cannot serialize empty ") + label + " tensor");
    }
    const Tensor contig = tensor.contiguous();
    const std::size_t rank = contig.rank();
    if (rank == 0 || rank > kMaxTensorRank) {
        throw std::invalid_argument(std::string("Invalid rank in ") + label + " tensor");
    }
    out.push_back(kDtypeFloat32);
    out.push_back(static_cast<std::uint8_t>(rank));
    for (const std::size_t dim : contig.shape().dims()) {
        write_u64_le(out, static_cast<std::uint64_t>(dim));
    }
    const float* data = contig.data();
    const std::size_t numel = contig.numel();
    for (std::size_t i = 0; i < numel; ++i) {
        write_f32_le(out, data[i]);
    }
}

void write_u32_count(std::vector<std::uint8_t>& out, std::size_t count, const char* label) {
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error(std::string("Checkpoint ") + label +
                                 " count exceeds uint32_t limit");
    }
    write_u32_le(out, static_cast<std::uint32_t>(count));
}

class ByteReader {
public:
    explicit ByteReader(std::span<const std::uint8_t> data) noexcept : data_(data) {}

    [[nodiscard]] std::size_t remaining() const noexcept {
        return data_.size() - pos_;
    }

    [[nodiscard]] std::uint8_t read_u8(const char* label) {
        ensure_available(1, label);
        return data_[pos_++];
    }

    [[nodiscard]] std::uint32_t read_u32_le(const char* label) {
        ensure_available(4, label);
        const std::uint32_t v = static_cast<std::uint32_t>(data_[pos_ + 0]) |
                                (static_cast<std::uint32_t>(data_[pos_ + 1]) << 8U) |
                                (static_cast<std::uint32_t>(data_[pos_ + 2]) << 16U) |
                                (static_cast<std::uint32_t>(data_[pos_ + 3]) << 24U);
        pos_ += 4;
        return v;
    }

    [[nodiscard]] std::uint64_t read_u64_le(const char* label) {
        ensure_available(8, label);
        std::uint64_t v = 0;
        for (unsigned i = 0; i < 8U; ++i) {
            v |= static_cast<std::uint64_t>(data_[pos_ + i]) << (i * 8U);
        }
        pos_ += 8;
        return v;
    }

    [[nodiscard]] float read_f32_le(const char* label) {
        return std::bit_cast<float>(read_u32_le(label));
    }

    [[nodiscard]] std::string read_string(const char* label) {
        const std::size_t len = static_cast<std::size_t>(read_u32_le(label));
        ensure_available(len, label);
        std::string out(reinterpret_cast<const char*>(data_.data() + pos_), len);
        pos_ += len;
        return out;
    }

    [[nodiscard]] Tensor read_float_tensor(const char* label) {
        const std::uint8_t dtype = read_u8(label);
        if (dtype != kDtypeFloat32) {
            throw std::invalid_argument(std::string("Unsupported dtype for float32 ") + label +
                                        " in checkpoint");
        }
        const std::size_t rank = static_cast<std::size_t>(read_u8(label));
        if (rank == 0 || rank > kMaxTensorRank) {
            throw std::runtime_error(std::string("Invalid tensor rank for ") + label +
                                     " in checkpoint");
        }
        std::array<std::size_t, kMaxTensorRank> dims{};
        std::size_t numel = 1;
        for (std::size_t i = 0; i < rank; ++i) {
            const std::uint64_t raw_dim = read_u64_le(label);
            if (raw_dim == 0 ||
                raw_dim > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                throw std::runtime_error(std::string("Invalid tensor extent for ") + label +
                                         " in checkpoint");
            }
            const std::size_t dim = static_cast<std::size_t>(raw_dim);
            if (numel > std::numeric_limits<std::size_t>::max() / dim) {
                throw std::runtime_error(std::string("Tensor element count overflow for ") + label +
                                         " in checkpoint");
            }
            dims[i] = dim;
            numel *= dim;
        }
        if (numel > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::runtime_error(std::string("Tensor byte size overflow for ") + label +
                                     " in checkpoint");
        }
        const std::size_t byte_count = numel * sizeof(float);
        ensure_available(byte_count, label);

        Tensor tensor(TensorShape(std::span<const std::size_t>(dims.data(), rank)));
        float* dst = tensor.data();
        for (std::size_t i = 0; i < numel; ++i) {
            dst[i] = read_f32_le(label);
        }
        return tensor;
    }

private:
    void ensure_available(std::size_t needed, const char* label) const {
        if (needed > remaining()) {
            throw std::runtime_error(std::string("Unexpected end of checkpoint while reading ") +
                                     label);
        }
    }

    std::span<const std::uint8_t> data_;
    std::size_t pos_{0};
};

std::uint32_t read_header_u32_le(std::span<const std::uint8_t> header,
                                 std::size_t offset) noexcept {
    return static_cast<std::uint32_t>(header[offset + 0]) |
           (static_cast<std::uint32_t>(header[offset + 1]) << 8U) |
           (static_cast<std::uint32_t>(header[offset + 2]) << 16U) |
           (static_cast<std::uint32_t>(header[offset + 3]) << 24U);
}

std::uint64_t read_header_u64_le(std::span<const std::uint8_t> header,
                                 std::size_t offset) noexcept {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8U; ++i) {
        v |= static_cast<std::uint64_t>(header[offset + i]) << (i * 8U);
    }
    return v;
}

void write_optimizer_section(std::vector<std::uint8_t>& out, const Optimizer& optimizer) {
    const detail::OptimizerSnapshot snap = detail::CheckpointAccess::snapshot_optimizer(optimizer);
    out.push_back(static_cast<std::uint8_t>(snap.kind));
    write_u64_le(out, snap.step_count);
    write_f32_le(out, snap.default_lr);
    write_f32_le(out, snap.default_weight_decay);
    write_u32_count(out, snap.groups.size(), "optimizer group");
    for (const detail::GroupSnapshot& g : snap.groups) {
        write_f32_le(out, g.lr);
        write_f32_le(out, g.weight_decay);
        write_u32_le(out, g.param_count);
    }
    if (snap.kind == detail::OptimizerKind::SGD) {
        write_f32_le(out, snap.momentum);
        out.push_back(snap.nesterov ? std::uint8_t{1} : std::uint8_t{0});
        write_u32_count(out, snap.velocities.size(), "SGD velocity");
        for (const Tensor& v : snap.velocities) {
            write_tensor_body(out, v, "SGD velocity");
        }
        return;
    }
    write_f32_le(out, snap.beta1);
    write_f32_le(out, snap.beta2);
    write_f32_le(out, snap.eps);
    write_u32_count(out, snap.m.size(), "Adam moment");
    for (const Tensor& m : snap.m) {
        write_tensor_body(out, m, "Adam first-moment");
    }
    for (const Tensor& v : snap.v) {
        write_tensor_body(out, v, "Adam second-moment");
    }
}

detail::OptimizerSnapshot read_optimizer_section(ByteReader& reader) {
    detail::OptimizerSnapshot snap;
    const std::uint8_t kind_byte = reader.read_u8("optimizer kind");
    switch (kind_byte) {
        case static_cast<std::uint8_t>(detail::OptimizerKind::SGD):
            snap.kind = detail::OptimizerKind::SGD;
            break;
        case static_cast<std::uint8_t>(detail::OptimizerKind::Adam):
            snap.kind = detail::OptimizerKind::Adam;
            break;
        case static_cast<std::uint8_t>(detail::OptimizerKind::AdamW):
            snap.kind = detail::OptimizerKind::AdamW;
            break;
        default:
            throw std::runtime_error("Unsupported optimizer kind in checkpoint");
    }
    snap.step_count = reader.read_u64_le("optimizer step_count");
    snap.default_lr = reader.read_f32_le("optimizer default_lr");
    snap.default_weight_decay = reader.read_f32_le("optimizer default_weight_decay");

    const std::size_t group_count = static_cast<std::size_t>(reader.read_u32_le("group count"));
    // Minimum serialized size per group record is 12 bytes (lr + weight_decay + param_count).
    if (group_count > reader.remaining() / 12) {
        throw std::runtime_error("Checkpoint optimizer group count exceeds remaining payload");
    }
    snap.groups.reserve(group_count);
    for (std::size_t i = 0; i < group_count; ++i) {
        const float lr = reader.read_f32_le("group lr");
        const float wd = reader.read_f32_le("group weight_decay");
        const std::uint32_t pcount = reader.read_u32_le("group param_count");
        snap.groups.push_back(detail::GroupSnapshot{lr, wd, pcount});
    }

    // Minimum serialized size per tensor record is 14 bytes (dtype + rank + 1 dim + 1 float).
    constexpr std::size_t kMinTensorBytes = 14;
    if (snap.kind == detail::OptimizerKind::SGD) {
        snap.momentum = reader.read_f32_le("SGD momentum");
        const std::uint8_t nesterov_byte = reader.read_u8("SGD nesterov");
        if (nesterov_byte > 1U) {
            throw std::runtime_error("Invalid boolean value for SGD nesterov in checkpoint");
        }
        snap.nesterov = (nesterov_byte == 1U);
        const std::size_t vel_count =
            static_cast<std::size_t>(reader.read_u32_le("velocity count"));
        if (vel_count > reader.remaining() / kMinTensorBytes) {
            throw std::runtime_error("Checkpoint SGD velocity count exceeds remaining payload");
        }
        snap.velocities.reserve(vel_count);
        for (std::size_t i = 0; i < vel_count; ++i) {
            snap.velocities.push_back(reader.read_float_tensor("SGD velocity"));
        }
        return snap;
    }

    snap.beta1 = reader.read_f32_le("Adam beta1");
    snap.beta2 = reader.read_f32_le("Adam beta2");
    snap.eps = reader.read_f32_le("Adam eps");
    const std::size_t moment_count = static_cast<std::size_t>(reader.read_u32_le("moment count"));
    if (moment_count > reader.remaining() / (2 * kMinTensorBytes)) {
        throw std::runtime_error("Checkpoint Adam moment count exceeds remaining payload");
    }
    snap.m.reserve(moment_count);
    snap.v.reserve(moment_count);
    for (std::size_t i = 0; i < moment_count; ++i) {
        snap.m.push_back(reader.read_float_tensor("Adam first-moment"));
    }
    for (std::size_t i = 0; i < moment_count; ++i) {
        snap.v.push_back(reader.read_float_tensor("Adam second-moment"));
    }
    return snap;
}

void write_scheduler_section(std::vector<std::uint8_t>& out, const LRScheduler& scheduler) {
    const detail::SchedulerSnapshot snap = detail::CheckpointAccess::snapshot_scheduler(scheduler);
    out.push_back(static_cast<std::uint8_t>(snap.kind));
    write_u64_le(out, snap.step_count);
    switch (snap.kind) {
        case detail::SchedulerKind::StepLR:
            write_u64_le(out, snap.step_size);
            write_f32_le(out, snap.gamma);
            break;
        case detail::SchedulerKind::LinearWarmup:
            write_u64_le(out, snap.warmup_steps);
            write_f32_le(out, snap.start_factor);
            break;
        case detail::SchedulerKind::CosineAnnealingLR:
            write_u64_le(out, snap.total_steps);
            write_f32_le(out, snap.min_lr);
            break;
        case detail::SchedulerKind::WarmupCosineLR:
            write_u64_le(out, snap.warmup_steps);
            write_u64_le(out, snap.total_steps);
            write_f32_le(out, snap.min_lr);
            write_f32_le(out, snap.start_factor);
            break;
    }
    write_u32_count(out, snap.base_lrs.size(), "scheduler base_lrs");
    for (const float base_lr : snap.base_lrs) {
        write_f32_le(out, base_lr);
    }
}

detail::SchedulerSnapshot read_scheduler_section(ByteReader& reader) {
    detail::SchedulerSnapshot snap;
    const std::uint8_t kind_byte = reader.read_u8("scheduler kind");
    switch (kind_byte) {
        case static_cast<std::uint8_t>(detail::SchedulerKind::StepLR):
            snap.kind = detail::SchedulerKind::StepLR;
            break;
        case static_cast<std::uint8_t>(detail::SchedulerKind::LinearWarmup):
            snap.kind = detail::SchedulerKind::LinearWarmup;
            break;
        case static_cast<std::uint8_t>(detail::SchedulerKind::CosineAnnealingLR):
            snap.kind = detail::SchedulerKind::CosineAnnealingLR;
            break;
        case static_cast<std::uint8_t>(detail::SchedulerKind::WarmupCosineLR):
            snap.kind = detail::SchedulerKind::WarmupCosineLR;
            break;
        default:
            throw std::runtime_error("Unsupported scheduler kind in checkpoint");
    }
    snap.step_count = reader.read_u64_le("scheduler step_count");
    switch (snap.kind) {
        case detail::SchedulerKind::StepLR:
            snap.step_size = reader.read_u64_le("StepLR step_size");
            snap.gamma = reader.read_f32_le("StepLR gamma");
            break;
        case detail::SchedulerKind::LinearWarmup:
            snap.warmup_steps = reader.read_u64_le("LinearWarmup warmup_steps");
            snap.start_factor = reader.read_f32_le("LinearWarmup start_factor");
            break;
        case detail::SchedulerKind::CosineAnnealingLR:
            snap.total_steps = reader.read_u64_le("CosineAnnealingLR total_steps");
            snap.min_lr = reader.read_f32_le("CosineAnnealingLR min_lr");
            break;
        case detail::SchedulerKind::WarmupCosineLR:
            snap.warmup_steps = reader.read_u64_le("WarmupCosineLR warmup_steps");
            snap.total_steps = reader.read_u64_le("WarmupCosineLR total_steps");
            snap.min_lr = reader.read_f32_le("WarmupCosineLR min_lr");
            snap.start_factor = reader.read_f32_le("WarmupCosineLR start_factor");
            break;
    }

    const std::size_t base_count = static_cast<std::size_t>(reader.read_u32_le("base_lrs count"));
    if (base_count > reader.remaining() / sizeof(float)) {
        throw std::runtime_error("Checkpoint scheduler base_lrs count exceeds remaining payload");
    }
    snap.base_lrs.reserve(base_count);
    for (std::size_t i = 0; i < base_count; ++i) {
        snap.base_lrs.push_back(reader.read_f32_le("scheduler base_lr"));
    }
    return snap;
}

std::unordered_map<std::string, Tensor> read_named_tensor_table(ByteReader& reader,
                                                                const char* label) {
    const std::size_t count = static_cast<std::size_t>(reader.read_u32_le(label));
    // Minimum serialized size per named tensor entry: 4 (name len) + 1 (dtype) + 1 (rank) +
    // 8 (1 dim) + 4 (1 float) = 18 bytes.
    if (count > reader.remaining() / 18) {
        throw std::runtime_error(std::string("Checkpoint ") + label +
                                 " count exceeds remaining payload");
    }
    std::unordered_map<std::string, Tensor> entries;
    entries.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::string name = reader.read_string(label);
        if (name.empty()) {
            throw std::runtime_error(std::string("Checkpoint contains an empty ") + label +
                                     " name");
        }
        Tensor tensor = reader.read_float_tensor(label);
        if (!entries.emplace(std::move(name), std::move(tensor)).second) {
            throw std::runtime_error(std::string("Checkpoint contains duplicate ") + label +
                                     " key");
        }
    }
    return entries;
}

struct TempFileCleanup {
    std::filesystem::path temp_path;
    bool committed{false};

    explicit TempFileCleanup(std::filesystem::path path) : temp_path(std::move(path)) {}

    ~TempFileCleanup() {
        if (!committed) {
            std::error_code ec;
            std::filesystem::remove(temp_path, ec);
        }
    }

    TempFileCleanup(const TempFileCleanup&) = delete;
    TempFileCleanup& operator=(const TempFileCleanup&) = delete;
};

void validate_target_path_for_save(const std::filesystem::path& path) {
    if (path.empty() || path.filename().empty()) {
        throw std::runtime_error("Checkpoint destination path must specify a file name");
    }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) {
        throw std::runtime_error("Checkpoint destination path refers to an existing directory");
    }
}

void write_atomic_file(const std::filesystem::path& target,
                       std::span<const std::uint8_t> header,
                       std::span<const std::uint8_t> payload,
                       std::uint32_t crc32) {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_path = target.string() + ".tmp." + std::to_string(nonce);
    TempFileCleanup cleanup(temp_path);

    {
        std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to open temporary checkpoint file for writing");
        }
        out.write(reinterpret_cast<const char*>(header.data()),
                  static_cast<std::streamsize>(header.size()));
        if (!payload.empty()) {
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
        }
        std::vector<std::uint8_t> trailer;
        trailer.reserve(kTrailerSize);
        write_u32_le(trailer, crc32);
        out.write(reinterpret_cast<const char*>(trailer.data()),
                  static_cast<std::streamsize>(trailer.size()));
        out.flush();
        if (!out) {
            throw std::runtime_error("Failed while writing checkpoint file bytes");
        }
    }

    std::error_code ec;
    std::filesystem::rename(temp_path, target, ec);
    if (ec) {
        throw std::runtime_error("Failed to atomically rename temporary checkpoint file: " +
                                 ec.message());
    }
    cleanup.committed = true;
}

std::vector<std::uint8_t> read_entire_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) {
        throw std::runtime_error("Checkpoint path refers to a directory");
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open checkpoint file for reading");
    }
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("Failed to determine checkpoint file size");
    }
    const std::size_t file_size = static_cast<std::size_t>(end_pos);
    in.seekg(0, std::ios::beg);
    if (!in) {
        throw std::runtime_error("Failed to seek to beginning of checkpoint file");
    }
    std::vector<std::uint8_t> bytes(file_size);
    if (file_size > 0) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(file_size));
        if (!in) {
            throw std::runtime_error("Failed to read checkpoint file contents");
        }
    }
    return bytes;
}

struct VerifiedCheckpoint {
    std::vector<std::uint8_t> bytes;
    std::uint32_t section_mask{0};
    std::size_t payload_size{0};
};

VerifiedCheckpoint read_and_verify_checkpoint(const std::filesystem::path& path) {
    std::vector<std::uint8_t> file_bytes = read_entire_file(path);
    if (file_bytes.size() < kHeaderSize) {
        throw std::runtime_error("Checkpoint file is smaller than the AICP header");
    }
    const std::span<const std::uint8_t> header(file_bytes.data(), kHeaderSize);
    for (std::size_t i = 0; i < kMagic.size(); ++i) {
        if (header[i] != kMagic[i]) {
            throw std::runtime_error("Invalid checkpoint magic bytes (expected AICP)");
        }
    }
    const std::uint32_t version = read_header_u32_le(header, 4);
    if (version != kFormatVersion) {
        throw std::runtime_error("Unsupported checkpoint format version");
    }
    const std::uint32_t flags = read_header_u32_le(header, 8);
    if ((flags & ~kAllowedFlags) != 0U) {
        throw std::runtime_error("Checkpoint header contains unsupported flags bits");
    }
    const std::uint32_t section_mask = read_header_u32_le(header, 12);
    if ((section_mask & ~kAllowedSections) != 0U) {
        throw std::runtime_error("Checkpoint header contains unknown section mask bits");
    }
    if ((section_mask & kSecParams) == 0U) {
        throw std::runtime_error("Checkpoint header is missing required parameters section");
    }
    const std::uint64_t payload_size_u64 = read_header_u64_le(header, 16);
    const bool has_crc32 = (flags & kFlagHasCrc32) != 0U;
    const std::size_t trailer_size = has_crc32 ? kTrailerSize : 0;
    if (file_bytes.size() < kHeaderSize + trailer_size) {
        throw std::runtime_error("Checkpoint file is truncated before header/trailer completion");
    }
    const std::size_t actual_payload_size = file_bytes.size() - kHeaderSize - trailer_size;
    if (payload_size_u64 != static_cast<std::uint64_t>(actual_payload_size)) {
        throw std::runtime_error("Checkpoint file size does not match header payload_size");
    }
    if (has_crc32) {
        const std::span<const std::uint8_t> covered(file_bytes.data(),
                                                    kHeaderSize + actual_payload_size);
        const std::uint32_t expected_crc =
            read_header_u32_le(file_bytes, kHeaderSize + actual_payload_size);
        if (compute_crc32(covered) != expected_crc) {
            throw std::runtime_error("Checkpoint CRC32 integrity check failed");
        }
    }
    return VerifiedCheckpoint{std::move(file_bytes), section_mask, actual_payload_size};
}

Metadata read_metadata_section(ByteReader& reader) {
    Metadata metadata;
    const std::size_t meta_count = static_cast<std::size_t>(reader.read_u32_le("metadata"));
    // Minimum serialized size per metadata entry is 8 bytes (two uint32_t lengths).
    if (meta_count > reader.remaining() / 8) {
        throw std::runtime_error("Checkpoint metadata count exceeds remaining payload");
    }
    for (std::size_t i = 0; i < meta_count; ++i) {
        std::string key = reader.read_string("metadata key");
        std::string value = reader.read_string("metadata value");
        if (!metadata.emplace(std::move(key), std::move(value)).second) {
            throw std::runtime_error("Checkpoint contains duplicate metadata key");
        }
    }
    return metadata;
}

}  // namespace

void save_checkpoint(const std::filesystem::path& path,
                     Module& model,
                     const Optimizer* optimizer,
                     const LRScheduler* scheduler,
                     const Metadata& metadata) {
    validate_target_path_for_save(path);

    if (optimizer != nullptr && scheduler != nullptr) {
        const Optimizer& bound_opt = detail::CheckpointAccess::scheduler_optimizer(*scheduler);
        if (&bound_opt != optimizer) {
            throw std::invalid_argument(
                "save_checkpoint scheduler is bound to a different Optimizer instance");
        }
    }

    const std::vector<NamedParameter> named_params =
        collect_unique_named_parameters(model.named_parameters());
    const std::vector<NamedBuffer> named_bufs = collect_unique_named_buffers(model.named_buffers());

    for (const auto& [name, param] : named_params) {
        if (param->empty() || !param->shapes_match()) {
            throw std::invalid_argument("Parameter '" + name +
                                        "' is empty or has mismatched data/grad shapes");
        }
    }
    for (const auto& [name, buf] : named_bufs) {
        if (buf->empty()) {
            throw std::invalid_argument("Buffer '" + name + "' is empty");
        }
    }

    std::uint32_t section_mask = kSecParams;
    if (!named_bufs.empty()) {
        section_mask |= kSecBuffers;
    }
    if (optimizer != nullptr) {
        section_mask |= kSecOptimizer;
    }
    if (scheduler != nullptr) {
        section_mask |= kSecScheduler;
    }
    if (!metadata.empty()) {
        section_mask |= kSecMetadata;
    }

    std::vector<std::uint8_t> payload;

    if ((section_mask & kSecMetadata) != 0U) {
        write_u32_count(payload, metadata.size(), "metadata");
        for (const auto& [key, val] : metadata) {
            write_string(payload, key);
            write_string(payload, val);
        }
    }

    write_u32_count(payload, named_params.size(), "parameter");
    for (const auto& [name, param] : named_params) {
        write_string(payload, name);
        write_tensor_body(payload, param->data, "parameter");
    }

    if ((section_mask & kSecBuffers) != 0U) {
        write_u32_count(payload, named_bufs.size(), "buffer");
        for (const auto& [name, buf] : named_bufs) {
            write_string(payload, name);
            write_tensor_body(payload, *buf, "buffer");
        }
    }

    if ((section_mask & kSecOptimizer) != 0U) {
        write_optimizer_section(payload, *optimizer);
    }

    if ((section_mask & kSecScheduler) != 0U) {
        write_scheduler_section(payload, *scheduler);
    }

    std::vector<std::uint8_t> header;
    header.reserve(kHeaderSize);
    header.insert(header.end(), kMagic.begin(), kMagic.end());
    write_u32_le(header, kFormatVersion);
    write_u32_le(header, kFlagHasCrc32);
    write_u32_le(header, section_mask);
    write_u64_le(header, static_cast<std::uint64_t>(payload.size()));

    std::uint32_t crc = update_crc32(0xFFFFFFFFU, header);
    crc = update_crc32(crc, payload);
    crc = ~crc;

    write_atomic_file(path, header, payload, crc);
}

Metadata read_checkpoint_metadata(const std::filesystem::path& path) {
    const VerifiedCheckpoint verified = read_and_verify_checkpoint(path);
    if ((verified.section_mask & kSecMetadata) == 0U) {
        return {};
    }
    ByteReader reader(
        std::span<const std::uint8_t>(verified.bytes.data() + kHeaderSize, verified.payload_size));
    return read_metadata_section(reader);
}

void load_checkpoint(const std::filesystem::path& path,
                     Module& model,
                     Optimizer* optimizer,
                     LRScheduler* scheduler,
                     Metadata* out_metadata) {
    // Phase 1: Integrity and exact framing verification.
    const VerifiedCheckpoint verified = read_and_verify_checkpoint(path);
    const std::uint32_t section_mask = verified.section_mask;
    const std::size_t payload_size = verified.payload_size;

    // Phase 2: Full staging and validation into temporary structures.
    const std::vector<NamedParameter> target_params =
        collect_unique_named_parameters(model.named_parameters());
    const std::vector<NamedBuffer> target_bufs =
        collect_unique_named_buffers(model.named_buffers());

    for (const auto& [name, param] : target_params) {
        if (param->empty() || !param->shapes_match()) {
            throw std::logic_error("Target parameter '" + name +
                                   "' is empty or has mismatched data/grad shapes");
        }
    }

    ByteReader reader(
        std::span<const std::uint8_t>(verified.bytes.data() + kHeaderSize, payload_size));

    Metadata staged_metadata;
    if ((section_mask & kSecMetadata) != 0U) {
        staged_metadata = read_metadata_section(reader);
    }

    auto staged_param_map = read_named_tensor_table(reader, "parameter");
    std::unordered_map<std::string, Tensor> staged_buf_map;
    if ((section_mask & kSecBuffers) != 0U) {
        staged_buf_map = read_named_tensor_table(reader, "buffer");
    }

    bool has_opt_section = (section_mask & kSecOptimizer) != 0U;
    detail::OptimizerSnapshot staged_opt;
    if (has_opt_section) {
        staged_opt = read_optimizer_section(reader);
    }

    bool has_sched_section = (section_mask & kSecScheduler) != 0U;
    detail::SchedulerSnapshot staged_sched;
    if (has_sched_section) {
        staged_sched = read_scheduler_section(reader);
    }

    if (reader.remaining() != 0) {
        throw std::runtime_error("Checkpoint payload contains unexpected trailing bytes");
    }

    // Exact key set and shape verification for parameters.
    if (staged_param_map.size() != target_params.size()) {
        throw std::invalid_argument(
            "Checkpoint parameter count does not match target model parameters");
    }
    std::vector<Tensor> ordered_params;
    ordered_params.reserve(target_params.size());
    for (const auto& [name, param] : target_params) {
        const auto it = staged_param_map.find(name);
        if (it == staged_param_map.end()) {
            throw std::invalid_argument("Checkpoint is missing parameter key '" + name + "'");
        }
        if (it->second.shape() != param->shape()) {
            throw std::invalid_argument("Shape mismatch while loading parameter '" + name + "'");
        }
        ordered_params.push_back(std::move(it->second));
    }

    // Exact key set and shape verification for buffers.
    if (staged_buf_map.size() != target_bufs.size()) {
        throw std::invalid_argument("Checkpoint buffer count does not match target model buffers");
    }
    std::vector<Tensor> ordered_bufs;
    ordered_bufs.reserve(target_bufs.size());
    for (const auto& [name, buf] : target_bufs) {
        const auto it = staged_buf_map.find(name);
        if (it == staged_buf_map.end()) {
            throw std::invalid_argument("Checkpoint is missing buffer key '" + name + "'");
        }
        if (it->second.shape() != buf->shape()) {
            throw std::invalid_argument("Shape mismatch while loading buffer '" + name + "'");
        }
        ordered_bufs.push_back(std::move(it->second));
    }

    if (optimizer != nullptr) {
        if (!has_opt_section) {
            throw std::invalid_argument(
                "Checkpoint does not contain the requested optimizer section");
        }
        detail::CheckpointAccess::validate_optimizer_snapshot(*optimizer, staged_opt);
    }

    if (scheduler != nullptr) {
        if (!has_sched_section) {
            throw std::invalid_argument(
                "Checkpoint does not contain the requested scheduler section");
        }
        const Optimizer& bound_opt = detail::CheckpointAccess::scheduler_optimizer(*scheduler);
        if (optimizer != nullptr && &bound_opt != optimizer) {
            throw std::invalid_argument(
                "load_checkpoint scheduler is bound to a different Optimizer instance");
        }
        const Optimizer* effective_opt = (optimizer != nullptr) ? optimizer : &bound_opt;
        detail::CheckpointAccess::validate_scheduler_snapshot(
            *scheduler, staged_sched, effective_opt);
    }

    // Phase 3: Non-throwing commit.
    for (std::size_t i = 0; i < target_params.size(); ++i) {
        target_params[i].second->data = std::move(ordered_params[i]);
    }
    for (std::size_t i = 0; i < target_bufs.size(); ++i) {
        *target_bufs[i].second = std::move(ordered_bufs[i]);
    }
    if (optimizer != nullptr) {
        detail::CheckpointAccess::commit_optimizer_snapshot(*optimizer, std::move(staged_opt));
    }
    if (scheduler != nullptr) {
        detail::CheckpointAccess::commit_scheduler_snapshot(*scheduler, std::move(staged_sched));
    }
    if (out_metadata != nullptr) {
        *out_metadata = std::move(staged_metadata);
    }
}

}  // namespace ai::io
