#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai::detail {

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

inline constexpr auto kCrc32Table = make_crc32_table();

[[nodiscard]] inline std::uint32_t update_crc32(std::uint32_t crc,
                                                std::span<const std::uint8_t> bytes) noexcept {
    for (const std::uint8_t b : bytes) {
        crc = kCrc32Table[(crc ^ b) & 0xFFU] ^ (crc >> 8U);
    }
    return crc;
}

[[nodiscard]] inline std::uint32_t compute_crc32(std::span<const std::uint8_t> bytes) noexcept {
    return ~update_crc32(0xFFFFFFFFU, bytes);
}

inline void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
}

inline void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

inline void append_i32_le(std::vector<std::uint8_t>& out, std::int32_t value) {
    append_u32_le(out, static_cast<std::uint32_t>(value));
}

inline void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
    }
}

[[nodiscard]] inline std::uint16_t read_u16_le(std::span<const std::uint8_t> bytes,
                                               std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(static_cast<unsigned>(bytes[offset]) |
                                      (static_cast<unsigned>(bytes[offset + 1U]) << 8U));
}

[[nodiscard]] inline std::uint32_t read_u32_le(std::span<const std::uint8_t> bytes,
                                               std::size_t offset) noexcept {
    return static_cast<std::uint32_t>(bytes[offset]) |
           (static_cast<std::uint32_t>(bytes[offset + 1U]) << 8U) |
           (static_cast<std::uint32_t>(bytes[offset + 2U]) << 16U) |
           (static_cast<std::uint32_t>(bytes[offset + 3U]) << 24U);
}

[[nodiscard]] inline std::int32_t read_i32_le(std::span<const std::uint8_t> bytes,
                                              std::size_t offset) noexcept {
    return static_cast<std::int32_t>(read_u32_le(bytes, offset));
}

[[nodiscard]] inline std::uint64_t read_u64_le(std::span<const std::uint8_t> bytes,
                                               std::size_t offset) noexcept {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 8U; ++i) {
        value |= static_cast<std::uint64_t>(bytes[offset + i]) << (i * 8U);
    }
    return value;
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

inline void validate_save_target_path(const std::filesystem::path& path, const char* label) {
    if (path.empty() || path.filename().empty()) {
        throw std::runtime_error(std::string(label) + " destination path must specify a file name");
    }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) {
        throw std::runtime_error(std::string(label) +
                                 " destination path refers to an existing directory");
    }
}

[[nodiscard]] inline std::filesystem::path make_temp_sibling_path(
    const std::filesystem::path& target) {
    static std::atomic<std::uint64_t> counter{0};
    const auto now_ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
    std::filesystem::path temp_path = target;
    temp_path += ".tmp." + std::to_string(now_ticks) + "." + std::to_string(seq);
    return temp_path;
}

inline void write_bytes_chunked(std::ofstream& out,
                                std::span<const std::uint8_t> bytes,
                                const char* label) {
    constexpr std::size_t kMaxWriteChunk = std::size_t{64} * std::size_t{1024} * std::size_t{1024};
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const std::size_t chunk =
            (bytes.size() - offset > kMaxWriteChunk) ? kMaxWriteChunk : (bytes.size() - offset);
        out.write(reinterpret_cast<const char*>(bytes.data() + offset),
                  static_cast<std::streamsize>(chunk));
        if (!out) {
            throw std::runtime_error(std::string("Failed while writing ") + label + " file bytes");
        }
        offset += chunk;
    }
}

template <typename WriteFn>
inline void write_atomic_stream(const std::filesystem::path& target,
                                WriteFn&& write_fn,
                                const char* label) {
    validate_save_target_path(target, label);
    const std::filesystem::path temp_path = make_temp_sibling_path(target);
    TempFileCleanup cleanup(temp_path);

    {
        std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            throw std::runtime_error(std::string("Failed to open temporary ") + label +
                                     " file for writing");
        }
        write_fn(out);
        out.flush();
        if (!out) {
            throw std::runtime_error(std::string("Failed while writing ") + label + " file bytes");
        }
    }

    std::error_code ec;
    std::filesystem::rename(temp_path, target, ec);
    if (ec) {
        throw std::runtime_error(std::string("Failed to atomically rename temporary ") + label +
                                 " file: " + ec.message());
    }
    cleanup.committed = true;
}

inline void write_atomic_segments(const std::filesystem::path& target,
                                  std::span<const std::span<const std::uint8_t>> segments,
                                  const char* label) {
    write_atomic_stream(
        target,
        [segments, label](std::ofstream& out) {
            for (const auto segment : segments) {
                if (!segment.empty()) {
                    write_bytes_chunked(out, segment, label);
                }
            }
        },
        label);
}

inline void write_atomic_file(const std::filesystem::path& target,
                              std::span<const std::uint8_t> bytes,
                              const char* label) {
    const std::array<std::span<const std::uint8_t>, 1> segments{bytes};
    write_atomic_segments(target, segments, label);
}

[[nodiscard]] inline std::uint64_t open_and_measure_file(const std::filesystem::path& path,
                                                         std::ifstream& in,
                                                         const char* label) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) {
        throw std::runtime_error(std::string(label) + " path refers to a directory");
    }
    in.open(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error(std::string("Failed to open ") + label + " file for reading");
    }
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) {
        throw std::runtime_error(std::string("Failed to determine ") + label + " file size");
    }
    if (!std::in_range<std::uint64_t>(end_pos)) {
        throw std::runtime_error(std::string(label) + " file size overflows uint64_t");
    }
    in.seekg(0, std::ios::beg);
    if (!in) {
        throw std::runtime_error(std::string("Failed to seek to beginning of ") + label + " file");
    }
    return static_cast<std::uint64_t>(end_pos);
}

[[nodiscard]] inline std::vector<std::uint8_t> read_entire_file(const std::filesystem::path& path,
                                                                const char* label) {
    std::ifstream in;
    const std::uint64_t file_size_u64 = open_and_measure_file(path, in, label);
    if (file_size_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
        file_size_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error(std::string(label) + " file size exceeds host addressable memory");
    }
    const auto file_size = static_cast<std::size_t>(file_size_u64);
    std::vector<std::uint8_t> bytes(file_size);
    constexpr std::size_t kMaxReadChunk = std::size_t{64} * std::size_t{1024} * std::size_t{1024};
    std::size_t offset = 0;
    while (offset < file_size) {
        const std::size_t chunk =
            (file_size - offset > kMaxReadChunk) ? kMaxReadChunk : (file_size - offset);
        in.read(reinterpret_cast<char*>(bytes.data() + offset),
                static_cast<std::streamsize>(chunk));
        const std::streamsize got = in.gcount();
        if (!in || got < 0 || static_cast<std::size_t>(got) != chunk) {
            throw std::runtime_error(std::string("Failed to read ") + label + " file contents");
        }
        offset += chunk;
    }
    return bytes;
}

}  // namespace ai::detail
