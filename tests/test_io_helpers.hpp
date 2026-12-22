/**
 * @file test_io_helpers.hpp
 * @brief Shared filesystem and binary IDX test helpers for CTest targets (header-only, no ai::core
 *        dependency).
 */

#pragma once

#include "test_utils.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace ai::test {

/**
 * @brief RAII temporary directory guard removed on destruction.
 *
 * Uses a monotonic counter plus steady_clock timestamp so concurrent or back-to-back tests never
 * collide on directory names. Non-copyable and non-movable.
 */
class TempDirGuard {
public:
    /**
     * @brief Creates a unique temporary directory tagged with @p tag.
     * @param tag Short identifier embedded in the directory name.
     */
    explicit TempDirGuard(std::string_view tag = "test") {
        static std::atomic<std::uint64_t> counter{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::uint64_t id = ++counter;
        path_ = std::filesystem::temp_directory_path() /
                ("ai_from_scratch_" + std::string(tag) + "_" + std::to_string(stamp) + "_" +
                 std::to_string(id));
        std::filesystem::create_directories(path_);
    }

    /**
     * @brief Removes the temporary directory recursively, ignoring cleanup errors.
     */
    ~TempDirGuard() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
    TempDirGuard(TempDirGuard&&) = delete;
    TempDirGuard& operator=(TempDirGuard&&) = delete;

    /**
     * @brief Returns the managed temporary directory path.
     * @return Const reference to the directory path.
     */
    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

    /**
     * @brief Returns the path for a file located inside the managed directory.
     * @param name Relative filename or subpath.
     * @return Combined filesystem path.
     */
    [[nodiscard]] std::filesystem::path file(const std::string& name) const {
        return path_ / name;
    }

private:
    std::filesystem::path path_;
};

/**
 * @brief Writes a 32-bit unsigned integer in big-endian byte order to @p out.
 * @param out Destination binary output stream.
 * @param value Value to serialize.
 */
inline void write_be_u32(std::ofstream& out, std::uint32_t value) {
    const unsigned char bytes[4] = {
        static_cast<unsigned char>((value >> 24U) & 0xFFU),
        static_cast<unsigned char>((value >> 16U) & 0xFFU),
        static_cast<unsigned char>((value >> 8U) & 0xFFU),
        static_cast<unsigned char>(value & 0xFFU),
    };
    out.write(reinterpret_cast<const char*>(bytes), 4);
}

/**
 * @brief Writes a binary IDX image file with caller-supplied header fields, payload, and optional
 *        trailing bytes (supports malformed/negative test fixtures).
 * @param path Destination file path.
 * @param magic 32-bit IDX magic number written in big-endian order.
 * @param count Image count header field.
 * @param rows Image height header field.
 * @param cols Image width header field.
 * @param payload Raw pixel payload bytes.
 * @param trailing Optional trailing bytes appended after @p payload.
 */
inline void write_idx_images_raw(const std::filesystem::path& path,
                                 std::uint32_t magic,
                                 std::uint32_t count,
                                 std::uint32_t rows,
                                 std::uint32_t cols,
                                 const std::vector<std::uint8_t>& payload,
                                 const std::vector<std::uint8_t>& trailing = {}) {
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "failed to open temp image IDX file for writing");
    write_be_u32(out, magic);
    write_be_u32(out, count);
    write_be_u32(out, rows);
    write_be_u32(out, cols);
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    if (!trailing.empty()) {
        out.write(reinterpret_cast<const char*>(trailing.data()),
                  static_cast<std::streamsize>(trailing.size()));
    }
    out.flush();
    AI_CHECK_MSG(out.good(), "failed to flush temp image IDX file");
}

/**
 * @brief Writes a valid IDX3 uint8 image file (magic 0x00000803), verifying pixel byte count.
 * @param path Destination file path.
 * @param count Number of images.
 * @param rows Image height in pixels.
 * @param cols Image width in pixels.
 * @param pixels Raw pixel bytes of exact length `count * rows * cols`.
 */
inline void write_idx_images(const std::filesystem::path& path,
                             std::uint32_t count,
                             std::uint32_t rows,
                             std::uint32_t cols,
                             const std::vector<std::uint8_t>& pixels) {
    const std::size_t expected = static_cast<std::size_t>(count) * static_cast<std::size_t>(rows) *
                                 static_cast<std::size_t>(cols);
    AI_CHECK_MSG(pixels.size() == expected, "Synthetic IDX image pixel size mismatch");
    write_idx_images_raw(path, 0x00000803U, count, rows, cols, pixels);
}

}  // namespace ai::test
