#include "ai/token_dataset.hpp"

#include "binary_io.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai {

namespace {

constexpr std::array<std::uint8_t, 4> kAitdMagic{'A', 'I', 'T', 'D'};
constexpr std::uint32_t kAitdVersion = 1U;
constexpr std::size_t kAitdHeaderBytes = 24U;
constexpr std::size_t kAitdTrailerBytes = 4U;
constexpr std::int32_t kMaxUInt16TokenId = 65535;
constexpr std::uint32_t kMaxInt32AsU32 =
    static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
constexpr std::size_t kReadChunkElements = 16384U;

[[nodiscard]] bool is_valid_dtype(TokenDType dtype) noexcept {
    return dtype == TokenDType::UInt16 || dtype == TokenDType::UInt32;
}

[[nodiscard]] std::size_t dtype_element_size(TokenDType dtype) noexcept {
    return dtype == TokenDType::UInt16 ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
}

void write_window_row(const std::vector<std::int32_t>& tokens,
                      std::size_t seq_len,
                      std::size_t start,
                      std::size_t row,
                      std::int32_t* input_ptr,
                      std::int32_t* target_ptr,
                      std::size_t row_bytes) noexcept {
    const std::size_t row_offset = row * seq_len;
    std::memcpy(input_ptr + row_offset, tokens.data() + start, row_bytes);
    std::memcpy(target_ptr + row_offset, tokens.data() + start + 1U, row_bytes);
}

}  // namespace

TokenDataset::TokenDataset(std::vector<std::int32_t> tokens, std::size_t seq_len) {
    if (seq_len == 0U) {
        throw std::invalid_argument("TokenDataset seq_len must be greater than 0");
    }
    if (tokens.size() <= seq_len) {
        throw std::invalid_argument("TokenDataset token count must strictly exceed seq_len");
    }
    for (const std::int32_t id : tokens) {
        if (id < 0) {
            throw std::invalid_argument("TokenDataset token IDs must be non-negative");
        }
    }
    tokens_ = std::move(tokens);
    seq_len_ = seq_len;
}

TokenDataset::TokenDataset(TokenDataset&& other) noexcept
    : tokens_(std::move(other.tokens_)), seq_len_(std::exchange(other.seq_len_, 0U)) {
    other.tokens_.clear();
}

TokenDataset& TokenDataset::operator=(TokenDataset&& other) noexcept {
    if (this != &other) {
        tokens_ = std::move(other.tokens_);
        other.tokens_.clear();
        seq_len_ = std::exchange(other.seq_len_, 0U);
    }
    return *this;
}

TokenDataset TokenDataset::from_bin(const std::filesystem::path& path, std::size_t seq_len) {
    if (seq_len == 0U) {
        throw std::invalid_argument("TokenDataset::from_bin seq_len must be greater than 0");
    }

    std::ifstream in;
    const std::uint64_t file_size = detail::open_and_measure_file(path, in, "AITD");
    if (file_size < static_cast<std::uint64_t>(kAitdHeaderBytes + kAitdTrailerBytes)) {
        throw std::runtime_error("AITD file is empty or truncated before header/trailer");
    }

    std::array<std::uint8_t, kAitdHeaderBytes> header{};
    in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
    const std::streamsize header_got = in.gcount();
    if (!in || header_got < 0 || static_cast<std::size_t>(header_got) != header.size()) {
        throw std::runtime_error("Failed to read AITD header bytes");
    }

    for (std::size_t i = 0U; i < kAitdMagic.size(); ++i) {
        if (header[i] != kAitdMagic[i]) {
            throw std::runtime_error("Invalid AITD file magic");
        }
    }

    const std::uint32_t version = detail::read_u32_le(header, 4U);
    if (version != kAitdVersion) {
        throw std::runtime_error("Unsupported AITD format version");
    }

    const std::uint32_t raw_dtype = detail::read_u32_le(header, 8U);
    if (raw_dtype != static_cast<std::uint32_t>(TokenDType::UInt16) &&
        raw_dtype != static_cast<std::uint32_t>(TokenDType::UInt32)) {
        throw std::runtime_error("Unknown AITD token dtype");
    }
    const auto dtype = static_cast<TokenDType>(raw_dtype);

    const std::uint32_t reserved = detail::read_u32_le(header, 12U);
    if (reserved != 0U) {
        throw std::runtime_error("AITD reserved header field must be zero");
    }

    const std::uint64_t token_count_u64 = detail::read_u64_le(header, 16U);
    if (token_count_u64 == 0U) {
        throw std::runtime_error("AITD file contains zero tokens");
    }

    const std::uint64_t elem_size_u64 = static_cast<std::uint64_t>(dtype_element_size(dtype));
    if (token_count_u64 > std::numeric_limits<std::uint64_t>::max() / elem_size_u64) {
        throw std::runtime_error("AITD token count overflows byte size");
    }
    if (token_count_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() /
                                                     sizeof(std::int32_t))) {
        throw std::runtime_error("AITD token count exceeds platform limits");
    }

    const std::uint64_t expected_payload_bytes = token_count_u64 * elem_size_u64;
    const std::uint64_t actual_payload_bytes =
        file_size - static_cast<std::uint64_t>(kAitdHeaderBytes + kAitdTrailerBytes);
    if (actual_payload_bytes < expected_payload_bytes) {
        throw std::runtime_error("AITD payload is truncated");
    }
    if (actual_payload_bytes > expected_payload_bytes) {
        throw std::runtime_error("AITD file contains unexpected trailing bytes");
    }

    if (token_count_u64 <= static_cast<std::uint64_t>(seq_len)) {
        throw std::invalid_argument(
            "TokenDataset::from_bin token count must strictly exceed seq_len");
    }

    std::uint32_t crc = detail::update_crc32(0xFFFFFFFFU, header);

    const auto token_count = static_cast<std::size_t>(token_count_u64);
    const std::size_t elem_size = dtype_element_size(dtype);
    const std::size_t chunk_capacity_elems = std::min(token_count, kReadChunkElements);
    std::vector<std::uint8_t> chunk(chunk_capacity_elems * elem_size);
    std::vector<std::int32_t> tokens;
    tokens.reserve(token_count);

    std::size_t remaining = token_count;
    while (remaining > 0U) {
        const std::size_t batch_elems = std::min(remaining, chunk_capacity_elems);
        const std::size_t batch_bytes = batch_elems * elem_size;
        in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(batch_bytes));
        const std::streamsize batch_got = in.gcount();
        if (!in || batch_got < 0 || static_cast<std::size_t>(batch_got) != batch_bytes) {
            throw std::runtime_error("Failed while reading AITD payload bytes");
        }
        crc = detail::update_crc32(crc, std::span<const std::uint8_t>(chunk.data(), batch_bytes));

        if (dtype == TokenDType::UInt16) {
            for (std::size_t i = 0U; i < batch_elems; ++i) {
                const std::uint16_t raw_id = detail::read_u16_le(chunk, i * sizeof(std::uint16_t));
                tokens.push_back(static_cast<std::int32_t>(raw_id));
            }
        } else {
            for (std::size_t i = 0U; i < batch_elems; ++i) {
                const std::uint32_t raw_id = detail::read_u32_le(chunk, i * sizeof(std::uint32_t));
                if (raw_id > kMaxInt32AsU32) {
                    throw std::runtime_error("AITD UInt32 token ID exceeds INT32_MAX");
                }
                tokens.push_back(static_cast<std::int32_t>(raw_id));
            }
        }
        remaining -= batch_elems;
    }

    std::array<std::uint8_t, kAitdTrailerBytes> trailer{};
    in.read(reinterpret_cast<char*>(trailer.data()), static_cast<std::streamsize>(trailer.size()));
    const std::streamsize trailer_got = in.gcount();
    if (!in || trailer_got < 0 || static_cast<std::size_t>(trailer_got) != trailer.size()) {
        throw std::runtime_error("Failed to read AITD CRC32 trailer");
    }
    if (~crc != detail::read_u32_le(trailer, 0U)) {
        throw std::runtime_error("AITD CRC32 integrity check failed");
    }

    return TokenDataset(std::move(tokens), seq_len);
}

void TokenDataset::save_bin(const std::filesystem::path& path,
                            std::span<const std::int32_t> tokens,
                            TokenDType dtype) {
    if (!is_valid_dtype(dtype)) {
        throw std::invalid_argument("TokenDataset::save_bin unknown TokenDType");
    }

    for (const std::int32_t id : tokens) {
        if (id < 0) {
            throw std::invalid_argument("TokenDataset::save_bin token IDs must be non-negative");
        }
        if (dtype == TokenDType::UInt16 && id > kMaxUInt16TokenId) {
            throw std::invalid_argument(
                "TokenDataset::save_bin UInt16 token ID exceeds maximum value 65535");
        }
    }

    const std::size_t elem_size = dtype_element_size(dtype);
    if (tokens.size() > std::numeric_limits<std::size_t>::max() / elem_size) {
        throw std::runtime_error("TokenDataset::save_bin payload size overflows std::size_t");
    }

    std::vector<std::uint8_t> header;
    header.reserve(kAitdHeaderBytes);
    header.insert(header.end(), kAitdMagic.begin(), kAitdMagic.end());
    detail::append_u32_le(header, kAitdVersion);
    detail::append_u32_le(header, static_cast<std::uint32_t>(dtype));
    detail::append_u32_le(header, 0U);
    detail::append_u64_le(header, static_cast<std::uint64_t>(tokens.size()));

    std::vector<std::uint8_t> chunk_bytes;
    const std::size_t chunk_elems = std::min(tokens.size(), kReadChunkElements);
    chunk_bytes.reserve(chunk_elems * elem_size);

    detail::write_atomic_stream(
        path,
        [&](std::ofstream& out) {
            std::uint32_t crc = detail::update_crc32(0xFFFFFFFFU, header);
            detail::write_bytes_chunked(out, header, "AITD");
            std::size_t offset = 0;
            while (offset < tokens.size()) {
                const std::size_t count = std::min(tokens.size() - offset, kReadChunkElements);
                chunk_bytes.clear();
                if (dtype == TokenDType::UInt16) {
                    for (std::size_t i = 0; i < count; ++i) {
                        detail::append_u16_le(chunk_bytes,
                                              static_cast<std::uint16_t>(tokens[offset + i]));
                    }
                } else {
                    for (std::size_t i = 0; i < count; ++i) {
                        detail::append_u32_le(chunk_bytes,
                                              static_cast<std::uint32_t>(tokens[offset + i]));
                    }
                }
                crc = detail::update_crc32(crc, chunk_bytes);
                detail::write_bytes_chunked(out, chunk_bytes, "AITD");
                offset += count;
            }
            std::vector<std::uint8_t> trailer;
            trailer.reserve(kAitdTrailerBytes);
            detail::append_u32_le(trailer, ~crc);
            detail::write_bytes_chunked(out, trailer, "AITD");
        },
        "AITD");
}

TokenBatch TokenDataset::get_batch(std::span<const std::size_t> start_indices) const {
    TokenBatch batch;
    get_batch_into(start_indices, batch);
    return batch;
}

void TokenDataset::get_batch_into(std::span<const std::size_t> start_indices,
                                  TokenBatch& out) const {
    if (start_indices.empty()) {
        throw std::invalid_argument("TokenDataset::get_batch start_indices must be non-empty");
    }
    const std::size_t windows = num_windows();
    for (const std::size_t start : start_indices) {
        if (start >= windows) {
            throw std::out_of_range("TokenDataset::get_batch start index out of range");
        }
    }

    const std::size_t batch_size = start_indices.size();
    const TensorShape batch_shape({batch_size, seq_len_});
    out.input_ids.resize_in_place(batch_shape);
    out.target_ids.resize_in_place(batch_shape);

    std::int32_t* input_ptr = out.input_ids.data();
    std::int32_t* target_ptr = out.target_ids.data();
    const std::size_t row_bytes = seq_len_ * sizeof(std::int32_t);
    for (std::size_t b = 0U; b < batch_size; ++b) {
        write_window_row(tokens_, seq_len_, start_indices[b], b, input_ptr, target_ptr, row_bytes);
    }
}

TokenBatch TokenDataset::sample_batch(std::size_t batch_size, std::mt19937& rng) const {
    TokenBatch batch;
    sample_batch_into(batch_size, rng, batch);
    return batch;
}

void TokenDataset::sample_batch_into(std::size_t batch_size,
                                     std::mt19937& rng,
                                     TokenBatch& out) const {
    if (batch_size == 0U) {
        throw std::invalid_argument("TokenDataset::sample_batch batch_size must be positive");
    }
    const std::size_t windows = num_windows();
    if (windows == 0U) {
        throw std::logic_error("TokenDataset contains no valid causal windows");
    }

    const TensorShape batch_shape({batch_size, seq_len_});
    out.input_ids.resize_in_place(batch_shape);
    out.target_ids.resize_in_place(batch_shape);

    std::int32_t* input_ptr = out.input_ids.data();
    std::int32_t* target_ptr = out.target_ids.data();
    const std::size_t row_bytes = seq_len_ * sizeof(std::int32_t);
    std::uniform_int_distribution<std::size_t> dist(0U, windows - 1U);
    for (std::size_t b = 0U; b < batch_size; ++b) {
        write_window_row(tokens_, seq_len_, dist(rng), b, input_ptr, target_ptr, row_bytes);
    }
}

std::size_t TokenDataset::num_tokens() const noexcept {
    return tokens_.size();
}

std::size_t TokenDataset::seq_len() const noexcept {
    return seq_len_;
}

std::size_t TokenDataset::num_windows() const noexcept {
    return tokens_.size() > seq_len_ ? tokens_.size() - seq_len_ : 0U;
}

std::span<const std::int32_t> TokenDataset::tokens() const noexcept {
    return tokens_;
}

}  // namespace ai
