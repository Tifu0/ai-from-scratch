#include "ai/token_dataset.hpp"

#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

static_assert(!std::is_copy_constructible_v<ai::TokenDataset>,
              "TokenDataset must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::TokenDataset>,
              "TokenDataset must not be copy-assignable");
static_assert(std::is_nothrow_move_constructible_v<ai::TokenDataset>,
              "TokenDataset must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<ai::TokenDataset>,
              "TokenDataset must be nothrow move-assignable");
static_assert(std::is_same_v<std::underlying_type_t<ai::TokenDType>, std::uint32_t>,
              "TokenDType underlying type must be std::uint32_t");
static_assert(static_cast<std::uint32_t>(ai::TokenDType::UInt16) == 1U,
              "TokenDType::UInt16 must equal 1");
static_assert(static_cast<std::uint32_t>(ai::TokenDType::UInt32) == 2U,
              "TokenDType::UInt32 must equal 2");
static_assert(std::is_same_v<decltype(ai::TokenBatch::input_ids), ai::IntTensor>,
              "TokenBatch::input_ids must be ai::IntTensor");
static_assert(std::is_same_v<decltype(ai::TokenBatch::target_ids), ai::IntTensor>,
              "TokenBatch::target_ids must be ai::IntTensor");

constexpr std::size_t kAitdHeaderBytes = 24U;
constexpr std::size_t kAitdTrailerBytes = 4U;
constexpr std::uint32_t kAitdVersion = 1U;
constexpr std::uint32_t kDtypeUInt16 = 1U;
constexpr std::uint32_t kDtypeUInt32 = 2U;

[[nodiscard]] std::uint32_t compute_crc32(const std::vector<std::uint8_t>& bytes,
                                          std::size_t length) noexcept {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0U; i < length; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void write_le_u16(std::vector<std::uint8_t>& buf, std::uint16_t value) {
    buf.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
}

void write_le_u32(std::vector<std::uint8_t>& buf, std::uint32_t value) {
    buf.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

void write_le_u64(std::vector<std::uint8_t>& buf, std::uint64_t value) {
    for (std::uint32_t shift = 0U; shift < 64U; shift += 8U) {
        buf.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
    }
}

[[nodiscard]] std::uint32_t read_le_u32(const std::vector<std::uint8_t>& buf, std::size_t offset) {
    return static_cast<std::uint32_t>(buf[offset]) |
           (static_cast<std::uint32_t>(buf[offset + 1U]) << 8U) |
           (static_cast<std::uint32_t>(buf[offset + 2U]) << 16U) |
           (static_cast<std::uint32_t>(buf[offset + 3U]) << 24U);
}

[[nodiscard]] std::uint64_t read_le_u64(const std::vector<std::uint8_t>& buf, std::size_t offset) {
    std::uint64_t value = 0U;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
        value |= static_cast<std::uint64_t>(buf[offset + i]) << (i * 8U);
    }
    return value;
}

void write_raw_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    AI_CHECK_MSG(out.is_open(), "failed to open temp file for writing");
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    out.flush();
    AI_CHECK_MSG(out.good(), "failed to flush temp file");
}

[[nodiscard]] std::vector<std::uint8_t> read_raw_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    AI_CHECK_MSG(in.is_open(), "failed to open temp file for reading");
    const std::streamoff size = in.tellg();
    AI_CHECK_MSG(size >= 0, "failed to determine temp file size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        AI_CHECK_MSG(in.good(), "failed to read temp file bytes");
    }
    return bytes;
}

void append_crc32_trailer(std::vector<std::uint8_t>& bytes) {
    write_le_u32(bytes, compute_crc32(bytes, bytes.size()));
}

[[nodiscard]] std::vector<std::uint8_t> make_aitd_header(std::array<char, 4> magic,
                                                         std::uint32_t version,
                                                         std::uint32_t dtype,
                                                         std::uint32_t reserved,
                                                         std::uint64_t num_tokens) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(kAitdHeaderBytes + kAitdTrailerBytes);
    for (char ch : magic) {
        bytes.push_back(static_cast<std::uint8_t>(ch));
    }
    write_le_u32(bytes, version);
    write_le_u32(bytes, dtype);
    write_le_u32(bytes, reserved);
    write_le_u64(bytes, num_tokens);
    AI_CHECK_MSG(bytes.size() == kAitdHeaderBytes, "AITD header helper must emit 24 bytes");
    return bytes;
}

[[nodiscard]] std::size_t count_dir_entries(const std::filesystem::path& dir) {
    std::size_t count = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        static_cast<void>(entry);
        ++count;
    }
    return count;
}

[[nodiscard]] bool span_equals(std::span<const std::int32_t> lhs,
                               std::span<const std::int32_t> rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0U; i < lhs.size(); ++i) {
        if (lhs[i] != rhs[i]) {
            return false;
        }
    }
    return true;
}

void verify_batch_matches_indices(const ai::TokenBatch& batch,
                                  std::span<const std::int32_t> corpus,
                                  std::span<const std::size_t> start_indices,
                                  std::size_t seq_len) {
    const std::size_t batch_size = start_indices.size();
    AI_CHECK_MSG(batch.input_ids.shape() == ai::TensorShape({batch_size, seq_len}),
                 "batch input_ids shape mismatch");
    AI_CHECK_MSG(batch.target_ids.shape() == ai::TensorShape({batch_size, seq_len}),
                 "batch target_ids shape mismatch");
    AI_CHECK_MSG(batch.input_ids.is_contiguous(), "batch input_ids must be contiguous");
    AI_CHECK_MSG(batch.target_ids.is_contiguous(), "batch target_ids must be contiguous");

    for (std::size_t b = 0U; b < batch_size; ++b) {
        const std::size_t start = start_indices[b];
        for (std::size_t t = 0U; t < seq_len; ++t) {
            AI_CHECK_MSG(batch.input_ids.at({b, t}) == corpus[start + t],
                         "input_ids[b, t] must equal tokens[start + t]");
            AI_CHECK_MSG(batch.target_ids.at({b, t}) == corpus[start + t + 1U],
                         "target_ids[b, t] must equal tokens[start + t + 1]");
            if (t + 1U < seq_len) {
                AI_CHECK_MSG(batch.target_ids.at({b, t}) == batch.input_ids.at({b, t + 1U}),
                             "causal shift invariant broken within window");
            }
        }
    }
}

void verify_batch_originates_from_corpus(const ai::TokenBatch& batch,
                                         std::span<const std::int32_t> corpus,
                                         std::size_t batch_size,
                                         std::size_t seq_len) {
    AI_CHECK_MSG(batch.input_ids.shape() == ai::TensorShape({batch_size, seq_len}),
                 "sampled input_ids shape mismatch");
    AI_CHECK_MSG(batch.target_ids.shape() == ai::TensorShape({batch_size, seq_len}),
                 "sampled target_ids shape mismatch");
    AI_CHECK_MSG(batch.input_ids.is_contiguous(), "sampled input_ids must be contiguous");
    AI_CHECK_MSG(batch.target_ids.is_contiguous(), "sampled target_ids must be contiguous");

    const std::size_t num_windows = corpus.size() - seq_len;
    for (std::size_t b = 0U; b < batch_size; ++b) {
        bool matched_window = false;
        for (std::size_t start = 0U; start < num_windows; ++start) {
            bool all_equal = true;
            for (std::size_t t = 0U; t < seq_len; ++t) {
                if (batch.input_ids.at({b, t}) != corpus[start + t] ||
                    batch.target_ids.at({b, t}) != corpus[start + t + 1U]) {
                    all_equal = false;
                    break;
                }
            }
            if (all_equal) {
                matched_window = true;
                break;
            }
        }
        AI_CHECK_MSG(matched_window,
                     "sampled batch row must originate from a valid +1 shifted corpus window");
    }
}

void test_in_memory_construction_and_get_batch() {
    const std::vector<std::int32_t> tokens{10, 20, 30, 40, 50, 60, 70, 80, 90};
    constexpr std::size_t kSeqLen = 4U;

    const ai::TokenDataset ds(tokens, kSeqLen);
    AI_CHECK_MSG(ds.num_tokens() == tokens.size(), "num_tokens() mismatch");
    AI_CHECK_MSG(ds.seq_len() == kSeqLen, "seq_len() mismatch");
    AI_CHECK_MSG(ds.num_windows() == tokens.size() - kSeqLen, "num_windows() mismatch");
    AI_CHECK_MSG(span_equals(ds.tokens(), tokens), "tokens() span mismatch");

    // Repeated, zero, and last-valid boundary start indices.
    const std::array<std::size_t, 4> indices{0U, 4U, 4U, 2U};
    const ai::TokenBatch batch = ds.get_batch(indices);
    verify_batch_matches_indices(batch, tokens, indices, kSeqLen);

    // Minimum valid sequence length: seq_len == 1, num_tokens == 2, num_windows == 1.
    const std::vector<std::int32_t> minimal_tokens{3, 7};
    const ai::TokenDataset minimal_ds(minimal_tokens, 1U);
    AI_CHECK_MSG(minimal_ds.num_tokens() == 2U, "minimal num_tokens() mismatch");
    AI_CHECK_MSG(minimal_ds.seq_len() == 1U, "minimal seq_len() mismatch");
    AI_CHECK_MSG(minimal_ds.num_windows() == 1U, "minimal num_windows() mismatch");
    const std::array<std::size_t, 2> min_indices{0U, 0U};
    const ai::TokenBatch min_batch = minimal_ds.get_batch(min_indices);
    verify_batch_matches_indices(min_batch, minimal_tokens, min_indices, 1U);
}

void test_get_batch_into_buffer_reuse() {
    const std::vector<std::int32_t> tokens{100, 101, 102, 103, 104, 105, 106, 107, 108, 109};
    constexpr std::size_t kSeqLen = 3U;
    const ai::TokenDataset ds(tokens, kSeqLen);

    ai::TokenBatch out;
    const std::array<std::size_t, 4> first_indices{0U, 2U, 5U, 6U};
    ds.get_batch_into(first_indices, out);
    verify_batch_matches_indices(out, tokens, first_indices, kSeqLen);

    const std::int32_t* const initial_input_ptr = out.input_ids.data();
    const std::int32_t* const initial_target_ptr = out.target_ids.data();
    AI_CHECK_MSG(initial_input_ptr != nullptr && initial_target_ptr != nullptr,
                 "get_batch_into must allocate valid output pointers");

    // Equal batch size must reuse existing allocations.
    const std::array<std::size_t, 4> same_size_indices{6U, 1U, 3U, 0U};
    ds.get_batch_into(same_size_indices, out);
    AI_CHECK_MSG(out.input_ids.data() == initial_input_ptr,
                 "get_batch_into must reuse input_ids storage for equal batch size");
    AI_CHECK_MSG(out.target_ids.data() == initial_target_ptr,
                 "get_batch_into must reuse target_ids storage for equal batch size");
    verify_batch_matches_indices(out, tokens, same_size_indices, kSeqLen);

    // Smaller batch size must also reuse existing allocations without shrinking.
    const std::array<std::size_t, 2> smaller_indices{4U, 1U};
    ds.get_batch_into(smaller_indices, out);
    AI_CHECK_MSG(out.input_ids.data() == initial_input_ptr,
                 "get_batch_into must reuse input_ids storage for smaller batch size");
    AI_CHECK_MSG(out.target_ids.data() == initial_target_ptr,
                 "get_batch_into must reuse target_ids storage for smaller batch size");
    verify_batch_matches_indices(out, tokens, smaller_indices, kSeqLen);
}

void test_sample_batch_reproducibility_and_reuse() {
    std::vector<std::int32_t> tokens;
    tokens.reserve(64U);
    for (std::int32_t i = 0; i < 64; ++i) {
        // Strictly unique token values make window-origin checks unambiguous.
        tokens.push_back(i * 13 + 7);
    }
    constexpr std::size_t kSeqLen = 5U;
    constexpr std::size_t kBatchSize = 8U;
    const ai::TokenDataset ds(tokens, kSeqLen);

    std::mt19937 rng_a(202604U);
    std::mt19937 rng_b(202604U);
    std::mt19937 rng_c(202604U);
    std::mt19937 rng_other(999999U);

    const ai::TokenBatch batch_a = ds.sample_batch(kBatchSize, rng_a);
    const ai::TokenBatch batch_b = ds.sample_batch(kBatchSize, rng_b);
    const ai::TokenBatch batch_other = ds.sample_batch(kBatchSize, rng_other);

    verify_batch_originates_from_corpus(batch_a, tokens, kBatchSize, kSeqLen);
    verify_batch_originates_from_corpus(batch_other, tokens, kBatchSize, kSeqLen);

    AI_CHECK_MSG(batch_a.input_ids.shape() == batch_b.input_ids.shape(),
                 "seeded sample_batch input shape mismatch");
    AI_CHECK_MSG(batch_a.target_ids.shape() == batch_b.target_ids.shape(),
                 "seeded sample_batch target shape mismatch");

    bool identical_same_seed = true;
    bool any_diff_other_seed = false;
    for (std::size_t i = 0U; i < batch_a.input_ids.numel(); ++i) {
        if (batch_a.input_ids.data()[i] != batch_b.input_ids.data()[i] ||
            batch_a.target_ids.data()[i] != batch_b.target_ids.data()[i]) {
            identical_same_seed = false;
        }
        if (batch_a.input_ids.data()[i] != batch_other.input_ids.data()[i]) {
            any_diff_other_seed = true;
        }
    }
    AI_CHECK_MSG(identical_same_seed,
                 "sample_batch must be exactly reproducible for identical std::mt19937 seed");
    AI_CHECK_MSG(any_diff_other_seed,
                 "sample_batch with distinct seeds should produce distinct windows");

    // Verify sample_batch_into matches sample_batch and reuses buffers.
    ai::TokenBatch reused;
    ds.sample_batch_into(kBatchSize, rng_c, reused);
    const std::int32_t* const initial_input_ptr = reused.input_ids.data();
    const std::int32_t* const initial_target_ptr = reused.target_ids.data();
    for (std::size_t i = 0U; i < batch_a.input_ids.numel(); ++i) {
        AI_CHECK_MSG(reused.input_ids.data()[i] == batch_a.input_ids.data()[i],
                     "sample_batch_into input_ids must match sample_batch for identical seed");
        AI_CHECK_MSG(reused.target_ids.data()[i] == batch_a.target_ids.data()[i],
                     "sample_batch_into target_ids must match sample_batch for identical seed");
    }

    ds.sample_batch_into(kBatchSize, rng_c, reused);
    AI_CHECK_MSG(reused.input_ids.data() == initial_input_ptr,
                 "sample_batch_into must reuse input_ids storage for equal batch size");
    AI_CHECK_MSG(reused.target_ids.data() == initial_target_ptr,
                 "sample_batch_into must reuse target_ids storage for equal batch size");
    verify_batch_originates_from_corpus(reused, tokens, kBatchSize, kSeqLen);

    ds.sample_batch_into(3U, rng_c, reused);
    AI_CHECK_MSG(reused.input_ids.data() == initial_input_ptr,
                 "sample_batch_into must reuse input_ids storage for smaller batch size");
    AI_CHECK_MSG(reused.target_ids.data() == initial_target_ptr,
                 "sample_batch_into must reuse target_ids storage for smaller batch size");
    verify_batch_originates_from_corpus(reused, tokens, 3U, kSeqLen);
}

void test_binary_round_trip_uint16_and_uint32() {
    ai::test::TempDirGuard tmp("token_dataset_rt");

    // UInt16 round-trip including exact boundary values 0 and 65535.
    {
        const std::vector<std::int32_t> tokens{0, 1, 255, 256, 32767, 32768, 65534, 65535};
        const auto path = tmp.file("tokens_u16.bin");
        ai::TokenDataset::save_bin(path, tokens, ai::TokenDType::UInt16);

        const std::vector<std::uint8_t> raw = read_raw_bytes(path);
        AI_CHECK_MSG(raw.size() == kAitdHeaderBytes + tokens.size() * sizeof(std::uint16_t) +
                                       kAitdTrailerBytes,
                     "UInt16 AITD file size mismatch");
        AI_CHECK_MSG(raw[0] == 'A' && raw[1] == 'I' && raw[2] == 'T' && raw[3] == 'D',
                     "UInt16 AITD magic mismatch");
        AI_CHECK_MSG(read_le_u32(raw, 4U) == kAitdVersion, "UInt16 AITD version mismatch");
        AI_CHECK_MSG(read_le_u32(raw, 8U) == kDtypeUInt16, "UInt16 AITD dtype mismatch");
        AI_CHECK_MSG(read_le_u32(raw, 12U) == 0U, "UInt16 AITD reserved field must be 0");
        AI_CHECK_MSG(read_le_u64(raw, 16U) == static_cast<std::uint64_t>(tokens.size()),
                     "UInt16 AITD num_tokens header mismatch");
        AI_CHECK_MSG(read_le_u32(raw, raw.size() - kAitdTrailerBytes) ==
                         compute_crc32(raw, raw.size() - kAitdTrailerBytes),
                     "UInt16 AITD CRC32 trailer mismatch");

        const ai::TokenDataset loaded = ai::TokenDataset::from_bin(path, 3U);
        AI_CHECK_MSG(loaded.num_tokens() == tokens.size(), "UInt16 loaded num_tokens mismatch");
        AI_CHECK_MSG(loaded.seq_len() == 3U, "UInt16 loaded seq_len mismatch");
        AI_CHECK_MSG(loaded.num_windows() == tokens.size() - 3U,
                     "UInt16 loaded num_windows mismatch");
        AI_CHECK_MSG(span_equals(loaded.tokens(), tokens), "UInt16 round-trip token mismatch");

        const std::array<std::size_t, 2> indices{0U, 4U};
        verify_batch_matches_indices(loaded.get_batch(indices), tokens, indices, 3U);
    }

    // UInt32 round-trip including 65536, INT32_MAX, and default dtype argument.
    {
        constexpr std::int32_t kInt32Max = std::numeric_limits<std::int32_t>::max();
        const std::vector<std::int32_t> tokens{0, 65535, 65536, 1234567, kInt32Max - 1, kInt32Max};
        const auto path = tmp.file("tokens_u32.bin");
        ai::TokenDataset::save_bin(path, tokens);  // Default must be TokenDType::UInt32.

        const std::vector<std::uint8_t> raw = read_raw_bytes(path);
        AI_CHECK_MSG(raw.size() == kAitdHeaderBytes + tokens.size() * sizeof(std::uint32_t) +
                                       kAitdTrailerBytes,
                     "UInt32 AITD file size mismatch");
        AI_CHECK_MSG(raw[0] == 'A' && raw[1] == 'I' && raw[2] == 'T' && raw[3] == 'D',
                     "UInt32 AITD magic mismatch");
        AI_CHECK_MSG(read_le_u32(raw, 4U) == kAitdVersion, "UInt32 AITD version mismatch");
        AI_CHECK_MSG(read_le_u32(raw, 8U) == kDtypeUInt32,
                     "default save_bin dtype must be TokenDType::UInt32");
        AI_CHECK_MSG(read_le_u32(raw, 12U) == 0U, "UInt32 AITD reserved field must be 0");
        AI_CHECK_MSG(read_le_u64(raw, 16U) == static_cast<std::uint64_t>(tokens.size()),
                     "UInt32 AITD num_tokens header mismatch");
        AI_CHECK_MSG(read_le_u32(raw, raw.size() - kAitdTrailerBytes) ==
                         compute_crc32(raw, raw.size() - kAitdTrailerBytes),
                     "UInt32 AITD CRC32 trailer mismatch");

        const ai::TokenDataset loaded = ai::TokenDataset::from_bin(path, 2U);
        AI_CHECK_MSG(loaded.num_tokens() == tokens.size(), "UInt32 loaded num_tokens mismatch");
        AI_CHECK_MSG(span_equals(loaded.tokens(), tokens), "UInt32 round-trip token mismatch");

        const std::array<std::size_t, 2> indices{0U, 3U};
        verify_batch_matches_indices(loaded.get_batch(indices), tokens, indices, 2U);
    }
}

void test_move_semantics() {
    const std::vector<std::int32_t> tokens{5, 6, 7, 8, 9, 10};
    constexpr std::size_t kSeqLen = 2U;

    ai::TokenDataset source(tokens, kSeqLen);
    ai::TokenDataset moved_ctor(std::move(source));

    AI_CHECK_MSG(moved_ctor.num_tokens() == tokens.size(), "move-constructed num_tokens mismatch");
    AI_CHECK_MSG(moved_ctor.seq_len() == kSeqLen, "move-constructed seq_len mismatch");
    AI_CHECK_MSG(moved_ctor.num_windows() == tokens.size() - kSeqLen,
                 "move-constructed num_windows mismatch");
    AI_CHECK_MSG(span_equals(moved_ctor.tokens(), tokens), "move-constructed tokens() mismatch");

    // Moved-from source must remain in a valid empty state without underflow.
    // NOLINTNEXTLINE(bugprone-use-after-move): intentionally verifying moved-from empty invariant.
    AI_CHECK_MSG(source.num_tokens() == 0U, "moved-from num_tokens must be 0");
    AI_CHECK_MSG(source.num_windows() == 0U, "moved-from num_windows must be 0");
    AI_CHECK_MSG(source.tokens().empty(), "moved-from tokens() must be empty");

    const std::array<std::size_t, 2> indices{0U, 3U};
    verify_batch_matches_indices(moved_ctor.get_batch(indices), tokens, indices, kSeqLen);

    ai::TokenDataset moved_assign(std::vector<std::int32_t>{1, 2, 3}, 1U);
    moved_assign = std::move(moved_ctor);

    AI_CHECK_MSG(moved_assign.num_tokens() == tokens.size(), "move-assigned num_tokens mismatch");
    AI_CHECK_MSG(moved_assign.seq_len() == kSeqLen, "move-assigned seq_len mismatch");
    AI_CHECK_MSG(moved_assign.num_windows() == tokens.size() - kSeqLen,
                 "move-assigned num_windows mismatch");
    AI_CHECK_MSG(span_equals(moved_assign.tokens(), tokens), "move-assigned tokens() mismatch");
    verify_batch_matches_indices(moved_assign.get_batch(indices), tokens, indices, kSeqLen);

    // NOLINTNEXTLINE(bugprone-use-after-move): intentionally verifying moved-from empty invariant.
    AI_CHECK_MSG(moved_ctor.num_tokens() == 0U, "move-assigned source num_tokens must be 0");
    AI_CHECK_MSG(moved_ctor.num_windows() == 0U, "move-assigned source num_windows must be 0");
    AI_CHECK_MSG(moved_ctor.tokens().empty(), "move-assigned source tokens() must be empty");
}

void test_save_bin_range_validation_and_atomicity() {
    ai::test::TempDirGuard tmp("token_dataset_save_err");

    const std::vector<std::int32_t> neg_front{-1, 0, 1, 2};
    const std::vector<std::int32_t> neg_mid{0, 1, -5, 2};
    const std::vector<std::int32_t> neg_min{0, std::numeric_limits<std::int32_t>::min(), 2};
    const std::vector<std::int32_t> u16_overflow{0, 65535, 65536};
    const std::vector<std::int32_t> u16_max_i32{0, std::numeric_limits<std::int32_t>::max()};

    // Non-existent target file must NOT be created (and no temp file left behind).
    const auto fresh_path = tmp.file("should_not_exist.bin");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(fresh_path, neg_front, ai::TokenDType::UInt16); },
        "save_bin(UInt16) must reject negative token at front");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(fresh_path, neg_mid, ai::TokenDType::UInt16); },
        "save_bin(UInt16) must reject negative token in middle");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(fresh_path, neg_min, ai::TokenDType::UInt32); },
        "save_bin(UInt32) must reject INT32_MIN token");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(fresh_path, neg_front, ai::TokenDType::UInt32); },
        "save_bin(UInt32) must reject negative token");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(fresh_path, u16_overflow, ai::TokenDType::UInt16); },
        "save_bin(UInt16) must reject token > 65535");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(fresh_path, u16_max_i32, ai::TokenDType::UInt16); },
        "save_bin(UInt16) must reject INT32_MAX");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            ai::TokenDataset::save_bin(
                fresh_path, std::vector<std::int32_t>{1, 2, 3}, static_cast<ai::TokenDType>(99U));
        },
        "save_bin must reject unknown TokenDType");
    AI_CHECK_MSG(!std::filesystem::exists(fresh_path),
                 "failed save_bin must not create target file");
    AI_CHECK_MSG(count_dir_entries(tmp.path()) == 0U,
                 "failed save_bin must not leave temporary files behind");

    // Existing file must remain byte-for-byte intact when save_bin throws.
    const auto existing_path = tmp.file("existing_sentinel.bin");
    const std::vector<std::uint8_t> sentinel{std::uint8_t{'S'},
                                             std::uint8_t{'E'},
                                             std::uint8_t{'N'},
                                             std::uint8_t{'T'},
                                             std::uint8_t{'I'},
                                             std::uint8_t{'N'},
                                             std::uint8_t{'E'},
                                             std::uint8_t{'L'},
                                             std::uint8_t{0x42},
                                             std::uint8_t{0xFF}};
    write_raw_bytes(existing_path, sentinel);

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(existing_path, neg_mid, ai::TokenDType::UInt16); },
        "save_bin(UInt16) with negative token must throw before modifying existing file");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(existing_path, neg_mid, ai::TokenDType::UInt32); },
        "save_bin(UInt32) with negative token must throw before modifying existing file");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::TokenDataset::save_bin(existing_path, u16_overflow, ai::TokenDType::UInt16); },
        "save_bin(UInt16) with token > 65535 must throw before modifying existing file");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            ai::TokenDataset::save_bin(
                existing_path, std::vector<std::int32_t>{1, 2, 3}, static_cast<ai::TokenDType>(0U));
        },
        "save_bin with invalid dtype must throw before modifying existing file");

    AI_CHECK_MSG(read_raw_bytes(existing_path) == sentinel,
                 "failed save_bin must leave existing file byte-for-byte untouched");
    AI_CHECK_MSG(count_dir_entries(tmp.path()) == 1U,
                 "failed save_bin over existing file must not leave temporary files behind");
}

void test_in_memory_and_batch_error_handling() {
    ai::test::expect_throws<std::invalid_argument>(
        []() { static_cast<void>(ai::TokenDataset(std::vector<std::int32_t>{1, 2, 3}, 0U)); },
        "seq_len == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { static_cast<void>(ai::TokenDataset(std::vector<std::int32_t>{1, 2, 3}, 3U)); },
        "tokens.size() == seq_len must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { static_cast<void>(ai::TokenDataset(std::vector<std::int32_t>{1, 2, 3}, 4U)); },
        "tokens.size() < seq_len must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() { static_cast<void>(ai::TokenDataset(std::vector<std::int32_t>{1, -1, 3, 4}, 2U)); },
        "negative token ID in constructor must throw std::invalid_argument");

    const ai::TokenDataset ds(std::vector<std::int32_t>{0, 1, 2, 3, 4}, 2U);
    ai::TokenBatch out;
    std::mt19937 rng(42U);

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ds.get_batch({})); },
        "get_batch with empty start_indices must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ds.get_batch_into({}, out); },
        "get_batch_into with empty start_indices must throw std::invalid_argument");

    const std::array<std::size_t, 2> oob_exact{0U, ds.num_windows()};
    const std::array<std::size_t, 1> oob_large{ds.num_windows() + 10U};
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(ds.get_batch(oob_exact)); },
        "get_batch with start index == num_windows() must throw std::out_of_range");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { ds.get_batch_into(oob_large, out); },
        "get_batch_into with out-of-range start index must throw std::out_of_range");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ds.sample_batch(0U, rng)); },
        "sample_batch with batch_size == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ds.sample_batch_into(0U, rng, out); },
        "sample_batch_into with batch_size == 0 must throw std::invalid_argument");
}

void test_from_bin_corruption_and_error_handling() {
    ai::test::TempDirGuard tmp("token_dataset_corrupt");
    constexpr std::array<char, 4> kValidMagic{'A', 'I', 'T', 'D'};

    // Valid small file for seq_len error checks.
    const auto valid_path = tmp.file("valid_4.bin");
    ai::TokenDataset::save_bin(
        valid_path, std::vector<std::int32_t>{1, 2, 3, 4}, ai::TokenDType::UInt16);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(valid_path, 0U)); },
        "from_bin with seq_len == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(valid_path, 4U)); },
        "from_bin with num_tokens == seq_len must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(valid_path, 5U)); },
        "from_bin with num_tokens < seq_len must throw std::invalid_argument");

    // Missing file and directory path.
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(tmp.file("missing.bin"), 1U)); },
        "from_bin on missing file must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(tmp.path(), 1U)); },
        "from_bin on directory path must throw std::runtime_error");

    // Empty file and truncated header.
    const auto empty_path = tmp.file("empty.bin");
    write_raw_bytes(empty_path, {});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(empty_path, 1U)); },
        "from_bin on 0-byte empty file must throw std::runtime_error");

    const auto trunc_hdr_path = tmp.file("trunc_hdr.bin");
    write_raw_bytes(trunc_hdr_path, std::vector<std::uint8_t>(23U, 0U));
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(trunc_hdr_path, 1U)); },
        "from_bin on truncated header must throw std::runtime_error");

    // Empty span writes valid 28-byte AITD frame (24-byte header + 4-byte CRC32), rejected by from_bin.
    const auto empty_tokens_path = tmp.file("empty_tokens.bin");
    ai::TokenDataset::save_bin(empty_tokens_path, {}, ai::TokenDType::UInt16);
    const std::vector<std::uint8_t> empty_tokens_raw = read_raw_bytes(empty_tokens_path);
    AI_CHECK_MSG(empty_tokens_raw.size() == kAitdHeaderBytes + kAitdTrailerBytes,
                 "empty save_bin must emit 24-byte header + 4-byte CRC32 trailer");
    AI_CHECK_MSG(read_le_u32(empty_tokens_raw, kAitdHeaderBytes) ==
                     compute_crc32(empty_tokens_raw, kAitdHeaderBytes),
                 "empty save_bin CRC32 trailer mismatch");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::TokenDataset::from_bin(empty_tokens_path, 1U)); },
        "from_bin on 0-token framed file must throw std::runtime_error");

    // Exhaustive truncation and single-bit flip sweep on a valid saved file.
    const std::vector<std::uint8_t> valid_raw = read_raw_bytes(valid_path);
    const auto corrupt_path = tmp.file("bitflip_or_trunc.bin");
    for (std::size_t cut = 0U; cut < valid_raw.size(); ++cut) {
        const std::vector<std::uint8_t> truncated(
            valid_raw.begin(), valid_raw.begin() + static_cast<std::ptrdiff_t>(cut));
        write_raw_bytes(corrupt_path, truncated);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(corrupt_path, 1U)); },
            "from_bin on truncated AITD file must throw std::runtime_error");
    }
    for (std::size_t idx = 0U; idx < valid_raw.size(); ++idx) {
        std::vector<std::uint8_t> flipped = valid_raw;
        flipped[idx] ^= 0x01U;
        write_raw_bytes(corrupt_path, flipped);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(corrupt_path, 1U)); },
            "from_bin on single-bit-flipped AITD file must throw std::runtime_error");
    }

    // Bad magic.
    {
        auto bytes = make_aitd_header({'A', 'I', 'B', 'P'}, kAitdVersion, kDtypeUInt16, 0U, 2U);
        write_le_u16(bytes, std::uint16_t{1});
        write_le_u16(bytes, std::uint16_t{2});
        append_crc32_trailer(bytes);
        const auto p = tmp.file("bad_magic.bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with bad magic must throw std::runtime_error");
    }

    // Unsupported versions.
    for (std::uint32_t bad_ver : {0U, 2U, 0xFFFFFFFFU}) {
        auto bytes = make_aitd_header(kValidMagic, bad_ver, kDtypeUInt16, 0U, 2U);
        write_le_u16(bytes, std::uint16_t{1});
        write_le_u16(bytes, std::uint16_t{2});
        append_crc32_trailer(bytes);
        const auto p = tmp.file("bad_ver_" + std::to_string(bad_ver) + ".bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with unsupported version must throw std::runtime_error");
    }

    // Unknown dtype.
    for (std::uint32_t bad_dtype : {0U, 3U, 99U}) {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, bad_dtype, 0U, 2U);
        write_le_u32(bytes, 1U);
        write_le_u32(bytes, 2U);
        append_crc32_trailer(bytes);
        const auto p = tmp.file("bad_dtype_" + std::to_string(bad_dtype) + ".bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with unknown dtype must throw std::runtime_error");
    }

    // Non-zero reserved field.
    for (std::uint32_t bad_reserved : {1U, 0x80000000U}) {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt16, bad_reserved, 2U);
        write_le_u16(bytes, std::uint16_t{1});
        write_le_u16(bytes, std::uint16_t{2});
        append_crc32_trailer(bytes);
        const auto p = tmp.file("bad_reserved_" + std::to_string(bad_reserved) + ".bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with non-zero reserved field must throw std::runtime_error");
    }

    // Valid header with num_tokens == 0.
    {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt16, 0U, 0U);
        append_crc32_trailer(bytes);
        const auto p = tmp.file("zero_tokens.bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with num_tokens == 0 must throw std::runtime_error");
    }

    // Truncated payload (UInt16 and UInt32, even with valid CRC32).
    {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt16, 0U, 3U);
        write_le_u16(bytes, std::uint16_t{10});
        write_le_u16(bytes, std::uint16_t{20});
        bytes.push_back(std::uint8_t{0x30});  // 1 byte short of 3rd uint16_t.
        append_crc32_trailer(bytes);
        const auto p = tmp.file("trunc_u16.bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with truncated UInt16 payload must throw std::runtime_error");
    }
    {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt32, 0U, 3U);
        write_le_u32(bytes, 10U);
        write_le_u32(bytes, 20U);
        append_crc32_trailer(bytes);
        const auto p = tmp.file("trunc_u32.bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with truncated UInt32 payload must throw std::runtime_error");
    }

    // Trailing bytes (UInt16 and UInt32).
    {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt16, 0U, 2U);
        write_le_u16(bytes, std::uint16_t{10});
        write_le_u16(bytes, std::uint16_t{20});
        bytes.push_back(std::uint8_t{0xAA});
        append_crc32_trailer(bytes);
        const auto p = tmp.file("trailing_u16.bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with trailing byte in UInt16 file must throw std::runtime_error");
    }
    {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt32, 0U, 2U);
        write_le_u32(bytes, 10U);
        write_le_u32(bytes, 20U);
        write_le_u32(bytes, 0xDEADBEEFU);
        append_crc32_trailer(bytes);
        const auto p = tmp.file("trailing_u32.bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with trailing bytes in UInt32 file must throw std::runtime_error");
    }

    // Overflowed num_tokens.
    for (std::uint64_t bad_count :
         {std::numeric_limits<std::uint64_t>::max(), std::uint64_t{1} << 62U}) {
        auto bytes_u16 = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt16, 0U, bad_count);
        append_crc32_trailer(bytes_u16);
        const auto p16 = tmp.file("overflow_u16_" + std::to_string(bad_count) + ".bin");
        write_raw_bytes(p16, bytes_u16);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p16, 1U)); },
            "from_bin with overflowed UInt16 num_tokens must throw std::runtime_error");

        auto bytes_u32 = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt32, 0U, bad_count);
        append_crc32_trailer(bytes_u32);
        const auto p32 = tmp.file("overflow_u32_" + std::to_string(bad_count) + ".bin");
        write_raw_bytes(p32, bytes_u32);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p32, 1U)); },
            "from_bin with overflowed UInt32 num_tokens must throw std::runtime_error");
    }

    // UInt32 token ID > INT32_MAX (0x80000000 and 0xFFFFFFFF) even with valid CRC32.
    for (std::uint32_t bad_id : {0x80000000U, 0xFFFFFFFFU}) {
        auto bytes = make_aitd_header(kValidMagic, kAitdVersion, kDtypeUInt32, 0U, 2U);
        write_le_u32(bytes, 5U);
        write_le_u32(bytes, bad_id);
        append_crc32_trailer(bytes);
        const auto p = tmp.file("u32_oob_" + std::to_string(bad_id) + ".bin");
        write_raw_bytes(p, bytes);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::TokenDataset::from_bin(p, 1U)); },
            "from_bin with UInt32 token ID > INT32_MAX must throw std::runtime_error");
    }

    // Valid UInt16 and UInt32 files: single-bit payload flips must be caught specifically by CRC32
    // (regression M7) even though the flipped token IDs remain in valid numeric range.
    {
        std::vector<std::uint8_t> u16_flipped = valid_raw;
        u16_flipped[kAitdHeaderBytes + 1U] ^= 0x01U;
        write_raw_bytes(corrupt_path, u16_flipped);
        bool u16_crc_failed = false;
        try {
            static_cast<void>(ai::TokenDataset::from_bin(corrupt_path, 1U));
        } catch (const std::runtime_error& err) {
            u16_crc_failed = (std::string(err.what()).find("CRC32") != std::string::npos);
        }
        AI_CHECK_MSG(u16_crc_failed,
                     "from_bin on UInt16 payload bit-flip must fail AITD CRC32 integrity check");

        const auto u32_path = tmp.file("valid_u32_flip.bin");
        ai::TokenDataset::save_bin(
            u32_path, std::vector<std::int32_t>{10, 20, 30, 40}, ai::TokenDType::UInt32);
        std::vector<std::uint8_t> u32_flipped = read_raw_bytes(u32_path);
        u32_flipped[kAitdHeaderBytes + 2U] ^= 0x04U;
        write_raw_bytes(u32_path, u32_flipped);
        bool u32_crc_failed = false;
        try {
            static_cast<void>(ai::TokenDataset::from_bin(u32_path, 1U));
        } catch (const std::runtime_error& err) {
            u32_crc_failed = (std::string(err.what()).find("CRC32") != std::string::npos);
        }
        AI_CHECK_MSG(u32_crc_failed,
                     "from_bin on UInt32 payload bit-flip must fail AITD CRC32 integrity check");
    }
}

}  // namespace

int main() {
    test_in_memory_construction_and_get_batch();
    test_get_batch_into_buffer_reuse();
    test_sample_batch_reproducibility_and_reuse();
    test_binary_round_trip_uint16_and_uint32();
    test_move_semantics();
    test_save_bin_range_validation_and_atomicity();
    test_in_memory_and_batch_error_handling();
    test_from_bin_corruption_and_error_handling();

    std::cout << "TokenDataset tests passed.\n";
    return 0;
}
