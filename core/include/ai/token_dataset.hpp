/**
 * @file token_dataset.hpp
 * @brief Pre-tokenized binary dataset reader/writer and causal sliding-window batch sampler.
 */

#pragma once

#include "ai/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <span>
#include <vector>

namespace ai {

/**
 * @brief On-disk element encoding for the portable little-endian AITD v1 binary token format.
 */
// NOLINTNEXTLINE(performance-enum-size): matches 32-bit AITD v1 binary format field contract.
enum class TokenDType : std::uint32_t {
    UInt16 = 1,  ///< Unsigned 16-bit little-endian token IDs supporting values in [0, 65535].
    UInt32 = 2,  ///< Unsigned 32-bit little-endian token IDs supporting values in [0, INT32_MAX].
};

/**
 * @brief Causal language modeling mini-batch holding contiguous (B, T) integer token windows.
 *
 * For every row b and time step t, target_ids[b, t] corresponds to the token immediately
 * following input_ids[b, t] in the underlying corpus (exact +1 offset) with zero float expansion.
 */
struct TokenBatch {
    IntTensor input_ids;   ///< Contiguous Row-Major input token IDs of shape (B, T).
    IntTensor target_ids;  ///< Contiguous Row-Major target token IDs of shape (B, T).
};

/**
 * @brief Pre-tokenized contiguous corpus providing sliding-window causal LM batch extraction.
 *
 * Does not inherit from ai::Dataset because it produces paired integer token windows rather than
 * floating-point sample batches. Non-copyable to prevent accidental duplication of large corpora,
 * and noexcept movable.
 */
class TokenDataset {
public:
    /**
     * @brief Constructs a TokenDataset taking ownership of a flat token ID sequence.
     * @param tokens Non-negative token ID sequence whose length must strictly exceed @p seq_len.
     * @param seq_len Fixed context window length T (must be > 0).
     * @throws std::invalid_argument If @p seq_len is 0, @p tokens.size() <= @p seq_len, or any
     *         token ID is negative.
     */
    TokenDataset(std::vector<std::int32_t> tokens, std::size_t seq_len);

    TokenDataset(const TokenDataset&) = delete;
    TokenDataset& operator=(const TokenDataset&) = delete;

    /**
     * @brief Move-constructs a TokenDataset, leaving @p other in a valid empty state.
     * @param other Source dataset whose buffer and window configuration are transferred.
     */
    TokenDataset(TokenDataset&& other) noexcept;

    /**
     * @brief Move-assigns a TokenDataset, leaving @p other in a valid empty state.
     * @param other Source dataset whose buffer and window configuration are transferred.
     * @return Reference to *this.
     */
    TokenDataset& operator=(TokenDataset&& other) noexcept;

    /**
     * @brief Loads a TokenDataset from a portable little-endian AITD v1 binary file.
     *
     * Validates readability, non-directory path, 24-byte header (magic `"AITD"`, version 1,
     * known dtype, zero reserved field), overflow-safe byte size, exact EOF (no truncation and no
     * trailing bytes), trailing 4-byte IEEE 802.3 CRC32 checksum over header plus payload, non-zero
     * token count exceeding @p seq_len, and non-overflowing UInt32 IDs (<= INT32_MAX).
     *
     * @param path Filesystem path to the AITD v1 binary file.
     * @param seq_len Fixed context window length T (must be > 0).
     * @return Constructed TokenDataset owning the decoded token IDs.
     * @throws std::invalid_argument If @p seq_len is 0 or the file's token count <= @p seq_len.
     * @throws std::runtime_error If the file cannot be read, is empty/corrupt, overflows platform
     *         limits, or contains a UInt32 token ID greater than INT32_MAX.
     */
    [[nodiscard]] static TokenDataset from_bin(const std::filesystem::path& path,
                                               std::size_t seq_len);

    /**
     * @brief Serializes token IDs to a portable little-endian AITD v1 binary file atomically.
     *
     * Validates @p dtype and every token ID's range before opening or modifying any file on disk.
     * Writes the 24-byte header, payload chunks, and trailing 4-byte IEEE 802.3 CRC32 checksum to
     * a sibling temporary file and atomically renames it into place so existing files remain
     * untouched on validation or I/O failure.
     *
     * @param path Destination binary file path.
     * @param tokens Contiguous span of non-negative token IDs to write.
     * @param dtype On-disk integer encoding (defaults to TokenDType::UInt32).
     * @throws std::invalid_argument If @p dtype is invalid, any token ID is negative, or
     *         @p dtype is TokenDType::UInt16 and any token ID exceeds 65535.
     * @throws std::runtime_error If payload size overflows platform limits or atomic writing fails.
     */
    static void save_bin(const std::filesystem::path& path,
                         std::span<const std::int32_t> tokens,
                         TokenDType dtype = TokenDType::UInt32);

    /**
     * @brief Extracts a causal LM mini-batch at the specified window start indices.
     * @param start_indices Non-empty span of start indices in [0, num_windows() - 1].
     * @return TokenBatch containing contiguous (B, T) input_ids and +1 shifted target_ids.
     * @throws std::invalid_argument If @p start_indices is empty.
     * @throws std::out_of_range If any index in @p start_indices is >= num_windows().
     */
    [[nodiscard]] TokenBatch get_batch(std::span<const std::size_t> start_indices) const;

    /**
     * @brief Extracts a causal LM mini-batch into @p out, reusing existing IntTensor capacity.
     * @param start_indices Non-empty span of start indices in [0, num_windows() - 1].
     * @param out Destination TokenBatch resized in place to shape (B, T).
     * @throws std::invalid_argument If @p start_indices is empty.
     * @throws std::out_of_range If any index in @p start_indices is >= num_windows().
     */
    void get_batch_into(std::span<const std::size_t> start_indices, TokenBatch& out) const;

    /**
     * @brief Uniformly samples @p batch_size causal LM windows using the caller-supplied PRNG.
     * @param batch_size Number of windows to sample (must be > 0).
     * @param rng Caller-owned Mersenne Twister PRNG controlling deterministic sampling.
     * @return TokenBatch containing contiguous (B, T) input_ids and +1 shifted target_ids.
     * @throws std::invalid_argument If @p batch_size is 0.
     * @throws std::logic_error If the dataset holds no valid windows (e.g., moved-from state).
     */
    [[nodiscard]] TokenBatch sample_batch(std::size_t batch_size, std::mt19937& rng) const;

    /**
     * @brief Uniformly samples @p batch_size causal LM windows into @p out, reusing capacity.
     * @param batch_size Number of windows to sample (must be > 0).
     * @param rng Caller-owned Mersenne Twister PRNG controlling deterministic sampling.
     * @param out Destination TokenBatch resized in place to shape (B, T).
     * @throws std::invalid_argument If @p batch_size is 0.
     * @throws std::logic_error If the dataset holds no valid windows (e.g., moved-from state).
     */
    void sample_batch_into(std::size_t batch_size, std::mt19937& rng, TokenBatch& out) const;

    /**
     * @brief Returns the total number of stored tokens.
     * @return Corpus length in tokens (0 for a moved-from dataset).
     */
    [[nodiscard]] std::size_t num_tokens() const noexcept;

    /**
     * @brief Returns the configured sequence window length T.
     * @return Window length in tokens (0 for a moved-from dataset).
     */
    [[nodiscard]] std::size_t seq_len() const noexcept;

    /**
     * @brief Returns the number of valid causal windows (num_tokens() - seq_len(), or 0 if empty).
     * @return Count of valid starting offsets in [0, num_windows() - 1].
     */
    [[nodiscard]] std::size_t num_windows() const noexcept;

    /**
     * @brief Returns a read-only view over the stored flat token ID buffer.
     * @return Non-owning span of length num_tokens().
     */
    [[nodiscard]] std::span<const std::int32_t> tokens() const noexcept;

private:
    std::vector<std::int32_t> tokens_;
    std::size_t seq_len_{0};
};

}  // namespace ai
