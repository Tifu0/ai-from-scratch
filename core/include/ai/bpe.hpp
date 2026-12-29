/**
 * @file bpe.hpp
 * @brief Deterministic byte-level Byte-Pair Encoding (BPE) tokenizer with binary persistence.
 */

#pragma once

#include "ai/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ai {

/**
 * @brief Deterministic byte-level BPE tokenizer with configurable special tokens and AIBP v1 I/O.
 *
 * Token IDs follow a fixed contiguous layout:
 * - `[0, S)`: configured special tokens in constructor order (defaults to `<pad>`, `<bos>`,
 *   `<eos>` yielding IDs 0, 1, 2).
 * - `[S, S + 256)`: all 256 raw single-byte tokens `0x00 .. 0xFF` (zero `<unk>` tokens).
 * - `[S + 256, S + 256 + M)`: learned merge tokens in creation/rank order.
 *
 * Encoding always treats input text strictly as raw bytes (never matching literal special-token
 * substrings inside the text) and applies merges in ascending rank order with left-to-right
 * tie-breaking. Copyable and movable value type owning no `Module` or `Parameter` state.
 */
class BPETokenizer {
public:
    /**
     * @brief Constructs a byte-level BPE tokenizer with the given special tokens.
     * @param special_tokens Ordered list of unique non-empty special token literals assigned IDs
     *                       `[0, S)`. Defaults to `{"<pad>", "<bos>", "<eos>"}`.
     * @throws std::invalid_argument If any special token is empty, duplicated, or if `S + 256`
     *                               exceeds `INT32_MAX`.
     */
    explicit BPETokenizer(std::vector<std::string> special_tokens = {std::string(kPadToken),
                                                                     std::string(kBosToken),
                                                                     std::string(kEosToken)});

    /**
     * @brief Trains merge rules deterministically on raw byte text, replacing any prior merges.
     *
     * Keeps configured special tokens fixed. Counts adjacent pairs in `uint64_t`, breaks frequency
     * ties by lexicographically smallest `(left_id, right_id)`, stops early when no pair reaches
     * `min_frequency` or sequence length falls below 2, and applies left-to-right non-overlapping
     * replacement. Previous merges remain unchanged if parameter validation throws.
     *
     * @param text Raw byte corpus used to learn merges.
     * @param vocab_size Target total vocabulary size (must satisfy
     *                   `base_vocab_size() <= vocab_size <= INT32_MAX`).
     * @param min_frequency Minimum adjacent pair frequency required for a merge (`>= 1`).
     * @throws std::invalid_argument If `vocab_size < base_vocab_size()`, `vocab_size > INT32_MAX`,
     *                               or `min_frequency == 0`.
     */
    void train(std::string_view text, std::size_t vocab_size, std::size_t min_frequency = 2);

    /**
     * @brief Encodes raw text bytes into token IDs in `O(N log N)` time via rank-ordered BPE.
     *
     * Literal occurrences of special-token text inside `text` are always encoded as raw bytes.
     *
     * @param text Input byte sequence to encode.
     * @param add_bos Whether to prepend the configured `<bos>` token ID.
     * @param add_eos Whether to append the configured `<eos>` token ID.
     * @return Vector of encoded token IDs.
     * @throws std::invalid_argument If `add_bos` is true without `<bos>` configured or `add_eos`
     *                               is true without `<eos>` configured.
     */
    [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text,
                                                   bool add_bos = false,
                                                   bool add_eos = false) const;

    /**
     * @brief Decodes token IDs verbatim back into a raw byte string.
     * @param ids Span of token IDs in `[0, vocab_size() - 1]`.
     * @param skip_special When true, omits special token IDs in `[0, S)`; when false, emits their
     *                     literal strings.
     * @return Decoded byte string without inserted spaces or UTF-8 replacement.
     * @throws std::out_of_range If any ID is negative or `>= vocab_size()`.
     */
    [[nodiscard]] std::string decode(std::span<const std::int32_t> ids,
                                     bool skip_special = true) const;

    /**
     * @brief Serializes the tokenizer atomically in portable little-endian `AIBP` v1 format.
     * @param path Destination file path.
     * @throws std::runtime_error If the destination is invalid, unwritable, or atomic rename fails,
     *                            or if a special token exceeds `UINT32_MAX` bytes.
     */
    void save(const std::filesystem::path& path) const;

    /**
     * @brief Loads and strictly validates a tokenizer from an `AIBP` v1 binary file.
     *
     * Reconstructs the vocabulary and pair-rank table deterministically from validated merge pairs
     * with Strong Exception Guarantee.
     *
     * @param path Source `AIBP` v1 file path.
     * @return Loaded and validated `BPETokenizer`.
     * @throws std::runtime_error On I/O failure, bad magic/version, CRC32 mismatch, truncation,
     *                            trailing bytes, overflowed counts/lengths, empty/duplicate special
     *                            tokens, invalid/duplicate merge operands, or excessive expanded
     *                            vocabulary size.
     */
    [[nodiscard]] static BPETokenizer load(const std::filesystem::path& path);

    /**
     * @brief Returns the total vocabulary size (`base_vocab_size() + num_merges()`).
     * @return Number of tokens in `[0, vocab_size())`.
     */
    [[nodiscard]] std::size_t vocab_size() const noexcept;

    /**
     * @brief Returns the base vocabulary size (`special_tokens().size() + 256`).
     * @return Count of special tokens plus the 256 raw single-byte tokens.
     */
    [[nodiscard]] std::size_t base_vocab_size() const noexcept;

    /**
     * @brief Returns the number of learned BPE merge rules.
     * @return Merge rule count `M`.
     */
    [[nodiscard]] std::size_t num_merges() const noexcept;

    /**
     * @brief Returns the configured special token literals in ID order `[0, S)`.
     * @return Const reference to the special token vector.
     */
    [[nodiscard]] const std::vector<std::string>& special_tokens() const noexcept;

    /**
     * @brief Returns the `<pad>` token ID if configured.
     * @return Token ID for `<pad>`, or `std::nullopt` if absent.
     */
    [[nodiscard]] std::optional<std::int32_t> pad_id() const noexcept;

    /**
     * @brief Returns the `<bos>` token ID if configured.
     * @return Token ID for `<bos>`, or `std::nullopt` if absent.
     */
    [[nodiscard]] std::optional<std::int32_t> bos_id() const noexcept;

    /**
     * @brief Returns the `<eos>` token ID if configured.
     * @return Token ID for `<eos>`, or `std::nullopt` if absent.
     */
    [[nodiscard]] std::optional<std::int32_t> eos_id() const noexcept;

    /**
     * @brief Looks up a configured special token literal by exact string match.
     * @param token Special token string literal to query.
     * @return Matching special token ID in `[0, S)`, or `std::nullopt` if not configured.
     */
    [[nodiscard]] std::optional<std::int32_t> special_token_id(
        std::string_view token) const noexcept;

    /**
     * @brief Maps a token ID to its stored literal or raw byte sequence.
     * @param id Token ID in `[0, vocab_size() - 1]`.
     * @return Non-owning view into the stored token byte sequence.
     * @throws std::out_of_range If `id` is negative or `>= vocab_size()`.
     */
    [[nodiscard]] std::string_view id_to_token(std::int32_t id) const;

private:
    struct TransparentStringHash {
        using is_transparent = void;

        std::size_t operator()(std::string_view view) const noexcept {
            return std::hash<std::string_view>{}(view);
        }
    };

    struct MergePair {
        std::int32_t left;
        std::int32_t right;
    };

    BPETokenizer(std::vector<std::string> special_tokens,
                 std::vector<std::string> vocab,
                 std::vector<MergePair> merges,
                 std::unordered_map<std::uint64_t, std::int32_t> pair_to_rank);

    void rebuild_special_lookup();

    std::vector<std::string> special_tokens_;
    std::unordered_map<std::string, std::int32_t, TransparentStringHash, std::equal_to<>>
        special_to_id_;
    std::optional<std::int32_t> pad_id_;
    std::optional<std::int32_t> bos_id_;
    std::optional<std::int32_t> eos_id_;
    std::vector<std::string> vocab_;
    std::vector<MergePair> merges_;
    std::unordered_map<std::uint64_t, std::int32_t> pair_to_rank_;
};

}  // namespace ai
