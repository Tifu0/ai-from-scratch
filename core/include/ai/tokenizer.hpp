/**
 * @file tokenizer.hpp
 * @brief Deterministic character- and word-level tokenizers with shared reserved token IDs.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ai {

/// Reserved token ID for padding (`<pad>`).
inline constexpr std::int32_t kPadTokenId = 0;

/// Reserved token ID for beginning-of-sequence (`<bos>`).
inline constexpr std::int32_t kBosTokenId = 1;

/// Reserved token ID for end-of-sequence (`<eos>`).
inline constexpr std::int32_t kEosTokenId = 2;

/// Reserved token ID for unknown out-of-vocabulary tokens (`<unk>`).
inline constexpr std::int32_t kUnkTokenId = 3;

/// Reserved string literal for padding token.
inline constexpr std::string_view kPadToken = "<pad>";

/// Reserved string literal for beginning-of-sequence token.
inline constexpr std::string_view kBosToken = "<bos>";

/// Reserved string literal for end-of-sequence token.
inline constexpr std::string_view kEosToken = "<eos>";

/// Reserved string literal for unknown token.
inline constexpr std::string_view kUnkToken = "<unk>";

/**
 * @brief Deterministic byte/character-level tokenizer with fixed reserved token IDs.
 *
 * Always reserves IDs 0..3 for `<pad>`, `<bos>`, `<eos>`, and `<unk>`. Unseen byte values discovered
 * during fit() are sorted strictly in ascending unsigned char order (0..255) so vocabulary
 * indices are deterministic and independent of corpus ordering or C locale settings.
 */
class CharTokenizer {
public:
    /**
     * @brief Constructs a CharTokenizer with the four reserved tokens and optionally fits corpus.
     * @param corpus Optional sequence of training strings used to build the initial vocabulary.
     */
    explicit CharTokenizer(std::span<const std::string> corpus = {});

    /**
     * @brief Extends the vocabulary with unseen byte values sorted ascending (0..255).
     * @param corpus Training strings scanned for new characters.
     */
    void fit(std::span<const std::string> corpus);

    /**
     * @brief Encodes raw text into token IDs, mapping unseen characters to kUnkTokenId.
     * @param text Input text string view.
     * @param add_bos Whether to prepend kBosTokenId.
     * @param add_eos Whether to append kEosTokenId.
     * @return Vector of integer token IDs.
     */
    [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text,
                                                   bool add_bos = false,
                                                   bool add_eos = false) const;

    /**
     * @brief Decodes token IDs back into a string.
     *
     * When skip_special is true, omits `<pad>`, `<bos>`, and `<eos>` while preserving `"<unk>"` markers.
     *
     * @param ids Span of token IDs in [0, vocab_size() - 1].
     * @param skip_special Whether to omit `<pad>`, `<bos>`, and `<eos>` from the decoded output.
     * @return Decoded string.
     * @throws std::out_of_range If any ID is negative or >= vocab_size().
     */
    [[nodiscard]] std::string decode(std::span<const std::int32_t> ids,
                                     bool skip_special = true) const;

    /**
     * @brief Maps a token literal (reserved string or single byte) to its vocabulary ID.
     * @param token Token literal to query.
     * @return Matching token ID, or kUnkTokenId if not present in the vocabulary.
     */
    [[nodiscard]] std::int32_t token_to_id(std::string_view token) const noexcept;

    /**
     * @brief Maps a vocabulary ID to its stored token string literal.
     * @param id Token ID in [0, vocab_size() - 1].
     * @return Non-owning view into the stored token string.
     * @throws std::out_of_range If id is negative or >= vocab_size().
     */
    [[nodiscard]] std::string_view id_to_token(std::int32_t id) const;

    /**
     * @brief Returns the total vocabulary size (always >= 4).
     * @return Number of registered tokens including reserved IDs.
     */
    [[nodiscard]] std::size_t vocab_size() const noexcept;

    /**
     * @brief Returns the reserved `<pad>` token ID.
     * @return kPadTokenId (0).
     */
    [[nodiscard]] static constexpr std::int32_t pad_id() noexcept {
        return kPadTokenId;
    }

    /**
     * @brief Returns the reserved `<bos>` token ID.
     * @return kBosTokenId (1).
     */
    [[nodiscard]] static constexpr std::int32_t bos_id() noexcept {
        return kBosTokenId;
    }

    /**
     * @brief Returns the reserved `<eos>` token ID.
     * @return kEosTokenId (2).
     */
    [[nodiscard]] static constexpr std::int32_t eos_id() noexcept {
        return kEosTokenId;
    }

    /**
     * @brief Returns the reserved `<unk>` token ID.
     * @return kUnkTokenId (3).
     */
    [[nodiscard]] static constexpr std::int32_t unk_id() noexcept {
        return kUnkTokenId;
    }

private:
    std::vector<std::string> id_to_token_;
    std::vector<std::int32_t> byte_to_id_;
};

/**
 * @brief Deterministic ASCII-whitespace word tokenizer with shared reserved token IDs.
 *
 * Splits strictly on locale-independent ASCII whitespace (space, horizontal tab, line feed,
 * carriage return, form feed, and vertical tab)
 * and optionally folds ASCII 'A'..'Z' to 'a'..'z'. New tokens meeting min_freq are ordered
 * deterministically by descending frequency and ascending lexicographic order. Literal
 * occurrences of reserved token strings (`<pad>`, `<bos>`, `<eos>`, `<unk>`) never create duplicates.
 */
class WordTokenizer {
public:
    /**
     * @brief Constructs a WordTokenizer with the four reserved tokens and optionally fits corpus.
     * @param corpus Optional sequence of training strings.
     * @param min_freq Minimum token occurrence count required to enter the vocabulary (>= 1).
     * @param lowercase Whether to apply locale-independent ASCII lowercasing.
     * @throws std::invalid_argument If min_freq == 0.
     */
    explicit WordTokenizer(std::span<const std::string> corpus = {},
                           std::size_t min_freq = 1,
                           bool lowercase = false);

    /**
     * @brief Extends the vocabulary with unseen non-reserved tokens appearing at least min_freq
     *        times in corpus.
     * @param corpus Training strings tokenized on ASCII whitespace.
     * @param min_freq Minimum token occurrence count within corpus (>= 1).
     * @throws std::invalid_argument If min_freq == 0.
     */
    void fit(std::span<const std::string> corpus, std::size_t min_freq = 1);

    /**
     * @brief Encodes whitespace-delimited words into token IDs, mapping OOV tokens to kUnkTokenId.
     * @param text Input text string view.
     * @param add_bos Whether to prepend kBosTokenId.
     * @param add_eos Whether to append kEosTokenId.
     * @return Vector of integer token IDs.
     */
    [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text,
                                                   bool add_bos = false,
                                                   bool add_eos = false) const;

    /**
     * @brief Decodes token IDs into a single-space-separated string.
     *
     * When skip_special is true, omits `<pad>`, `<bos>`, and `<eos>` while preserving `"<unk>"` markers.
     *
     * @param ids Span of token IDs in [0, vocab_size() - 1].
     * @param skip_special Whether to omit `<pad>`, `<bos>`, and `<eos>` from the decoded output.
     * @return Decoded space-joined string.
     * @throws std::out_of_range If any ID is negative or >= vocab_size().
     */
    [[nodiscard]] std::string decode(std::span<const std::int32_t> ids,
                                     bool skip_special = true) const;

    /**
     * @brief Maps a token string to its vocabulary ID (applying ASCII lowercasing if enabled).
     * @param token Token literal to query.
     * @return Matching token ID, or kUnkTokenId if not present in the vocabulary.
     */
    [[nodiscard]] std::int32_t token_to_id(std::string_view token) const noexcept;

    /**
     * @brief Maps a vocabulary ID to its stored token string literal.
     * @param id Token ID in [0, vocab_size() - 1].
     * @return Non-owning view into the stored token string.
     * @throws std::out_of_range If id is negative or >= vocab_size().
     */
    [[nodiscard]] std::string_view id_to_token(std::int32_t id) const;

    /**
     * @brief Returns the total vocabulary size (always >= 4).
     * @return Number of registered tokens including reserved IDs.
     */
    [[nodiscard]] std::size_t vocab_size() const noexcept;

    /**
     * @brief Reports whether locale-independent ASCII lowercasing is enabled.
     * @return True if lowercasing is active; false otherwise.
     */
    [[nodiscard]] bool lowercase() const noexcept;

    /**
     * @brief Returns the reserved `<pad>` token ID.
     * @return kPadTokenId (0).
     */
    [[nodiscard]] static constexpr std::int32_t pad_id() noexcept {
        return kPadTokenId;
    }

    /**
     * @brief Returns the reserved `<bos>` token ID.
     * @return kBosTokenId (1).
     */
    [[nodiscard]] static constexpr std::int32_t bos_id() noexcept {
        return kBosTokenId;
    }

    /**
     * @brief Returns the reserved `<eos>` token ID.
     * @return kEosTokenId (2).
     */
    [[nodiscard]] static constexpr std::int32_t eos_id() noexcept {
        return kEosTokenId;
    }

    /**
     * @brief Returns the reserved `<unk>` token ID.
     * @return kUnkTokenId (3).
     */
    [[nodiscard]] static constexpr std::int32_t unk_id() noexcept {
        return kUnkTokenId;
    }

private:
    bool lowercase_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::int32_t> token_to_id_;
};

}  // namespace ai
