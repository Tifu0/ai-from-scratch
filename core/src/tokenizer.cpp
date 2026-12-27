#include "ai/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ai {

namespace {

constexpr std::size_t kByteAlphabetSize = 256;

void seed_reserved_tokens(std::vector<std::string>& id_to_token) {
    id_to_token.clear();
    id_to_token.reserve(4);
    id_to_token.emplace_back(kPadToken);
    id_to_token.emplace_back(kBosToken);
    id_to_token.emplace_back(kEosToken);
    id_to_token.emplace_back(kUnkToken);
}

std::optional<std::int32_t> reserved_token_id(std::string_view token) noexcept {
    if (token == kPadToken) {
        return kPadTokenId;
    }
    if (token == kBosToken) {
        return kBosTokenId;
    }
    if (token == kEosToken) {
        return kEosTokenId;
    }
    if (token == kUnkToken) {
        return kUnkTokenId;
    }
    return std::nullopt;
}

bool is_skipped_special_id(std::int32_t id) noexcept {
    return id == kPadTokenId || id == kBosTokenId || id == kEosTokenId;
}

bool is_ascii_whitespace(unsigned char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v';
}

char ascii_to_lower(char ch) noexcept {
    const auto byte = static_cast<unsigned char>(ch);
    if (byte >= 'A' && byte <= 'Z') {
        return static_cast<char>(byte + ('a' - 'A'));
    }
    return ch;
}

std::string normalize_token(std::string_view token, bool lowercase) {
    std::string out(token);
    if (lowercase) {
        for (char& ch : out) {
            ch = ascii_to_lower(ch);
        }
    }
    return out;
}

template <typename Callback>
void for_each_ascii_word(std::string_view text, Callback&& on_word) {
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        while (i < n && is_ascii_whitespace(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        const std::size_t start = i;
        while (i < n && !is_ascii_whitespace(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        if (i > start) {
            on_word(text.substr(start, i - start));
        }
    }
}

}  // namespace

CharTokenizer::CharTokenizer(std::span<const std::string> corpus)
    : byte_to_id_(kByteAlphabetSize, kUnkTokenId) {
    seed_reserved_tokens(id_to_token_);
    if (!corpus.empty()) {
        fit(corpus);
    }
}

void CharTokenizer::fit(std::span<const std::string> corpus) {
    std::array<bool, kByteAlphabetSize> unseen{};
    for (const std::string& text : corpus) {
        for (const char ch : text) {
            const auto byte = static_cast<unsigned char>(ch);
            if (byte_to_id_[byte] == kUnkTokenId) {
                unseen[byte] = true;
            }
        }
    }
    for (std::size_t byte = 0; byte < kByteAlphabetSize; ++byte) {
        if (!unseen[byte]) {
            continue;
        }
        byte_to_id_[byte] = static_cast<std::int32_t>(id_to_token_.size());
        id_to_token_.emplace_back(1U, static_cast<char>(static_cast<unsigned char>(byte)));
    }
}

std::vector<std::int32_t> CharTokenizer::encode(std::string_view text,
                                                bool add_bos,
                                                bool add_eos) const {
    std::vector<std::int32_t> ids;
    ids.reserve(text.size() + (add_bos ? 1U : 0U) + (add_eos ? 1U : 0U));
    if (add_bos) {
        ids.push_back(kBosTokenId);
    }
    for (const char ch : text) {
        ids.push_back(byte_to_id_[static_cast<unsigned char>(ch)]);
    }
    if (add_eos) {
        ids.push_back(kEosTokenId);
    }
    return ids;
}

std::string CharTokenizer::decode(std::span<const std::int32_t> ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size());
    for (const std::int32_t id : ids) {
        const std::string_view token = id_to_token(id);
        if (skip_special && is_skipped_special_id(id)) {
            continue;
        }
        out.append(token);
    }
    return out;
}

std::int32_t CharTokenizer::token_to_id(std::string_view token) const noexcept {
    if (const auto reserved = reserved_token_id(token); reserved.has_value()) {
        return *reserved;
    }
    if (token.size() == 1U) {
        return byte_to_id_[static_cast<unsigned char>(token[0])];
    }
    return kUnkTokenId;
}

std::string_view CharTokenizer::id_to_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) {
        throw std::out_of_range("CharTokenizer token ID out of range");
    }
    return id_to_token_[static_cast<std::size_t>(id)];
}

std::size_t CharTokenizer::vocab_size() const noexcept {
    return id_to_token_.size();
}

WordTokenizer::WordTokenizer(std::span<const std::string> corpus,
                             std::size_t min_freq,
                             bool lowercase)
    : lowercase_(lowercase) {
    if (min_freq < 1U) {
        throw std::invalid_argument("WordTokenizer min_freq must be >= 1");
    }
    seed_reserved_tokens(id_to_token_);
    token_to_id_.emplace(std::string(kPadToken), kPadTokenId);
    token_to_id_.emplace(std::string(kBosToken), kBosTokenId);
    token_to_id_.emplace(std::string(kEosToken), kEosTokenId);
    token_to_id_.emplace(std::string(kUnkToken), kUnkTokenId);
    if (!corpus.empty()) {
        fit(corpus, min_freq);
    }
}

void WordTokenizer::fit(std::span<const std::string> corpus, std::size_t min_freq) {
    if (min_freq < 1U) {
        throw std::invalid_argument("WordTokenizer::fit min_freq must be >= 1");
    }

    std::unordered_map<std::string, std::size_t> counts;
    for (const std::string& text : corpus) {
        for_each_ascii_word(text, [&](std::string_view raw) {
            std::string token = normalize_token(raw, lowercase_);
            if (reserved_token_id(token).has_value() || token_to_id_.contains(token)) {
                return;
            }
            ++counts[std::move(token)];
        });
    }

    std::vector<std::pair<std::string, std::size_t>> candidates;
    candidates.reserve(counts.size());
    for (const auto& [token, count] : counts) {
        if (count >= min_freq) {
            candidates.emplace_back(token, count);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.second != rhs.second) {
            return lhs.second > rhs.second;
        }
        return lhs.first < rhs.first;
    });

    const std::size_t max_vocab =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (candidates.size() > max_vocab - id_to_token_.size()) {
        throw std::length_error("WordTokenizer vocabulary size exceeds int32_t range");
    }

    id_to_token_.reserve(id_to_token_.size() + candidates.size());
    for (auto& [token, count] : candidates) {
        static_cast<void>(count);
        const auto next_id = static_cast<std::int32_t>(id_to_token_.size());
        token_to_id_.emplace(token, next_id);
        id_to_token_.push_back(std::move(token));
    }
}

std::vector<std::int32_t> WordTokenizer::encode(std::string_view text,
                                                bool add_bos,
                                                bool add_eos) const {
    std::vector<std::int32_t> ids;
    if (add_bos) {
        ids.push_back(kBosTokenId);
    }
    for_each_ascii_word(text, [&](std::string_view word) { ids.push_back(token_to_id(word)); });
    if (add_eos) {
        ids.push_back(kEosTokenId);
    }
    return ids;
}

std::string WordTokenizer::decode(std::span<const std::int32_t> ids, bool skip_special) const {
    std::string out;
    bool first = true;
    for (const std::int32_t id : ids) {
        const std::string_view token = id_to_token(id);
        if (skip_special && is_skipped_special_id(id)) {
            continue;
        }
        if (!first) {
            out.push_back(' ');
        }
        out.append(token);
        first = false;
    }
    return out;
}

std::int32_t WordTokenizer::token_to_id(std::string_view token) const noexcept {
    if (const auto reserved = reserved_token_id(token); reserved.has_value()) {
        return *reserved;
    }
    try {
        const std::string key = normalize_token(token, lowercase_);
        if (const auto reserved = reserved_token_id(key); reserved.has_value()) {
            return *reserved;
        }
        const auto it = token_to_id_.find(key);
        return (it != token_to_id_.end()) ? it->second : kUnkTokenId;
    } catch (...) {
        return kUnkTokenId;
    }
}

std::string_view WordTokenizer::id_to_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) {
        throw std::out_of_range("WordTokenizer token ID out of range");
    }
    return id_to_token_[static_cast<std::size_t>(id)];
}

std::size_t WordTokenizer::vocab_size() const noexcept {
    return id_to_token_.size();
}

bool WordTokenizer::lowercase() const noexcept {
    return lowercase_;
}

}  // namespace ai
