#include "ai/bpe.hpp"

#include "binary_io.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ai {

namespace {

constexpr std::array<std::uint8_t, 4> kAibpMagic{'A', 'I', 'B', 'P'};
constexpr std::uint32_t kAibpVersion = 1U;
constexpr std::size_t kAibpHeaderSize = 16U;
constexpr std::size_t kAibpTrailerSize = 4U;
constexpr std::size_t kByteAlphabetSize = 256U;
constexpr std::size_t kMaxVocabSize =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
// Bounds reconstructed merge token bytes on load to defeat exponential merge bombs.
constexpr std::size_t kMaxLoadedVocabBytes =
    std::size_t{256} * std::size_t{1024} * std::size_t{1024};
constexpr std::size_t kNoneIndex = std::numeric_limits<std::size_t>::max();

[[nodiscard]] constexpr std::uint64_t pack_pair(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(right));
}

[[nodiscard]] constexpr std::int32_t unpack_left(std::uint64_t key) noexcept {
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(key >> 32U));
}

[[nodiscard]] constexpr std::int32_t unpack_right(std::uint64_t key) noexcept {
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(key & 0xFFFFFFFFULL));
}

void validate_special_tokens(const std::vector<std::string>& specials) {
    if (specials.size() > kMaxVocabSize - kByteAlphabetSize) {
        throw std::invalid_argument(
            "BPETokenizer special token count leaves insufficient capacity for 256 base bytes");
    }
    std::unordered_set<std::string_view> seen;
    seen.reserve(specials.size());
    for (const std::string& token : specials) {
        if (token.empty()) {
            throw std::invalid_argument("BPETokenizer special tokens must be non-empty");
        }
        if (!seen.insert(token).second) {
            throw std::invalid_argument("BPETokenizer special tokens must be unique");
        }
    }
}

void populate_base_vocab(const std::vector<std::string>& specials,
                         std::vector<std::string>& vocab,
                         std::size_t reserve_total) {
    vocab.clear();
    vocab.reserve(reserve_total);
    for (const std::string& token : specials) {
        vocab.push_back(token);
    }
    for (std::size_t byte = 0; byte < kByteAlphabetSize; ++byte) {
        vocab.emplace_back(1U, static_cast<char>(static_cast<std::uint8_t>(byte)));
    }
}

struct EncodeNode {
    std::int32_t token;
    std::size_t prev;
    std::size_t next;
    std::uint64_t version;
    bool alive;
};

struct EncodeHeapEntry {
    std::int32_t rank;
    std::size_t left;
    std::size_t right;
    std::uint64_t left_version;
    std::uint64_t right_version;
};

struct EncodeHeapGreater {
    bool operator()(const EncodeHeapEntry& a, const EncodeHeapEntry& b) const noexcept {
        if (a.rank != b.rank) {
            return a.rank > b.rank;
        }
        return a.left > b.left;
    }
};

}  // namespace

BPETokenizer::BPETokenizer(std::vector<std::string> special_tokens)
    : special_tokens_(std::move(special_tokens)) {
    validate_special_tokens(special_tokens_);
    rebuild_special_lookup();
    populate_base_vocab(special_tokens_, vocab_, special_tokens_.size() + kByteAlphabetSize);
}

BPETokenizer::BPETokenizer(std::vector<std::string> special_tokens,
                           std::vector<std::string> vocab,
                           std::vector<MergePair> merges,
                           std::unordered_map<std::uint64_t, std::int32_t> pair_to_rank)
    : special_tokens_(std::move(special_tokens)),
      vocab_(std::move(vocab)),
      merges_(std::move(merges)),
      pair_to_rank_(std::move(pair_to_rank)) {
    rebuild_special_lookup();
}

void BPETokenizer::rebuild_special_lookup() {
    special_to_id_.clear();
    special_to_id_.reserve(special_tokens_.size());
    for (std::size_t i = 0; i < special_tokens_.size(); ++i) {
        special_to_id_.emplace(special_tokens_[i], static_cast<std::int32_t>(i));
    }
    pad_id_ = special_token_id(kPadToken);
    bos_id_ = special_token_id(kBosToken);
    eos_id_ = special_token_id(kEosToken);
}

void BPETokenizer::train(std::string_view text, std::size_t vocab_size, std::size_t min_frequency) {
    const std::size_t base_size = base_vocab_size();
    if (vocab_size < base_size || vocab_size > kMaxVocabSize) {
        throw std::invalid_argument(
            "BPETokenizer::train requires base_vocab_size() <= vocab_size <= INT32_MAX");
    }
    if (min_frequency == 0U) {
        throw std::invalid_argument("BPETokenizer::train requires min_frequency >= 1");
    }

    const std::size_t max_merges = vocab_size - base_size;
    // Every merge requires at least one pair reaching min_frequency, so (text.size() - 1) must
    // be >= min_frequency and each merge shrinks the sequence by at least ceil(min_frequency / 2).
    const bool can_merge =
        max_merges > 0U && text.size() >= 2U && (text.size() - 1U) >= min_frequency;
    if (!can_merge) {
        std::vector<std::string> new_vocab;
        populate_base_vocab(special_tokens_, new_vocab, base_size);
        vocab_ = std::move(new_vocab);
        merges_.clear();
        pair_to_rank_.clear();
        return;
    }

    const std::size_t min_len_drop = (min_frequency / 2U) + (min_frequency & 1U);
    const std::size_t merge_upper_bound =
        std::min(max_merges, 1U + (text.size() - 1U - min_frequency) / min_len_drop);
    std::vector<std::string> new_vocab;
    populate_base_vocab(special_tokens_, new_vocab, base_size + merge_upper_bound);
    std::vector<MergePair> new_merges;
    new_merges.reserve(merge_upper_bound);
    std::unordered_map<std::uint64_t, std::int32_t> new_pair_to_rank;
    new_pair_to_rank.reserve(merge_upper_bound);

    {
        const std::size_t special_count = special_tokens_.size();
        std::vector<std::int32_t> tokens;
        tokens.reserve(text.size());
        for (const char ch : text) {
            tokens.push_back(static_cast<std::int32_t>(
                special_count + static_cast<std::size_t>(static_cast<std::uint8_t>(ch))));
        }

        std::vector<std::int32_t> next_tokens;
        next_tokens.reserve(tokens.size());
        std::unordered_map<std::uint64_t, std::uint64_t> pair_counts;

        for (std::size_t step = 0; step < max_merges && tokens.size() >= 2U; ++step) {
            pair_counts.clear();
            for (std::size_t i = 0; i + 1U < tokens.size(); ++i) {
                ++pair_counts[pack_pair(tokens[i], tokens[i + 1U])];
            }

            std::uint64_t best_key = 0U;
            std::uint64_t best_count = 0U;
            for (const auto& [key, count] : pair_counts) {
                if (count > best_count || (count == best_count && key < best_key)) {
                    best_key = key;
                    best_count = count;
                }
            }
            if (best_count < static_cast<std::uint64_t>(min_frequency)) {
                break;
            }

            const std::int32_t left_id = unpack_left(best_key);
            const std::int32_t right_id = unpack_right(best_key);
            const auto new_id = static_cast<std::int32_t>(new_vocab.size());
            const auto rank = static_cast<std::int32_t>(new_merges.size());

            const std::string& left_str = new_vocab[static_cast<std::size_t>(left_id)];
            const std::string& right_str = new_vocab[static_cast<std::size_t>(right_id)];
            std::string merged;
            merged.reserve(left_str.size() + right_str.size());
            merged.append(left_str);
            merged.append(right_str);

            new_merges.push_back(MergePair{left_id, right_id});
            new_pair_to_rank.emplace(best_key, rank);
            new_vocab.push_back(std::move(merged));

            next_tokens.clear();
            std::size_t i = 0;
            while (i < tokens.size()) {
                if (i + 1U < tokens.size() && tokens[i] == left_id && tokens[i + 1U] == right_id) {
                    next_tokens.push_back(new_id);
                    i += 2U;
                } else {
                    next_tokens.push_back(tokens[i]);
                    ++i;
                }
            }
            tokens.swap(next_tokens);
        }
    }

    vocab_ = std::move(new_vocab);
    merges_ = std::move(new_merges);
    pair_to_rank_ = std::move(new_pair_to_rank);
}

std::vector<std::int32_t> BPETokenizer::encode(std::string_view text,
                                               bool add_bos,
                                               bool add_eos) const {
    if (add_bos && !bos_id_.has_value()) {
        throw std::invalid_argument(
            "BPETokenizer::encode requested add_bos but <bos> is not configured");
    }
    if (add_eos && !eos_id_.has_value()) {
        throw std::invalid_argument(
            "BPETokenizer::encode requested add_eos but <eos> is not configured");
    }

    const std::size_t special_count = special_tokens_.size();
    const std::size_t extra_tokens =
        static_cast<std::size_t>(add_bos ? 1U : 0U) + static_cast<std::size_t>(add_eos ? 1U : 0U);

    if (text.empty()) {
        std::vector<std::int32_t> out;
        out.reserve(extra_tokens);
        if (add_bos) {
            out.push_back(*bos_id_);
        }
        if (add_eos) {
            out.push_back(*eos_id_);
        }
        return out;
    }

    if (text.size() == 1U || merges_.empty()) {
        std::vector<std::int32_t> out;
        out.reserve(text.size() + extra_tokens);
        if (add_bos) {
            out.push_back(*bos_id_);
        }
        for (const char ch : text) {
            out.push_back(static_cast<std::int32_t>(
                special_count + static_cast<std::size_t>(static_cast<std::uint8_t>(ch))));
        }
        if (add_eos) {
            out.push_back(*eos_id_);
        }
        return out;
    }

    const std::size_t n = text.size();
    std::vector<EncodeNode> nodes;
    nodes.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        nodes.push_back(EncodeNode{
            static_cast<std::int32_t>(special_count +
                                      static_cast<std::size_t>(static_cast<std::uint8_t>(text[i]))),
            i == 0U ? kNoneIndex : i - 1U,
            i + 1U == n ? kNoneIndex : i + 1U,
            0U,
            true});
    }

    std::priority_queue<EncodeHeapEntry, std::vector<EncodeHeapEntry>, EncodeHeapGreater> heap;
    const auto push_if_mergeable = [&](std::size_t left_idx, std::size_t right_idx) {
        if (left_idx == kNoneIndex || right_idx == kNoneIndex) {
            return;
        }
        const auto it =
            pair_to_rank_.find(pack_pair(nodes[left_idx].token, nodes[right_idx].token));
        if (it != pair_to_rank_.end()) {
            heap.push(EncodeHeapEntry{it->second,
                                      left_idx,
                                      right_idx,
                                      nodes[left_idx].version,
                                      nodes[right_idx].version});
        }
    };

    for (std::size_t i = 0; i + 1U < n; ++i) {
        push_if_mergeable(i, i + 1U);
    }

    const std::size_t base_size = base_vocab_size();
    std::size_t alive_count = n;
    while (!heap.empty()) {
        const EncodeHeapEntry entry = heap.top();
        heap.pop();

        EncodeNode& left_node = nodes[entry.left];
        EncodeNode& right_node = nodes[entry.right];
        if (!left_node.alive || !right_node.alive || left_node.next != entry.right ||
            right_node.prev != entry.left || left_node.version != entry.left_version ||
            right_node.version != entry.right_version) {
            continue;
        }

        const std::size_t next_idx = right_node.next;
        left_node.token =
            static_cast<std::int32_t>(base_size + static_cast<std::size_t>(entry.rank));
        ++left_node.version;
        left_node.next = next_idx;
        right_node.alive = false;
        if (next_idx != kNoneIndex) {
            nodes[next_idx].prev = entry.left;
        }
        --alive_count;

        push_if_mergeable(left_node.prev, entry.left);
        push_if_mergeable(entry.left, left_node.next);
    }

    std::vector<std::int32_t> out;
    out.reserve(alive_count + extra_tokens);
    if (add_bos) {
        out.push_back(*bos_id_);
    }
    for (std::size_t cur = 0; cur != kNoneIndex; cur = nodes[cur].next) {
        out.push_back(nodes[cur].token);
    }
    if (add_eos) {
        out.push_back(*eos_id_);
    }
    return out;
}

std::string BPETokenizer::decode(std::span<const std::int32_t> ids, bool skip_special) const {
    const std::size_t special_count = special_tokens_.size();
    const std::size_t total_vocab = vocab_.size();
    std::size_t total_bytes = 0;
    for (const std::int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= total_vocab) {
            throw std::out_of_range("BPETokenizer::decode received out-of-range token ID");
        }
        const auto uid = static_cast<std::size_t>(id);
        if (!skip_special || uid >= special_count) {
            const std::size_t piece_size = vocab_[uid].size();
            if (total_bytes > std::numeric_limits<std::size_t>::max() - piece_size) {
                throw std::length_error("BPETokenizer::decode output size overflows std::size_t");
            }
            total_bytes += piece_size;
        }
    }

    std::string out;
    out.reserve(total_bytes);
    for (const std::int32_t id : ids) {
        const auto uid = static_cast<std::size_t>(id);
        if (skip_special && uid < special_count) {
            continue;
        }
        out.append(vocab_[uid]);
    }
    return out;
}

void BPETokenizer::save(const std::filesystem::path& path) const {
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    if (merges_.size() > kMaxSize / 8U) {
        throw std::runtime_error("BPETokenizer serialized merge table overflows std::size_t");
    }
    std::size_t payload_bytes = merges_.size() * 8U;
    for (const std::string& token : special_tokens_) {
        if (token.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::runtime_error("BPETokenizer special token exceeds AIBP v1 length limit");
        }
        if (token.size() > kMaxSize - 4U || (4U + token.size()) > kMaxSize - payload_bytes) {
            throw std::runtime_error("BPETokenizer serialized payload overflows std::size_t");
        }
        payload_bytes += 4U + token.size();
    }

    std::vector<std::uint8_t> header;
    header.reserve(kAibpHeaderSize);
    header.insert(header.end(), kAibpMagic.begin(), kAibpMagic.end());
    detail::append_u32_le(header, kAibpVersion);
    detail::append_u32_le(header, static_cast<std::uint32_t>(special_tokens_.size()));
    detail::append_u32_le(header, static_cast<std::uint32_t>(merges_.size()));

    std::vector<std::uint8_t> payload;
    payload.reserve(payload_bytes);
    for (const std::string& token : special_tokens_) {
        detail::append_u32_le(payload, static_cast<std::uint32_t>(token.size()));
        for (const char ch : token) {
            payload.push_back(static_cast<std::uint8_t>(ch));
        }
    }
    for (const MergePair& rule : merges_) {
        detail::append_i32_le(payload, rule.left);
        detail::append_i32_le(payload, rule.right);
    }

    std::uint32_t crc = detail::update_crc32(0xFFFFFFFFU, header);
    crc = detail::update_crc32(crc, payload);
    crc = ~crc;

    std::vector<std::uint8_t> trailer;
    trailer.reserve(kAibpTrailerSize);
    detail::append_u32_le(trailer, crc);

    const std::array<std::span<const std::uint8_t>, 3> segments{
        std::span<const std::uint8_t>(header),
        std::span<const std::uint8_t>(payload),
        std::span<const std::uint8_t>(trailer),
    };
    detail::write_atomic_segments(path, segments, "AIBP tokenizer");
}

BPETokenizer BPETokenizer::load(const std::filesystem::path& path) {
    std::ifstream in;
    const std::uint64_t file_size = detail::open_and_measure_file(path, in, "AIBP tokenizer");
    if (file_size < kAibpHeaderSize + kAibpTrailerSize) {
        throw std::runtime_error("AIBP tokenizer file is truncated before header/trailer");
    }

    std::array<std::uint8_t, kAibpHeaderSize> header{};
    in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (!in || static_cast<std::size_t>(in.gcount()) != header.size()) {
        throw std::runtime_error("Failed to read AIBP tokenizer header");
    }

    const std::span<const std::uint8_t> header_span(header);
    for (std::size_t i = 0; i < kAibpMagic.size(); ++i) {
        if (header[i] != kAibpMagic[i]) {
            throw std::runtime_error("Invalid AIBP tokenizer magic");
        }
    }
    const std::uint32_t version = detail::read_u32_le(header_span, 4U);
    if (version != kAibpVersion) {
        throw std::runtime_error("Unsupported AIBP tokenizer version");
    }
    const std::uint32_t special_count = detail::read_u32_le(header_span, 8U);
    const std::uint32_t merge_count = detail::read_u32_le(header_span, 12U);

    if (static_cast<std::size_t>(special_count) > kMaxVocabSize - kByteAlphabetSize) {
        throw std::runtime_error("AIBP special_count exceeds INT32_MAX capacity");
    }
    if (static_cast<std::size_t>(merge_count) >
        kMaxVocabSize - kByteAlphabetSize - static_cast<std::size_t>(special_count)) {
        throw std::runtime_error("AIBP vocab size exceeds INT32_MAX capacity");
    }

    const std::uint64_t payload_size = file_size - kAibpHeaderSize - kAibpTrailerSize;
    const std::uint64_t min_special_bytes = static_cast<std::uint64_t>(special_count) * 4ULL;
    const std::uint64_t merge_bytes = static_cast<std::uint64_t>(merge_count) * 8ULL;
    if (min_special_bytes > payload_size || merge_bytes > payload_size - min_special_bytes) {
        throw std::runtime_error("AIBP header counts exceed file payload size");
    }
    if (payload_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
        payload_size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("AIBP payload size exceeds host addressable memory");
    }

    std::vector<std::uint8_t> payload(static_cast<std::size_t>(payload_size));
    if (!payload.empty()) {
        in.read(reinterpret_cast<char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
        if (!in || static_cast<std::size_t>(in.gcount()) != payload.size()) {
            throw std::runtime_error("Failed to read AIBP tokenizer payload");
        }
    }

    std::array<std::uint8_t, kAibpTrailerSize> trailer{};
    in.read(reinterpret_cast<char*>(trailer.data()), static_cast<std::streamsize>(trailer.size()));
    if (!in || static_cast<std::size_t>(in.gcount()) != trailer.size()) {
        throw std::runtime_error("Failed to read AIBP tokenizer CRC32 trailer");
    }

    std::uint32_t expected_crc = detail::update_crc32(0xFFFFFFFFU, header_span);
    expected_crc = detail::update_crc32(expected_crc, payload);
    expected_crc = ~expected_crc;
    if (detail::read_u32_le(trailer, 0U) != expected_crc) {
        throw std::runtime_error("AIBP tokenizer CRC32 checksum mismatch");
    }

    const std::span<const std::uint8_t> payload_span(payload);
    const std::size_t merge_bytes_sz = static_cast<std::size_t>(merge_bytes);
    std::size_t pos = 0;

    std::vector<std::string> specials;
    specials.reserve(special_count);
    std::unordered_set<std::string_view> seen_specials;
    seen_specials.reserve(special_count);
    std::size_t total_vocab_bytes = kByteAlphabetSize;

    for (std::uint32_t i = 0; i < special_count; ++i) {
        const std::size_t remaining = payload.size() - pos;
        if (remaining < 4U || remaining - 4U < merge_bytes_sz) {
            throw std::runtime_error("AIBP special token entry truncated");
        }
        const std::uint32_t len = detail::read_u32_le(payload_span, pos);
        pos += 4U;
        if (len == 0U) {
            throw std::runtime_error("AIBP special token must not be empty");
        }
        if (static_cast<std::size_t>(len) > payload.size() - pos - merge_bytes_sz) {
            throw std::runtime_error("AIBP special token length exceeds payload bounds");
        }
        const std::string_view token_view(reinterpret_cast<const char*>(payload.data() + pos), len);
        if (!seen_specials.insert(token_view).second) {
            throw std::runtime_error("AIBP duplicate special token");
        }
        if (token_view.size() > kMaxLoadedVocabBytes - total_vocab_bytes) {
            throw std::runtime_error("AIBP vocabulary exceeds maximum allowed byte size");
        }
        total_vocab_bytes += token_view.size();
        specials.emplace_back(token_view);
        pos += len;
    }

    if (payload.size() - pos != merge_bytes_sz) {
        throw std::runtime_error("AIBP payload size mismatch");
    }

    const std::size_t special_count_sz = static_cast<std::size_t>(special_count);
    const std::size_t merge_count_sz = static_cast<std::size_t>(merge_count);
    std::vector<std::string> vocab;
    populate_base_vocab(specials, vocab, special_count_sz + kByteAlphabetSize + merge_count_sz);

    std::vector<MergePair> merges;
    merges.reserve(merge_count_sz);
    std::unordered_map<std::uint64_t, std::int32_t> pair_to_rank;
    pair_to_rank.reserve(merge_count_sz);

    const auto min_operand = static_cast<std::int32_t>(special_count_sz);
    for (std::size_t r = 0; r < merge_count_sz; ++r) {
        const std::int32_t left = detail::read_i32_le(payload_span, pos);
        const std::int32_t right = detail::read_i32_le(payload_span, pos + 4U);
        pos += 8U;

        const auto max_operand_excl =
            static_cast<std::int32_t>(special_count_sz + kByteAlphabetSize + r);
        if (left < min_operand || left >= max_operand_excl || right < min_operand ||
            right >= max_operand_excl) {
            throw std::runtime_error("AIBP merge operand out of range");
        }

        const std::uint64_t key = pack_pair(left, right);
        if (!pair_to_rank.emplace(key, static_cast<std::int32_t>(r)).second) {
            throw std::runtime_error("AIBP duplicate merge pair");
        }

        const std::string& left_str = vocab[static_cast<std::size_t>(left)];
        const std::string& right_str = vocab[static_cast<std::size_t>(right)];
        if (left_str.size() > kMaxLoadedVocabBytes - total_vocab_bytes ||
            right_str.size() > kMaxLoadedVocabBytes - total_vocab_bytes - left_str.size()) {
            throw std::runtime_error("AIBP reconstructed vocabulary exceeds maximum byte size");
        }
        total_vocab_bytes += left_str.size() + right_str.size();

        std::string merged;
        merged.reserve(left_str.size() + right_str.size());
        merged.append(left_str);
        merged.append(right_str);
        vocab.push_back(std::move(merged));
        merges.push_back(MergePair{left, right});
    }

    return BPETokenizer(
        std::move(specials), std::move(vocab), std::move(merges), std::move(pair_to_rank));
}

std::size_t BPETokenizer::vocab_size() const noexcept {
    return vocab_.size();
}

std::size_t BPETokenizer::base_vocab_size() const noexcept {
    return special_tokens_.size() + kByteAlphabetSize;
}

std::size_t BPETokenizer::num_merges() const noexcept {
    return merges_.size();
}

const std::vector<std::string>& BPETokenizer::special_tokens() const noexcept {
    return special_tokens_;
}

std::optional<std::int32_t> BPETokenizer::pad_id() const noexcept {
    return pad_id_;
}

std::optional<std::int32_t> BPETokenizer::bos_id() const noexcept {
    return bos_id_;
}

std::optional<std::int32_t> BPETokenizer::eos_id() const noexcept {
    return eos_id_;
}

std::optional<std::int32_t> BPETokenizer::special_token_id(std::string_view token) const noexcept {
    const auto it = special_to_id_.find(token);
    if (it == special_to_id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string_view BPETokenizer::id_to_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= vocab_.size()) {
        throw std::out_of_range("BPETokenizer::id_to_token received out-of-range token ID");
    }
    return vocab_[static_cast<std::size_t>(id)];
}

}  // namespace ai
