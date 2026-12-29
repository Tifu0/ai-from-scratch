#include "ai/bpe.hpp"

#include "ai/tokenizer.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

static_assert(std::is_copy_constructible_v<ai::BPETokenizer>);
static_assert(std::is_copy_assignable_v<ai::BPETokenizer>);
static_assert(std::is_move_constructible_v<ai::BPETokenizer>);
static_assert(std::is_move_assignable_v<ai::BPETokenizer>);

// AIBP v1 wire format (little-endian):
//   Header (16 bytes): magic "AIBP" (4), version=1 (u32), special_count (u32), merge_count (u32)
//   Payload:
//     special_count x [byte_len (u32), raw bytes (byte_len)]
//     merge_count   x [left_id (i32), right_id (i32)]
//   Trailer (4 bytes): IEEE 802.3 CRC32 over header + payload
constexpr std::uint32_t kAibpVersion = 1U;
constexpr std::size_t kByteAlphabetSize = 256U;
constexpr std::uint32_t kMaxInt32AsU32 =
    static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());

[[nodiscard]] std::uint32_t compute_crc32(const std::vector<std::uint8_t>& bytes,
                                          std::size_t length) noexcept {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < length; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

void append_i32_le(std::vector<std::uint8_t>& out, std::int32_t value) {
    append_u32_le(out, static_cast<std::uint32_t>(value));
}

void append_str(std::vector<std::uint8_t>& out, std::string_view str) {
    append_u32_le(out, static_cast<std::uint32_t>(str.size()));
    for (const char ch : str) {
        out.push_back(static_cast<std::uint8_t>(ch));
    }
}

[[nodiscard]] std::vector<std::uint8_t> build_aibp_frame(std::string_view magic,
                                                         std::uint32_t version,
                                                         std::uint32_t special_count,
                                                         std::uint32_t merge_count,
                                                         const std::vector<std::uint8_t>& payload,
                                                         bool append_valid_crc = true) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(16U + payload.size() + 4U);
    for (std::size_t i = 0; i < 4U; ++i) {
        bytes.push_back(static_cast<std::uint8_t>(magic[i]));
    }
    append_u32_le(bytes, version);
    append_u32_le(bytes, special_count);
    append_u32_le(bytes, merge_count);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    if (append_valid_crc) {
        append_u32_le(bytes, compute_crc32(bytes, bytes.size()));
    }
    return bytes;
}

[[nodiscard]] std::vector<std::uint8_t> read_file_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    AI_CHECK_MSG(in.is_open(), "failed to open test file for reading");
    const std::streamsize sz = in.tellg();
    AI_CHECK_MSG(sz >= 0, "tellg failed");
    std::vector<std::uint8_t> data(static_cast<std::size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!data.empty()) {
        in.read(reinterpret_cast<char*>(data.data()), sz);
        AI_CHECK_MSG(static_cast<bool>(in), "failed to read test file bytes");
    }
    return data;
}

void write_file_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    AI_CHECK_MSG(out.is_open(), "failed to open test file for writing");
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        AI_CHECK_MSG(static_cast<bool>(out), "failed to write test file bytes");
    }
}

[[nodiscard]] std::int32_t byte_id(std::size_t special_count, char ch) noexcept {
    return static_cast<std::int32_t>(special_count +
                                     static_cast<std::size_t>(static_cast<std::uint8_t>(ch)));
}

struct MergePair {
    std::int32_t left;
    std::int32_t right;
};

[[nodiscard]] std::vector<std::int32_t> reference_rank_encode(
    std::string_view text, std::size_t special_count, const std::vector<MergePair>& merges) {
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (const char ch : text) {
        ids.push_back(byte_id(special_count, ch));
    }
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const MergePair rule = merges[rank];
        const std::int32_t merged_id =
            static_cast<std::int32_t>(special_count + kByteAlphabetSize + rank);
        std::vector<std::int32_t> next;
        next.reserve(ids.size());
        std::size_t i = 0;
        while (i < ids.size()) {
            if (i + 1U < ids.size() && ids[i] == rule.left && ids[i + 1U] == rule.right) {
                next.push_back(merged_id);
                i += 2U;
            } else {
                next.push_back(ids[i]);
                ++i;
            }
        }
        ids = std::move(next);
    }
    return ids;
}

void append_repeated_isolated_pair(std::string& out,
                                   std::string_view chunk,
                                   std::size_t count,
                                   std::uint8_t& next_sep) {
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(static_cast<char>(next_sep));
        ++next_sep;
        out.append(chunk);
        out.push_back(static_cast<char>(next_sep));
        ++next_sep;
    }
}

void assert_round_trip(const ai::BPETokenizer& tok,
                       std::string_view text,
                       bool has_bos_and_eos,
                       const char* label) {
    const auto ids_plain = tok.encode(text, false, false);
    AI_CHECK_MSG(tok.decode(ids_plain, true) == text, label);
    AI_CHECK_MSG(tok.decode(ids_plain, false) == text, label);

    if (has_bos_and_eos) {
        const auto ids_wrapped = tok.encode(text, true, true);
        AI_CHECK_MSG(ids_wrapped.size() == ids_plain.size() + 2U, label);
        const auto bos_id = tok.bos_id();
        const auto eos_id = tok.eos_id();
        AI_CHECK_MSG(bos_id.has_value() && eos_id.has_value(), label);
        if (bos_id.has_value()) {
            AI_CHECK_MSG(ids_wrapped.front() == *bos_id, label);
        }
        if (eos_id.has_value()) {
            AI_CHECK_MSG(ids_wrapped.back() == *eos_id, label);
        }
        AI_CHECK_MSG(tok.decode(ids_wrapped, true) == text, label);
        std::string expected_full;
        expected_full.append(ai::kBosToken);
        expected_full.append(text);
        expected_full.append(ai::kEosToken);
        AI_CHECK_MSG(tok.decode(ids_wrapped, false) == expected_full, label);
    }
}

void assert_tokenizers_equivalent(const ai::BPETokenizer& a,
                                  const ai::BPETokenizer& b,
                                  const char* label) {
    AI_CHECK_MSG(a.vocab_size() == b.vocab_size(), label);
    AI_CHECK_MSG(a.base_vocab_size() == b.base_vocab_size(), label);
    AI_CHECK_MSG(a.num_merges() == b.num_merges(), label);
    AI_CHECK_MSG(a.special_tokens() == b.special_tokens(), label);
    AI_CHECK_MSG(a.pad_id() == b.pad_id(), label);
    AI_CHECK_MSG(a.bos_id() == b.bos_id(), label);
    AI_CHECK_MSG(a.eos_id() == b.eos_id(), label);

    for (std::size_t i = 0; i < a.vocab_size(); ++i) {
        const auto id = static_cast<std::int32_t>(i);
        AI_CHECK_MSG(a.id_to_token(id) == b.id_to_token(id), label);
    }

    const std::string nul_text("a\0b\0\0c", 6U);
    std::string all_bytes;
    all_bytes.reserve(kByteAlphabetSize);
    for (std::size_t byte = 0; byte < kByteAlphabetSize; ++byte) {
        all_bytes.push_back(static_cast<char>(static_cast<std::uint8_t>(byte)));
    }
    const std::array<std::string_view, 8> probes{
        "",
        "abababab",
        "aaa aaaa aaaaa",
        "El ni\xC3\xB1o comi\xC3\xB3 jalapeno\xCC\x83s en Espa\xC3\xB1"
        "a \xE2\x80\x94 \xC2\xBF"
        "c\xC3\xB3mo?",
        "emoji \xF0\x9F\x8C\x8D\xF0\x9F\x9A\x80\xF0\x9F\x8E\x89",
        "<pad><bos><eos><unk>",
        nul_text,
        all_bytes,
    };
    const bool has_bos = a.bos_id().has_value();
    const bool has_eos = a.eos_id().has_value();
    for (const std::string_view probe : probes) {
        const auto ea = a.encode(probe, false, false);
        const auto eb = b.encode(probe, false, false);
        AI_CHECK_MSG(ea == eb, label);
        AI_CHECK_MSG(a.decode(ea, true) == b.decode(eb, true), label);
        AI_CHECK_MSG(a.decode(ea, false) == b.decode(eb, false), label);
        if (has_bos && has_eos) {
            const auto wa = a.encode(probe, true, true);
            const auto wb = b.encode(probe, true, true);
            AI_CHECK_MSG(wa == wb, label);
            AI_CHECK_MSG(a.decode(wa, true) == b.decode(wb, true), label);
            AI_CHECK_MSG(a.decode(wa, false) == b.decode(wb, false), label);
        }
    }
}

void test_special_token_layout_and_getters() {
    const ai::BPETokenizer default_tok;
    static_assert(noexcept(default_tok.vocab_size()));
    static_assert(noexcept(default_tok.base_vocab_size()));
    static_assert(noexcept(default_tok.num_merges()));
    static_assert(noexcept(default_tok.special_tokens()));
    static_assert(noexcept(default_tok.pad_id()));
    static_assert(noexcept(default_tok.bos_id()));
    static_assert(noexcept(default_tok.eos_id()));
    static_assert(noexcept(default_tok.special_token_id("<pad>")));

    AI_CHECK(
        default_tok.special_tokens() ==
        (std::vector<std::string>{
            std::string(ai::kPadToken), std::string(ai::kBosToken), std::string(ai::kEosToken)}));
    AI_CHECK(default_tok.pad_id() == std::optional<std::int32_t>{ai::kPadTokenId});
    AI_CHECK(default_tok.bos_id() == std::optional<std::int32_t>{ai::kBosTokenId});
    AI_CHECK(default_tok.eos_id() == std::optional<std::int32_t>{ai::kEosTokenId});
    AI_CHECK(default_tok.base_vocab_size() == 259U);
    AI_CHECK(default_tok.vocab_size() == 259U);
    AI_CHECK(default_tok.num_merges() == 0U);
    AI_CHECK(default_tok.special_token_id("<pad>") == std::optional<std::int32_t>{0});
    AI_CHECK(default_tok.special_token_id("<bos>") == std::optional<std::int32_t>{1});
    AI_CHECK(default_tok.special_token_id("<eos>") == std::optional<std::int32_t>{2});
    AI_CHECK(!default_tok.special_token_id("<unk>").has_value());
    AI_CHECK(!default_tok.special_token_id("a").has_value());

    AI_CHECK(default_tok.id_to_token(0) == "<pad>");
    AI_CHECK(default_tok.id_to_token(1) == "<bos>");
    AI_CHECK(default_tok.id_to_token(2) == "<eos>");
    const std::string_view zero_byte = default_tok.id_to_token(3);
    AI_CHECK(zero_byte.size() == 1U && static_cast<std::uint8_t>(zero_byte[0]) == 0x00U);
    const std::string_view byte_a = default_tok.id_to_token(byte_id(3U, 'A'));
    AI_CHECK(byte_a == "A");
    const std::string_view last_byte = default_tok.id_to_token(258);
    AI_CHECK(last_byte.size() == 1U && static_cast<std::uint8_t>(last_byte[0]) == 0xFFU);

    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(default_tok.id_to_token(-1)); }, "negative id_to_token must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(default_tok.id_to_token(259)); },
        "out-of-range id_to_token must throw");

    // Empty special token list.
    const ai::BPETokenizer no_specials({});
    AI_CHECK(no_specials.special_tokens().empty());
    AI_CHECK(no_specials.base_vocab_size() == 256U);
    AI_CHECK(no_specials.vocab_size() == 256U);
    AI_CHECK(!no_specials.pad_id().has_value());
    AI_CHECK(!no_specials.bos_id().has_value());
    AI_CHECK(!no_specials.eos_id().has_value());
    AI_CHECK(!no_specials.special_token_id("<pad>").has_value());
    AI_CHECK(!no_specials.special_token_id("<bos>").has_value());
    AI_CHECK(!no_specials.special_token_id("<eos>").has_value());
    const std::string_view raw_zero = no_specials.id_to_token(0);
    AI_CHECK(raw_zero.size() == 1U && static_cast<std::uint8_t>(raw_zero[0]) == 0x00U);
    const std::string_view raw_ff = no_specials.id_to_token(255);
    AI_CHECK(raw_ff.size() == 1U && static_cast<std::uint8_t>(raw_ff[0]) == 0xFFU);

    // Custom reordered special tokens omitting <bos>.
    const ai::BPETokenizer custom({"<sep>", "<eos>", "<pad>"});
    AI_CHECK(custom.base_vocab_size() == 259U);
    AI_CHECK(custom.special_token_id("<sep>") == std::optional<std::int32_t>{0});
    AI_CHECK(custom.eos_id() == std::optional<std::int32_t>{1});
    AI_CHECK(custom.pad_id() == std::optional<std::int32_t>{2});
    AI_CHECK(!custom.bos_id().has_value());
    AI_CHECK(custom.encode("hi", false, true) ==
             (std::vector<std::int32_t>{byte_id(3U, 'h'), byte_id(3U, 'i'), 1}));
    const std::vector<std::int32_t> custom_ids{0, byte_id(3U, 'x'), 1, 2};
    AI_CHECK(custom.decode(custom_ids, true) == "x");
    AI_CHECK(custom.decode(custom_ids, false) == "<sep>x<eos><pad>");

    // Missing <bos> / <eos> rejection in encode.
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(no_specials.encode("hi", true, false)); },
        "add_bos without <bos> must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(no_specials.encode("hi", false, true)); },
        "add_eos without <eos> must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(no_specials.encode("", true, true)); },
        "add_bos/add_eos on empty text without tokens must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(custom.encode("hi", true, false)); },
        "add_bos without <bos> in custom specials must throw");

    // Constructor rejects empty and duplicate special tokens.
    ai::test::expect_throws<std::invalid_argument>([] { ai::BPETokenizer bad({""}); },
                                                   "empty special token literal must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::BPETokenizer bad({"<pad>", ""}); },
                                                   "empty special token in list must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::BPETokenizer bad({"<pad>", "<pad>"}); },
                                                   "duplicate special tokens must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::BPETokenizer bad({"<a>", "<b>", "<a>"}); },
        "non-adjacent duplicate special tokens must throw");
}

void test_training_merges_tie_breaking_and_retraining() {
    // Repeated corpus deterministic merges.
    ai::BPETokenizer tok;
    tok.train("ababab", 260U, 2U);
    AI_CHECK(tok.num_merges() == 1U);
    AI_CHECK(tok.vocab_size() == 260U);
    AI_CHECK(tok.id_to_token(259) == "ab");
    AI_CHECK(tok.encode("ababab") == (std::vector<std::int32_t>{259, 259, 259}));

    // Requesting two merges yields (a,b)->259 then (259,259)->260.
    tok.train("ababab", 261U, 2U);
    AI_CHECK(tok.num_merges() == 2U);
    AI_CHECK(tok.vocab_size() == 261U);
    AI_CHECK(tok.id_to_token(259) == "ab");
    AI_CHECK(tok.id_to_token(260) == "abab");
    AI_CHECK(tok.encode("ababab") == (std::vector<std::int32_t>{260, 259}));

    // Early stop when remaining pairs fall below min_frequency.
    tok.train("ababab", 270U, 2U);
    AI_CHECK(tok.num_merges() == 2U);
    AI_CHECK(tok.vocab_size() == 261U);

    // min_frequency enforcement.
    tok.train("ababab", 270U, 3U);
    AI_CHECK(tok.num_merges() == 1U);
    AI_CHECK(tok.id_to_token(259) == "ab");

    tok.train("ababab", 270U, 4U);
    AI_CHECK(tok.num_merges() == 0U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size());

    tok.train("ab", 260U, 1U);
    AI_CHECK(tok.num_merges() == 1U);
    AI_CHECK(tok.id_to_token(259) == "ab");

    // Lexicographic (left_id, right_id) tie-breaking regardless of appearance order.
    // Unique separator bytes eliminate any unintended cross-boundary pairs.
    std::uint8_t sep = 0x80U;
    std::string tie_ab_first_corpus;
    append_repeated_isolated_pair(tie_ab_first_corpus, "ab", 2U, sep);
    append_repeated_isolated_pair(tie_ab_first_corpus, "cd", 2U, sep);
    std::string tie_cd_first_corpus;
    append_repeated_isolated_pair(tie_cd_first_corpus, "cd", 2U, sep);
    append_repeated_isolated_pair(tie_cd_first_corpus, "ab", 2U, sep);
    ai::BPETokenizer tie_ab_first;
    tie_ab_first.train(tie_ab_first_corpus, 260U, 2U);
    ai::BPETokenizer tie_cd_first;
    tie_cd_first.train(tie_cd_first_corpus, 260U, 2U);
    AI_CHECK(tie_ab_first.id_to_token(259) == "ab");
    AI_CHECK(tie_cd_first.id_to_token(259) == "ab");

    // Equal left_id, smaller right_id wins even when appearing second.
    std::string tie_right_corpus;
    append_repeated_isolated_pair(tie_right_corpus, "ad", 2U, sep);
    append_repeated_isolated_pair(tie_right_corpus, "ac", 2U, sep);
    ai::BPETokenizer tie_right;
    tie_right.train(tie_right_corpus, 260U, 2U);
    AI_CHECK(tie_right.id_to_token(259) == "ac");

    // Smaller left_id with larger right_id beats larger left_id with smaller right_id.
    std::string tie_left_corpus;
    append_repeated_isolated_pair(tie_left_corpus, "ba", 2U, sep);
    append_repeated_isolated_pair(tie_left_corpus, "ac", 2U, sep);
    ai::BPETokenizer tie_left;
    tie_left.train(tie_left_corpus, 260U, 2U);
    AI_CHECK(tie_left.id_to_token(259) == "ac");

    // Early stop on empty, 1-byte, and low-frequency texts.
    tok.train("", 300U, 2U);
    AI_CHECK(tok.num_merges() == 0U);
    tok.train("x", 300U, 1U);
    AI_CHECK(tok.num_merges() == 0U);
    tok.train("abcdefgh", 300U, 2U);
    AI_CHECK(tok.num_merges() == 0U);

    // Huge vocab_size with empty/short corpora must not reserve O(vocab_size) or throw bad_alloc.
    const auto huge_vocab = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    tok.train("", huge_vocab, 2U);
    AI_CHECK(tok.num_merges() == 0U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size());
    tok.train("x", huge_vocab, 1U);
    AI_CHECK(tok.num_merges() == 0U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size());
    tok.train("ab", huge_vocab, 2U);
    AI_CHECK(tok.num_merges() == 0U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size());
    tok.train("abc", huge_vocab, 1U);
    AI_CHECK(tok.num_merges() == 2U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size() + 2U);

    // Regression (M6): retraining from non-zero merges with 100'000'000 vocab_size on empty and
    // 1-byte corpora resets cleanly to the exact base vocabulary without std::bad_alloc.
    constexpr std::size_t kLargeVocab = 100'000'000U;
    tok.train("ababab", 260U, 2U);
    AI_CHECK(tok.num_merges() == 1U);
    tok.train("", kLargeVocab, 2U);
    AI_CHECK(tok.num_merges() == 0U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size());
    tok.train("ababab", 260U, 2U);
    AI_CHECK(tok.num_merges() == 1U);
    tok.train("z", kLargeVocab, 1U);
    AI_CHECK(tok.num_merges() == 0U);
    AI_CHECK(tok.vocab_size() == tok.base_vocab_size());

    // Idempotent retraining resets prior merges while keeping custom special tokens fixed.
    ai::BPETokenizer retrain({"<pad>", "<eos>"});
    retrain.train("ababab", 259U, 2U);
    AI_CHECK(retrain.num_merges() == 1U);
    AI_CHECK(retrain.id_to_token(258) == "ab");

    retrain.train("xyzxyz", 259U, 2U);
    ai::BPETokenizer fresh({"<pad>", "<eos>"});
    fresh.train("xyzxyz", 259U, 2U);
    assert_tokenizers_equivalent(retrain, fresh, "retraining must match fresh tokenizer");
    AI_CHECK(retrain.id_to_token(258) != "ab");

    retrain.train("xyzxyz", retrain.base_vocab_size(), 2U);
    AI_CHECK(retrain.num_merges() == 0U);
    AI_CHECK(retrain.vocab_size() == retrain.base_vocab_size());

    // Invalid training parameters leave previous state untouched.
    retrain.train("ababab", 259U, 2U);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { retrain.train("ababab", retrain.base_vocab_size() - 1U, 2U); },
        "vocab_size < base_vocab_size must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { retrain.train("ababab", 0U, 2U); },
                                                   "vocab_size == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { retrain.train("ababab", 259U, 0U); },
                                                   "min_frequency == 0 must throw");
    if constexpr (sizeof(std::size_t) > sizeof(std::int32_t)) {
        const std::size_t too_large =
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U;
        ai::test::expect_throws<std::invalid_argument>(
            [&] { retrain.train("ababab", too_large, 2U); }, "vocab_size > INT32_MAX must throw");
    }
    AI_CHECK(retrain.num_merges() == 1U);
    AI_CHECK(retrain.id_to_token(258) == "ab");
}

void test_encode_decode_contracts_and_rank_order() {
    ai::BPETokenizer tok;
    tok.train("<eos><eos><eos>", 264U, 2U);

    // Literal special token substrings are encoded strictly as raw bytes, never as IDs 0..2.
    const std::vector<std::int32_t> lit_eos = tok.encode("<eos>", false, false);
    AI_CHECK(!lit_eos.empty());
    for (const std::int32_t id : lit_eos) {
        AI_CHECK(id >= 3);
    }
    AI_CHECK(tok.decode(lit_eos, true) == "<eos>");
    AI_CHECK(tok.decode(lit_eos, false) == "<eos>");

    const std::vector<std::int32_t> lit_eos_wrapped = tok.encode("<eos>", true, true);
    AI_CHECK(lit_eos_wrapped.front() == 1);
    AI_CHECK(lit_eos_wrapped.back() == 2);
    for (std::size_t i = 1; i + 1U < lit_eos_wrapped.size(); ++i) {
        AI_CHECK(lit_eos_wrapped[i] >= 3);
    }
    AI_CHECK(tok.decode(lit_eos_wrapped, true) == "<eos>");
    AI_CHECK(tok.decode(lit_eos_wrapped, false) == "<bos><eos><eos>");

    // Empty input handling.
    AI_CHECK(tok.encode("", false, false).empty());
    AI_CHECK(tok.encode("", true, false) == (std::vector<std::int32_t>{1}));
    AI_CHECK(tok.encode("", false, true) == (std::vector<std::int32_t>{2}));
    AI_CHECK(tok.encode("", true, true) == (std::vector<std::int32_t>{1, 2}));
    AI_CHECK(tok.decode({}).empty());

    // decode() bounds checks.
    const std::int32_t oob_id = static_cast<std::int32_t>(tok.vocab_size());
    const std::vector<std::int32_t> neg_ids{3, -1};
    const std::vector<std::int32_t> min_ids{std::numeric_limits<std::int32_t>::min()};
    const std::vector<std::int32_t> eq_ids{oob_id};
    const std::vector<std::int32_t> max_ids{std::numeric_limits<std::int32_t>::max()};
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(tok.decode(neg_ids, true)); }, "negative ID in decode must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(tok.decode(min_ids, false)); }, "INT32_MIN in decode must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(tok.decode(eq_ids, true)); },
                                               "ID == vocab_size in decode must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(tok.decode(max_ids, false)); }, "INT32_MAX in decode must throw");

    // Overlapping "aaa" / "aaaa" / "aaaaa" left-to-right non-overlapping replacement.
    std::string aaa_corpus;
    std::uint8_t sep = 0x80U;
    append_repeated_isolated_pair(aaa_corpus, "aa", 4U, sep);
    ai::BPETokenizer aaa_tok;
    aaa_tok.train(aaa_corpus, 260U, 2U);
    AI_CHECK(aaa_tok.num_merges() == 1U);
    AI_CHECK(aaa_tok.id_to_token(259) == "aa");
    const std::int32_t a_id = byte_id(3U, 'a');
    AI_CHECK(aaa_tok.encode("aaa") == (std::vector<std::int32_t>{259, a_id}));
    AI_CHECK(aaa_tok.encode("aaaa") == (std::vector<std::int32_t>{259, 259}));
    AI_CHECK(aaa_tok.encode("aaaaa") == (std::vector<std::int32_t>{259, 259, a_id}));

    // Rank-order equivalence against naive rank-by-rank left-to-right encoder.
    // Unique separator bytes prevent any unintended cross-boundary merges.
    // Counts: (a,a)=6, (c,d)=1+4=5, (b,c)=4 -> (b,260)=4, (a,b)=3, (d,a)=2.
    std::string rank_corpus;
    sep = 0x80U;
    append_repeated_isolated_pair(rank_corpus, "aa", 6U, sep);   // rank 0: (a,a) -> 259
    append_repeated_isolated_pair(rank_corpus, "cd", 1U, sep);   // rank 1: (c,d) -> 260 (5 total)
    append_repeated_isolated_pair(rank_corpus, "bcd", 4U, sep);  // rank 2: (b,260) -> 261 (4 total)
    append_repeated_isolated_pair(rank_corpus, "ab", 3U, sep);   // rank 3: (a,b) -> 262
    append_repeated_isolated_pair(rank_corpus, "da", 2U, sep);   // rank 4: (d,a) -> 263

    const std::vector<MergePair> expected_merges{
        {byte_id(3U, 'a'), byte_id(3U, 'a')},
        {byte_id(3U, 'c'), byte_id(3U, 'd')},
        {byte_id(3U, 'b'), 260},
        {byte_id(3U, 'a'), byte_id(3U, 'b')},
        {byte_id(3U, 'd'), byte_id(3U, 'a')},
    };
    ai::BPETokenizer rank_tok;
    rank_tok.train(rank_corpus, 259U + expected_merges.size(), 2U);
    AI_CHECK(rank_tok.num_merges() == expected_merges.size());
    AI_CHECK(rank_tok.id_to_token(259) == "aa");
    AI_CHECK(rank_tok.id_to_token(260) == "cd");
    AI_CHECK(rank_tok.id_to_token(261) == "bcd");
    AI_CHECK(rank_tok.id_to_token(262) == "ab");
    AI_CHECK(rank_tok.id_to_token(263) == "da");

    // Direct check where greedy left-to-right (ab) would disagree with rank order (cd -> bcd).
    AI_CHECK(rank_tok.encode("abcd") == (std::vector<std::int32_t>{a_id, 261}));
    AI_CHECK(rank_tok.encode("bcda") == (std::vector<std::int32_t>{261, a_id}));
    AI_CHECK(rank_tok.encode("aaab") == (std::vector<std::int32_t>{259, 262}));
    AI_CHECK(rank_tok.encode("aaabcdab") == (std::vector<std::int32_t>{259, a_id, 261, 262}));

    // Seeded fuzz against exact reference rank-by-rank left-to-right encoder.
    std::mt19937 rng(20260501U);
    const std::string_view alphabet = "abcde";
    std::uniform_int_distribution<std::size_t> len_dist(0U, 48U);
    std::uniform_int_distribution<std::size_t> char_dist(0U, alphabet.size() - 1U);
    for (int trial = 0; trial < 200; ++trial) {
        const std::size_t len = len_dist(rng);
        std::string sample;
        sample.reserve(len);
        for (std::size_t i = 0; i < len; ++i) {
            sample.push_back(alphabet[char_dist(rng)]);
        }
        const auto actual = rank_tok.encode(sample, false, false);
        const auto expected = reference_rank_encode(sample, 3U, expected_merges);
        AI_CHECK_MSG(actual == expected, "rank-ordered encode diverged from reference");
        AI_CHECK_MSG(rank_tok.decode(actual, true) == sample, "decode mismatch on fuzz input");
    }

    // Copy / move value semantics preserve encoding behavior independently.
    ai::BPETokenizer copy_tok(rank_tok);
    assert_tokenizers_equivalent(rank_tok, copy_tok, "copy-constructed tokenizer mismatch");
    ai::BPETokenizer moved_tok(std::move(copy_tok));
    assert_tokenizers_equivalent(rank_tok, moved_tok, "move-constructed tokenizer mismatch");
    ai::BPETokenizer assigned_tok;
    assigned_tok = rank_tok;
    assert_tokenizers_equivalent(rank_tok, assigned_tok, "copy-assigned tokenizer mismatch");
}

void test_round_trip_properties() {
    const std::string nul_seq("a\0b\0\0c\0", 7U);
    std::string all_bytes_asc;
    std::string all_bytes_desc;
    all_bytes_asc.reserve(kByteAlphabetSize);
    all_bytes_desc.reserve(kByteAlphabetSize);
    for (std::size_t i = 0; i < kByteAlphabetSize; ++i) {
        all_bytes_asc.push_back(static_cast<char>(static_cast<std::uint8_t>(i)));
        all_bytes_desc.push_back(
            static_cast<char>(static_cast<std::uint8_t>(kByteAlphabetSize - 1U - i)));
    }
    const std::string spanish_utf8 =
        "El ping\xC3\xBCino ni\xC3\xB1o comi\xC3\xB3 jalape\xC3\xB1os en Espa\xC3\xB1"
        "a \xE2\x80\x94"
        " \xC2\xBF"
        "c\xC3\xB3mo est\xC3\xA1s? \xC2\xA1"
        "A\xC3\xB1o 2026!";
    const std::string emoji_utf8 =
        "UTF-8 emojis: \xF0\x9F\x8C\x8D\xF0\x9F\x9A\x80\xF0\x9F\x91\xA8\xE2\x80\x8D"
        "\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6"
        "\xF0\x9F\x8E\x89\xE2\x9C\xA8";
    const std::vector<std::string> explicit_vectors{
        "",
        "Hello, World! 0123456789 ~`!@#$%^&*()_+-=[]{}|;':\",./<>?",
        spanish_utf8,
        emoji_utf8,
        "line1\nline2\r\nline3\tindent\v\f\r",
        nul_seq,
        all_bytes_asc,
        all_bytes_desc,
        "<pad><bos><eos><pad><bos><eos>",
    };

    ai::BPETokenizer untrained;
    ai::BPETokenizer no_specials({});
    for (const std::string& vec : explicit_vectors) {
        assert_round_trip(untrained, vec, true, "untrained explicit round-trip failed");
        assert_round_trip(no_specials, vec, false, "no-specials explicit round-trip failed");
    }

    // Train on corpus combining UTF-8, emojis, NUL bytes, whitespace, and literal markers.
    std::string train_corpus;
    for (int rep = 0; rep < 6; ++rep) {
        for (const std::string& vec : explicit_vectors) {
            train_corpus.append(vec);
        }
        train_corpus.append("ababab cdcd \xF0\x9F\x9A\x80\xF0\x9F\x9A\x80 <eos><eos> ");
    }
    ai::BPETokenizer trained;
    trained.train(train_corpus, 320U, 2U);
    AI_CHECK(trained.num_merges() > 20U);

    no_specials.train(train_corpus, 310U, 2U);
    AI_CHECK(no_specials.num_merges() > 20U);

    for (const std::string& vec : explicit_vectors) {
        assert_round_trip(trained, vec, true, "trained explicit round-trip failed");
        assert_round_trip(no_specials, vec, false, "trained no-specials round-trip failed");
    }

    // Seeded arbitrary raw byte sequences (0x00..0xFF).
    std::mt19937 rng(987654321U);
    std::uniform_int_distribution<std::size_t> len_dist(0U, 128U);
    std::uniform_int_distribution<unsigned> byte_dist(0U, 255U);
    for (int trial = 0; trial < 100; ++trial) {
        const std::size_t len = len_dist(rng);
        std::string raw;
        raw.reserve(len);
        for (std::size_t i = 0; i < len; ++i) {
            raw.push_back(static_cast<char>(static_cast<std::uint8_t>(byte_dist(rng))));
        }
        assert_round_trip(untrained, raw, true, "untrained random raw-byte round-trip failed");
        assert_round_trip(trained, raw, true, "trained random raw-byte round-trip failed");
        assert_round_trip(no_specials, raw, false, "no-specials random raw-byte round-trip failed");
    }

    // Seeded compressible strings triggering dense multi-step merges.
    const std::string small_alpha("abc\0\xFF \n", 7U);
    std::uniform_int_distribution<std::size_t> long_len_dist(0U, 200U);
    std::uniform_int_distribution<std::size_t> alpha_dist(0U, small_alpha.size() - 1U);
    for (int trial = 0; trial < 100; ++trial) {
        const std::size_t len = long_len_dist(rng);
        std::string sample;
        sample.reserve(len);
        for (std::size_t i = 0; i < len; ++i) {
            sample.push_back(small_alpha[alpha_dist(rng)]);
        }
        assert_round_trip(trained, sample, true, "trained compressible round-trip failed");
    }
}

void test_serialization_round_trip_and_corruption() {
    ai::test::TempDirGuard temp("bpe");

    // 1. Round-trip with default specials and learned merges.
    ai::BPETokenizer tok;
    tok.train("ababab cdcd ababab \xC3\xB1\xC3\xB1\xC3\xB1 <eos><eos><eos>", 268U, 2U);
    AI_CHECK(tok.num_merges() >= 4U);
    const fs::path model_path = temp.file("model.aibp");
    tok.save(model_path);
    const ai::BPETokenizer loaded = ai::BPETokenizer::load(model_path);
    assert_tokenizers_equivalent(tok, loaded, "AIBP round-trip (default specials) mismatch");

    // Overwriting an existing file succeeds atomically.
    tok.train("xyzxyz xyzxyz", 261U, 2U);
    tok.save(model_path);
    const ai::BPETokenizer reloaded = ai::BPETokenizer::load(model_path);
    assert_tokenizers_equivalent(tok, reloaded, "AIBP overwrite round-trip mismatch");

    // 2. Round-trip with empty special token list and learned merges.
    ai::BPETokenizer empty_specials({});
    empty_specials.train("ababab cdcd", 259U, 2U);
    const fs::path empty_spec_path = temp.file("empty_specials.aibp");
    empty_specials.save(empty_spec_path);
    const ai::BPETokenizer loaded_empty_spec = ai::BPETokenizer::load(empty_spec_path);
    assert_tokenizers_equivalent(
        empty_specials, loaded_empty_spec, "AIBP round-trip (empty specials) mismatch");

    // 3. Round-trip with custom specials and zero merges.
    const ai::BPETokenizer zero_merges({"<eos>", "<extra>"});
    const fs::path zero_path = temp.file("zero_merges.aibp");
    zero_merges.save(zero_path);
    const ai::BPETokenizer loaded_zero = ai::BPETokenizer::load(zero_path);
    assert_tokenizers_equivalent(zero_merges, loaded_zero, "AIBP round-trip (0 merges) mismatch");

    // 4. Valid hand-crafted AIBP v1 frame verifies exact wire format agreement.
    {
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<bos>");
        append_str(payload, "<eos>");
        append_i32_le(payload, byte_id(3U, 'a'));
        append_i32_le(payload, byte_id(3U, 'b'));
        const fs::path manual_path = temp.file("manual.aibp");
        write_file_bytes(manual_path, build_aibp_frame("AIBP", kAibpVersion, 3U, 1U, payload));
        const ai::BPETokenizer manual_tok = ai::BPETokenizer::load(manual_path);
        AI_CHECK(manual_tok.vocab_size() == 260U);
        AI_CHECK(manual_tok.num_merges() == 1U);
        AI_CHECK(manual_tok.id_to_token(259) == "ab");
        AI_CHECK(manual_tok.encode("abab") == (std::vector<std::int32_t>{259, 259}));
    }

    // 5. Missing file, directory path, and uncreatable parent directory.
    ai::test::expect_throws<std::runtime_error>(
        [&] { static_cast<void>(ai::BPETokenizer::load(temp.file("missing.aibp"))); },
        "loading missing file must throw");
    ai::test::expect_throws<std::runtime_error>(
        [&] { static_cast<void>(ai::BPETokenizer::load(temp.path())); },
        "loading directory path must throw");
    ai::test::expect_throws<std::runtime_error>(
        [&] { tok.save(temp.path() / "no_such_dir" / "out.aibp"); },
        "saving into missing directory must throw");

    // 6. Exhaustive truncation, trailing bytes, and bit flips on a saved file.
    const std::vector<std::uint8_t> valid_bytes = read_file_bytes(model_path);
    AI_CHECK(valid_bytes.size() > 24U);
    const fs::path corrupt_path = temp.file("corrupt.aibp");

    for (std::size_t cut = 0; cut < valid_bytes.size(); ++cut) {
        const std::vector<std::uint8_t> truncated(
            valid_bytes.begin(), valid_bytes.begin() + static_cast<std::ptrdiff_t>(cut));
        write_file_bytes(corrupt_path, truncated);
        ai::test::expect_throws<std::runtime_error>(
            [&] { static_cast<void>(ai::BPETokenizer::load(corrupt_path)); },
            "truncated AIBP file must throw");
    }

    for (const std::size_t extra : {std::size_t{1}, std::size_t{4}, std::size_t{16}}) {
        auto extended = valid_bytes;
        extended.insert(extended.end(), extra, std::uint8_t{0xCD});
        write_file_bytes(corrupt_path, extended);
        ai::test::expect_throws<std::runtime_error>(
            [&] { static_cast<void>(ai::BPETokenizer::load(corrupt_path)); },
            "AIBP file with trailing bytes must throw");
    }

    // Explicit CRC32 mismatch and deterministic single-bit flip sweep.
    {
        auto bad_crc = valid_bytes;
        bad_crc.back() ^= 0x01U;
        write_file_bytes(corrupt_path, bad_crc);
        ai::test::expect_throws<std::runtime_error>(
            [&] { static_cast<void>(ai::BPETokenizer::load(corrupt_path)); },
            "CRC32 mismatch in trailer must throw");
    }
    std::mt19937 rng(5551234U);
    std::uniform_int_distribution<std::size_t> idx_dist(0U, valid_bytes.size() - 1U);
    std::uniform_int_distribution<unsigned> bit_dist(0U, 7U);
    for (int trial = 0; trial < 48; ++trial) {
        auto flipped = valid_bytes;
        flipped[idx_dist(rng)] ^= static_cast<std::uint8_t>(1U << bit_dist(rng));
        write_file_bytes(corrupt_path, flipped);
        ai::test::expect_throws<std::runtime_error>(
            [&] { static_cast<void>(ai::BPETokenizer::load(corrupt_path)); },
            "single-bit-flipped AIBP file must throw");
    }

    // 7. Semantic corruptions with valid CRC32.
    const auto expect_corrupt = [&](const std::vector<std::uint8_t>& frame, const char* msg) {
        write_file_bytes(corrupt_path, frame);
        ai::test::expect_throws<std::runtime_error>(
            [&] { static_cast<void>(ai::BPETokenizer::load(corrupt_path)); }, msg);
    };

    expect_corrupt(build_aibp_frame("NOPE", kAibpVersion, 0U, 0U, {}), "bad AIBP magic must throw");
    expect_corrupt(build_aibp_frame("AICP", kAibpVersion, 0U, 0U, {}),
                   "AICP magic in AIBP loader must throw");
    expect_corrupt(build_aibp_frame("AIBP", 0U, 0U, 0U, {}),
                   "unsupported AIBP version 0 must throw");
    expect_corrupt(build_aibp_frame("AIBP", 2U, 0U, 0U, {}),
                   "unsupported AIBP version 2 must throw");

    // Duplicate special token.
    {
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<pad>");
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 2U, 0U, payload),
                       "duplicate special token in AIBP must throw");
    }

    // Empty special token.
    {
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "");
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 2U, 0U, payload),
                       "empty special token in AIBP must throw");
    }

    // Invalid merge operands: left < S, right < S, negative, left >= S + 256 + r,
    // right >= S + 256 + r.
    const auto make_merge_frame = [](std::int32_t left, std::int32_t right) {
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<bos>");
        append_str(payload, "<eos>");
        append_i32_le(payload, left);
        append_i32_le(payload, right);
        return build_aibp_frame("AIBP", kAibpVersion, 3U, 1U, payload);
    };
    expect_corrupt(make_merge_frame(-1, byte_id(3U, 'a')),
                   "negative left merge operand must throw");
    expect_corrupt(make_merge_frame(byte_id(3U, 'a'), -1),
                   "negative right merge operand must throw");
    expect_corrupt(make_merge_frame(2, byte_id(3U, 'a')),
                   "special-token left merge operand (< S) must throw");
    expect_corrupt(make_merge_frame(byte_id(3U, 'a'), 0),
                   "special-token right merge operand (< S) must throw");
    expect_corrupt(make_merge_frame(259, byte_id(3U, 'a')),
                   "self-referencing left merge operand (>= S+256+r) must throw");
    expect_corrupt(make_merge_frame(byte_id(3U, 'a'), 259),
                   "self-referencing right merge operand (>= S+256+r) must throw");
    expect_corrupt(make_merge_frame(300, byte_id(3U, 'a')), "future left merge operand must throw");

    // Duplicate merge pair.
    {
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<bos>");
        append_str(payload, "<eos>");
        append_i32_le(payload, byte_id(3U, 'a'));
        append_i32_le(payload, byte_id(3U, 'b'));
        append_i32_le(payload, byte_id(3U, 'a'));
        append_i32_le(payload, byte_id(3U, 'b'));
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 3U, 2U, payload),
                       "duplicate merge pair in AIBP must throw");
    }

    // Overflowed counts and string lengths (checked before allocation).
    expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 0xFFFFFFFFU, 0U, {}),
                   "overflowed special_count must throw");
    expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 0U, 0xFFFFFFFFU, {}),
                   "overflowed merge_count must throw");
    expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, kMaxInt32AsU32 - 255U, 0U, {}),
                   "special_count exceeding INT32_MAX - 256 must throw");
    {
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<bos>");
        append_str(payload, "<eos>");
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 3U, kMaxInt32AsU32 - 258U, payload),
                       "vocab_size overflowing INT32_MAX must throw");
    }
    {
        std::vector<std::uint8_t> payload;
        append_u32_le(payload, 0xFFFFFFFFU);
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 1U, 0U, payload),
                       "overflowed special token string length must throw");
    }
    {
        std::vector<std::uint8_t> payload;
        append_u32_le(payload, 6U);
        const std::string_view short_bytes = "<pad>";
        for (const char ch : short_bytes) {
            payload.push_back(static_cast<std::uint8_t>(ch));
        }
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 1U, 0U, payload),
                       "special token string length past payload end must throw");
    }
    {
        // Truncated merge entry with valid CRC32.
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<bos>");
        append_str(payload, "<eos>");
        append_i32_le(payload, byte_id(3U, 'a'));
        expect_corrupt(build_aibp_frame("AIBP", kAibpVersion, 3U, 1U, payload),
                       "truncated merge operand with valid CRC32 must throw");
    }

    // Exponential merge bomb: 28 doubling merges expand past 256 MiB and must be rejected cleanly
    // before allocating the overflowing token.
    {
        constexpr std::uint32_t kBombMerges = 28U;
        std::vector<std::uint8_t> payload;
        append_str(payload, "<pad>");
        append_str(payload, "<bos>");
        append_str(payload, "<eos>");
        std::int32_t prev_id = byte_id(3U, 'a');
        for (std::uint32_t r = 0U; r < kBombMerges; ++r) {
            append_i32_le(payload, prev_id);
            append_i32_le(payload, prev_id);
            prev_id = static_cast<std::int32_t>(3U + kByteAlphabetSize + r);
        }
        write_file_bytes(corrupt_path,
                         build_aibp_frame("AIBP", kAibpVersion, 3U, kBombMerges, payload));
        bool hit_size_limit = false;
        try {
            static_cast<void>(ai::BPETokenizer::load(corrupt_path));
        } catch (const std::runtime_error& err) {
            const std::string_view msg(err.what());
            hit_size_limit = (msg.find("maximum byte size") != std::string_view::npos);
        }
        AI_CHECK_MSG(hit_size_limit,
                     "exponential AIBP merge bomb exceeding 256 MiB must fail the byte-size guard");
    }
}

}  // namespace

int main() {
    try {
        test_special_token_layout_and_getters();
        test_training_merges_tie_breaking_and_retraining();
        test_encode_decode_contracts_and_rank_order();
        test_round_trip_properties();
        test_serialization_round_trip_and_corruption();
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "Unhandled exception in test_bpe: " << err.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Unknown unhandled exception in test_bpe\n";
        return 1;
    }
}
