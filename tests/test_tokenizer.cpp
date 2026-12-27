#include "ai/tokenizer.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void test_reserved_ids_consistency() {
    static_assert(ai::kPadTokenId == 0);
    static_assert(ai::kBosTokenId == 1);
    static_assert(ai::kEosTokenId == 2);
    static_assert(ai::kUnkTokenId == 3);

    ai::CharTokenizer ct;
    ai::WordTokenizer wt;
    AI_CHECK(ct.pad_id() == wt.pad_id() && ct.pad_id() == 0);
    AI_CHECK(ct.bos_id() == wt.bos_id() && ct.bos_id() == 1);
    AI_CHECK(ct.eos_id() == wt.eos_id() && ct.eos_id() == 2);
    AI_CHECK(ct.unk_id() == wt.unk_id() && ct.unk_id() == 3);
    AI_CHECK(ct.vocab_size() == 4);
    AI_CHECK(wt.vocab_size() == 4);
    AI_CHECK(ct.id_to_token(0) == "<pad>" && wt.id_to_token(0) == "<pad>");
    AI_CHECK(ct.id_to_token(1) == "<bos>" && wt.id_to_token(1) == "<bos>");
    AI_CHECK(ct.id_to_token(2) == "<eos>" && wt.id_to_token(2) == "<eos>");
    AI_CHECK(ct.id_to_token(3) == "<unk>" && wt.id_to_token(3) == "<unk>");
}

void test_char_tokenizer() {
    const std::vector<std::string> c1{"cab", "b"};
    const std::vector<std::string> c2{"bc", "a"};
    ai::CharTokenizer t1(c1);
    ai::CharTokenizer t2(c2);
    AI_CHECK(t1.vocab_size() == 7);
    AI_CHECK(t2.vocab_size() == 7);
    AI_CHECK(t1.id_to_token(4) == "a");
    AI_CHECK(t1.id_to_token(5) == "b");
    AI_CHECK(t1.id_to_token(6) == "c");
    AI_CHECK(t1.encode("abc") == t2.encode("abc"));

    const auto enc = t1.encode("axb", true, true);
    AI_CHECK((enc == std::vector<std::int32_t>{1, 4, 3, 5, 2}));
    AI_CHECK(t1.decode(enc, true) == "a<unk>b");
    AI_CHECK(t1.decode(enc, false) == "<bos>a<unk>b<eos>");

    const auto empty_plain = t1.encode("", false, false);
    const auto empty_wrapped = t1.encode("", true, true);
    AI_CHECK(empty_plain.empty());
    AI_CHECK((empty_wrapped == std::vector<std::int32_t>{1, 2}));

    AI_CHECK(t1.token_to_id("<pad>") == 0);
    AI_CHECK(t1.token_to_id("z") == 3);

    // Incremental fit adds only unseen chars in ascending order.
    const std::vector<std::string> extra{"db"};
    t1.fit(extra);
    AI_CHECK(t1.vocab_size() == 8);
    AI_CHECK(t1.id_to_token(7) == "d");

    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(t1.id_to_token(-1)); },
                                               "negative id_to_token must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(t1.id_to_token(8)); },
                                               "oob id_to_token must throw");
    const std::vector<std::int32_t> bad_ids{1, 99};
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(t1.decode(bad_ids)); },
                                               "oob decode must throw");
}

void test_word_tokenizer() {
    ai::test::expect_throws<std::invalid_argument>([] { ai::WordTokenizer bad({}, 0); },
                                                   "min_freq == 0 must throw");

    const std::vector<std::string> corpus{
        "Hello\tWorld  hello\nfoo\r\n<pad> <bos> <eos> <unk> foo\vbar\f"};
    ai::WordTokenizer wt(corpus, 2, true);
    AI_CHECK(wt.lowercase());
    // Frequencies (lowercased): "foo": 2, "hello": 2; "world": 1, "bar": 1; reserved ignored.
    // Tie broken lexicographically: "foo" (4), "hello" (5).
    AI_CHECK(wt.vocab_size() == 6);
    AI_CHECK(wt.id_to_token(4) == "foo");
    AI_CHECK(wt.id_to_token(5) == "hello");
    AI_CHECK(wt.token_to_id("HELLO") == 5);
    AI_CHECK(wt.token_to_id("world") == 3);
    AI_CHECK(wt.token_to_id("<pad>") == 0);

    const auto enc = wt.encode("  HELLO   missing\tfoo\n", true, true);
    AI_CHECK((enc == std::vector<std::int32_t>{1, 5, 3, 4, 2}));
    AI_CHECK(wt.decode(enc, true) == "hello <unk> foo");
    AI_CHECK(wt.decode(enc, false) == "<bos> hello <unk> foo <eos>");

    const auto ws_only = wt.encode(" \t\n\r\f\v ");
    AI_CHECK(ws_only.empty());

    // Case-sensitive mode preserves case.
    const std::vector<std::string> cs_corpus{"Apple apple"};
    ai::WordTokenizer cs(cs_corpus, 1, false);
    AI_CHECK(!cs.lowercase());
    AI_CHECK(cs.vocab_size() == 6);
    AI_CHECK(cs.id_to_token(4) == "Apple");
    AI_CHECK(cs.id_to_token(5) == "apple");

    const std::vector<std::string> one_x{"x"};
    ai::test::expect_throws<std::invalid_argument>([&] { cs.fit(one_x, 0); },
                                                   "fit min_freq == 0 must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cs.id_to_token(-1)); },
                                               "negative id_to_token must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cs.id_to_token(6)); },
                                               "oob id_to_token must throw");
    const std::vector<std::int32_t> bad_ids{4, -2};
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(cs.decode(bad_ids)); },
                                               "negative id in decode must throw");
}

}  // namespace

int main() {
    test_reserved_ids_consistency();
    test_char_tokenizer();
    test_word_tokenizer();
    return 0;
}
