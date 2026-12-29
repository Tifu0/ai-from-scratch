#include "ai/sequence_data.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

static_assert(!std::is_copy_constructible_v<ai::SequenceDataset>,
              "SequenceDataset must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::SequenceDataset>,
              "SequenceDataset must not be copy-assignable");
static_assert(std::is_nothrow_move_constructible_v<ai::SequenceDataset>,
              "SequenceDataset must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<ai::SequenceDataset>,
              "SequenceDataset must be nothrow move-assignable");

void test_pad_collate_variable_lengths() {
    const std::vector<ai::SequenceSample> samples{
        {{1, 4, 5}, {7, 8}},
        {{1, 6, 7, 8, 2}, {9}},
        {{1, 2}, {10, 11, 12, 2}},
    };
    const ai::PaddedBatch batch = ai::pad_collate(samples, ai::kPadTokenId, -100);

    AI_CHECK(batch.inputs.shape() == ai::TensorShape({3, 5}));
    AI_CHECK(batch.padding_mask.shape() == ai::TensorShape({3, 5}));
    AI_CHECK(batch.targets.shape() == ai::TensorShape({3, 4}));
    AI_CHECK(batch.target_padding_mask.shape() == ai::TensorShape({3, 4}));
    AI_CHECK((batch.input_lengths == std::vector<std::size_t>{3, 5, 2}));
    AI_CHECK((batch.target_lengths == std::vector<std::size_t>{2, 1, 4}));

    for (std::size_t b = 0; b < 3; ++b) {
        for (std::size_t t = 0; t < 5; ++t) {
            if (t < samples[b].input.size()) {
                AI_CHECK(batch.inputs.at({b, t}) == samples[b].input[t]);
                AI_CHECK(batch.padding_mask.at({b, t}) == 0);
            } else {
                AI_CHECK(batch.inputs.at({b, t}) == ai::kPadTokenId);
                AI_CHECK(batch.padding_mask.at({b, t}) == 1);
            }
        }
        for (std::size_t t = 0; t < 4; ++t) {
            if (t < samples[b].target.size()) {
                AI_CHECK(batch.targets.at({b, t}) == samples[b].target[t]);
                AI_CHECK(batch.target_padding_mask.at({b, t}) == 0);
            } else {
                AI_CHECK(batch.targets.at({b, t}) == -100);
                AI_CHECK(batch.target_padding_mask.at({b, t}) == 1);
            }
        }
    }
}

void test_pad_collate_identical_and_empty_sequences() {
    const std::vector<ai::SequenceSample> identical{
        {{4, 5, 6}, {7, 8}},
        {{9, 10, 11}, {12, 13}},
    };
    const ai::PaddedBatch bi = ai::pad_collate(identical);
    AI_CHECK(bi.inputs.shape() == ai::TensorShape({2, 3}));
    AI_CHECK(bi.targets.shape() == ai::TensorShape({2, 2}));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t < 3; ++t) {
            AI_CHECK(bi.padding_mask.at({b, t}) == 0);
        }
        for (std::size_t t = 0; t < 2; ++t) {
            AI_CHECK(bi.target_padding_mask.at({b, t}) == 0);
        }
    }

    // Mixed empty + non-empty sequences.
    const std::vector<ai::SequenceSample> mixed{
        {{}, {4, 5}},
        {{7, 8, 9}, {}},
    };
    const ai::PaddedBatch bm = ai::pad_collate(mixed, 0, 0);
    AI_CHECK(bm.inputs.shape() == ai::TensorShape({2, 3}));
    AI_CHECK(bm.targets.shape() == ai::TensorShape({2, 2}));
    AI_CHECK((bm.input_lengths == std::vector<std::size_t>{0, 3}));
    AI_CHECK((bm.target_lengths == std::vector<std::size_t>{2, 0}));
    for (std::size_t t = 0; t < 3; ++t) {
        AI_CHECK(bm.inputs.at({0, t}) == 0);
        AI_CHECK(bm.padding_mask.at({0, t}) == 1);
    }
    for (std::size_t t = 0; t < 2; ++t) {
        AI_CHECK(bm.targets.at({1, t}) == 0);
        AI_CHECK(bm.target_padding_mask.at({1, t}) == 1);
    }

    // All-empty batch: shape (B, 0), empty() == true, data() == nullptr, zero UB.
    const std::vector<ai::SequenceSample> all_empty{{{}, {}}, {{}, {}}};
    const ai::PaddedBatch be = ai::pad_collate(all_empty);
    AI_CHECK(be.inputs.shape() == ai::TensorShape({2, 0}));
    AI_CHECK(be.padding_mask.shape() == ai::TensorShape({2, 0}));
    AI_CHECK(be.targets.shape() == ai::TensorShape({2, 0}));
    AI_CHECK(be.target_padding_mask.shape() == ai::TensorShape({2, 0}));
    AI_CHECK(be.inputs.empty() && be.inputs.data() == nullptr);
    AI_CHECK(be.padding_mask.empty() && be.padding_mask.data() == nullptr);
    AI_CHECK(be.targets.empty() && be.targets.data() == nullptr);
    AI_CHECK(be.target_padding_mask.empty() && be.target_padding_mask.data() == nullptr);
    AI_CHECK((be.input_lengths == std::vector<std::size_t>{0, 0}));
    AI_CHECK((be.target_lengths == std::vector<std::size_t>{0, 0}));
}

void test_sequence_dataset_and_errors() {
    ai::test::expect_throws<std::invalid_argument>([] { static_cast<void>(ai::pad_collate({})); },
                                                   "empty samples must throw");
    const std::vector<ai::SequenceSample> one{{{4}, {5}}};
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(ai::pad_collate(one, -1, 0)); }, "negative pad_id must throw");

    ai::SequenceDataset ds({{{1, 2}, {3}}, {{4, 5, 6}, {7, 8}}, {{9}, {10}}});
    AI_CHECK(ds.size() == 3 && !ds.empty());
    AI_CHECK((ds.at(1).input == std::vector<std::int32_t>{4, 5, 6}));
    AI_CHECK((ds[2].target == std::vector<std::int32_t>{10}));

    const std::vector<std::size_t> idxs{2, 1};
    const ai::PaddedBatch batch = ds.get_batch(idxs, ai::kPadTokenId, 99);
    AI_CHECK(batch.inputs.shape() == ai::TensorShape({2, 3}));
    AI_CHECK(batch.inputs.at({0, 0}) == 9 && batch.inputs.at({0, 1}) == 0);
    AI_CHECK(batch.padding_mask.at({0, 0}) == 0 && batch.padding_mask.at({0, 1}) == 1);
    AI_CHECK(batch.targets.at({0, 1}) == 99 && batch.target_padding_mask.at({0, 1}) == 1);

    ai::SequenceDataset moved(std::move(ds));
    AI_CHECK(moved.size() == 3);
    // NOLINTNEXTLINE(bugprone-use-after-move): intentionally verifying moved-from empty invariant.
    AI_CHECK(ds.empty());

    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(moved.at(3)); },
                                               "at() oob must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { static_cast<void>(moved.get_batch({})); },
                                                   "empty indices must throw");
    const std::vector<std::size_t> bad_idxs{0, 5};
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(moved.get_batch(bad_idxs)); }, "get_batch oob must throw");
    const std::vector<std::size_t> repeated_idxs{1, 1, 2};
    const ai::PaddedBatch rep_batch = moved.get_batch(repeated_idxs, ai::kPadTokenId, -100);
    AI_CHECK(rep_batch.inputs.shape() == ai::TensorShape({3, 3}));
    AI_CHECK((rep_batch.input_lengths == std::vector<std::size_t>{3, 3, 1}));
    AI_CHECK((rep_batch.target_lengths == std::vector<std::size_t>{2, 2, 1}));
    for (std::size_t b = 0; b < 2; ++b) {
        AI_CHECK(rep_batch.inputs.at({b, 0}) == 4 && rep_batch.inputs.at({b, 1}) == 5 &&
                 rep_batch.inputs.at({b, 2}) == 6);
        AI_CHECK(rep_batch.targets.at({b, 0}) == 7 && rep_batch.targets.at({b, 1}) == 8);
    }
    AI_CHECK(rep_batch.inputs.at({2, 0}) == 9 && rep_batch.inputs.at({2, 1}) == ai::kPadTokenId);
    AI_CHECK(rep_batch.targets.at({2, 1}) == -100 && rep_batch.target_padding_mask.at({2, 1}) == 1);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(moved.get_batch(repeated_idxs, -1, 0)); },
        "get_batch negative pad_id must throw");

    // Verify get_batch preserves T_max == 0 protection without copying empty samples.
    const ai::SequenceDataset empty_ds({{{}, {}}, {{}, {}}});
    const std::vector<std::size_t> empty_idxs{1, 0, 1};
    const ai::PaddedBatch empty_batch = empty_ds.get_batch(empty_idxs);
    AI_CHECK(empty_batch.inputs.shape() == ai::TensorShape({3, 0}));
    AI_CHECK(empty_batch.padding_mask.shape() == ai::TensorShape({3, 0}));
    AI_CHECK(empty_batch.targets.shape() == ai::TensorShape({3, 0}));
    AI_CHECK(empty_batch.target_padding_mask.shape() == ai::TensorShape({3, 0}));
    AI_CHECK(empty_batch.inputs.empty() && empty_batch.inputs.data() == nullptr);
    AI_CHECK(empty_batch.targets.empty() && empty_batch.targets.data() == nullptr);
}

}  // namespace

int main() {
    test_pad_collate_variable_lengths();
    test_pad_collate_identical_and_empty_sequences();
    test_sequence_dataset_and_errors();
    return 0;
}
