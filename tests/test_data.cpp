#include "ai/data.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/optimizers.hpp"
#include "ai/parameter.hpp"
#include "ai/sequential.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace {

static_assert(std::is_abstract_v<ai::Dataset>,
              "ai::Dataset must be an abstract base class");
static_assert(std::has_virtual_destructor_v<ai::Dataset>,
              "ai::Dataset must have a virtual destructor");
static_assert(!std::is_copy_constructible_v<ai::Dataset>,
              "ai::Dataset must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Dataset>,
              "ai::Dataset must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Dataset>,
              "ai::Dataset must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Dataset>,
              "ai::Dataset must not be move-assignable");

static_assert(std::is_base_of_v<ai::Dataset, ai::TensorDataset>,
              "ai::TensorDataset must inherit from ai::Dataset");
static_assert(std::is_final_v<ai::TensorDataset>,
              "ai::TensorDataset must be final");
static_assert(!std::is_copy_constructible_v<ai::TensorDataset>,
              "ai::TensorDataset must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::TensorDataset>,
              "ai::TensorDataset must not be copy-assignable");
static_assert(std::is_move_constructible_v<ai::TensorDataset>,
              "ai::TensorDataset must be move-constructible");
static_assert(std::is_move_assignable_v<ai::TensorDataset>,
              "ai::TensorDataset must be move-assignable");

static_assert(!std::is_copy_constructible_v<ai::DataLoader>,
              "ai::DataLoader must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::DataLoader>,
              "ai::DataLoader must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::DataLoader>,
              "ai::DataLoader must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::DataLoader>,
              "ai::DataLoader must not be move-assignable");
static_assert(std::is_constructible_v<ai::DataLoader,
                                    const ai::Dataset&,
                                    Eigen::Index,
                                    bool,
                                    std::uint32_t,
                                    bool>,
              "ai::DataLoader must be constructible from lvalue const Dataset&");
static_assert(std::is_constructible_v<ai::DataLoader,
                                    const ai::TensorDataset&,
                                    Eigen::Index,
                                    bool,
                                    std::uint32_t>,
              "ai::DataLoader must be constructible from lvalue const TensorDataset& (4 args)");
static_assert(!std::is_constructible_v<ai::DataLoader,
                                     ai::TensorDataset&&,
                                     Eigen::Index,
                                     bool,
                                     std::uint32_t,
                                     bool>,
              "ai::DataLoader must not be constructible from rvalue TensorDataset&&");
static_assert(!std::is_constructible_v<ai::DataLoader,
                                     ai::TensorDataset&&,
                                     Eigen::Index,
                                     bool,
                                     std::uint32_t>,
              "ai::DataLoader must not be constructible from rvalue TensorDataset&& (4 args)");
static_assert(!std::is_constructible_v<ai::DataLoader,
                                     const ai::TensorDataset&&,
                                     Eigen::Index,
                                     bool,
                                     std::uint32_t,
                                     bool>,
              "ai::DataLoader must not be constructible from const rvalue TensorDataset&&");
static_assert(!std::is_constructible_v<ai::DataLoader,
                                     const ai::TensorDataset&&,
                                     Eigen::Index,
                                     bool,
                                     std::uint32_t>,
              "ai::DataLoader must not be constructible from const rvalue TensorDataset&& (4 args)");
static_assert(!std::is_constructible_v<ai::DataLoader,
                                     ai::Dataset&&,
                                     Eigen::Index,
                                     bool,
                                     std::uint32_t,
                                     bool>,
              "ai::DataLoader must not be constructible from rvalue Dataset&&");
static_assert(!std::is_constructible_v<ai::DataLoader,
                                     const ai::Dataset&&,
                                     Eigen::Index,
                                     bool,
                                     std::uint32_t>,
              "ai::DataLoader must not be constructible from const rvalue Dataset&& (4 args)");

void check_all_finite(const ai::Tensor& t, const char* message) {
    const ai::Tensor tc = t.contiguous();
    for (std::size_t i = 0; i < tc.numel(); ++i) {
        AI_CHECK_MSG(std::isfinite(tc.data()[i]), message);
    }
}

void write_raw_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "failed to open temp file for raw byte write");
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    out.flush();
    AI_CHECK_MSG(out.good(), "failed to flush temp raw byte file");
}

void write_idx_labels_file(const std::filesystem::path& path,
                           std::uint32_t magic,
                           std::uint32_t count,
                           const std::vector<std::uint8_t>& payload,
                           const std::vector<std::uint8_t>& trailing = {}) {
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "failed to open temp label IDX file for writing");
    ai::test::write_be_u32(out, magic);
    ai::test::write_be_u32(out, count);
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    if (!trailing.empty()) {
        out.write(reinterpret_cast<const char*>(trailing.data()),
                  static_cast<std::streamsize>(trailing.size()));
    }
    out.flush();
    AI_CHECK_MSG(out.good(), "failed to flush temp label IDX file");
}

ai::TensorDataset make_sequential_id_dataset(Eigen::Index n, Eigen::Index d) {
    ai::Tensor x(ai::TensorShape({static_cast<std::size_t>(n), static_cast<std::size_t>(d)}));
    ai::IntTensor y(ai::TensorShape({static_cast<std::size_t>(n)}));
    for (Eigen::Index r = 0; r < n; ++r) {
        for (Eigen::Index c = 0; c < d; ++c) {
            x.data()[static_cast<std::size_t>(r * d + c)] = static_cast<float>(r * 10 + c);
        }
        y.data()[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(r);
    }
    return ai::TensorDataset(std::move(x), std::move(y));
}

std::vector<std::int32_t> collect_epoch_order(ai::DataLoader& loader) {
    std::vector<std::int32_t> order;
    ai::Batch batch;
    while (loader.has_next()) {
        loader.next(batch);
        for (std::size_t i = 0; i < batch.targets.numel(); ++i) {
            order.push_back(batch.targets.data()[i]);
        }
    }
    return order;
}

void test_tensor_dataset_and_batch_extraction() {
    const ai::Tensor inputs(
        ai::TensorShape({4, 3}),
        std::vector<float>{
            1.0f,  2.0f,  3.0f,
            4.0f,  5.0f,  6.0f,
            7.0f,  8.0f,  9.0f,
           10.0f, 11.0f, 12.0f});
    const ai::IntTensor targets(
        ai::TensorShape({4}), std::vector<std::int32_t>{10, 20, 30, 40});

    ai::TensorDataset ds(inputs, targets);
    AI_CHECK_MSG(ds.size() == 4, "TensorDataset size mismatch");
    AI_CHECK_MSG(ds.feature_dim() == 3, "TensorDataset feature_dim mismatch");
    AI_CHECK_MSG(ds.sample_shape() == ai::TensorShape({3}), "TensorDataset sample_shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(ds.inputs(), inputs, 0.0f, 0.0f),
                 "TensorDataset inputs() getter mismatch");
    AI_CHECK_MSG(ds.targets().shape() == targets.shape(),
                 "TensorDataset targets() shape mismatch");
    for (std::size_t i = 0; i < targets.numel(); ++i) {
        AI_CHECK_MSG(ds.targets().data()[i] == targets.data()[i],
                     "TensorDataset targets() getter mismatch");
    }

    // Polymorphic access via const ai::Dataset&
    const ai::Dataset& base_ref = ds;
    AI_CHECK_MSG(base_ref.size() == 4 && base_ref.feature_dim() == 3,
                 "Dataset polymorphic size/feature_dim mismatch");

    const ai::Batch batch = base_ref.get_batch({3, 0, 3, 1});
    AI_CHECK_MSG(batch.inputs.shape() == ai::TensorShape({4, 3}),
                 "get_batch inputs shape mismatch");
    AI_CHECK_MSG(batch.targets.shape() == ai::TensorShape({4}),
                 "get_batch targets shape mismatch");
    const auto batch_mat = batch.inputs.flatten_last_dim();
    const auto inputs_mat = inputs.flatten_last_dim();
    AI_CHECK_MSG(batch_mat.row(0).isApprox(inputs_mat.row(3), 0.0f) && batch.targets.data()[0] == 40,
                 "get_batch row 0 mismatch");
    AI_CHECK_MSG(batch_mat.row(1).isApprox(inputs_mat.row(0), 0.0f) && batch.targets.data()[1] == 10,
                 "get_batch row 1 mismatch");
    AI_CHECK_MSG(batch_mat.row(2).isApprox(inputs_mat.row(3), 0.0f) && batch.targets.data()[2] == 40,
                 "get_batch repeated index row 2 mismatch");
    AI_CHECK_MSG(batch_mat.row(3).isApprox(inputs_mat.row(1), 0.0f) && batch.targets.data()[3] == 20,
                 "get_batch row 3 mismatch");

    // Non-owning std::span<const Eigen::Index> extraction + get_batch_into pointer stability.
    const std::array<Eigen::Index, 3> span_backing = {2, 1, 0};
    const std::span<const Eigen::Index> full_span(span_backing);
    ai::Batch reused_batch;
    base_ref.get_batch_into(full_span, reused_batch);
    const float* const reused_inputs_ptr = reused_batch.inputs.data();
    const std::int32_t* const reused_targets_ptr = reused_batch.targets.data();
    AI_CHECK_MSG(reused_batch.inputs.shape() == ai::TensorShape({3, 3}),
                 "span get_batch_into shape mismatch");
    AI_CHECK_MSG(reused_batch.inputs.flatten_last_dim().row(0).isApprox(inputs_mat.row(2), 0.0f) &&
                     reused_batch.targets.data()[0] == 30,
                 "span get_batch_into row 0 mismatch");
    AI_CHECK_MSG(reused_batch.inputs.flatten_last_dim().row(2).isApprox(inputs_mat.row(0), 0.0f) &&
                     reused_batch.targets.data()[2] == 10,
                 "span get_batch_into row 2 mismatch");

    // Same-shape second call must preserve allocation pointers without reallocation.
    const std::array<Eigen::Index, 3> span_same_size = {0, 3, 1};
    base_ref.get_batch_into(span_same_size, reused_batch);
    AI_CHECK_MSG(reused_batch.inputs.data() == reused_inputs_ptr,
                 "get_batch_into with same batch size must reuse input buffer without reallocation");
    AI_CHECK_MSG(reused_batch.targets.data() == reused_targets_ptr,
                 "get_batch_into with same batch size must reuse target buffer without reallocation");
    AI_CHECK_MSG(reused_batch.inputs.flatten_last_dim().row(1).isApprox(inputs_mat.row(3), 0.0f) &&
                     reused_batch.targets.data()[1] == 40,
                 "same-size get_batch_into mismatch");

    base_ref.get_batch_into(full_span.subspan(1, 2), reused_batch);
    AI_CHECK_MSG(reused_batch.inputs.shape() == ai::TensorShape({2, 3}) &&
                     reused_batch.targets.data()[0] == 20 &&
                     reused_batch.targets.data()[1] == 10,
                 "subspan get_batch_into mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(base_ref.get_batch(std::span<const Eigen::Index>{})); },
        "get_batch with empty span must throw std::invalid_argument");

    // 4D (N, C, H, W) TensorDataset check
    {
        ai::Tensor img_inputs(ai::TensorShape({5, 2, 3, 2}));
        ai::IntTensor img_targets(ai::TensorShape({5}));
        for (std::size_t n = 0; n < 5; ++n) {
            img_targets.data()[n] = static_cast<std::int32_t>(n + 100);
            for (std::size_t j = 0; j < 12; ++j) {
                img_inputs.data()[n * 12 + j] = static_cast<float>(n * 100 + j);
            }
        }
        ai::TensorDataset img_ds(img_inputs, img_targets);
        AI_CHECK_MSG(img_ds.size() == 5, "4D TensorDataset size mismatch");
        AI_CHECK_MSG(img_ds.sample_shape() == ai::TensorShape({2, 3, 2}),
                     "4D TensorDataset sample_shape must be (C, H, W)");
        AI_CHECK_MSG(img_ds.feature_dim() == 12, "4D TensorDataset feature_dim mismatch");

        const ai::Batch img_batch = img_ds.get_batch({4, 1, 2});
        AI_CHECK_MSG(img_batch.inputs.shape() == ai::TensorShape({3, 2, 3, 2}),
                     "4D get_batch inputs shape mismatch");
        AI_CHECK_MSG(img_batch.targets.shape() == ai::TensorShape({3}),
                     "4D get_batch targets shape mismatch");
        AI_CHECK_MSG(img_batch.targets.data()[0] == 104 &&
                         img_batch.targets.data()[1] == 101 &&
                         img_batch.targets.data()[2] == 102,
                     "4D get_batch target values mismatch");
        for (std::size_t j = 0; j < 12; ++j) {
            AI_CHECK_MSG(ai::test::approx_equal(img_batch.inputs.data()[j], static_cast<float>(400 + j), 0.0f, 0.0f),
                         "4D get_batch sample 0 data mismatch");
            AI_CHECK_MSG(ai::test::approx_equal(img_batch.inputs.data()[12 + j], static_cast<float>(100 + j), 0.0f, 0.0f),
                         "4D get_batch sample 1 data mismatch");
            AI_CHECK_MSG(ai::test::approx_equal(img_batch.inputs.data()[24 + j], static_cast<float>(200 + j), 0.0f, 0.0f),
                         "4D get_batch sample 2 data mismatch");
        }
    }

    // Move construction and move assignment
    ai::TensorDataset moved_ds = std::move(ds);
    AI_CHECK_MSG(moved_ds.size() == 4 && moved_ds.feature_dim() == 3,
                 "move-constructed TensorDataset size mismatch");
    // NOLINTNEXTLINE(bugprone-use-after-move): intentionally verifying moved-from empty invariant.
    AI_CHECK_MSG(ds.size() == 0 && ds.feature_dim() == 0,
                 "moved-from TensorDataset must be empty");

    ai::TensorDataset assigned_ds(
        ai::Tensor(ai::TensorShape({1, 1}), 1.0f), ai::IntTensor(ai::TensorShape({1}), std::int32_t{0}));
    assigned_ds = std::move(moved_ds);
    AI_CHECK_MSG(assigned_ds.size() == 4 && assigned_ds.feature_dim() == 3,
                 "move-assigned TensorDataset size mismatch");
    for (std::size_t i = 0; i < targets.numel(); ++i) {
        AI_CHECK_MSG(assigned_ds.targets().data()[i] == targets.data()[i],
                     "move-assigned TensorDataset targets mismatch");
    }

    // Error cases
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            ai::TensorDataset bad(ai::Tensor{}, ai::IntTensor{});
        },
        "TensorDataset with empty tensors must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            ai::TensorDataset bad(
                ai::Tensor(ai::TensorShape({3}), 1.0f),
                ai::IntTensor(ai::TensorShape({3}), std::int32_t{0}));
        },
        "TensorDataset with rank < 2 inputs must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            ai::TensorDataset bad(
                ai::Tensor(ai::TensorShape({3, 2}), 1.0f),
                ai::IntTensor(ai::TensorShape({2}), std::int32_t{0}));
        },
        "TensorDataset with mismatched target leading dim must throw std::invalid_argument");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(assigned_ds.get_batch({})); },
        "get_batch with empty indices must throw std::invalid_argument");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(assigned_ds.get_batch({0, -1})); },
        "get_batch with negative index must throw std::out_of_range");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(assigned_ds.get_batch({1, 4})); },
        "get_batch with index == size() must throw std::out_of_range");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(ds.get_batch({0})); },
        "get_batch on moved-from TensorDataset must throw std::out_of_range");
}

void test_dataloader_sequential_and_drop_last() {
    const ai::TensorDataset ds = make_sequential_id_dataset(7, 2);

    // shuffle = false, drop_last = false (7 samples, batch_size = 3 -> sizes 3, 3, 1)
    {
        ai::DataLoader loader(ds, 3, false, 42U, false);
        AI_CHECK_MSG(loader.num_batches() == 3, "num_batches with drop_last=false mismatch");
        AI_CHECK_MSG(loader.batch_size() == 3, "batch_size getter mismatch");
        AI_CHECK_MSG(loader.dataset_size() == 7, "dataset_size getter mismatch");
        AI_CHECK_MSG(!loader.shuffle(), "shuffle getter mismatch");
        AI_CHECK_MSG(!loader.drop_last(), "drop_last getter mismatch");

        ai::Batch reused;
        AI_CHECK_MSG(loader.has_next(), "has_next must be true at start of epoch");
        loader.next(reused);
        const float* const buf_in = reused.inputs.data();
        const std::int32_t* const buf_tgt = reused.targets.data();
        AI_CHECK_MSG(reused.inputs.shape() == ai::TensorShape({3, 2}), "batch 0 shape mismatch");
        AI_CHECK_MSG(reused.targets.data()[0] == 0 && reused.targets.data()[1] == 1 &&
                         reused.targets.data()[2] == 2,
                     "batch 0 targets mismatch");

        AI_CHECK_MSG(loader.has_next(), "has_next must be true before batch 1");
        loader.next(reused);
        AI_CHECK_MSG(reused.inputs.data() == buf_in && reused.targets.data() == buf_tgt,
                     "DataLoader::next(Batch&) must reuse allocated buffers on batch 1");
        AI_CHECK_MSG(reused.inputs.shape() == ai::TensorShape({3, 2}), "batch 1 shape mismatch");
        AI_CHECK_MSG(reused.targets.data()[0] == 3 && reused.targets.data()[1] == 4 &&
                         reused.targets.data()[2] == 5,
                     "batch 1 targets mismatch");

        AI_CHECK_MSG(loader.has_next(), "has_next must be true before trailing partial batch");
        loader.next(reused);
        AI_CHECK_MSG(reused.inputs.shape() == ai::TensorShape({1, 2}), "partial batch 2 shape mismatch");
        AI_CHECK_MSG(reused.targets.shape() == ai::TensorShape({1}) && reused.targets.data()[0] == 6,
                     "partial batch 2 target mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(reused.inputs.data()[0], 60.0f, 0.0f, 0.0f) &&
                         ai::test::approx_equal(reused.inputs.data()[1], 61.0f, 0.0f, 0.0f),
                     "partial batch 2 input values mismatch");

        AI_CHECK_MSG(!loader.has_next(), "has_next must be false at end of epoch");
        ai::test::expect_throws<std::out_of_range>(
            [&]() { static_cast<void>(loader.next()); },
            "next() at end of epoch must throw std::out_of_range");

        loader.reset();
        AI_CHECK_MSG(loader.has_next(), "has_next must be true after reset()");
        AI_CHECK_MSG(collect_epoch_order(loader) == std::vector<std::int32_t>({0, 1, 2, 3, 4, 5, 6}),
                     "sequential order after reset() must remain identical");
    }

    // shuffle = false, drop_last = true (7 samples, batch_size = 3 -> sizes 3, 3)
    {
        ai::DataLoader loader(ds, 3, false, 42U, true);
        AI_CHECK_MSG(loader.num_batches() == 2, "num_batches with drop_last=true mismatch");
        AI_CHECK_MSG(loader.drop_last(), "drop_last true getter mismatch");
        AI_CHECK_MSG(collect_epoch_order(loader) == std::vector<std::int32_t>({0, 1, 2, 3, 4, 5}),
                     "drop_last=true must omit trailing partial batch");
        ai::test::expect_throws<std::out_of_range>(
            [&]() { static_cast<void>(loader.next()); },
            "next() after full drop_last batches must throw std::out_of_range");
    }

    // batch_size > dataset_size edge cases
    {
        const ai::TensorDataset small_ds = make_sequential_id_dataset(3, 4);

        ai::DataLoader drop_loader(small_ds, 5, false, 7U, true);
        AI_CHECK_MSG(drop_loader.num_batches() == 0,
                     "batch_size > N with drop_last=true must yield num_batches() == 0");
        AI_CHECK_MSG(!drop_loader.has_next(),
                     "batch_size > N with drop_last=true must have has_next() == false");
        ai::test::expect_throws<std::out_of_range>(
            [&]() { static_cast<void>(drop_loader.next()); },
            "next() with num_batches() == 0 must throw std::out_of_range");

        ai::DataLoader keep_loader(small_ds, 5, false, 7U, false);
        AI_CHECK_MSG(keep_loader.num_batches() == 1,
                     "batch_size > N with drop_last=false must yield num_batches() == 1");
        AI_CHECK_MSG(keep_loader.has_next(), "keep_loader must have 1 partial batch");
        const ai::Batch b = keep_loader.next();
        AI_CHECK_MSG(b.inputs.dim(0) == 3 && b.targets.numel() == 3,
                     "keep_loader partial batch size mismatch");
        AI_CHECK_MSG(!keep_loader.has_next(), "keep_loader must be exhausted after 1 batch");
    }

    // Custom Dataset implementation passed to DataLoader (proving decoupling from TensorDataset)
    class ProceduralDataset final : public ai::Dataset {
    public:
        ProceduralDataset(Eigen::Index n, Eigen::Index d)
            : n_(n),
              sample_shape_({static_cast<std::size_t>(d)}) {}

        Eigen::Index size() const noexcept override { return n_; }
        Eigen::Index feature_dim() const noexcept override {
            return static_cast<Eigen::Index>(sample_shape_[0]);
        }
        ai::TensorShape sample_shape() const override { return sample_shape_; }

        ai::Batch get_batch(std::span<const Eigen::Index> indices) const override {
            ai::Batch out;
            get_batch_into(indices, out);
            return out;
        }

        void get_batch_into(std::span<const Eigen::Index> indices, ai::Batch& out) const override {
            const std::size_t b = indices.size();
            const std::size_t d = sample_shape_[0];
            const ai::TensorShape target_in_shape({b, d});
            const ai::TensorShape target_lbl_shape({b});
            if (out.inputs.shape() != target_in_shape || !out.inputs.is_contiguous()) {
                out.inputs = ai::Tensor(target_in_shape);
            }
            if (out.targets.shape() != target_lbl_shape || !out.targets.is_contiguous()) {
                out.targets = ai::IntTensor(target_lbl_shape);
            }
            for (std::size_t r = 0; r < b; ++r) {
                const Eigen::Index idx = indices[r];
                for (std::size_t c = 0; c < d; ++c) {
                    out.inputs.data()[r * d + c] = static_cast<float>(idx);
                }
                out.targets.data()[r] = static_cast<std::int32_t>(idx);
            }
        }

    private:
        Eigen::Index n_;
        ai::TensorShape sample_shape_;
    };

    ProceduralDataset custom_ds(5, 2);
    ai::DataLoader custom_loader(custom_ds, 2, false, 1U, false);
    AI_CHECK_MSG(custom_loader.num_batches() == 3, "DataLoader on custom Dataset num_batches mismatch");
    AI_CHECK_MSG(collect_epoch_order(custom_loader) == std::vector<std::int32_t>({0, 1, 2, 3, 4}),
                 "DataLoader on custom Dataset sequence mismatch");
}

void test_dataloader_shuffling_determinism_and_errors() {
    constexpr Eigen::Index kSamples = 12;
    const ai::TensorDataset ds = make_sequential_id_dataset(kSamples, 2);

    ai::DataLoader loader_a(ds, 5, true, 12345U, false);
    ai::DataLoader loader_b(ds, 5, true, 12345U, false);
    ai::DataLoader loader_diff(ds, 5, true, 99999U, false);

    AI_CHECK_MSG(loader_a.shuffle(), "shuffle true getter mismatch");
    AI_CHECK_MSG(loader_a.num_batches() == 3, "shuffled num_batches mismatch");

    std::vector<std::int32_t> expected_all;
    expected_all.reserve(static_cast<std::size_t>(kSamples));
    for (std::int32_t i = 0; i < kSamples; ++i) {
        expected_all.push_back(i);
    }

    const std::vector<std::int32_t> ep0_a = collect_epoch_order(loader_a);
    const std::vector<std::int32_t> ep0_b = collect_epoch_order(loader_b);
    const std::vector<std::int32_t> ep0_diff = collect_epoch_order(loader_diff);

    AI_CHECK_MSG(ep0_a == ep0_b,
                 "DataLoaders with identical seed must produce identical shuffled epoch 0");
    AI_CHECK_MSG(ep0_a != ep0_diff,
                 "DataLoaders with distinct seeds must produce distinct shuffled epochs");
    AI_CHECK_MSG(ep0_a != expected_all,
                 "shuffled epoch 0 should differ from unshuffled identity order");

    std::vector<std::int32_t> sorted_ep0 = ep0_a;
    std::sort(sorted_ep0.begin(), sorted_ep0.end());
    AI_CHECK_MSG(sorted_ep0 == expected_all,
                 "shuffled epoch 0 must visit every index [0, N-1] exactly once");

    loader_a.reset();
    loader_b.reset();
    const std::vector<std::int32_t> ep1_a = collect_epoch_order(loader_a);
    const std::vector<std::int32_t> ep1_b = collect_epoch_order(loader_b);
    AI_CHECK_MSG(ep1_a == ep1_b,
                 "DataLoaders with identical seed must remain identical in epoch 1");
    AI_CHECK_MSG(ep1_a != ep0_a,
                 "consecutive epochs after reset() must yield distinct deterministic permutations");

    std::vector<std::int32_t> sorted_ep1 = ep1_a;
    std::sort(sorted_ep1.begin(), sorted_ep1.end());
    AI_CHECK_MSG(sorted_ep1 == expected_all,
                 "shuffled epoch 1 must visit every index [0, N-1] exactly once");

    loader_a.reset();
    const std::vector<std::int32_t> ep2_a = collect_epoch_order(loader_a);
    AI_CHECK_MSG(ep2_a != ep1_a,
                 "epoch 2 after reset() must yield another distinct permutation");

    // Verify input rows strictly align with their shuffled target IDs
    loader_a.reset();
    while (loader_a.has_next()) {
        const ai::Batch b = loader_a.next();
        const auto in_mat = b.inputs.flatten_last_dim();
        for (Eigen::Index r = 0; r < in_mat.rows(); ++r) {
            const std::int32_t id = b.targets.data()[static_cast<std::size_t>(r)];
            AI_CHECK_MSG(ai::test::approx_equal(in_mat(r, 0), static_cast<float>(id * 10), 0.0f, 0.0f) &&
                             ai::test::approx_equal(in_mat(r, 1), static_cast<float>(id * 10 + 1), 0.0f, 0.0f),
                         "shuffled batch row features must stay paired with corresponding target");
        }
    }

    // Error cases
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::DataLoader bad(ds, 0, false, 1U); },
        "DataLoader with batch_size == 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::DataLoader bad(ds, -4, true, 1U); },
        "DataLoader with negative batch_size must throw std::invalid_argument");

    ai::TensorDataset moved_source = make_sequential_id_dataset(2, 2);
    ai::TensorDataset moved_dest = std::move(moved_source);
    ai::test::expect_throws<std::invalid_argument>(
        // NOLINTNEXTLINE(bugprone-use-after-move): intentionally verifying moved-from empty invariant.
        [&]() { ai::DataLoader bad(moved_source, 1, false, 1U); },
        "DataLoader on empty/moved-from Dataset must throw std::invalid_argument");
}

void test_mnist_loader_valid_formats_and_options() {
    ai::test::TempDirGuard tmp("data_valid");

    // 1. Standard 28x28 images + normalization true/false
    {
        constexpr std::uint32_t kCount = 4;
        constexpr std::uint32_t kRows = 28;
        constexpr std::uint32_t kCols = 28;
        constexpr std::uint32_t kDim = kRows * kCols;

        std::vector<std::uint8_t> img_bytes(static_cast<std::size_t>(kCount) * kDim);
        for (std::uint32_t n = 0; n < kCount; ++n) {
            for (std::uint32_t r = 0; r < kRows; ++r) {
                for (std::uint32_t c = 0; c < kCols; ++c) {
                    img_bytes[n * kDim + r * kCols + c] =
                        static_cast<std::uint8_t>((n * 53u + r * 7u + c * 3u) & 0xFFu);
                }
            }
        }
        img_bytes[0] = 0u;
        img_bytes[1] = 255u;

        const std::vector<std::uint8_t> lbl_bytes = {3u, 9u, 0u, 7u};
        const auto img_path = tmp.file("train-images-28x28.idx3-ubyte");
        const auto lbl_path = tmp.file("train-labels-28x28.idx1-ubyte");
        ai::test::write_idx_images_raw(img_path, 0x00000803u, kCount, kRows, kCols, img_bytes);
        write_idx_labels_file(lbl_path, 0x00000801u, kCount, lbl_bytes);

        const ai::Tensor norm_imgs = ai::MNISTLoader::load_images(img_path, true);
        AI_CHECK_MSG(norm_imgs.shape() == ai::TensorShape({4, 784}),
                     "28x28 load_images shape mismatch");
        const auto norm_mat = norm_imgs.flatten_last_dim();
        AI_CHECK_MSG(ai::test::approx_equal(norm_mat(0, 0), 0.0f, 0.0f, 0.0f),
                     "normalized pixel 0 must equal 0.0f");
        AI_CHECK_MSG(ai::test::approx_equal(norm_mat(0, 1), 1.0f, 1e-6f, 0.0f),
                     "normalized pixel 255 must equal 1.0f");
        for (std::uint32_t n = 0; n < kCount; ++n) {
            for (std::uint32_t j = 0; j < kDim; ++j) {
                const float expected = static_cast<float>(img_bytes[n * kDim + j]) * (1.0f / 255.0f);
                AI_CHECK_MSG(ai::test::approx_equal(
                                 norm_mat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(j)),
                                 expected, 1e-6f, 0.0f),
                             "normalized 28x28 pixel value mismatch");
            }
        }

        const ai::Tensor raw_imgs = ai::MNISTLoader::load_images(img_path, false);
        const auto raw_mat = raw_imgs.flatten_last_dim();
        AI_CHECK_MSG(ai::test::approx_equal(raw_mat(0, 1), 255.0f, 0.0f, 0.0f),
                     "unnormalized pixel 255 must equal 255.0f");
        for (std::uint32_t n = 0; n < kCount; ++n) {
            for (std::uint32_t j = 0; j < kDim; ++j) {
                const float expected = static_cast<float>(img_bytes[n * kDim + j]);
                AI_CHECK_MSG(ai::test::approx_equal(
                                 raw_mat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(j)),
                                 expected, 0.0f, 0.0f),
                             "unnormalized 28x28 pixel value mismatch");
            }
        }

        const ai::IntTensor labels = ai::MNISTLoader::load_labels(lbl_path);
        AI_CHECK_MSG(labels.shape() == ai::TensorShape({4}) &&
                         labels.data()[0] == 3 && labels.data()[1] == 9 &&
                         labels.data()[2] == 0 && labels.data()[3] == 7,
                     "load_labels values mismatch");

        const ai::TensorDataset norm_ds = ai::MNISTLoader::load(img_path, lbl_path, true);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(norm_ds.inputs(), norm_imgs, 0.0f, 0.0f),
                     "MNISTLoader::load normalized TensorDataset inputs mismatch");
        const ai::Batch norm_batch = norm_ds.get_batch({0, 3});
        AI_CHECK_MSG(norm_batch.inputs.flatten_last_dim().row(0).isApprox(norm_mat.row(0), 0.0f) &&
                         norm_batch.inputs.flatten_last_dim().row(1).isApprox(norm_mat.row(3), 0.0f),
                     "MNISTLoader::load get_batch normalized pixel preservation mismatch");

        const ai::TensorDataset nchw_norm = ai::MNISTLoader::load_nchw(img_path, lbl_path, true);
        AI_CHECK_MSG(nchw_norm.inputs().shape() == ai::TensorShape({4U, 1U, 28U, 28U}),
                     "28x28 load_nchw inputs shape mismatch");
        AI_CHECK_MSG(nchw_norm.sample_shape() == ai::TensorShape({1U, 28U, 28U}),
                     "28x28 load_nchw sample_shape mismatch");
        AI_CHECK_MSG(nchw_norm.feature_dim() == static_cast<Eigen::Index>(kDim),
                     "28x28 load_nchw feature_dim mismatch");
        AI_CHECK_MSG(nchw_norm.targets().shape() == ai::TensorShape({4U}) &&
                         nchw_norm.targets().data()[0] == 3 && nchw_norm.targets().data()[1] == 9 &&
                         nchw_norm.targets().data()[2] == 0 && nchw_norm.targets().data()[3] == 7,
                     "28x28 load_nchw labels mismatch");
        for (std::size_t i = 0; i < nchw_norm.inputs().numel(); ++i) {
            AI_CHECK_MSG(ai::test::approx_equal(
                             nchw_norm.inputs().data()[i], norm_imgs.data()[i], 0.0f, 0.0f),
                         "load_nchw normalized pixel buffer must match load_images");
        }

        const ai::TensorDataset nchw_raw = ai::MNISTLoader::load_nchw(img_path, lbl_path, false);
        AI_CHECK_MSG(nchw_raw.inputs().shape() == ai::TensorShape({4U, 1U, 28U, 28U}),
                     "28x28 unnormalized load_nchw inputs shape mismatch");
        for (std::size_t i = 0; i < nchw_raw.inputs().numel(); ++i) {
            AI_CHECK_MSG(
                ai::test::approx_equal(nchw_raw.inputs().data()[i], raw_imgs.data()[i], 0.0f, 0.0f),
                "load_nchw unnormalized pixel buffer must match load_images");
        }
    }

    // 2. Arbitrary 4x5 resolution, labels > 9 (0..255), max_samples, and composition with DataLoader
    {
        constexpr std::uint32_t kCount = 6;
        constexpr std::uint32_t kRows = 4;
        constexpr std::uint32_t kCols = 5;
        constexpr std::uint32_t kDim = kRows * kCols;

        std::vector<std::uint8_t> img_bytes(static_cast<std::size_t>(kCount) * kDim);
        for (std::size_t i = 0; i < img_bytes.size(); ++i) {
            img_bytes[i] = static_cast<std::uint8_t>((i * 11u) % 256u);
        }
        const std::vector<std::uint8_t> lbl_bytes = {0u, 10u, 15u, 25u, 128u, 255u};

        const auto img_path = tmp.file("emnist-4x5.idx3-ubyte");
        const auto lbl_path = tmp.file("emnist-labels.idx1-ubyte");
        ai::test::write_idx_images_raw(img_path, 0x00000803u, kCount, kRows, kCols, img_bytes);
        write_idx_labels_file(lbl_path, 0x00000801u, kCount, lbl_bytes);

        const ai::TensorDataset subset = ai::MNISTLoader::load(img_path, lbl_path, true, 3);
        AI_CHECK_MSG(subset.size() == 3 && subset.feature_dim() == 20,
                     "MNISTLoader::load with max_samples=3 shape mismatch");
        AI_CHECK_MSG(subset.targets().data()[0] == 0 &&
                         subset.targets().data()[1] == 10 &&
                         subset.targets().data()[2] == 15,
                     "MNISTLoader::load with max_samples=3 labels mismatch");

        const ai::TensorDataset full = ai::MNISTLoader::load(img_path, lbl_path, false, 100);
        AI_CHECK_MSG(full.size() == 6 && full.feature_dim() == 20,
                     "MNISTLoader::load with max_samples > count shape mismatch");
        const std::vector<std::int32_t> expected_full = {0, 10, 15, 25, 128, 255};
        for (std::size_t i = 0; i < expected_full.size(); ++i) {
            AI_CHECK_MSG(full.targets().data()[i] == expected_full[i],
                         "MNISTLoader::load must preserve uint8 labels > 9 up to 255");
        }

        ai::DataLoader loader(full, 4, false, 1U, false);
        AI_CHECK_MSG(loader.num_batches() == 2, "MNISTLoader -> DataLoader num_batches mismatch");
        const ai::Batch b0 = loader.next();
        const ai::Batch b1 = loader.next();
        AI_CHECK_MSG(b0.inputs.shape() == ai::TensorShape({4, 20}),
                     "MNISTLoader -> DataLoader batch 0 shape mismatch");
        AI_CHECK_MSG(b1.inputs.dim(0) == 2 &&
                         b1.targets.data()[0] == 128 &&
                         b1.targets.data()[1] == 255,
                     "MNISTLoader -> DataLoader batch 1 labels mismatch");

        const ai::TensorDataset nchw_subset =
            ai::MNISTLoader::load_nchw(img_path, lbl_path, true, 3);
        AI_CHECK_MSG(nchw_subset.inputs().shape() == ai::TensorShape({3U, 1U, 4U, 5U}),
                     "MNISTLoader::load_nchw with max_samples=3 shape mismatch");
        AI_CHECK_MSG(nchw_subset.sample_shape() == ai::TensorShape({1U, 4U, 5U}),
                     "MNISTLoader::load_nchw with max_samples=3 sample_shape mismatch");
        AI_CHECK_MSG(nchw_subset.targets().data()[0] == 0 &&
                         nchw_subset.targets().data()[1] == 10 &&
                         nchw_subset.targets().data()[2] == 15,
                     "MNISTLoader::load_nchw with max_samples=3 labels mismatch");

        const ai::TensorDataset nchw_full =
            ai::MNISTLoader::load_nchw(img_path, lbl_path, false, 100);
        AI_CHECK_MSG(nchw_full.inputs().shape() == ai::TensorShape({6U, 1U, 4U, 5U}),
                     "MNISTLoader::load_nchw with max_samples > count shape mismatch");
        for (std::size_t i = 0; i < expected_full.size(); ++i) {
            AI_CHECK_MSG(nchw_full.targets().data()[i] == expected_full[i],
                         "MNISTLoader::load_nchw must preserve uint8 labels > 9 up to 255");
        }
        ai::DataLoader nchw_loader(nchw_full, 4, false, 1U, false);
        const ai::Batch nb0 = nchw_loader.next();
        const ai::Batch nb1 = nchw_loader.next();
        AI_CHECK_MSG(nb0.inputs.shape() == ai::TensorShape({4U, 1U, 4U, 5U}),
                     "MNISTLoader::load_nchw -> DataLoader batch 0 shape mismatch");
        AI_CHECK_MSG(nb1.inputs.shape() == ai::TensorShape({2U, 1U, 4U, 5U}),
                     "MNISTLoader::load_nchw -> DataLoader batch 1 shape mismatch");
    }
}

void test_mnist_loader_error_handling() {
    ai::test::TempDirGuard tmp("data_err");

    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(tmp.file("does_not_exist.idx3-ubyte"))); },
        "load_images on missing file must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_labels(tmp.file("does_not_exist.idx1-ubyte"))); },
        "load_labels on missing file must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(tmp.file(""))); },
        "load_images on directory path must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() {
            static_cast<void>(ai::MNISTLoader::load_nchw(tmp.file("does_not_exist.idx3-ubyte"),
                                                         tmp.file("does_not_exist.idx1-ubyte")));
        },
        "load_nchw on missing file must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_nchw(tmp.file(""), tmp.file(""))); },
        "load_nchw on directory path must throw std::runtime_error");

    const auto valid_img = tmp.file("valid.idx3-ubyte");
    const auto valid_lbl = tmp.file("valid.idx1-ubyte");
    ai::test::write_idx_images_raw(
        valid_img, 0x00000803u, 3, 2, 2, std::vector<std::uint8_t>(12, 1u));
    write_idx_labels_file(valid_lbl, 0x00000801u, 3, {0u, 1u, 2u});

    for (Eigen::Index bad_max : {Eigen::Index{0}, Eigen::Index{-5}}) {
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::MNISTLoader::load_images(valid_img, true, bad_max)); },
            "load_images with max_samples <= 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::MNISTLoader::load_labels(valid_lbl, bad_max)); },
            "load_labels with max_samples <= 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { static_cast<void>(ai::MNISTLoader::load(valid_img, valid_lbl, true, bad_max)); },
            "load with max_samples <= 0 must throw std::invalid_argument");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() {
                static_cast<void>(ai::MNISTLoader::load_nchw(valid_img, valid_lbl, true, bad_max));
            },
            "load_nchw with max_samples <= 0 must throw std::invalid_argument");
    }

    const auto bad_img_magic = tmp.file("bad_magic.idx3-ubyte");
    const auto bad_lbl_magic = tmp.file("bad_magic.idx1-ubyte");
    ai::test::write_idx_images_raw(
        bad_img_magic, 0x00000801u, 2, 2, 2, std::vector<std::uint8_t>(8, 0u));
    write_idx_labels_file(bad_lbl_magic, 0x00000803u, 2, {0u, 1u});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(bad_img_magic)); },
        "load_images with wrong magic must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_labels(bad_lbl_magic)); },
        "load_labels with wrong magic must throw std::runtime_error");

    const auto trunc_img_hdr = tmp.file("trunc_hdr.idx3-ubyte");
    const auto trunc_lbl_hdr = tmp.file("trunc_hdr.idx1-ubyte");
    write_raw_bytes(trunc_img_hdr, {0x00u, 0x00u, 0x08u, 0x03u, 0x00u, 0x00u, 0x00u, 0x02u});
    write_raw_bytes(trunc_lbl_hdr, {0x00u, 0x00u, 0x08u, 0x01u, 0x00u});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(trunc_img_hdr)); },
        "load_images with truncated header must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_labels(trunc_lbl_hdr)); },
        "load_labels with truncated header must throw std::runtime_error");

    const auto zero_count_img = tmp.file("zero_count.idx3-ubyte");
    const auto zero_rows_img = tmp.file("zero_rows.idx3-ubyte");
    const auto zero_cols_img = tmp.file("zero_cols.idx3-ubyte");
    const auto zero_count_lbl = tmp.file("zero_count.idx1-ubyte");
    ai::test::write_idx_images_raw(zero_count_img, 0x00000803u, 0, 2, 2, {});
    ai::test::write_idx_images_raw(zero_rows_img, 0x00000803u, 2, 0, 2, {});
    ai::test::write_idx_images_raw(zero_cols_img, 0x00000803u, 2, 2, 0, {});
    write_idx_labels_file(zero_count_lbl, 0x00000801u, 0, {});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(zero_count_img)); },
        "load_images with count == 0 must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(zero_rows_img)); },
        "load_images with rows == 0 must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(zero_cols_img)); },
        "load_images with cols == 0 must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_labels(zero_count_lbl)); },
        "load_labels with count == 0 must throw std::runtime_error");

    const auto trunc_img_payload = tmp.file("trunc_payload.idx3-ubyte");
    const auto trunc_lbl_payload = tmp.file("trunc_payload.idx1-ubyte");
    ai::test::write_idx_images_raw(
        trunc_img_payload, 0x00000803u, 3, 2, 2, std::vector<std::uint8_t>(11, 5u));
    write_idx_labels_file(trunc_lbl_payload, 0x00000801u, 3, {0u, 1u});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(trunc_img_payload, true, 1)); },
        "load_images with truncated payload must throw even when max_samples < count");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_labels(trunc_lbl_payload, 1)); },
        "load_labels with truncated payload must throw even when max_samples < count");

    const auto extra_img_bytes = tmp.file("extra_bytes.idx3-ubyte");
    const auto extra_lbl_bytes = tmp.file("extra_bytes.idx1-ubyte");
    ai::test::write_idx_images_raw(
        extra_img_bytes, 0x00000803u, 3, 2, 2, std::vector<std::uint8_t>(12, 5u), {0xAAu});
    write_idx_labels_file(extra_lbl_bytes, 0x00000801u, 3, {0u, 1u, 2u}, {0xBBu});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_images(extra_img_bytes, true, 1)); },
        "load_images with trailing extra bytes must throw even when max_samples < count");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_labels(extra_lbl_bytes, 1)); },
        "load_labels with trailing extra bytes must throw even when max_samples < count");

    const auto four_imgs = tmp.file("four.idx3-ubyte");
    ai::test::write_idx_images_raw(
        four_imgs, 0x00000803u, 4, 2, 2, std::vector<std::uint8_t>(16, 2u));
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load(four_imgs, valid_lbl)); },
        "MNISTLoader::load with N_images != N_labels must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load(four_imgs, valid_lbl, true, 2)); },
        "MNISTLoader::load with N_images != N_labels must throw even with smaller max_samples");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_nchw(four_imgs, valid_lbl)); },
        "MNISTLoader::load_nchw with N_images != N_labels must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::MNISTLoader::load_nchw(four_imgs, valid_lbl, true, 2)); },
        "MNISTLoader::load_nchw with N_images != N_labels must throw even with smaller "
        "max_samples");

    const auto overflow_img = tmp.file("overflow_alloc.idx3-ubyte");
    ai::test::write_idx_images_raw(
        overflow_img, 0x00000803u, 0x40000000u, 0x00010000u, 0x00010000u, {});
    bool threw_limit = false;
    try {
        static_cast<void>(ai::MNISTLoader::load_images(overflow_img));
    } catch (const std::runtime_error& ex) {
        const std::string msg(ex.what());
        threw_limit = (msg.find("exceed platform limits") != std::string::npos);
    }
    AI_CHECK_MSG(threw_limit,
                 "load_images with total_payload_bytes > SIZE_MAX / sizeof(float) must fail platform-limit check");

    {
        std::filesystem::path non_regular;
        bool ready = false;
#ifdef _WIN32
        non_regular = std::filesystem::path("NUL");
        std::error_code ec;
        ready = std::filesystem::exists(non_regular, ec) &&
                !std::filesystem::is_regular_file(non_regular, ec);
#else
        non_regular = tmp.file("named_pipe.idx3-ubyte");
        ready = (::mkfifo(non_regular.c_str(), 0600) == 0);
#endif
        if (ready) {
            bool threw_non_regular = false;
            try {
                static_cast<void>(ai::MNISTLoader::load_images(non_regular));
            } catch (const std::runtime_error& ex) {
                const std::string msg(ex.what());
                threw_non_regular = (msg.find("not a regular file") != std::string::npos);
            }
            AI_CHECK_MSG(threw_non_regular,
                         "load_images on non-regular file must throw std::runtime_error mentioning not a regular file");
            bool threw_non_regular_nchw = false;
            try {
                static_cast<void>(ai::MNISTLoader::load_nchw(non_regular, valid_lbl));
            } catch (const std::runtime_error& ex) {
                const std::string msg(ex.what());
                threw_non_regular_nchw = (msg.find("not a regular file") != std::string::npos);
            }
            AI_CHECK_MSG(threw_non_regular_nchw,
                         "load_nchw on non-regular file must throw std::runtime_error mentioning "
                         "not a regular file");
        }
    }
}

void test_end_to_end_dataloader_training_integration() {
    constexpr std::size_t kSamples = 18;
    constexpr std::size_t kFeatures = 4;
    ai::Tensor x(ai::TensorShape({kSamples, kFeatures}));
    ai::IntTensor y(ai::TensorShape({kSamples}));

    const std::array<std::array<float, 4>, 3> centers = {{
        { 1.5f,  0.2f, -1.2f,  0.4f},
        {-1.3f,  1.4f,  0.3f, -0.5f},
        { 0.1f, -1.4f,  1.5f,  0.8f}}};

    for (std::size_t i = 0; i < kSamples; ++i) {
        const std::size_t cls = i % 3;
        const std::size_t group = i / 3U;
        const float offset = 0.08f * (static_cast<float>(group) - 2.0f);
        for (std::size_t j = 0; j < kFeatures; ++j) {
            x.data()[i * kFeatures + j] = centers[cls][j] + offset;
        }
        y.data()[i] = static_cast<std::int32_t>(cls);
    }

    ai::TensorDataset dataset(std::move(x), std::move(y));
    ai::DataLoader loader(dataset, 6, true, 2026U, false);

    ai::Sequential net;
    net.add<ai::Linear>(static_cast<Eigen::Index>(kFeatures), 12, ai::InitStrategy::He, 7U, true);
    net.add<ai::ReLU>();
    net.add<ai::Linear>(12, 3, ai::InitStrategy::Xavier, 11U, true);

    ai::CrossEntropyLoss ce(ai::Reduction::Mean);
    ai::AdamW opt(net.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 1e-3f);

    float first_epoch_loss = 0.0f;
    float last_epoch_loss = 0.0f;
    constexpr int kEpochs = 20;
    ai::Batch batch;

    for (int epoch = 0; epoch < kEpochs; ++epoch) {
        if (epoch > 0) {
            loader.reset();
        }
        float epoch_loss_sum = 0.0f;
        Eigen::Index batches_seen = 0;
        while (loader.has_next()) {
            loader.next(batch);
            opt.zero_grad();
            const ai::Tensor logits = net.forward(batch.inputs);
            check_all_finite(logits, "training logits must remain finite");
            const float loss = ce.forward(logits, batch.targets);
            AI_CHECK_MSG(std::isfinite(loss), "training batch loss must remain finite");
            static_cast<void>(net.backward(ce.backward()));
            opt.step();
            epoch_loss_sum += loss;
            ++batches_seen;
        }
        AI_CHECK_MSG(batches_seen == loader.num_batches(), "epoch batch count mismatch");
        const float avg_loss = epoch_loss_sum / static_cast<float>(batches_seen);
        if (epoch == 0) {
            first_epoch_loss = avg_loss;
        }
        last_epoch_loss = avg_loss;
    }

    AI_CHECK_MSG(last_epoch_loss < first_epoch_loss * 0.2f,
                 "DataLoader + Sequential + AdamW end-to-end training must reduce loss substantially");
    for (const ai::Parameter* param : net.parameters()) {
        check_all_finite(param->data, "trained parameters must remain finite");
    }
}

}  // namespace

int main() {
    test_tensor_dataset_and_batch_extraction();
    test_dataloader_sequential_and_drop_last();
    test_dataloader_shuffling_determinism_and_errors();
    test_mnist_loader_valid_formats_and_options();
    test_mnist_loader_error_handling();
    test_end_to_end_dataloader_training_integration();

    std::cout << "Data tests passed.\n";
    return 0;
}
