#include "ai/transforms.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Dataset, ai::ImageDataset>,
              "ai::ImageDataset must inherit from ai::Dataset");
static_assert(!std::is_copy_constructible_v<ai::ImageDataset>,
              "ai::ImageDataset must not be copy-constructible");
static_assert(!std::is_constructible_v<ai::ImageDataset,
                                       ai::TensorDataset&&,
                                       std::vector<std::unique_ptr<ai::ImageTransform>>,
                                       std::uint32_t>,
              "ai::ImageDataset must reject rvalue Dataset temporaries");

ai::Tensor make_ramp_images(std::size_t b, std::size_t c, std::size_t h, std::size_t w) {
    ai::Tensor t(ai::TensorShape({b, c, h, w}));
    for (std::size_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = static_cast<float>(i);
    }
    return t;
}

void test_normalize_and_horizontal_flip() {
    std::mt19937 rng(42U);
    ai::Tensor imgs(ai::TensorShape({2, 2, 1, 2}),
                    {1.0f, 3.0f, 10.0f, 20.0f, 5.0f, 7.0f, 30.0f, 40.0f});
    ai::Normalize norm({1.0f, 10.0f}, {2.0f, 5.0f});
    norm.apply(imgs, rng);
    const ai::Tensor expected(ai::TensorShape({2, 2, 1, 2}),
                              {0.0f, 1.0f, 0.0f, 2.0f, 2.0f, 3.0f, 4.0f, 6.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(imgs, expected, 1e-6f, 0.0f),
                 "Normalize channel values mismatch");

    // Flip p = 0 must be exact no-op; p = 1 must flip every row.
    ai::Tensor orig = make_ramp_images(2, 2, 2, 3);
    ai::Tensor untouched = orig.clone();
    ai::RandomHorizontalFlip flip0(0.0f);
    flip0.apply(untouched, rng);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(untouched, orig, 0.0f, 0.0f),
                 "RandomHorizontalFlip p=0 must not modify images");

    ai::Tensor flipped = orig.clone();
    ai::RandomHorizontalFlip flip1(1.0f);
    flip1.apply(flipped, rng);
    AI_CHECK_MSG(ai::test::approx_equal(flipped.at({0, 0, 0, 0}), orig.at({0, 0, 0, 2}), 0.0f),
                 "RandomHorizontalFlip p=1 must mirror columns");
    AI_CHECK_MSG(ai::test::approx_equal(flipped.at({1, 1, 1, 2}), orig.at({1, 1, 1, 0}), 0.0f),
                 "RandomHorizontalFlip p=1 batch/channel mismatch");
}

void test_random_crop_and_reproducibility() {
    const ai::Tensor raw = make_ramp_images(4, 3, 6, 6);
    const ai::IntTensor labels(ai::TensorShape({4}), {0, 1, 2, 3});
    const ai::TensorDataset base(raw, labels);
    const ai::Tensor base_snapshot = base.inputs().clone();

    auto make_pipeline = []() {
        std::vector<std::unique_ptr<ai::ImageTransform>> ops;
        ops.push_back(std::make_unique<ai::RandomCrop>(ai::Size2D(4), ai::Size2D(1), -1.0f));
        ops.push_back(std::make_unique<ai::RandomHorizontalFlip>(0.5f));
        ops.push_back(std::make_unique<ai::Normalize>(std::vector<float>{0.0f, 0.0f, 0.0f},
                                                      std::vector<float>{10.0f, 10.0f, 10.0f}));
        return ops;
    };

    ai::ImageDataset ds_a1(base, make_pipeline(), 2026U);
    ai::ImageDataset ds_a2(base, make_pipeline(), 2026U);
    ai::ImageDataset ds_b(base, make_pipeline(), 9999U);

    AI_CHECK_MSG(ds_a1.size() == 4, "ImageDataset size mismatch");
    AI_CHECK_MSG(ds_a1.sample_shape() == ai::TensorShape({3, 4, 4}),
                 "ImageDataset sample_shape must reflect RandomCrop output");
    AI_CHECK_MSG(ds_a1.feature_dim() == 48, "ImageDataset feature_dim must reflect RandomCrop");

    const ai::Batch ba1 = ds_a1.get_batch({0, 1, 2, 3});
    const ai::Batch ba2 = ds_a2.get_batch({0, 1, 2, 3});
    const ai::Batch bb = ds_b.get_batch({0, 1, 2, 3});

    AI_CHECK_MSG(ba1.inputs.shape() == ai::TensorShape({4, 3, 4, 4}),
                 "cropped batch shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(ba1.inputs, ba2.inputs, 0.0f, 0.0f),
                 "identical seeds must reproduce transforms bitwise");
    AI_CHECK_MSG(!ai::test::tensors_approx_equal(ba1.inputs, bb.inputs, 1e-6f, 0.0f),
                 "different seeds must produce distinct augmentations");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(base.inputs(), base_snapshot, 0.0f, 0.0f),
                 "ImageDataset must never mutate the underlying base Dataset");
}

void test_error_handling() {
    ai::test::expect_throws<std::invalid_argument>([]() { ai::Normalize({}, {}); },
                                                   "empty Normalize params must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::Normalize({0.0f, 1.0f}, {1.0f}); },
                                                   "mismatched Normalize lengths must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::Normalize({0.0f}, {0.0f}); },
                                                   "zero std in Normalize must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::RandomHorizontalFlip(-0.1f); },
                                                   "p < 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::RandomHorizontalFlip(1.1f); },
                                                   "p > 1 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::RandomCrop({0, 4}); },
                                                   "non-positive crop_size must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::RandomCrop({4, 4}, {-1, 0}); },
                                                   "negative padding must throw");

    std::mt19937 rng(1U);
    ai::Tensor small(ai::TensorShape({1, 3, 2, 2}), 0.0f);
    ai::RandomCrop too_big({4, 4}, {0, 0});
    ai::test::expect_throws<std::invalid_argument>([&]() { too_big.apply(small, rng); },
                                                   "crop larger than padded input must throw");

    ai::TensorDataset flat_ds(ai::Tensor(ai::TensorShape({2, 16}), 0.0f),
                              ai::IntTensor(ai::TensorShape({2}), {0, 1}));
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::ImageDataset ds(flat_ds, {}, 1U); },
        "ImageDataset with non-3D sample_shape must throw");

    const ai::TensorDataset img_ds(make_ramp_images(2, 3, 4, 4),
                                   ai::IntTensor(ai::TensorShape({2}), {0, 1}));
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            std::vector<std::unique_ptr<ai::ImageTransform>> bad;
            bad.push_back(nullptr);
            ai::ImageDataset ds(img_ds, std::move(bad), 1U);
        },
        "null transform pointer must throw");
}

}  // namespace

int main() {
    test_normalize_and_horizontal_flip();
    test_random_crop_and_reproducibility();
    test_error_handling();

    std::cout << "Transforms and ImageDataset tests passed.\n";
    return 0;
}
