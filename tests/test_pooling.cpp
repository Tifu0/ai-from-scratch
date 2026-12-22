#include "ai/pooling.hpp"
#include "ai/spatial.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::MaxPool2D>,
              "ai::MaxPool2D must inherit from ai::Module");
static_assert(std::is_base_of_v<ai::Module, ai::AvgPool2D>,
              "ai::AvgPool2D must inherit from ai::Module");
static_assert(std::is_base_of_v<ai::Module, ai::AdaptiveAvgPool2D>,
              "ai::AdaptiveAvgPool2D must inherit from ai::Module");
static_assert(std::is_base_of_v<ai::Module, ai::Flatten>,
              "ai::Flatten must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::MaxPool2D>,
              "ai::MaxPool2D must not be copy-constructible");
static_assert(!std::is_move_constructible_v<ai::AvgPool2D>,
              "ai::AvgPool2D must not be move-constructible");

ai::Tensor make_unique_spaced_tensor(const ai::TensorShape& shape) {
    ai::Tensor t(shape);
    float* p = t.data();
    // Spread values by 0.03f centered around 0 so MaxPool2D perturbations (eps = 1e-3f) never tie
    // and weighted losses stay small enough for clean finite-difference precision.
    const float center = 0.5f * static_cast<float>(t.numel() - 1);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        const std::size_t permuted = (i * 7 + 3) % t.numel();
        p[i] = 0.03f * (static_cast<float>(permuted) - center);
    }
    return t;
}

void test_max_pool2d_values_tie_breaking_and_overlap() {
    ai::MaxPool2D pool(2);
    AI_CHECK_MSG(pool.kernel_size() == ai::Size2D(2), "MaxPool2D kernel mismatch");
    AI_CHECK_MSG(pool.stride() == ai::Size2D(2), "MaxPool2D default stride must equal kernel");
    AI_CHECK_MSG(pool.padding() == ai::Size2D(0), "MaxPool2D default padding must be 0");

    // Tie at index (0, 0) and (0, 1): first maximum in Row-Major order must win gradient.
    const ai::Tensor x(ai::TensorShape({1, 1, 2, 2}), {5.0f, 5.0f, 1.0f, 2.0f});
    const ai::Tensor y = pool.forward(x);
    AI_CHECK_MSG(y.shape() == ai::TensorShape({1, 1, 1, 1}), "MaxPool2D output shape mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(y.data()[0], 5.0f, 0.0f), "MaxPool2D value mismatch");

    const ai::Tensor dx = pool.backward(ai::Tensor(ai::TensorShape({1, 1, 1, 1}), {3.0f}));
    const ai::Tensor expected_dx(ai::TensorShape({1, 1, 2, 2}), {3.0f, 0.0f, 0.0f, 0.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx, expected_dx, 0.0f, 0.0f),
                 "MaxPool2D deterministic tie-breaking mismatch");

    // Overlapping windows with stride=1, padding=1, kernel=3 -> gradients must accumulate (+=).
    ai::MaxPool2D overlap(3, ai::Size2D(1), ai::Size2D(1));
    const ai::Tensor x_ov(ai::TensorShape({1, 1, 3, 3}),
                          {0.0f, 0.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    const ai::Tensor y_ov = overlap.forward(x_ov);
    AI_CHECK_MSG(y_ov.shape() == ai::TensorShape({1, 1, 3, 3}), "padded MaxPool2D shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     y_ov, ai::Tensor(ai::TensorShape({1, 1, 3, 3}), 9.0f), 0.0f, 0.0f),
                 "center element should dominate every overlapping window");
    const ai::Tensor dx_ov = overlap.backward(ai::Tensor(ai::TensorShape({1, 1, 3, 3}), 1.0f));
    AI_CHECK_MSG(ai::test::approx_equal(dx_ov.at({0, 0, 1, 1}), 9.0f, 0.0f),
                 "overlapping MaxPool2D backward must accumulate all 9 window routes");
}

void test_avg_pool2d_pad_modes() {
    const ai::Tensor x(ai::TensorShape({1, 1, 2, 2}), {1.0f, 2.0f, 3.0f, 4.0f});

    ai::AvgPool2D include_pad(3, ai::Size2D(1), ai::Size2D(1), true);
    AI_CHECK_MSG(include_pad.count_include_pad(), "count_include_pad getter mismatch");
    const ai::Tensor y_inc = include_pad.forward(x);
    // For (0,0), window covers [0,2)x[0,2) sum = 10, divisor = 9.
    AI_CHECK_MSG(ai::test::approx_equal(y_inc.at({0, 0, 0, 0}), 10.0f / 9.0f, 1e-6f),
                 "AvgPool2D count_include_pad=true mismatch");

    ai::AvgPool2D exclude_pad(3, ai::Size2D(1), ai::Size2D(1), false);
    AI_CHECK_MSG(!exclude_pad.count_include_pad(), "count_include_pad getter mismatch");
    const ai::Tensor y_exc = exclude_pad.forward(x);
    // For (0,0), window covers [0,2)x[0,2) sum = 10, divisor = 4.
    AI_CHECK_MSG(ai::test::approx_equal(y_exc.at({0, 0, 0, 0}), 10.0f / 4.0f, 1e-6f),
                 "AvgPool2D count_include_pad=false mismatch");
}

void test_adaptive_avg_pool2d_modes() {
    // Global Average Pooling (1, 1).
    ai::AdaptiveAvgPool2D gap(1);
    AI_CHECK_MSG(gap.output_size() == ai::Size2D(1), "AdaptiveAvgPool2D output_size mismatch");
    const ai::Tensor x(
        ai::TensorShape({1, 2, 2, 3}),
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f});
    const ai::Tensor y_gap = gap.forward(x);
    AI_CHECK_MSG(y_gap.shape() == ai::TensorShape({1, 2, 1, 1}), "GAP output shape mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(y_gap.at({0, 0, 0, 0}), 3.5f, 1e-6f), "GAP ch0 mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(y_gap.at({0, 1, 0, 0}), 35.0f, 1e-6f), "GAP ch1 mismatch");

    // Non-divisible downsampling: (5, 7) -> (2, 3).
    ai::AdaptiveAvgPool2D down({2, 3});
    const ai::Tensor x_nd(ai::TensorShape({2, 2, 5, 7}), 2.0f);
    const ai::Tensor y_nd = down.forward(x_nd);
    AI_CHECK_MSG(y_nd.shape() == ai::TensorShape({2, 2, 2, 3}),
                 "adaptive downsample shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     y_nd, ai::Tensor(ai::TensorShape({2, 2, 2, 3}), 2.0f), 1e-6f, 0.0f),
                 "constant tensor adaptive average must preserve constant");

    // Upsampling: (2, 2) -> (4, 4).
    ai::AdaptiveAvgPool2D up(4);
    const ai::Tensor x_up(ai::TensorShape({1, 1, 2, 2}), {1.0f, 2.0f, 3.0f, 4.0f});
    const ai::Tensor y_up = up.forward(x_up);
    AI_CHECK_MSG(y_up.shape() == ai::TensorShape({1, 1, 4, 4}), "adaptive upsample shape mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(y_up.at({0, 0, 0, 0}), 1.0f, 1e-6f),
                 "upsample (0,0) mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(y_up.at({0, 0, 3, 3}), 4.0f, 1e-6f),
                 "upsample (3,3) mismatch");
}

void test_flatten_zero_copy_and_non_contiguous() {
    ai::Flatten flatten;
    const ai::Tensor x(ai::TensorShape({2, 3, 4, 5}), 1.5f);
    const ai::Tensor y = flatten.forward(x);
    AI_CHECK_MSG(y.shape() == ai::TensorShape({2, 60}), "Flatten output shape mismatch");
    AI_CHECK_MSG(y.data() == x.data(), "Flatten must be O(1) zero-copy on contiguous input");

    const ai::Tensor dy(ai::TensorShape({2, 60}), 0.5f);
    const ai::Tensor dx = flatten.backward(dy);
    AI_CHECK_MSG(dx.shape() == ai::TensorShape({2, 3, 4, 5}), "Flatten backward shape mismatch");
    AI_CHECK_MSG(dx.data() == dy.data(), "Flatten backward must be zero-copy on contiguous grad");

    // Non-contiguous input must still flatten correctly without corrupting layout.
    ai::Tensor base(ai::TensorShape({2, 4, 3, 2}));
    for (std::size_t i = 0; i < base.numel(); ++i) {
        base.data()[i] = static_cast<float>(i);
    }
    const ai::Tensor x_nc = base.permute({0, 2, 1, 3});
    AI_CHECK_MSG(!x_nc.is_contiguous(), "permuted tensor must be non-contiguous");
    const ai::Tensor y_nc = flatten.forward(x_nc);
    const ai::Tensor y_c = flatten.forward(x_nc.contiguous());
    AI_CHECK_MSG(y_nc.shape() == ai::TensorShape({2, 24}), "non-contiguous Flatten shape mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_nc, y_c, 0.0f, 0.0f),
                 "non-contiguous Flatten values mismatch");
}

void test_finite_difference_gradients() {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-3f;
    constexpr float kRelTol = 2e-3f;

    // MaxPool2D with distinct well-spaced values (no perturbation ties).
    {
        ai::MaxPool2D pool(3, ai::Size2D(1), ai::Size2D(1));
        ai::Tensor x = make_unique_spaced_tensor(ai::TensorShape({2, 2, 4, 4}));
        const ai::Tensor y = pool.forward(x);
        const ai::Tensor up = make_unique_spaced_tensor(y.shape());
        const ai::Tensor analytic_dx = pool.backward(up);
        ai::test::check_finite_diff(
            x,
            analytic_dx,
            [&]() { return ai::test::weighted_loss(pool.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "MaxPool2D finite-diff mismatch");
    }

    // AvgPool2D with count_include_pad = true and false.
    for (bool include_pad : {true, false}) {
        ai::AvgPool2D pool(3, ai::Size2D(2), ai::Size2D(1), include_pad);
        ai::Tensor x = make_unique_spaced_tensor(ai::TensorShape({2, 2, 4, 5}));
        const ai::Tensor y = pool.forward(x);
        const ai::Tensor up = make_unique_spaced_tensor(y.shape());
        const ai::Tensor analytic_dx = pool.backward(up);
        ai::test::check_finite_diff(
            x,
            analytic_dx,
            [&]() { return ai::test::weighted_loss(pool.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "AvgPool2D finite-diff mismatch");
    }

    // AdaptiveAvgPool2D: GAP (1,1) and non-divisible (2,3).
    for (ai::Size2D out_sz : {ai::Size2D(1), ai::Size2D{2, 3}}) {
        ai::AdaptiveAvgPool2D pool(out_sz);
        ai::Tensor x = make_unique_spaced_tensor(ai::TensorShape({2, 2, 5, 4}));
        const ai::Tensor y = pool.forward(x);
        const ai::Tensor up = make_unique_spaced_tensor(y.shape());
        const ai::Tensor analytic_dx = pool.backward(up);
        ai::test::check_finite_diff(
            x,
            analytic_dx,
            [&]() { return ai::test::weighted_loss(pool.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "AdaptiveAvgPool2D finite-diff mismatch");
    }

    // AdaptiveAvgPool2D upsampling: (2, 2) -> (4, 4).
    {
        ai::AdaptiveAvgPool2D pool(4);
        ai::Tensor x = make_unique_spaced_tensor(ai::TensorShape({2, 2, 2, 2}));
        const ai::Tensor y = pool.forward(x);
        const ai::Tensor up = make_unique_spaced_tensor(y.shape());
        const ai::Tensor analytic_dx = pool.backward(up);
        ai::test::check_finite_diff(
            x,
            analytic_dx,
            [&]() { return ai::test::weighted_loss(pool.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            "AdaptiveAvgPool2D upsampling finite-diff mismatch");
    }
}

void test_no_grad_and_errors() {
    ai::test::expect_throws<std::invalid_argument>([]() { ai::MaxPool2D(0); },
                                                   "MaxPool2D kernel == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::MaxPool2D(2, ai::Size2D(0)); },
                                                   "MaxPool2D stride == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::MaxPool2D(3, ai::Size2D(1), ai::Size2D(2)); },
        "MaxPool2D padding > kernel/2 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::AvgPool2D(3, ai::Size2D(1), ai::Size2D(2)); },
        "AvgPool2D padding > kernel/2 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::AdaptiveAvgPool2D({0, 2}); },
                                                   "AdaptiveAvgPool2D output_size <= 0 must throw");

    ai::MaxPool2D max_pool(2);
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            static_cast<void>(max_pool.backward(ai::Tensor(ai::TensorShape({1, 1, 1, 1}), 1.0f)));
        },
        "MaxPool2D backward before forward must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(max_pool.forward(ai::Tensor(ai::TensorShape({1, 1, 1, 1}), 1.0f)));
        },
        "MaxPool2D input smaller than kernel must throw");

    {
        ai::NoGradGuard guard;
        static_cast<void>(max_pool.forward(ai::Tensor(ai::TensorShape({1, 1, 4, 4}), 1.0f)));
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            static_cast<void>(max_pool.backward(ai::Tensor(ai::TensorShape({1, 1, 2, 2}), 1.0f)));
        },
        "MaxPool2D backward after NoGradGuard-only forward must throw");

    ai::AvgPool2D avg_pool(2);
    {
        ai::NoGradGuard guard;
        static_cast<void>(avg_pool.forward(ai::Tensor(ai::TensorShape({1, 1, 4, 4}), 1.0f)));
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            static_cast<void>(avg_pool.backward(ai::Tensor(ai::TensorShape({1, 1, 2, 2}), 1.0f)));
        },
        "AvgPool2D backward after NoGradGuard-only forward must throw");

    ai::AdaptiveAvgPool2D adaptive_pool(2);
    {
        ai::NoGradGuard guard;
        static_cast<void>(adaptive_pool.forward(ai::Tensor(ai::TensorShape({1, 1, 4, 4}), 1.0f)));
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            static_cast<void>(
                adaptive_pool.backward(ai::Tensor(ai::TensorShape({1, 1, 2, 2}), 1.0f)));
        },
        "AdaptiveAvgPool2D backward after NoGradGuard-only forward must throw");

    ai::Flatten flatten;
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(flatten.forward(ai::Tensor(ai::TensorShape({4}), 1.0f))); },
        "Flatten rank < 2 must throw");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(flatten.backward(ai::Tensor(ai::TensorShape({2, 4}), 1.0f))); },
        "Flatten backward before forward must throw");
}

}  // namespace

int main() {
    test_max_pool2d_values_tie_breaking_and_overlap();
    test_avg_pool2d_pad_modes();
    test_adaptive_avg_pool2d_modes();
    test_flatten_zero_copy_and_non_contiguous();
    test_finite_difference_gradients();
    test_no_grad_and_errors();

    std::cout << "Pooling and Flatten tests passed.\n";
    return 0;
}
