#include "ai/conv2d.hpp"
#include "ai/spatial.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::Conv2D>, "ai::Conv2D must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::Conv2D>,
              "ai::Conv2D must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Conv2D>, "ai::Conv2D must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Conv2D>,
              "ai::Conv2D must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Conv2D>, "ai::Conv2D must not be move-assignable");

static_assert(ai::Size2D(3) == ai::Size2D{3, 3},
              "Size2D single-value constructor must produce square dimensions");
static_assert(ai::Size2D(2, 5).h == 2 && ai::Size2D(2, 5).w == 5,
              "Size2D two-value constructor must store (h, w)");

ai::Tensor make_patterned_tensor(const ai::TensorShape& shape, float scale, float offset) {
    ai::Tensor t(shape);
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        const int signed_i = static_cast<int>(i % 13) - 6;
        ptr[i] = offset + scale * static_cast<float>(signed_i);
    }
    return t;
}

void test_construction_options_and_discovery() {
    ai::Conv2DOptions opts{.stride = 2, .padding = 1, .dilation = 1, .use_bias = true};
    auto conv = std::make_unique<ai::Conv2D>(3, 8, 3, ai::InitStrategy::He, 42U, opts);
    ai::Conv2D* raw = conv.get();
    std::unique_ptr<ai::Module> mod = std::move(conv);

    AI_CHECK_MSG(raw->in_channels() == 3, "in_channels mismatch");
    AI_CHECK_MSG(raw->out_channels() == 8, "out_channels mismatch");
    AI_CHECK_MSG(raw->kernel_size() == ai::Size2D(3), "kernel_size mismatch");
    AI_CHECK_MSG(raw->stride() == ai::Size2D(2), "stride mismatch");
    AI_CHECK_MSG(raw->padding() == ai::Size2D(1), "padding mismatch");
    AI_CHECK_MSG(raw->dilation() == ai::Size2D(1), "dilation mismatch");
    AI_CHECK_MSG(raw->has_bias(), "has_bias should be true");
    AI_CHECK_MSG(!raw->is_1x1_fast_path(), "3x3 conv must not use 1x1 fast path");
    AI_CHECK_MSG(raw->weight().shape() == ai::TensorShape({8, 3, 3, 3}),
                 "weight shape must be (C_out, C_in, K_h, K_w)");
    AI_CHECK_MSG(raw->bias().shape() == ai::TensorShape({8}), "bias shape must be (C_out)");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     raw->bias().data, ai::Tensor(ai::TensorShape({8}), 0.0f), 0.0f, 0.0f),
                 "bias must initialize to zero");

    const auto params = mod->parameters();
    AI_CHECK_MSG(params.size() == 2, "parameters() must return weight and bias");
    AI_CHECK_MSG(params[0] == &raw->weight() && params[1] == &raw->bias(),
                 "parameters() pointers must match members");

    const auto named = mod->named_parameters();
    AI_CHECK_MSG(named.size() == 2, "named_parameters() size mismatch");
    AI_CHECK_MSG(named[0].first == "weight" && named[0].second == &raw->weight(),
                 "named_parameters()[0] mismatch");
    AI_CHECK_MSG(named[1].first == "bias" && named[1].second == &raw->bias(),
                 "named_parameters()[1] mismatch");
    AI_CHECK_MSG(mod->buffers().empty() && mod->named_buffers().empty(),
                 "Conv2D must expose no buffers");

    // Verify no-bias and 1x1 fast-path detection.
    ai::Conv2D conv_1x1(4, 6, 1, ai::InitStrategy::Xavier, 99U, {.use_bias = false});
    AI_CHECK_MSG(conv_1x1.is_1x1_fast_path(), "1x1 s=1 p=0 d=1 must activate fast path");
    AI_CHECK_MSG(!conv_1x1.has_bias() && conv_1x1.bias().empty(), "bias must be empty");
    AI_CHECK_MSG(conv_1x1.parameters().size() == 1, "no-bias parameters() must return 1 entry");
    AI_CHECK_MSG(conv_1x1.named_parameters().size() == 1,
                 "no-bias named_parameters() must return 1 entry");

    ai::Conv2D conv_1x1_s2(4, 6, 1, ai::InitStrategy::Xavier, 99U, {.stride = 2});
    AI_CHECK_MSG(!conv_1x1_s2.is_1x1_fast_path(), "1x1 stride=2 must bypass fast path");
    ai::Conv2D conv_1x1_p1(4, 6, 1, ai::InitStrategy::Xavier, 99U, {.padding = 1});
    AI_CHECK_MSG(!conv_1x1_p1.is_1x1_fast_path(), "1x1 padding=1 must bypass fast path");
    ai::Conv2D conv_1x1_d2(4, 6, 1, ai::InitStrategy::Xavier, 99U, {.dilation = 2});
    AI_CHECK_MSG(!conv_1x1_d2.is_1x1_fast_path(), "1x1 dilation=2 must bypass fast path");
}

void test_init_reproducibility_and_variance() {
    ai::Conv2D a(3, 8, ai::Size2D{3, 5}, ai::InitStrategy::He, 1234U);
    ai::Conv2D b(3, 8, ai::Size2D{3, 5}, ai::InitStrategy::He, 1234U);
    ai::Conv2D c(3, 8, ai::Size2D{3, 5}, ai::InitStrategy::He, 5678U);

    AI_CHECK_MSG(ai::test::tensors_approx_equal(a.weight().data, b.weight().data, 0.0f, 0.0f),
                 "identical seeds must produce bitwise-equal weights");
    AI_CHECK_MSG(!ai::test::tensors_approx_equal(a.weight().data, c.weight().data, 1e-6f, 0.0f),
                 "distinct seeds must produce distinct weights");

    constexpr Eigen::Index kCin = 64;
    constexpr Eigen::Index kCout = 64;
    constexpr Eigen::Index kK = 3;
    const double fan_in = static_cast<double>(kCin * kK * kK);
    const double fan_out = static_cast<double>(kCout * kK * kK);

    auto check_var = [&](ai::InitStrategy strat, double expected_var, const char* msg) {
        ai::Conv2D layer(kCin, kCout, kK, strat, 777U);
        const Eigen::Index n = static_cast<Eigen::Index>(layer.weight().numel());
        const auto w =
            Eigen::Map<const Eigen::ArrayXf>(layer.weight().data.data(), n).cast<double>();
        const double mean = w.mean();
        const double var = (w - mean).square().mean();
        AI_CHECK_MSG(std::abs(mean) < 0.02, msg);
        AI_CHECK_MSG(std::abs(var - expected_var) / expected_var < 0.12, msg);
    };

    check_var(ai::InitStrategy::He, 2.0 / fan_in, "Conv2D He variance mismatch");
    check_var(
        ai::InitStrategy::Xavier, 2.0 / (fan_in + fan_out), "Conv2D Xavier variance mismatch");
}

void test_output_shapes_and_known_values() {
    // Exact 1x1-channel 2x2 kernel manual convolution check.
    ai::Conv2D conv(1, 1, 2, ai::InitStrategy::He, 1U, {.stride = 1, .padding = 0});
    auto params = conv.parameters();
    params[0]->data = ai::Tensor(ai::TensorShape({1, 1, 2, 2}), {1.0f, 2.0f, 3.0f, 4.0f});
    params[1]->data = ai::Tensor(ai::TensorShape({1}), {0.5f});

    const ai::Tensor x(ai::TensorShape({1, 1, 3, 3}),
                       {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
    const ai::Tensor y = conv.forward(x);
    AI_CHECK_MSG(y.shape() == ai::TensorShape({1, 1, 2, 2}), "manual conv output shape mismatch");
    // top-left: 1*1+2*2+3*4+4*5+0.5 = 37.5
    // top-right: 1*2+2*3+3*5+4*6+0.5 = 47.5
    // bot-left: 1*4+2*5+3*7+4*8+0.5 = 67.5
    // bot-right: 1*5+2*6+3*8+4*9+0.5 = 77.5
    const ai::Tensor expected(ai::TensorShape({1, 1, 2, 2}), {37.5f, 47.5f, 67.5f, 77.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y, expected, 1e-6f, 0.0f),
                 "manual 2x2 conv values mismatch");

    // Rectangular kernel with asymmetric stride/padding/dilation.
    ai::Conv2D rect(2,
                    5,
                    ai::Size2D{3, 2},
                    ai::InitStrategy::Xavier,
                    3U,
                    {.stride = {2, 1}, .padding = {1, 2}, .dilation = {2, 3}});
    const ai::Tensor x_rect(ai::TensorShape({3, 2, 7, 8}), 0.25f);
    // K_eff_h = 2*(3-1)+1 = 5; H_out = (7 + 2 - 5)/2 + 1 = 3
    // K_eff_w = 3*(2-1)+1 = 4; W_out = (8 + 4 - 4)/1 + 1 = 9
    const ai::Tensor y_rect = rect.forward(x_rect);
    AI_CHECK_MSG(y_rect.shape() == ai::TensorShape({3, 5, 3, 9}),
                 "rectangular dilated conv output shape mismatch");
}

void test_1x1_fast_path_matches_im2col_detail() {
    for (bool use_bias : {true, false}) {
        ai::Conv2D conv(4, 6, 1, ai::InitStrategy::Xavier, 55U, {.use_bias = use_bias});
        AI_CHECK_MSG(conv.is_1x1_fast_path(), "expected 1x1 fast path");
        auto params = conv.parameters();
        if (use_bias) {
            params[1]->data =
                ai::Tensor(ai::TensorShape({6}), {0.2f, -0.3f, 0.1f, 0.4f, -0.5f, 0.25f});
        }

        // Batch size 16 exercises multi-threaded OpenMP accumulation and reduction paths.
        const ai::Tensor x = make_patterned_tensor(ai::TensorShape({16, 4, 5, 6}), 0.1f, -0.05f);
        const ai::Tensor dy = make_patterned_tensor(ai::TensorShape({16, 6, 5, 6}), 0.08f, 0.03f);

        conv.zero_grad();
        const ai::Tensor y_fast = conv.forward(x);
        const ai::Tensor dx_fast = conv.backward(dy);
        const ai::Tensor dw_fast = conv.weight().grad.clone();
        const ai::Tensor db_fast = use_bias ? conv.bias().grad.clone() : ai::Tensor{};

        // Repeat backward with persistent grad workspace and verify exact deterministic accumulation.
        const ai::Tensor dx_fast_2 = conv.backward(dy);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_fast_2, dx_fast, 0.0f, 0.0f),
                     "repeated 1x1 backward dX must be bitwise deterministic");
        ai::Tensor dw_expected = dw_fast.clone();
        for (std::size_t i = 0; i < dw_expected.numel(); ++i) {
            dw_expected.data()[i] *= 2.0f;
        }
        AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.weight().grad, dw_expected, 1e-5f, 1e-5f),
                     "repeated 1x1 backward must accumulate dW using persistent workspace");
        if (use_bias) {
            ai::Tensor db_expected = db_fast.clone();
            for (std::size_t i = 0; i < db_expected.numel(); ++i) {
                db_expected.data()[i] *= 2.0f;
            }
            AI_CHECK_MSG(
                ai::test::tensors_approx_equal(conv.bias().grad, db_expected, 1e-5f, 1e-5f),
                "repeated 1x1 backward must accumulate db using persistent workspace");
        }

        ai::Tensor workspace;
        ai::detail::Conv2DBackwardWorkspace grad_ws;
        const ai::Tensor* b_ptr = use_bias ? &conv.bias().data : nullptr;
        const ai::Tensor y_im2col = ai::detail::conv2d_forward_im2col(
            x, conv.weight().data, b_ptr, {1, 1}, {0, 0}, {1, 1}, workspace);
        ai::Tensor dw_im2col(conv.weight().shape(), 0.0f);
        ai::Tensor db_im2col = use_bias ? ai::Tensor(conv.bias().shape(), 0.0f) : ai::Tensor{};
        ai::Tensor* db_ptr = use_bias ? &db_im2col : nullptr;
        const ai::Tensor dx_im2col = ai::detail::conv2d_backward_im2col(dy,
                                                                        x,
                                                                        conv.weight().data,
                                                                        dw_im2col,
                                                                        db_ptr,
                                                                        {1, 1},
                                                                        {0, 0},
                                                                        {1, 1},
                                                                        workspace,
                                                                        &grad_ws);

        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_fast, y_im2col, 1e-5f, 1e-5f),
                     "1x1 fast-path forward must match im2col");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_fast, dx_im2col, 1e-5f, 1e-5f),
                     "1x1 fast-path backward dX must match im2col");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dw_fast, dw_im2col, 1e-5f, 1e-5f),
                     "1x1 fast-path backward dW must match im2col");
        if (use_bias) {
            AI_CHECK_MSG(ai::test::tensors_approx_equal(db_fast, db_im2col, 1e-5f, 1e-5f),
                         "1x1 fast-path backward db must match im2col");
        }

        // Verify persistent workspace handles a smaller batch size without losing exactness.
        const ai::Tensor x_small =
            make_patterned_tensor(ai::TensorShape({3, 4, 5, 6}), 0.1f, -0.05f);
        const ai::Tensor dy_small =
            make_patterned_tensor(ai::TensorShape({3, 6, 5, 6}), 0.08f, 0.03f);
        conv.zero_grad();
        static_cast<void>(conv.forward(x_small));
        const ai::Tensor dx_small_fast = conv.backward(dy_small);
        dw_im2col.fill(0.0f);
        if (use_bias) {
            db_im2col.fill(0.0f);
        }
        const ai::Tensor dx_small_im2col = ai::detail::conv2d_backward_im2col(dy_small,
                                                                              x_small,
                                                                              conv.weight().data,
                                                                              dw_im2col,
                                                                              db_ptr,
                                                                              {1, 1},
                                                                              {0, 0},
                                                                              {1, 1},
                                                                              workspace,
                                                                              &grad_ws);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_small_fast, dx_small_im2col, 1e-5f, 1e-5f),
                     "1x1 backward after shrinking batch must match im2col");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.weight().grad, dw_im2col, 1e-5f, 1e-5f),
                     "1x1 dW after shrinking batch must match im2col");

        // Verify NoGradGuard leaves cached_input_ empty and matches grad-enabled forward output.
        ai::Conv2D conv_ng(4, 6, 1, ai::InitStrategy::Xavier, 55U, {.use_bias = use_bias});
        if (use_bias) {
            conv_ng.parameters()[1]->data = conv.bias().data.clone();
        }
        ai::Tensor y_ng;
        {
            ai::NoGradGuard guard;
            y_ng = conv_ng.forward(x_small);
        }
        const ai::Tensor y_ref_small = conv.forward(x_small);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_ng, y_ref_small, 1e-6f, 0.0f),
                     "1x1 NoGradGuard forward must match grad-enabled forward");
        ai::test::expect_throws<std::logic_error>(
            [&]() { static_cast<void>(conv_ng.backward(dy_small)); },
            "1x1 backward after NoGradGuard-only forward must throw std::logic_error");

        // Verify non-contiguous permuted input works identically on the 1x1 fast-path.
        const ai::Tensor x_nc_base =
            make_patterned_tensor(ai::TensorShape({3, 5, 4, 6}), 0.1f, -0.05f);
        const ai::Tensor x_nc = x_nc_base.permute({0, 2, 1, 3});
        AI_CHECK_MSG(!x_nc.is_contiguous(), "permuted 1x1 input must be non-contiguous");
        conv.zero_grad();
        const ai::Tensor y_nc = conv.forward(x_nc);
        const ai::Tensor dx_nc = conv.backward(dy_small);
        const ai::Tensor dw_nc = conv.weight().grad.clone();
        const ai::Tensor db_nc = use_bias ? conv.bias().grad.clone() : ai::Tensor{};
        conv.zero_grad();
        const ai::Tensor y_c = conv.forward(x_nc.contiguous());
        const ai::Tensor dx_c = conv.backward(dy_small);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y_nc, y_c, 1e-6f, 0.0f),
                     "1x1 non-contiguous forward must match contiguous");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_nc, dx_c, 1e-6f, 0.0f),
                     "1x1 non-contiguous backward dX must match contiguous");
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dw_nc, conv.weight().grad, 1e-6f, 0.0f),
                     "1x1 non-contiguous backward dW must match contiguous");
        if (use_bias) {
            AI_CHECK_MSG(ai::test::tensors_approx_equal(db_nc, conv.bias().grad, 1e-6f, 0.0f),
                         "1x1 non-contiguous backward db must match contiguous");
        }

        // Verify single-sample (B=1) repeated backward accumulation and zero_grad().
        const ai::Tensor x_b1 = make_patterned_tensor(ai::TensorShape({1, 4, 3, 4}), 0.1f, 0.01f);
        const ai::Tensor dy_b1 =
            make_patterned_tensor(ai::TensorShape({1, 6, 3, 4}), 0.07f, -0.02f);
        conv.zero_grad();
        static_cast<void>(conv.forward(x_b1));
        const ai::Tensor dx_b1_1 = conv.backward(dy_b1);
        const ai::Tensor dw_b1_1 = conv.weight().grad.clone();
        const ai::Tensor db_b1_1 = use_bias ? conv.bias().grad.clone() : ai::Tensor{};
        const ai::Tensor dx_b1_2 = conv.backward(dy_b1);
        const ai::Tensor dx_b1_3 = conv.backward(dy_b1);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_b1_2, dx_b1_1, 0.0f, 0.0f) &&
                         ai::test::tensors_approx_equal(dx_b1_3, dx_b1_1, 0.0f, 0.0f),
                     "1x1 B=1 repeated backward dX must match bitwise");
        ai::Tensor dw_b1_3x = dw_b1_1.clone();
        for (std::size_t i = 0; i < dw_b1_3x.numel(); ++i) {
            dw_b1_3x.data()[i] *= 3.0f;
        }
        AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.weight().grad, dw_b1_3x, 1e-5f, 1e-5f),
                     "1x1 B=1 triple backward must accumulate 3x dW");
        if (use_bias) {
            ai::Tensor db_b1_3x = db_b1_1.clone();
            for (std::size_t i = 0; i < db_b1_3x.numel(); ++i) {
                db_b1_3x.data()[i] *= 3.0f;
            }
            AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.bias().grad, db_b1_3x, 1e-5f, 1e-5f),
                         "1x1 B=1 triple backward must accumulate 3x db");
        }
        conv.zero_grad();
        AI_CHECK_MSG(ai::test::tensors_approx_equal(
                         conv.weight().grad, ai::Tensor(conv.weight().shape(), 0.0f), 0.0f, 0.0f),
                     "1x1 zero_grad must clear weight grad");
        if (use_bias) {
            AI_CHECK_MSG(ai::test::tensors_approx_equal(
                             conv.bias().grad, ai::Tensor(conv.bias().shape(), 0.0f), 0.0f, 0.0f),
                         "1x1 zero_grad must clear bias grad");
        }
    }
}

void test_im2col_workspace_and_grad_buffer_reuse() {
    const ai::Size2D stride{1, 1};
    const ai::Size2D padding{1, 1};
    const ai::Size2D dilation{1, 1};

    ai::Conv2D conv(3, 5, 3, ai::InitStrategy::He, 321U, {.padding = padding, .use_bias = true});
    conv.parameters()[1]->data =
        ai::Tensor(ai::TensorShape({5}), {0.1f, -0.2f, 0.3f, -0.4f, 0.25f});
    const ai::Tensor& w = conv.weight().data;
    const ai::Tensor& b = conv.bias().data;

    ai::Tensor workspace;
    ai::detail::Conv2DBackwardWorkspace grad_ws;

    const ai::Tensor x_large = make_patterned_tensor(ai::TensorShape({4, 3, 8, 8}), 0.09f, -0.03f);
    const ai::Tensor dy_large = make_patterned_tensor(ai::TensorShape({4, 5, 8, 8}), 0.06f, 0.02f);

    const ai::Tensor y_large_1 =
        ai::detail::conv2d_forward_im2col(x_large, w, &b, stride, padding, dilation, workspace);
    AI_CHECK_MSG(!workspace.empty(), "im2col workspace must be allocated on first forward");
    const float* const ws_ptr = workspace.data();
    const std::size_t ws_numel = workspace.numel();

    ai::Tensor dw_reuse(w.shape(), 0.0f);
    ai::Tensor db_reuse(b.shape(), 0.0f);
    const ai::Tensor dx_large_1 = ai::detail::conv2d_backward_im2col(
        dy_large, x_large, w, dw_reuse, &db_reuse, stride, padding, dilation, workspace, &grad_ws);
    AI_CHECK_MSG(workspace.data() == ws_ptr && workspace.numel() == ws_numel,
                 "im2col backward must reuse forward workspace without reallocation");
    AI_CHECK_MSG(!grad_ws.db_scratch.empty(),
                 "db_scratch must be allocated when bias_grad != null");
    const double* const db_ptr = grad_ws.db_scratch.data();
    const std::size_t db_size = grad_ws.db_scratch.size();
    const bool has_dw_scratch = !grad_ws.dw_scratch.empty();
    const float* const dw_ptr = has_dw_scratch ? grad_ws.dw_scratch.data() : nullptr;
    const std::size_t dw_numel = has_dw_scratch ? grad_ws.dw_scratch.numel() : 0U;

    // Repeated call with identical shape must retain pointers and match a fresh workspace call.
    const ai::Tensor y_large_2 =
        ai::detail::conv2d_forward_im2col(x_large, w, &b, stride, padding, dilation, workspace);
    dw_reuse.fill(0.0f);
    db_reuse.fill(0.0f);
    const ai::Tensor dx_large_2 = ai::detail::conv2d_backward_im2col(
        dy_large, x_large, w, dw_reuse, &db_reuse, stride, padding, dilation, workspace, &grad_ws);
    AI_CHECK_MSG(workspace.data() == ws_ptr && workspace.numel() == ws_numel,
                 "repeated im2col calls must reuse workspace capacity");
    AI_CHECK_MSG(grad_ws.db_scratch.data() == db_ptr && grad_ws.db_scratch.size() == db_size,
                 "repeated im2col backward must reuse db_scratch without reallocation");
    if (has_dw_scratch) {
        AI_CHECK_MSG(grad_ws.dw_scratch.data() == dw_ptr && grad_ws.dw_scratch.numel() == dw_numel,
                     "repeated im2col backward must reuse dw_scratch without reallocation");
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_large_1, y_large_2, 0.0f, 0.0f),
                 "repeated im2col forward must match bitwise");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_large_1, dx_large_2, 0.0f, 0.0f),
                 "repeated im2col backward dX must match bitwise");

    // Shrinking batch and spatial dims must retain capacity and match fresh-workspace results.
    const ai::Tensor x_small = make_patterned_tensor(ai::TensorShape({2, 3, 4, 4}), 0.11f, 0.04f);
    const ai::Tensor dy_small = make_patterned_tensor(ai::TensorShape({2, 5, 4, 4}), 0.05f, -0.01f);
    const ai::Tensor y_small_reuse =
        ai::detail::conv2d_forward_im2col(x_small, w, &b, stride, padding, dilation, workspace);
    dw_reuse.fill(0.0f);
    db_reuse.fill(0.0f);
    const ai::Tensor dx_small_reuse = ai::detail::conv2d_backward_im2col(
        dy_small, x_small, w, dw_reuse, &db_reuse, stride, padding, dilation, workspace, &grad_ws);
    AI_CHECK_MSG(workspace.data() == ws_ptr && workspace.numel() == ws_numel,
                 "shrinking im2col input must retain workspace without reallocation");
    AI_CHECK_MSG(grad_ws.db_scratch.data() == db_ptr && grad_ws.db_scratch.size() == db_size,
                 "shrinking im2col backward must retain db_scratch without reallocation");
    if (has_dw_scratch) {
        AI_CHECK_MSG(grad_ws.dw_scratch.data() == dw_ptr && grad_ws.dw_scratch.numel() == dw_numel,
                     "shrinking im2col backward must retain dw_scratch without reallocation");
    }

    ai::Tensor fresh_ws;
    const ai::Tensor y_small_fresh =
        ai::detail::conv2d_forward_im2col(x_small, w, &b, stride, padding, dilation, fresh_ws);
    ai::Tensor dw_fresh(w.shape(), 0.0f);
    ai::Tensor db_fresh(b.shape(), 0.0f);
    const ai::Tensor dx_small_fresh = ai::detail::conv2d_backward_im2col(
        dy_small, x_small, w, dw_fresh, &db_fresh, stride, padding, dilation, fresh_ws, nullptr);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_small_reuse, y_small_fresh, 0.0f, 0.0f),
                 "reused workspace forward must match fresh workspace after shrink");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_small_reuse, dx_small_fresh, 0.0f, 0.0f),
                 "reused workspace backward dX must match fresh workspace after shrink");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dw_reuse, dw_fresh, 1e-6f, 1e-6f),
                 "reused workspace backward dW must match fresh workspace after shrink");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(db_reuse, db_fresh, 1e-6f, 1e-6f),
                 "reused workspace backward db must match fresh workspace after shrink");

    // Growing beyond initial capacity must expand cleanly and preserve exact parity.
    const ai::Tensor x_bigger =
        make_patterned_tensor(ai::TensorShape({4, 3, 10, 10}), 0.07f, -0.02f);
    const ai::Tensor dy_bigger =
        make_patterned_tensor(ai::TensorShape({4, 5, 10, 10}), 0.04f, 0.03f);
    const ai::Tensor y_big_reuse =
        ai::detail::conv2d_forward_im2col(x_bigger, w, &b, stride, padding, dilation, workspace);
    AI_CHECK_MSG(workspace.numel() > ws_numel, "workspace must grow when shape exceeds capacity");
    dw_reuse.fill(0.0f);
    db_reuse.fill(0.0f);
    const ai::Tensor dx_big_reuse = ai::detail::conv2d_backward_im2col(dy_bigger,
                                                                       x_bigger,
                                                                       w,
                                                                       dw_reuse,
                                                                       &db_reuse,
                                                                       stride,
                                                                       padding,
                                                                       dilation,
                                                                       workspace,
                                                                       &grad_ws);
    ai::Tensor fresh_big_ws;
    const ai::Tensor y_big_fresh =
        ai::detail::conv2d_forward_im2col(x_bigger, w, &b, stride, padding, dilation, fresh_big_ws);
    dw_fresh.fill(0.0f);
    db_fresh.fill(0.0f);
    const ai::Tensor dx_big_fresh = ai::detail::conv2d_backward_im2col(dy_bigger,
                                                                       x_bigger,
                                                                       w,
                                                                       dw_fresh,
                                                                       &db_fresh,
                                                                       stride,
                                                                       padding,
                                                                       dilation,
                                                                       fresh_big_ws,
                                                                       nullptr);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_big_reuse, y_big_fresh, 0.0f, 0.0f),
                 "reused workspace forward must match fresh workspace after grow");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx_big_reuse, dx_big_fresh, 0.0f, 0.0f),
                 "reused workspace backward dX must match fresh workspace after grow");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dw_reuse, dw_fresh, 1e-6f, 1e-6f),
                 "reused workspace backward dW must match fresh workspace after grow");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(db_reuse, db_fresh, 1e-6f, 1e-6f),
                 "reused workspace backward db must match fresh workspace after grow");
}

void run_conv_grad_check(ai::Size2D kernel,
                         ai::Conv2DOptions opts,
                         const ai::TensorShape& in_shape,
                         std::uint32_t seed,
                         const char* label) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 1e-3f;
    constexpr float kRelTol = 2e-3f;

    ai::Conv2D conv(
        static_cast<Eigen::Index>(in_shape[1]), 3, kernel, ai::InitStrategy::Xavier, seed, opts);
    auto params = conv.parameters();
    if (opts.use_bias) {
        params[1]->data = ai::Tensor(ai::TensorShape({3}), {0.15f, -0.2f, 0.3f});
    }

    ai::Tensor x = make_patterned_tensor(in_shape, 0.08f, -0.02f);
    conv.zero_grad();
    const ai::Tensor y_ref = conv.forward(x);
    const ai::Tensor upstream = make_patterned_tensor(y_ref.shape(), 0.07f, 0.04f);

    const ai::Tensor analytic_dx = conv.backward(upstream);
    const ai::Tensor analytic_dw = conv.weight().grad.clone();
    const ai::Tensor analytic_db = opts.use_bias ? conv.bias().grad.clone() : ai::Tensor{};

    ai::test::check_finite_diff(
        x,
        analytic_dx,
        [&]() { return ai::test::weighted_loss(conv.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        label);
    ai::test::check_finite_diff(
        params[0]->data,
        analytic_dw,
        [&]() { return ai::test::weighted_loss(conv.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        label);
    if (opts.use_bias) {
        ai::test::check_finite_diff(
            params[1]->data,
            analytic_db,
            [&]() { return ai::test::weighted_loss(conv.forward(x), upstream); },
            kEps,
            kAbsTol,
            kRelTol,
            label);
    }
}

void test_finite_difference_gradients() {
    run_conv_grad_check(3,
                        {.stride = 2, .padding = 1, .dilation = 2, .use_bias = true},
                        ai::TensorShape({2, 2, 6, 5}),
                        101U,
                        "Conv2D 3x3 dilated padded strided grad mismatch");
    run_conv_grad_check(3,
                        {.stride = 1, .padding = 1, .dilation = 1, .use_bias = false},
                        ai::TensorShape({2, 2, 4, 4}),
                        102U,
                        "Conv2D 3x3 no-bias grad mismatch");
    run_conv_grad_check(1,
                        {.stride = 1, .padding = 0, .dilation = 1, .use_bias = true},
                        ai::TensorShape({2, 3, 4, 3}),
                        103U,
                        "Conv2D 1x1 fast-path with bias grad mismatch");
    run_conv_grad_check(1,
                        {.stride = 1, .padding = 0, .dilation = 1, .use_bias = false},
                        ai::TensorShape({2, 3, 4, 3}),
                        104U,
                        "Conv2D 1x1 fast-path no-bias grad mismatch");
}

void test_accumulation_non_contiguous_and_no_grad() {
    ai::Conv2D conv(2, 3, 3, ai::InitStrategy::He, 77U, {.padding = 1, .use_bias = true});
    const ai::Tensor x1 = make_patterned_tensor(ai::TensorShape({2, 2, 4, 4}), 0.1f, 0.0f);
    const ai::Tensor dy1 = make_patterned_tensor(ai::TensorShape({2, 3, 4, 4}), 0.05f, 0.02f);

    static_cast<void>(conv.forward(x1));
    static_cast<void>(conv.backward(dy1));
    const ai::Tensor dw1 = conv.weight().grad.clone();
    const ai::Tensor db1 = conv.bias().grad.clone();

    // Second backward must accumulate rather than overwrite.
    static_cast<void>(conv.backward(dy1));
    ai::Tensor dw_expected = dw1.clone();
    ai::Tensor db_expected = db1.clone();
    for (std::size_t i = 0; i < dw_expected.numel(); ++i) {
        dw_expected.data()[i] *= 2.0f;
    }
    for (std::size_t i = 0; i < db_expected.numel(); ++i) {
        db_expected.data()[i] *= 2.0f;
    }
    AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.weight().grad, dw_expected, 1e-5f, 1e-5f),
                 "Conv2D weight grad must accumulate across backward calls");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.bias().grad, db_expected, 1e-5f, 1e-5f),
                 "Conv2D bias grad must accumulate across backward calls");

    conv.zero_grad();
    AI_CHECK_MSG(ai::test::tensors_approx_equal(
                     conv.weight().grad, ai::Tensor(conv.weight().shape(), 0.0f), 0.0f, 0.0f),
                 "zero_grad must clear weight grad");

    // Non-contiguous permuted input must match contiguous input.
    const ai::Tensor base = make_patterned_tensor(ai::TensorShape({2, 4, 2, 4}), 0.1f, 0.0f);
    const ai::Tensor x_nc = base.permute({0, 2, 1, 3});
    AI_CHECK_MSG(!x_nc.is_contiguous(), "permuted tensor must be non-contiguous");
    const ai::Tensor y_nc = conv.forward(x_nc);
    const ai::Tensor y_c = conv.forward(x_nc.contiguous());
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_nc, y_c, 1e-6f, 0.0f),
                 "non-contiguous forward must match contiguous forward");

    // Fresh module under NoGradGuard must reject subsequent backward().
    ai::Conv2D fresh(2, 3, 3, ai::InitStrategy::He, 88U, {.padding = 1});
    {
        ai::NoGradGuard guard;
        const ai::Tensor y_ng = fresh.forward(x1);
        AI_CHECK_MSG(y_ng.shape() == ai::TensorShape({2, 3, 4, 4}),
                     "NoGradGuard forward shape mismatch");
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(fresh.backward(dy1)); },
        "backward() after NoGradGuard-only forward must throw std::logic_error");
}

void test_error_handling_and_atomicity() {
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(0, 4, 3, ai::InitStrategy::He, 1U); }, "in_channels == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(4, -1, 3, ai::InitStrategy::He, 1U); }, "out_channels < 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(4, 4, {0, 3}, ai::InitStrategy::He, 1U); }, "kernel == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(4, 4, 3, ai::InitStrategy::He, 1U, {.stride = 0}); },
        "stride == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(4, 4, 3, ai::InitStrategy::He, 1U, {.padding = -1}); },
        "padding < 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(4, 4, 3, ai::InitStrategy::He, 1U, {.dilation = 0}); },
        "dilation == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Conv2D(4, 4, 3, static_cast<ai::InitStrategy>(99), 1U); },
        "invalid InitStrategy must throw");

    ai::Conv2D conv(3, 4, 3, ai::InitStrategy::He, 11U, {.padding = 0, .use_bias = true});
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            static_cast<void>(conv.backward(ai::Tensor(ai::TensorShape({1, 4, 2, 2}), 1.0f)));
        },
        "backward before forward must throw std::logic_error");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(conv.forward(ai::Tensor{})); }, "empty input must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(conv.forward(ai::Tensor(ai::TensorShape({2, 3, 4}), 1.0f))); },
        "rank != 4 input must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(conv.forward(ai::Tensor(ai::TensorShape({2, 2, 4, 4}), 1.0f))); },
        "channel mismatch must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(conv.forward(ai::Tensor(ai::TensorShape({2, 3, 2, 2}), 1.0f))); },
        "input smaller than kernel must throw");

    // Atomic backward failure when bias_.grad is corrupted must preserve weight_.grad.
    const ai::Tensor x(ai::TensorShape({1, 3, 4, 4}), 0.5f);
    const ai::Tensor dy(ai::TensorShape({1, 4, 2, 2}), 0.25f);
    static_cast<void>(conv.forward(x));
    static_cast<void>(conv.backward(dy));
    const ai::Tensor saved_w_grad = conv.weight().grad.clone();
    conv.parameters()[1]->grad = ai::Tensor(ai::TensorShape({1, 1}), 0.0f);
    ai::test::expect_throws<std::logic_error>([&]() { static_cast<void>(conv.backward(dy)); },
                                              "corrupted bias_.grad must throw std::logic_error");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(conv.weight().grad, saved_w_grad, 0.0f, 0.0f),
                 "weight_.grad must remain untouched on atomic failure");

    // Shape mismatch in backward().
    conv.parameters()[1]->grad = ai::Tensor(ai::TensorShape({4}), 0.0f);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(conv.backward(ai::Tensor(ai::TensorShape({1, 4, 3, 3}), 1.0f)));
        },
        "mismatched grad_output shape must throw std::invalid_argument");
}

}  // namespace

int main() {
    test_construction_options_and_discovery();
    test_init_reproducibility_and_variance();
    test_output_shapes_and_known_values();
    test_1x1_fast_path_matches_im2col_detail();
    test_im2col_workspace_and_grad_buffer_reuse();
    test_finite_difference_gradients();
    test_accumulation_non_contiguous_and_no_grad();
    test_error_handling_and_atomicity();

    std::cout << "Conv2D tests passed.\n";
    return 0;
}
