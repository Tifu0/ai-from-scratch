#include "ai/normalization.hpp"
#include "ai/tensor.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

ai::Tensor make_random_tensor(const ai::TensorShape& shape,
                              std::uint32_t seed,
                              float low = -1.5f,
                              float high = 1.5f) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dist(rng);
    }
    return t;
}

bool all_finite(const ai::Tensor& t) {
    const ai::Tensor tc = t.contiguous();
    const float* p = tc.data();
    for (std::size_t i = 0; i < tc.numel(); ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

void test_layernorm_init_and_metadata() {
    ai::LayerNorm ln_aff(4, 1e-5f, true);
    AI_CHECK(ln_aff.normalized_dim() == 4);
    AI_CHECK(ai::test::approx_equal(ln_aff.eps(), 1e-5f, 1e-12f));
    AI_CHECK(ln_aff.has_affine());
    AI_CHECK(ln_aff.parameters().size() == 2);
    AI_CHECK(ln_aff.buffers().empty());
    const auto named = ln_aff.named_parameters();
    AI_CHECK(named.size() == 2);
    AI_CHECK(named[0].first == "gamma" && named[0].second == &ln_aff.gamma());
    AI_CHECK(named[1].first == "beta" && named[1].second == &ln_aff.beta());
    for (std::size_t i = 0; i < 4; ++i) {
        AI_CHECK(ln_aff.gamma().data.at({i}) == 1.0f);
        AI_CHECK(ln_aff.beta().data.at({i}) == 0.0f);
    }

    ai::LayerNorm ln_noaff(4, 1e-5f, false);
    AI_CHECK(!ln_noaff.has_affine());
    AI_CHECK(ln_noaff.parameters().empty());
    AI_CHECK(ln_noaff.named_parameters().empty());
    AI_CHECK(ln_noaff.buffers().empty());
    AI_CHECK(ln_noaff.gamma().empty());
    AI_CHECK(ln_noaff.beta().empty());
}

void test_rmsnorm_init_and_metadata() {
    ai::RMSNorm rms_aff(5, 1e-6f, true);
    AI_CHECK(rms_aff.normalized_dim() == 5);
    AI_CHECK(ai::test::approx_equal(rms_aff.eps(), 1e-6f, 1e-12f));
    AI_CHECK(rms_aff.has_affine());
    AI_CHECK(rms_aff.parameters().size() == 1);
    AI_CHECK(rms_aff.buffers().empty());
    const auto named = rms_aff.named_parameters();
    AI_CHECK(named.size() == 1);
    AI_CHECK(named[0].first == "gamma" && named[0].second == &rms_aff.gamma());
    for (std::size_t i = 0; i < 5; ++i) {
        AI_CHECK(rms_aff.gamma().data.at({i}) == 1.0f);
    }

    ai::RMSNorm rms_noaff(5, 1e-6f, false);
    AI_CHECK(!rms_noaff.has_affine());
    AI_CHECK(rms_noaff.parameters().empty());
    AI_CHECK(rms_noaff.named_parameters().empty());
    AI_CHECK(rms_noaff.gamma().empty());
}

void test_shapes_and_d_equals_1() {
    const std::vector<ai::TensorShape> shapes = {
        ai::TensorShape({6}),
        ai::TensorShape({3, 6}),
        ai::TensorShape({2, 4, 6}),
        ai::TensorShape({2, 2, 3, 6}),
    };
    for (std::size_t idx = 0; idx < shapes.size(); ++idx) {
        const auto& shape = shapes[idx];
        const ai::Tensor x = make_random_tensor(shape, 100U + static_cast<std::uint32_t>(idx));
        ai::LayerNorm ln(6);
        ai::RMSNorm rms(6);
        const ai::Tensor y_ln = ln.forward(x);
        const ai::Tensor y_rms = rms.forward(x);
        AI_CHECK(y_ln.shape() == shape && y_ln.is_contiguous());
        AI_CHECK(y_rms.shape() == shape && y_rms.is_contiguous());
        const ai::Tensor dy = make_random_tensor(shape, 200U + static_cast<std::uint32_t>(idx));
        AI_CHECK(ln.backward(dy).shape() == shape);
        AI_CHECK(rms.backward(dy).shape() == shape);

        // Verify LayerNorm row mean == 0 and variance ~= 1, RMSNorm RMS ~= 1
        const auto y_ln_mat =
            y_ln.as_row_major_matrix(static_cast<Eigen::Index>(y_ln.numel() / 6), 6);
        const auto y_rms_mat =
            y_rms.as_row_major_matrix(static_cast<Eigen::Index>(y_rms.numel() / 6), 6);
        for (Eigen::Index r = 0; r < y_ln_mat.rows(); ++r) {
            const double mean = y_ln_mat.row(r).cast<double>().mean();
            const double var = (y_ln_mat.row(r).array().cast<double>() - mean).square().mean();
            const double ms = y_rms_mat.row(r).array().cast<double>().square().mean();
            AI_CHECK(ai::test::approx_equal_double(mean, 0.0, 1e-5));
            AI_CHECK(ai::test::approx_equal_double(var, 1.0, 1e-4));
            AI_CHECK(ai::test::approx_equal_double(ms, 1.0, 1e-4));
        }
    }

    // D == 1 edge case
    ai::LayerNorm ln1(1, 1e-5f, true);
    const_cast<ai::Tensor&>(ln1.gamma().data).at({0}) = 3.0f;
    const_cast<ai::Tensor&>(ln1.beta().data).at({0}) = -2.0f;
    const ai::Tensor x1(ai::TensorShape({2, 1}), std::vector<float>{5.0f, -7.0f});
    const ai::Tensor y1 = ln1.forward(x1);
    AI_CHECK(ai::test::approx_equal(y1.at({0, 0}), -2.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(y1.at({1, 0}), -2.0f, 1e-6f));
    const ai::Tensor dy1(ai::TensorShape({2, 1}), std::vector<float>{1.5f, 2.5f});
    const ai::Tensor dx1 = ln1.backward(dy1);
    AI_CHECK(ai::test::approx_equal(dx1.at({0, 0}), 0.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(dx1.at({1, 0}), 0.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(ln1.gamma().grad.at({0}), 0.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(ln1.beta().grad.at({0}), 4.0f, 1e-6f));

    // RMSNorm D == 1 edge case (analytical double reference including zero row + FD check)
    constexpr float kRmsEps = 1e-5f;
    ai::RMSNorm rms1(1, kRmsEps, true);
    const_cast<ai::Tensor&>(rms1.gamma().data).at({0}) = 3.0f;
    const ai::Tensor xr1(ai::TensorShape({3, 1}), std::vector<float>{5.0f, -7.0f, 0.0f});
    const ai::Tensor dyr1(ai::TensorShape({3, 1}), std::vector<float>{1.5f, 2.5f, -0.5f});
    rms1.zero_grad();
    const ai::Tensor yr1 = rms1.forward(xr1);
    const ai::Tensor dxr1 = rms1.backward(dyr1);
    double ref_dgamma = 0.0;
    for (std::size_t r = 0; r < 3; ++r) {
        const double x_d = static_cast<double>(xr1.at({r, 0}));
        const double dy_d = static_cast<double>(dyr1.at({r, 0}));
        const double inv_rms = 1.0 / std::sqrt(x_d * x_d + static_cast<double>(kRmsEps));
        const double x_hat = x_d * inv_rms;
        const double y_ref = 3.0 * x_hat;
        const double c = (dy_d * 3.0) * x_hat;
        const double dx_ref = inv_rms * (dy_d * 3.0 - x_hat * c);
        ref_dgamma += dy_d * x_hat;
        AI_CHECK(ai::test::approx_equal(yr1.at({r, 0}), static_cast<float>(y_ref), 1e-5f));
        AI_CHECK(ai::test::approx_equal(dxr1.at({r, 0}), static_cast<float>(dx_ref), 1e-4f, 1e-4f));
    }
    AI_CHECK(
        ai::test::approx_equal(rms1.gamma().grad.at({0}), static_cast<float>(ref_dgamma), 1e-5f));

    ai::RMSNorm rms1_fd(1, 1e-3f, true);
    const_cast<ai::Tensor&>(rms1_fd.gamma().data).at({0}) = 2.0f;
    ai::Tensor xr_fd(ai::TensorShape({3, 1}), std::vector<float>{1.2f, -0.8f, 0.0f});
    const ai::Tensor wr_fd(ai::TensorShape({3, 1}), std::vector<float>{0.7f, -1.1f, 0.9f});
    rms1_fd.zero_grad();
    static_cast<void>(rms1_fd.forward(xr_fd));
    const ai::Tensor dx_fd = rms1_fd.backward(wr_fd);
    const ai::Tensor dg_fd = rms1_fd.gamma().grad.clone();
    auto eval_rms1 = [&]() {
        ai::NoGradGuard guard;
        return ai::test::weighted_loss(rms1_fd.forward(xr_fd), wr_fd);
    };
    ai::test::check_finite_diff(xr_fd, dx_fd, eval_rms1, 1e-3f, 1e-3f, 2e-3f, "RMSNorm D=1 dX");
    ai::test::check_finite_diff(const_cast<ai::Tensor&>(rms1_fd.gamma().data),
                                dg_fd,
                                eval_rms1,
                                1e-3f,
                                1e-3f,
                                2e-3f,
                                "RMSNorm D=1 dgamma");
}

void test_numerical_stability() {
    // Large constant offset for LayerNorm (two-pass double variance prevents cancellation)
    const ai::Tensor base = make_random_tensor(ai::TensorShape({2, 8}), 301U, -1.0f, 1.0f);
    ai::Tensor shifted(ai::TensorShape({2, 8}));
    for (std::size_t i = 0; i < base.numel(); ++i) {
        shifted.data()[i] = 1e5f + base.data()[i];
    }
    ai::LayerNorm ln(8, 1e-5f, false);
    const ai::Tensor y_base = ln.forward(base);
    const ai::Tensor y_shifted = ln.forward(shifted);
    AI_CHECK(all_finite(y_shifted));
    AI_CHECK(ai::test::tensors_approx_equal(y_base, y_shifted, 2e-2f, 2e-2f));

    // Large magnitude for RMSNorm (cast to double before squaring prevents float overflow)
    const ai::Tensor big(
        ai::TensorShape({2, 4}),
        std::vector<float>{1e20f, -2e20f, 3e20f, -1e20f, 5e19f, 5e19f, -5e19f, 5e19f});
    ai::RMSNorm rms(4, 1e-6f, false);
    const ai::Tensor y_big = rms.forward(big);
    AI_CHECK(all_finite(y_big));
    const ai::Tensor dy_big = make_random_tensor(ai::TensorShape({2, 4}), 302U);
    const ai::Tensor dx_big = rms.backward(dy_big);
    AI_CHECK(all_finite(dx_big));
}

void test_non_contiguous_no_grad_and_accumulation() {
    const ai::Tensor raw = make_random_tensor(ai::TensorShape({2, 5, 3}), 401U);
    const ai::Tensor view = raw.permute({0, 2, 1});
    AI_CHECK(!view.is_contiguous());

    ai::LayerNorm ln(5);
    ai::RMSNorm rms(5);
    const ai::Tensor ln_view = ln.forward(view);
    const ai::Tensor ln_contig = ln.forward(view.contiguous());
    AI_CHECK(ai::test::tensors_approx_equal(ln_view, ln_contig, 1e-6f, 0.0f));

    const ai::Tensor rms_view = rms.forward(view);
    const ai::Tensor rms_contig = rms.forward(view.contiguous());
    AI_CHECK(ai::test::tensors_approx_equal(rms_view, rms_contig, 1e-6f, 0.0f));

    // NoGradGuard does not populate cache
    {
        ai::LayerNorm fresh_ln(5);
        ai::RMSNorm fresh_rms(5);
        {
            ai::NoGradGuard guard;
            AI_CHECK(fresh_ln.forward(view).shape() == view.shape());
            AI_CHECK(fresh_rms.forward(view).shape() == view.shape());
        }
        const ai::Tensor dy = make_random_tensor(view.shape(), 402U);
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(fresh_ln.backward(dy)); },
            "LayerNorm backward after NoGradGuard must throw");
        ai::test::expect_throws<std::logic_error>(
            [&] { static_cast<void>(fresh_rms.backward(dy)); },
            "RMSNorm backward after NoGradGuard must throw");
    }

    // Exact additive gradient accumulation (dg1 + dg2) & zero_grad for LayerNorm and RMSNorm
    const ai::Tensor dy1 = make_random_tensor(view.shape(), 403U);
    const ai::Tensor dy2 = make_random_tensor(view.shape(), 404U);

    ln.zero_grad();
    static_cast<void>(ln.forward(view));
    static_cast<void>(ln.backward(dy1));
    const ai::Tensor ln_dg1 = ln.gamma().grad.clone();
    const ai::Tensor ln_db1 = ln.beta().grad.clone();
    ln.zero_grad();
    static_cast<void>(ln.forward(view));
    static_cast<void>(ln.backward(dy2));
    const ai::Tensor ln_dg2 = ln.gamma().grad.clone();
    const ai::Tensor ln_db2 = ln.beta().grad.clone();

    ln.zero_grad();
    static_cast<void>(ln.forward(view));
    static_cast<void>(ln.backward(dy1));
    static_cast<void>(ln.backward(dy2));
    for (std::size_t i = 0; i < 5; ++i) {
        AI_CHECK(ai::test::approx_equal(
            ln.gamma().grad.at({i}), ln_dg1.at({i}) + ln_dg2.at({i}), 1e-5f));
        AI_CHECK(
            ai::test::approx_equal(ln.beta().grad.at({i}), ln_db1.at({i}) + ln_db2.at({i}), 1e-5f));
    }
    ln.zero_grad();
    for (std::size_t i = 0; i < 5; ++i) {
        AI_CHECK(ln.gamma().grad.at({i}) == 0.0f);
        AI_CHECK(ln.beta().grad.at({i}) == 0.0f);
    }

    rms.zero_grad();
    static_cast<void>(rms.forward(view));
    static_cast<void>(rms.backward(dy1));
    const ai::Tensor rms_dg1 = rms.gamma().grad.clone();
    rms.zero_grad();
    static_cast<void>(rms.forward(view));
    static_cast<void>(rms.backward(dy2));
    const ai::Tensor rms_dg2 = rms.gamma().grad.clone();

    rms.zero_grad();
    static_cast<void>(rms.forward(view));
    static_cast<void>(rms.backward(dy1));
    static_cast<void>(rms.backward(dy2));
    for (std::size_t i = 0; i < 5; ++i) {
        AI_CHECK(ai::test::approx_equal(
            rms.gamma().grad.at({i}), rms_dg1.at({i}) + rms_dg2.at({i}), 1e-5f));
    }
    rms.zero_grad();
    for (std::size_t i = 0; i < 5; ++i) {
        AI_CHECK(rms.gamma().grad.at({i}) == 0.0f);
    }
}

void test_error_paths() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    ai::test::expect_throws<std::invalid_argument>([] { ai::LayerNorm ln(0); },
                                                   "LayerNorm dim <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::LayerNorm ln(4, 0.0f); },
                                                   "LayerNorm eps <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { ai::LayerNorm ln(4, nan_v); },
                                                   "LayerNorm NaN eps must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { ai::LayerNorm ln(4, inf_v); },
                                                   "LayerNorm Inf eps must throw");

    ai::test::expect_throws<std::invalid_argument>([] { ai::RMSNorm rms(0); },
                                                   "RMSNorm dim <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::RMSNorm rms(4, 0.0f); },
                                                   "RMSNorm eps == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::RMSNorm rms(4, -1e-6f); },
                                                   "RMSNorm negative eps must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { ai::RMSNorm rms(4, nan_v); },
                                                   "RMSNorm NaN eps must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { ai::RMSNorm rms(4, inf_v); },
                                                   "RMSNorm +Inf eps must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { ai::RMSNorm rms(4, -inf_v); },
                                                   "RMSNorm -Inf eps must throw");

    ai::LayerNorm ln(4);
    ai::RMSNorm rms(4);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(ln.forward(ai::Tensor())); }, "LayerNorm empty input must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(ln.forward(ai::Tensor(ai::TensorShape({2, 3})))); },
        "LayerNorm wrong dim must throw");
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(ln.backward(ai::Tensor(ai::TensorShape({2, 4})))); },
        "LayerNorm backward before forward must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rms.forward(ai::Tensor())); }, "RMSNorm empty input must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rms.forward(ai::Tensor(ai::TensorShape({2, 3})))); },
        "RMSNorm wrong dim must throw");
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(rms.backward(ai::Tensor(ai::TensorShape({2, 4})))); },
        "RMSNorm backward before forward must throw");

    const ai::Tensor x = make_random_tensor(ai::TensorShape({2, 4}), 501U);
    static_cast<void>(ln.forward(x));
    static_cast<void>(rms.forward(x));
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(ln.backward(ai::Tensor(ai::TensorShape({2, 5})))); },
        "LayerNorm backward shape mismatch must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rms.backward(ai::Tensor(ai::TensorShape({2, 5})))); },
        "RMSNorm backward shape mismatch must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rms.backward(ai::Tensor())); },
        "RMSNorm empty grad_output must throw");

    // Corrupted gamma.data invariant must throw std::logic_error in RMSNorm forward & backward.
    ai::RMSNorm rms_bad_data(4);
    const_cast<ai::Tensor&>(rms_bad_data.gamma().data) = ai::Tensor(ai::TensorShape({2}), 1.0f);
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(rms_bad_data.forward(x)); },
        "RMSNorm forward with corrupted gamma.data must throw");
    ai::RMSNorm rms_bad_bwd(4);
    static_cast<void>(rms_bad_bwd.forward(x));
    const_cast<ai::Tensor&>(rms_bad_bwd.gamma().data) = ai::Tensor(ai::TensorShape({2}), 1.0f);
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(rms_bad_bwd.backward(x)); },
        "RMSNorm backward with corrupted gamma.data must throw");
}

void test_atomic_parameter_validation() {
    ai::LayerNorm ln(4);
    const ai::Tensor x = make_random_tensor(ai::TensorShape({2, 4}), 601U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({2, 4}), 602U);
    // forward() does not touch or validate .grad, so corrupted .grad must not fail forward().
    auto& beta_mut = const_cast<ai::Parameter&>(ln.beta());
    beta_mut.grad = ai::Tensor(ai::TensorShape({2}));  // corrupt shape
    const ai::Tensor y_ln = ln.forward(x);
    AI_CHECK(y_ln.shape() == x.shape());
    const ai::Tensor gamma_grad_before = ln.gamma().grad.clone();
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(ln.backward(dy)); },
                                              "LayerNorm backward with corrupted beta must throw");
    AI_CHECK(ai::test::tensors_approx_equal(ln.gamma().grad, gamma_grad_before, 0.0f, 0.0f));

    ai::RMSNorm rms(4);
    auto& rms_gamma_mut = const_cast<ai::Parameter&>(rms.gamma());
    rms_gamma_mut.grad = ai::Tensor(ai::TensorShape({2}));  // corrupt shape
    const ai::Tensor y_rms = rms.forward(x);
    AI_CHECK(y_rms.shape() == x.shape());
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(rms.backward(dy)); },
                                              "RMSNorm backward with corrupted gamma must throw");
}

void test_large_batch_parallel_parity() {
    // Exercise multi-row shapes above OpenMP thresholds against a direct double reference.
    const ai::TensorShape shape({4, 64, 64});
    const ai::Tensor x = make_random_tensor(shape, 650U, -2.0f, 2.0f);
    const ai::Tensor dy = make_random_tensor(shape, 651U, -1.0f, 1.0f);
    const ai::Tensor gamma_init = make_random_tensor(ai::TensorShape({64}), 652U, 0.5f, 1.5f);
    const ai::Tensor beta_init = make_random_tensor(ai::TensorShape({64}), 653U, -0.5f, 0.5f);

    ai::LayerNorm ln(64, 1e-5f, true);
    const_cast<ai::Tensor&>(ln.gamma().data).copy_from(gamma_init);
    const_cast<ai::Tensor&>(ln.beta().data).copy_from(beta_init);
    ln.zero_grad();
    const ai::Tensor y_ln = ln.forward(x);
    const ai::Tensor dx_ln = ln.backward(dy);

    ai::RMSNorm rms(64, 1e-6f, true);
    const_cast<ai::Tensor&>(rms.gamma().data).copy_from(gamma_init);
    rms.zero_grad();
    const ai::Tensor y_rms = rms.forward(x);
    const ai::Tensor dx_rms = rms.backward(dy);

    const std::size_t rows = std::size_t{4} * std::size_t{64};
    const std::size_t dim = 64;
    std::vector<double> ref_ln_dg(dim, 0.0);
    std::vector<double> ref_ln_db(dim, 0.0);
    std::vector<double> ref_rms_dg(dim, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* xr = x.data() + r * dim;
        const float* dyr = dy.data() + r * dim;
        double mean = 0.0;
        double ms = 0.0;
        for (std::size_t j = 0; j < dim; ++j) {
            const double xv = static_cast<double>(xr[j]);
            mean += xv;
            ms += xv * xv;
        }
        mean /= static_cast<double>(dim);
        ms /= static_cast<double>(dim);
        double var = 0.0;
        for (std::size_t j = 0; j < dim; ++j) {
            const double d = static_cast<double>(xr[j]) - mean;
            var += d * d;
        }
        var /= static_cast<double>(dim);
        const double inv_std = 1.0 / std::sqrt(var + 1e-5);
        const double inv_rms = 1.0 / std::sqrt(ms + 1e-6);
        double s1 = 0.0;
        double s2 = 0.0;
        double c_rms = 0.0;
        for (std::size_t j = 0; j < dim; ++j) {
            const double g = static_cast<double>(gamma_init.data()[j]);
            const double b = static_cast<double>(beta_init.data()[j]);
            const double dy_v = static_cast<double>(dyr[j]);
            const double xh_ln = (static_cast<double>(xr[j]) - mean) * inv_std;
            const double xh_rms = static_cast<double>(xr[j]) * inv_rms;
            AI_CHECK(ai::test::approx_equal(
                y_ln.data()[r * dim + j], static_cast<float>(xh_ln * g + b), 1e-5f));
            AI_CHECK(ai::test::approx_equal(
                y_rms.data()[r * dim + j], static_cast<float>(xh_rms * g), 1e-5f));
            ref_ln_dg[j] += dy_v * xh_ln;
            ref_ln_db[j] += dy_v;
            ref_rms_dg[j] += dy_v * xh_rms;
            const double dy_t = dy_v * g;
            s1 += dy_t;
            s2 += dy_t * xh_ln;
            c_rms += dy_t * xh_rms;
        }
        c_rms /= static_cast<double>(dim);
        const double coeff = inv_std / static_cast<double>(dim);
        for (std::size_t j = 0; j < dim; ++j) {
            const double g = static_cast<double>(gamma_init.data()[j]);
            const double dy_t = static_cast<double>(dyr[j]) * g;
            const double xh_ln = (static_cast<double>(xr[j]) - mean) * inv_std;
            const double xh_rms = static_cast<double>(xr[j]) * inv_rms;
            const float expected_dx_ln =
                static_cast<float>(coeff * (static_cast<double>(dim) * dy_t - s1 - xh_ln * s2));
            const float expected_dx_rms = static_cast<float>(inv_rms * (dy_t - xh_rms * c_rms));
            AI_CHECK(ai::test::approx_equal(dx_ln.data()[r * dim + j], expected_dx_ln, 1e-5f));
            AI_CHECK(ai::test::approx_equal(dx_rms.data()[r * dim + j], expected_dx_rms, 1e-5f));
        }
    }
    for (std::size_t j = 0; j < dim; ++j) {
        AI_CHECK(ai::test::approx_equal(
            ln.gamma().grad.data()[j], static_cast<float>(ref_ln_dg[j]), 1e-4f));
        AI_CHECK(ai::test::approx_equal(
            ln.beta().grad.data()[j], static_cast<float>(ref_ln_db[j]), 1e-4f));
        AI_CHECK(ai::test::approx_equal(
            rms.gamma().grad.data()[j], static_cast<float>(ref_rms_dg[j]), 1e-4f));
    }
}

void test_finite_difference_gradients() {
    const ai::TensorShape shape({2, 3, 5});
    const ai::Tensor weights = make_random_tensor(shape, 701U, -1.0f, 1.0f);

    // LayerNorm affine
    {
        ai::LayerNorm ln(5, 1e-4f, true);
        ai::Tensor gamma_init = make_random_tensor(ai::TensorShape({5}), 702U, 0.5f, 1.5f);
        ai::Tensor beta_init = make_random_tensor(ai::TensorShape({5}), 703U, -0.5f, 0.5f);
        const_cast<ai::Tensor&>(ln.gamma().data).copy_from(gamma_init);
        const_cast<ai::Tensor&>(ln.beta().data).copy_from(beta_init);
        ai::Tensor x = make_random_tensor(shape, 704U, -1.0f, 1.0f);

        ln.zero_grad();
        const ai::Tensor y = ln.forward(x);
        const ai::Tensor dx = ln.backward(weights);
        const ai::Tensor dgamma = ln.gamma().grad.clone();
        const ai::Tensor dbeta = ln.beta().grad.clone();

        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(ln.forward(x), weights);
        };
        ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 1e-3f, 2e-3f, "LayerNorm dX");
        ai::test::check_finite_diff(const_cast<ai::Tensor&>(ln.gamma().data),
                                    dgamma,
                                    eval_loss,
                                    1e-3f,
                                    1e-3f,
                                    2e-3f,
                                    "LayerNorm dgamma");
        ai::test::check_finite_diff(const_cast<ai::Tensor&>(ln.beta().data),
                                    dbeta,
                                    eval_loss,
                                    1e-3f,
                                    1e-3f,
                                    2e-3f,
                                    "LayerNorm dbeta");
    }

    // LayerNorm non-affine
    {
        ai::LayerNorm ln(5, 1e-4f, false);
        ai::Tensor x = make_random_tensor(shape, 705U, -1.0f, 1.0f);
        const ai::Tensor y = ln.forward(x);
        static_cast<void>(y);
        const ai::Tensor dx = ln.backward(weights);
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(ln.forward(x), weights);
        };
        ai::test::check_finite_diff(
            x, dx, eval_loss, 1e-3f, 1e-3f, 2e-3f, "LayerNorm non-affine dX");
    }

    // RMSNorm affine
    {
        ai::RMSNorm rms(5, 1e-4f, true);
        const ai::Tensor gamma_init = make_random_tensor(ai::TensorShape({5}), 706U, 0.5f, 1.5f);
        const_cast<ai::Tensor&>(rms.gamma().data).copy_from(gamma_init);
        ai::Tensor x = make_random_tensor(shape, 707U, -1.0f, 1.0f);

        rms.zero_grad();
        static_cast<void>(rms.forward(x));
        const ai::Tensor dx = rms.backward(weights);
        const ai::Tensor dgamma = rms.gamma().grad.clone();

        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(rms.forward(x), weights);
        };
        ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 1e-3f, 2e-3f, "RMSNorm dX");
        ai::test::check_finite_diff(const_cast<ai::Tensor&>(rms.gamma().data),
                                    dgamma,
                                    eval_loss,
                                    1e-3f,
                                    1e-3f,
                                    2e-3f,
                                    "RMSNorm dgamma");
    }

    // RMSNorm non-affine
    {
        ai::RMSNorm rms(5, 1e-4f, false);
        ai::Tensor x = make_random_tensor(shape, 708U, -1.0f, 1.0f);
        static_cast<void>(rms.forward(x));
        const ai::Tensor dx = rms.backward(weights);
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(rms.forward(x), weights);
        };
        ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 1e-3f, 2e-3f, "RMSNorm non-affine dX");
    }
}

}  // namespace

int main() {
    test_layernorm_init_and_metadata();
    test_rmsnorm_init_and_metadata();
    test_shapes_and_d_equals_1();
    test_numerical_stability();
    test_non_contiguous_no_grad_and_accumulation();
    test_error_paths();
    test_atomic_parameter_validation();
    test_large_batch_parallel_parity();
    test_finite_difference_gradients();
    return 0;
}
