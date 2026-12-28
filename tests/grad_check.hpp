#pragma once

#include "ai/tensor.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::test {

template <typename ExceptionType, typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        threw = true;
    }
    AI_CHECK_MSG(threw, message);
}

[[nodiscard]] inline bool approx_equal(float a,
                                       float b,
                                       float abs_tol = 1e-5f,
                                       float rel_tol = 0.0f) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    const float diff = std::abs(a - b);
    const float scale = std::max(std::abs(a), std::abs(b));
    return diff <= abs_tol || diff <= rel_tol * scale;
}

[[nodiscard]] inline bool approx_equal_double(double a,
                                              double b,
                                              double abs_tol = 1e-9,
                                              double rel_tol = 0.0) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    const double diff = std::abs(a - b);
    const double scale = std::max(std::abs(a), std::abs(b));
    return diff <= abs_tol || diff <= rel_tol * scale;
}

[[nodiscard]] inline bool tensors_approx_equal(const ai::Tensor& a,
                                               const ai::Tensor& b,
                                               float abs_tol = 1e-4f,
                                               float rel_tol = 1e-3f) {
    if (a.shape() != b.shape()) {
        return false;
    }
    if (a.empty()) {
        return true;
    }
    const ai::Tensor ac = a.contiguous();
    const ai::Tensor bc = b.contiguous();
    const float* pa = ac.data();
    const float* pb = bc.data();
    for (std::size_t i = 0; i < ac.numel(); ++i) {
        if (!approx_equal(pa[i], pb[i], abs_tol, rel_tol)) {
            return false;
        }
    }
    return true;
}

namespace detail {

struct ScalarRestoreGuard {
    float* slot;
    float value;

    ScalarRestoreGuard(float* s, float v) noexcept : slot(s), value(v) {}
    ScalarRestoreGuard(const ScalarRestoreGuard&) = delete;
    ScalarRestoreGuard& operator=(const ScalarRestoreGuard&) = delete;
    ScalarRestoreGuard(ScalarRestoreGuard&&) = delete;
    ScalarRestoreGuard& operator=(ScalarRestoreGuard&&) = delete;
    ~ScalarRestoreGuard() noexcept {
        *slot = value;
    }
};

struct BufferRestoreGuard {
    float* dst;
    const std::vector<float>& backup;

    BufferRestoreGuard(float* d, const std::vector<float>& b) noexcept : dst(d), backup(b) {}
    BufferRestoreGuard(const BufferRestoreGuard&) = delete;
    BufferRestoreGuard& operator=(const BufferRestoreGuard&) = delete;
    BufferRestoreGuard(BufferRestoreGuard&&) = delete;
    BufferRestoreGuard& operator=(BufferRestoreGuard&&) = delete;
    ~BufferRestoreGuard() noexcept {
        std::copy(backup.begin(), backup.end(), dst);
    }
};

}  // namespace detail

[[nodiscard]] inline double weighted_loss(const ai::Tensor& output, const ai::Tensor& weights) {
    AI_CHECK_MSG(output.shape() == weights.shape(), "weighted_loss shapes must match");
    if (output.empty()) {
        return 0.0;
    }
    const ai::Tensor oc = output.contiguous();
    const ai::Tensor wc = weights.contiguous();
    double sum = 0.0;
    const float* po = oc.data();
    const float* pw = wc.data();
    for (std::size_t i = 0; i < oc.numel(); ++i) {
        sum += static_cast<double>(po[i]) * static_cast<double>(pw[i]);
    }
    return sum;
}

template <typename EvalLossFn, typename SkipPred>
void check_finite_diff(ai::Tensor& target,
                       const ai::Tensor& analytic_grad,
                       EvalLossFn&& eval_loss,
                       float eps,
                       float abs_tol,
                       float rel_tol,
                       const char* message,
                       SkipPred&& should_skip) {
    AI_CHECK_MSG(!target.empty(), "check_finite_diff target must not be empty");
    AI_CHECK_MSG(target.is_contiguous(), "check_finite_diff target must be contiguous");
    AI_CHECK_MSG(analytic_grad.shape() == target.shape(),
                 "check_finite_diff analytic_grad shape mismatch");

    const ai::Tensor grad_c = analytic_grad.contiguous();
    float* target_ptr = target.data();
    const float* grad_ptr = grad_c.data();
    const double two_eps = 2.0 * static_cast<double>(eps);

    for (std::size_t i = 0; i < target.numel(); ++i) {
        const float orig = target_ptr[i];
        if (should_skip(orig)) {
            continue;
        }
        double lp = 0.0;
        double lm = 0.0;
        {
            const detail::ScalarRestoreGuard restore(&target_ptr[i], orig);
            target_ptr[i] = orig + eps;
            lp = static_cast<double>(eval_loss());
            target_ptr[i] = orig - eps;
            lm = static_cast<double>(eval_loss());
        }

        const float numerical = static_cast<float>((lp - lm) / two_eps);
        AI_CHECK_MSG(approx_equal(grad_ptr[i], numerical, abs_tol, rel_tol), message);
    }
}

template <typename EvalLossFn>
void check_finite_diff(ai::Tensor& target,
                       const ai::Tensor& analytic_grad,
                       EvalLossFn&& eval_loss,
                       float eps = 1e-3f,
                       float abs_tol = 1e-4f,
                       float rel_tol = 1e-3f,
                       const char* message = "finite-difference gradient mismatch") {
    check_finite_diff(target,
                      analytic_grad,
                      std::forward<EvalLossFn>(eval_loss),
                      eps,
                      abs_tol,
                      rel_tol,
                      message,
                      [](float) noexcept { return false; });
}

template <typename EvalLossFn>
void check_directional_finite_diff(ai::Tensor& target,
                                   const ai::Tensor& analytic_grad,
                                   EvalLossFn&& eval_loss,
                                   std::uint32_t seed = 1337U,
                                   std::size_t num_directions = 4,
                                   float eps = 1e-3f,
                                   float abs_tol = 1e-3f,
                                   float rel_tol = 2e-3f,
                                   const char* message = "directional finite-difference mismatch") {
    AI_CHECK_MSG(!target.empty(), "check_directional_finite_diff target must not be empty");
    AI_CHECK_MSG(target.is_contiguous(), "check_directional_finite_diff target must be contiguous");
    AI_CHECK_MSG(analytic_grad.shape() == target.shape(),
                 "check_directional_finite_diff analytic_grad shape mismatch");
    AI_CHECK_MSG(num_directions > 0, "num_directions must be positive");

    const std::size_t n = target.numel();
    const ai::Tensor grad_c = analytic_grad.contiguous();
    const float* grad_ptr = grad_c.data();
    float* target_ptr = target.data();

    std::vector<float> orig_copy(target_ptr, target_ptr + n);
    std::vector<double> dir(n);
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double two_eps = 2.0 * static_cast<double>(eps);
    const double eps_d = static_cast<double>(eps);

    for (std::size_t d = 0; d < num_directions; ++d) {
        double norm_sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            dir[i] = normal(rng);
            norm_sq += dir[i] * dir[i];
        }
        if (norm_sq == 0.0) {
            dir[0] = 1.0;
            norm_sq = 1.0;
        }
        const double inv_norm = 1.0 / std::sqrt(norm_sq);
        double analytic_proj = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            dir[i] *= inv_norm;
            analytic_proj += static_cast<double>(grad_ptr[i]) * dir[i];
        }

        double lp = 0.0;
        double lm = 0.0;
        {
            const detail::BufferRestoreGuard restore(target_ptr, orig_copy);
            for (std::size_t i = 0; i < n; ++i) {
                target_ptr[i] =
                    static_cast<float>(static_cast<double>(orig_copy[i]) + eps_d * dir[i]);
            }
            lp = static_cast<double>(eval_loss());

            for (std::size_t i = 0; i < n; ++i) {
                target_ptr[i] =
                    static_cast<float>(static_cast<double>(orig_copy[i]) - eps_d * dir[i]);
            }
            lm = static_cast<double>(eval_loss());
        }

        const float numeric_proj = static_cast<float>((lp - lm) / two_eps);
        AI_CHECK_MSG(
            approx_equal(static_cast<float>(analytic_proj), numeric_proj, abs_tol, rel_tol),
            message);
    }
}

}  // namespace ai::test
