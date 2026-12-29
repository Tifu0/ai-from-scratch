#include "ai/schedulers.hpp"

#include "ai/optimizers.hpp"
#include "ai/parameter.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_abstract_v<ai::LRScheduler>, "ai::LRScheduler must be abstract");
static_assert(std::has_virtual_destructor_v<ai::LRScheduler>,
              "ai::LRScheduler must have a virtual destructor");
static_assert(!std::is_copy_constructible_v<ai::LRScheduler>);
static_assert(!std::is_copy_assignable_v<ai::LRScheduler>);
static_assert(!std::is_move_constructible_v<ai::LRScheduler>);
static_assert(!std::is_move_assignable_v<ai::LRScheduler>);

template <typename SchedT>
constexpr bool check_scheduler_traits() {
    static_assert(std::is_base_of_v<ai::LRScheduler, SchedT>,
                  "Scheduler must derive from ai::LRScheduler");
    static_assert(std::is_final_v<SchedT>, "Concrete scheduler must be final");
    static_assert(!std::is_copy_constructible_v<SchedT>);
    static_assert(!std::is_copy_assignable_v<SchedT>);
    static_assert(!std::is_move_constructible_v<SchedT>);
    static_assert(!std::is_move_assignable_v<SchedT>);
    return true;
}

static_assert(check_scheduler_traits<ai::StepLR>());
static_assert(check_scheduler_traits<ai::LinearWarmup>());
static_assert(check_scheduler_traits<ai::CosineAnnealingLR>());
static_assert(check_scheduler_traits<ai::WarmupCosineLR>());

float group_lr(const ai::Optimizer& opt, std::size_t idx) {
    const auto& lr = opt.param_groups().at(idx).lr;
    AI_CHECK_MSG(lr.has_value(), "param group lr must be populated");
    return lr.value_or(-1.0f);
}

void test_step_lr_exact_and_multi_group() {
    ai::Parameter p0(ai::TensorShape({1, 1}));
    ai::Parameter p1(ai::TensorShape({1, 1}));
    ai::SGD opt(ai::ParamGroups{
                    ai::ParamGroup{{&p0}, 0.1f, 0.0f},
                    ai::ParamGroup{{&p1}, 0.01f, 0.0f},
                },
                0.1f);

    ai::StepLR sched(opt, 3, 0.5f);
    AI_CHECK_MSG(sched.step_count() == 0, "initial step_count must be 0");
    AI_CHECK_MSG(sched.step_size() == 3, "step_size accessor mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(sched.gamma(), 0.5f, 1e-6f, 1e-5f), "gamma accessor mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), 0.1f, 1e-6f, 1e-5f), "step 0 group 0 lr");
    AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 1), 0.01f, 1e-6f, 1e-5f),
                 "step 0 group 1 lr");

    const std::vector<float> expected_scale{1.0f, 1.0f, 0.5f, 0.5f, 0.5f, 0.25f, 0.25f};
    for (std::size_t s = 1; s <= expected_scale.size(); ++s) {
        sched.step();
        AI_CHECK_MSG(sched.step_count() == s, "step_count mismatch");
        const float scale = expected_scale[s - 1];
        AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), 0.1f * scale, 1e-6f, 1e-5f),
                     "StepLR group 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 1), 0.01f * scale, 1e-6f, 1e-5f),
                     "StepLR group 1 mismatch");
    }
}

void test_linear_warmup_boundaries() {
    ai::Parameter p0(ai::TensorShape({1, 1}));
    ai::Parameter p1(ai::TensorShape({1, 1}));
    ai::AdamW opt(ai::ParamGroups{
                      ai::ParamGroup{{&p0}, 0.1f, 0.0f},
                      ai::ParamGroup{{&p1}, 0.02f, 0.0f},
                  },
                  0.1f);

    ai::LinearWarmup sched(opt, 4, 0.2f);
    AI_CHECK_MSG(sched.warmup_steps() == 4, "warmup_steps accessor mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(sched.start_factor(), 0.2f, 1e-6f, 1e-5f), "start_factor accessor mismatch");
    // At step = 0: start_factor * base_lr
    AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), 0.02f, 1e-6f, 1e-5f),
                 "step 0 warmup group 0");
    AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 1), 0.004f, 1e-6f, 1e-5f),
                 "step 0 warmup group 1");

    for (std::size_t s = 1; s <= 6; ++s) {
        sched.step();
        const double factor = (s >= 4) ? 1.0 : (0.2 + 0.8 * static_cast<double>(s) / 4.0);
        AI_CHECK_MSG(ai::test::approx_equal(
                         group_lr(opt, 0), static_cast<float>(0.1 * factor), 1e-6f, 1e-5f),
                     "LinearWarmup group 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(
                         group_lr(opt, 1), static_cast<float>(0.02 * factor), 1e-6f, 1e-5f),
                     "LinearWarmup group 1 mismatch");
    }

    // warmup_steps = 0 starts immediately at base_lr.
    ai::SGD sgd({&p0}, 0.5f);
    ai::LinearWarmup zero_warmup(sgd, 0, 0.0f);
    AI_CHECK_MSG(ai::test::approx_equal(sgd.lr(), 0.5f, 1e-6f, 1e-5f), "0-step warmup must keep base_lr at step 0");
    zero_warmup.step();
    AI_CHECK_MSG(ai::test::approx_equal(sgd.lr(), 0.5f, 1e-6f, 1e-5f), "0-step warmup must keep base_lr after step");
}

void test_cosine_annealing_boundaries_and_frozen_group() {
    ai::Parameter p0(ai::TensorShape({1, 1}));
    ai::Parameter p_frozen(ai::TensorShape({1, 1}));
    ai::SGD opt(ai::ParamGroups{
                    ai::ParamGroup{{&p0}, 0.1f, 0.0f},
                    ai::ParamGroup{{&p_frozen}, 0.0f, 0.0f},
                },
                0.1f);

    constexpr std::size_t kTotalSteps = 4;
    constexpr float kMinLr = 0.02f;
    ai::CosineAnnealingLR sched(opt, kTotalSteps, kMinLr);
    AI_CHECK_MSG(sched.total_steps() == kTotalSteps, "total_steps accessor mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(sched.min_lr(), kMinLr, 1e-6f, 1e-5f), "min_lr accessor mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), 0.1f, 1e-6f, 1e-5f),
                 "cosine step 0 must equal base_lr");
    AI_CHECK_MSG(group_lr(opt, 1) == 0.0f, "frozen group must remain 0.0f");

    constexpr double kPi = 3.14159265358979323846;
    for (std::size_t s = 1; s <= 6; ++s) {
        sched.step();
        const double p = static_cast<double>(std::min(s, kTotalSteps)) / static_cast<double>(kTotalSteps);
        const double expected =
            static_cast<double>(kMinLr) +
            (0.1 - static_cast<double>(kMinLr)) * 0.5 * (1.0 + std::cos(kPi * p));
        AI_CHECK_MSG(
            ai::test::approx_equal(group_lr(opt, 0), static_cast<float>(expected), 1e-6f, 1e-5f),
            "CosineAnnealingLR step mismatch (including step >= total_steps)");
        AI_CHECK_MSG(group_lr(opt, 1) == 0.0f, "frozen group must stay 0.0f even with min_lr > 0");
    }
    AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), kMinLr, 1e-6f, 1e-5f),
                 "CosineAnnealingLR must clamp at min_lr for step >= total_steps");
}

void test_warmup_cosine_boundaries() {
    ai::Parameter p0(ai::TensorShape({1, 1}));
    ai::Parameter p1(ai::TensorShape({1, 1}));
    ai::AdamW opt(ai::ParamGroups{
                      ai::ParamGroup{{&p0}, 0.1f, 0.0f},
                      ai::ParamGroup{{&p1}, 0.005f, 0.0f},
                  },
                  0.1f);

    constexpr std::size_t kWarmup = 2;
    constexpr std::size_t kTotal = 6;
    constexpr float kMinLr = 0.01f;
    constexpr float kStartFactor = 0.0f;
    ai::WarmupCosineLR sched(opt, kWarmup, kTotal, kMinLr, kStartFactor);

    AI_CHECK_MSG(group_lr(opt, 0) == 0.0f, "step=0 with start_factor=0 must be 0");
    AI_CHECK_MSG(group_lr(opt, 1) == 0.0f, "group 1 step=0 must be 0");

    constexpr double kPi = 3.14159265358979323846;
    for (std::size_t s = 1; s <= 8; ++s) {
        sched.step();
        auto expected_for = [&](double base) -> float {
            if (s < kWarmup) {
                return static_cast<float>(base * (static_cast<double>(s) / static_cast<double>(kWarmup)));
            }
            const double eta_min = std::min(static_cast<double>(kMinLr), base);
            if (s >= kTotal) {
                return static_cast<float>(eta_min);
            }
            const double p = static_cast<double>(s - kWarmup) / static_cast<double>(kTotal - kWarmup);
            return static_cast<float>(eta_min + (base - eta_min) * 0.5 * (1.0 + std::cos(kPi * p)));
        };
        AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), expected_for(0.1), 1e-6f, 1e-5f),
                     "WarmupCosineLR group 0 mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 1), expected_for(0.005), 1e-6f, 1e-5f),
                     "WarmupCosineLR group 1 (base < min_lr clamped) mismatch");
        if (s == kWarmup) {
            AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), 0.1f, 1e-6f, 1e-5f),
                         "end of warmup must reach exact base_lr");
        }
        if (s >= kTotal) {
            AI_CHECK_MSG(ai::test::approx_equal(group_lr(opt, 0), kMinLr, 1e-6f, 1e-5f),
                         "step >= total_steps must saturate at min_lr");
        }
    }
}

void test_scheduler_validation_errors_and_empty_groups() {
    ai::Parameter p(ai::TensorShape({1, 1}));
    ai::SGD opt({&p}, 0.1f);
    const float nan_val = std::numeric_limits<float>::quiet_NaN();

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::StepLR s(opt, 0, 0.5f); }, "StepLR step_size=0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::StepLR s(opt, 2, -0.1f); }, "StepLR negative gamma must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::StepLR s(opt, 2, nan_val); }, "StepLR NaN gamma must throw");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::LinearWarmup s(opt, 3, -0.1f); }, "LinearWarmup start_factor < 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::LinearWarmup s(opt, 3, 1.1f); }, "LinearWarmup start_factor > 1 must throw");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::CosineAnnealingLR s(opt, 0, 0.0f); }, "CosineAnnealingLR total_steps=0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::CosineAnnealingLR s(opt, 4, -0.01f); }, "CosineAnnealingLR min_lr < 0 must throw");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::WarmupCosineLR s(opt, 2, 0, 0.0f); }, "WarmupCosineLR total_steps=0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::WarmupCosineLR s(opt, 5, 4, 0.0f); }, "WarmupCosineLR warmup > total must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::WarmupCosineLR s(opt, 1, 4, -0.01f); }, "WarmupCosineLR min_lr < 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { ai::WarmupCosineLR s(opt, 1, 4, 0.0f, 1.5f); },
        "WarmupCosineLR start_factor > 1 must throw");

    ai::SGD empty_opt(ai::ParamGroups::from_vector({}), 0.1f);
    ai::StepLR empty_sched(empty_opt, 1, 0.5f);
    AI_CHECK_MSG(empty_sched.base_lrs().size() == 1 && ai::test::approx_equal(empty_sched.base_lrs()[0], 0.1f, 1e-6f, 1e-5f),
          "empty param groups should snapshot optimizer.lr()");
    empty_sched.step();
    AI_CHECK_MSG(ai::test::approx_equal(empty_opt.lr(), 0.05f, 1e-6f, 1e-5f),
          "empty param groups step() should update optimizer.lr()");
}

}  // namespace

int main() {
    try {
        test_step_lr_exact_and_multi_group();
        test_linear_warmup_boundaries();
        test_cosine_annealing_boundaries_and_frozen_group();
        test_warmup_cosine_boundaries();
        test_scheduler_validation_errors_and_empty_groups();

        std::cout << "Scheduler tests passed.\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "Unhandled exception in test_schedulers: " << err.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Unknown unhandled exception in test_schedulers\n";
        return 1;
    }
}
