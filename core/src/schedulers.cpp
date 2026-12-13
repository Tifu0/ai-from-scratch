#include "ai/schedulers.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ai {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::size_t validate_positive_steps(std::size_t steps, const char* name) {
    if (steps == 0) {
        throw std::invalid_argument(std::string("Scheduler ") + name + " must be > 0");
    }
    return steps;
}

float validate_non_negative_finite(float value, const char* name) {
    if (!std::isfinite(value) || value < 0.0f) {
        throw std::invalid_argument(
            std::string("Scheduler ") + name + " must be finite and non-negative");
    }
    return value;
}

float validate_start_factor(float value) {
    if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
        throw std::invalid_argument(
            "Scheduler start_factor must be finite and in [0.0, 1.0]");
    }
    return value;
}

float linear_warmup_lr(float base_lr,
                       std::size_t step,
                       std::size_t warmup_steps,
                       float start_factor) {
    if (warmup_steps == 0 || step >= warmup_steps) {
        return base_lr;
    }
    const double sf = static_cast<double>(start_factor);
    const double progress = static_cast<double>(step) / static_cast<double>(warmup_steps);
    const double factor = sf + (1.0 - sf) * progress;
    return static_cast<float>(static_cast<double>(base_lr) * factor);
}

float cosine_decay_lr(float base_lr,
                      float min_lr,
                      std::size_t elapsed,
                      std::size_t decay_steps) {
    const double base_d = static_cast<double>(base_lr);
    const double eta_min = std::min(static_cast<double>(min_lr), base_d);
    if (elapsed >= decay_steps) {
        return static_cast<float>(eta_min);
    }
    if (elapsed == 0) {
        return base_lr;
    }
    const double progress = static_cast<double>(elapsed) / static_cast<double>(decay_steps);
    const double cosine = 0.5 * (1.0 + std::cos(kPi * progress));
    return static_cast<float>(eta_min + (base_d - eta_min) * cosine);
}

}  // namespace

LRScheduler::LRScheduler(Optimizer& optimizer) : optimizer_(optimizer) {
    const auto& groups = optimizer_.param_groups();
    if (groups.empty()) {
        base_lrs_.push_back(optimizer_.lr());
    } else {
        base_lrs_.reserve(groups.size());
        for (const ParamGroup& group : groups) {
            base_lrs_.push_back(group.lr.value_or(optimizer_.lr()));
        }
    }
}

void LRScheduler::step() {
    ++step_count_;
    apply_current_step();
}

std::size_t LRScheduler::step_count() const noexcept {
    return step_count_;
}

const std::vector<float>& LRScheduler::base_lrs() const noexcept {
    return base_lrs_;
}

std::vector<float> LRScheduler::get_last_lr() const {
    const auto& groups = optimizer_.param_groups();
    if (groups.empty()) {
        return {optimizer_.lr()};
    }
    std::vector<float> lrs;
    lrs.reserve(groups.size());
    for (const ParamGroup& group : groups) {
        lrs.push_back(group.lr.value_or(optimizer_.lr()));
    }
    return lrs;
}

void LRScheduler::apply_current_step() {
    if (optimizer_.param_groups().empty()) {
        optimizer_.set_lr(compute_group_lr(0, base_lrs_[0], step_count_));
        return;
    }
    const std::size_t count = optimizer_.num_param_groups();
    for (std::size_t i = 0; i < count; ++i) {
        optimizer_.set_group_lr(i, compute_group_lr(i, base_lrs_[i], step_count_));
    }
}

StepLR::StepLR(Optimizer& optimizer, std::size_t step_size, float gamma)
    : LRScheduler(optimizer),
      step_size_(validate_positive_steps(step_size, "step_size")),
      gamma_(validate_non_negative_finite(gamma, "gamma")) {
    apply_current_step();
}

std::size_t StepLR::step_size() const noexcept {
    return step_size_;
}

float StepLR::gamma() const noexcept {
    return gamma_;
}

float StepLR::compute_group_lr(std::size_t, float base_lr, std::size_t step) const {
    const std::size_t exponent = step / step_size_;
    if (exponent == 0) {
        return base_lr;
    }
    const double factor = std::pow(static_cast<double>(gamma_), static_cast<double>(exponent));
    return static_cast<float>(static_cast<double>(base_lr) * factor);
}

LinearWarmup::LinearWarmup(Optimizer& optimizer, std::size_t warmup_steps, float start_factor)
    : LRScheduler(optimizer),
      warmup_steps_(warmup_steps),
      start_factor_(validate_start_factor(start_factor)) {
    apply_current_step();
}

std::size_t LinearWarmup::warmup_steps() const noexcept {
    return warmup_steps_;
}

float LinearWarmup::start_factor() const noexcept {
    return start_factor_;
}

float LinearWarmup::compute_group_lr(std::size_t, float base_lr, std::size_t step) const {
    return linear_warmup_lr(base_lr, step, warmup_steps_, start_factor_);
}

CosineAnnealingLR::CosineAnnealingLR(Optimizer& optimizer, std::size_t total_steps, float min_lr)
    : LRScheduler(optimizer),
      total_steps_(validate_positive_steps(total_steps, "total_steps")),
      min_lr_(validate_non_negative_finite(min_lr, "min_lr")) {
    apply_current_step();
}

std::size_t CosineAnnealingLR::total_steps() const noexcept {
    return total_steps_;
}

float CosineAnnealingLR::min_lr() const noexcept {
    return min_lr_;
}

float CosineAnnealingLR::compute_group_lr(std::size_t, float base_lr, std::size_t step) const {
    return cosine_decay_lr(base_lr, min_lr_, step, total_steps_);
}

WarmupCosineLR::WarmupCosineLR(Optimizer& optimizer,
                               std::size_t warmup_steps,
                               std::size_t total_steps,
                               float min_lr,
                               float start_factor)
    : LRScheduler(optimizer),
      warmup_steps_(warmup_steps),
      total_steps_(validate_positive_steps(total_steps, "total_steps")),
      min_lr_(validate_non_negative_finite(min_lr, "min_lr")),
      start_factor_(validate_start_factor(start_factor)) {
    if (warmup_steps_ > total_steps_) {
        throw std::invalid_argument("Scheduler warmup_steps must be <= total_steps");
    }
    apply_current_step();
}

std::size_t WarmupCosineLR::warmup_steps() const noexcept {
    return warmup_steps_;
}

std::size_t WarmupCosineLR::total_steps() const noexcept {
    return total_steps_;
}

float WarmupCosineLR::min_lr() const noexcept {
    return min_lr_;
}

float WarmupCosineLR::start_factor() const noexcept {
    return start_factor_;
}

float WarmupCosineLR::compute_group_lr(std::size_t, float base_lr, std::size_t step) const {
    if (step < warmup_steps_) {
        return linear_warmup_lr(base_lr, step, warmup_steps_, start_factor_);
    }
    if (warmup_steps_ == total_steps_) {
        return base_lr;
    }
    return cosine_decay_lr(base_lr, min_lr_, step - warmup_steps_, total_steps_ - warmup_steps_);
}

}  // namespace ai
