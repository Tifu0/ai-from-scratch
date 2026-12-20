/**
 * @file schedulers.hpp
 * @brief Learning rate schedulers operating over decoupled Optimizer instances.
 */

#pragma once

#include "ai/optimizers.hpp"

#include <cstddef>
#include <vector>

namespace ai {

namespace detail {
struct CheckpointAccess;
}  // namespace detail

/**
 * @brief Abstract base class for deterministic learning-rate schedulers.
 *
 * Captures each parameter group's initial base learning rate from an Optimizer at
 * construction and updates learning rates proportionally across groups on each step().
 * The referenced Optimizer must outlive the scheduler. Copying and moving are deleted
 * to preserve reference integrity and prevent object slicing.
 */
class LRScheduler {
public:
    /**
     * @brief Virtual destructor enabling safe polymorphic deletion.
     */
    virtual ~LRScheduler() = default;

    LRScheduler(const LRScheduler&) = delete;
    LRScheduler& operator=(const LRScheduler&) = delete;
    LRScheduler(LRScheduler&&) = delete;
    LRScheduler& operator=(LRScheduler&&) = delete;

    /**
     * @brief Advances the schedule by one step and updates optimizer learning rates.
     */
    void step();

    /**
     * @brief Returns the number of completed step() calls.
     * @return Step count (0 immediately after construction).
     */
    [[nodiscard]] std::size_t step_count() const noexcept;

    /**
     * @brief Returns the initial learning rates snapshotted per parameter group at construction.
     * @return Const reference to the ordered base learning rates vector.
     */
    [[nodiscard]] const std::vector<float>& base_lrs() const noexcept;

    /**
     * @brief Returns the currently active learning rates from the attached optimizer.
     * @return Vector of active learning rates per parameter group (or `{optimizer.lr()}` if
     *         the optimizer has zero parameter groups).
     */
    [[nodiscard]] std::vector<float> get_last_lr() const;

protected:
    /**
     * @brief Constructs a scheduler bound to an existing optimizer and snapshots its base rates.
     * @param optimizer Non-owning reference to an Optimizer that must outlive this scheduler.
     */
    explicit LRScheduler(Optimizer& optimizer);

    /**
     * @brief Applies compute_group_lr() for the current step_count() to all optimizer groups.
     */
    void apply_current_step();

    /**
     * @brief Computes the learning rate for a single parameter group at a given step.
     * @param group_index Zero-based parameter group index.
     * @param base_lr Initial learning rate snapshotted for this group.
     * @param step Current schedule step index (>= 0).
     * @return Computed finite non-negative learning rate for the group.
     */
    [[nodiscard]] virtual float compute_group_lr(std::size_t group_index,
                                                 float base_lr,
                                                 std::size_t step) const = 0;

private:
    friend struct detail::CheckpointAccess;

    Optimizer& optimizer_;
    std::vector<float> base_lrs_;
    std::size_t step_count_{0};
};

/**
 * @brief Step-decay learning-rate scheduler multiplying rates by gamma every step_size steps.
 *
 * Computes `base_lr * gamma^(floor(step / step_size))` in double precision for each group.
 */
class StepLR final : public LRScheduler {
public:
    /**
     * @brief Constructs a StepLR scheduler and applies step 0 rates to the optimizer.
     * @param optimizer Target optimizer whose learning rates will be scheduled.
     * @param step_size Period in steps between multiplicative decays (must be > 0).
     * @param gamma Multiplicative decay factor (must be finite and >= 0.0f).
     * @throws std::invalid_argument If step_size == 0, or gamma is non-finite or < 0.0f.
     */
    StepLR(Optimizer& optimizer, std::size_t step_size, float gamma = 0.1f);

    /**
     * @brief Returns the decay period in steps.
     * @return Positive step period.
     */
    [[nodiscard]] std::size_t step_size() const noexcept;

    /**
     * @brief Returns the multiplicative decay factor.
     * @return Finite non-negative gamma factor.
     */
    [[nodiscard]] float gamma() const noexcept;

private:
    friend struct detail::CheckpointAccess;

    [[nodiscard]] float compute_group_lr(std::size_t group_index,
                                         float base_lr,
                                         std::size_t step) const override;

    std::size_t step_size_;
    float gamma_;
};

/**
 * @brief Linear warmup scheduler ramping rates from `start_factor * base_lr` to `base_lr`.
 *
 * Applies `base_lr * (start_factor + (1 - start_factor) * step / warmup_steps)` for
 * `step < warmup_steps`, and holds `base_lr` once `step >= warmup_steps` or `warmup_steps == 0`.
 */
class LinearWarmup final : public LRScheduler {
public:
    /**
     * @brief Constructs a LinearWarmup scheduler and applies step 0 rates to the optimizer.
     * @param optimizer Target optimizer whose learning rates will be scheduled.
     * @param warmup_steps Number of linear warmup steps (0 disables warmup).
     * @param start_factor Initial multiplier at step 0 in [0.0f, 1.0f].
     * @throws std::invalid_argument If start_factor is non-finite or outside [0.0f, 1.0f].
     */
    LinearWarmup(Optimizer& optimizer, std::size_t warmup_steps, float start_factor = 0.0f);

    /**
     * @brief Returns the configured number of warmup steps.
     * @return Warmup step count.
     */
    [[nodiscard]] std::size_t warmup_steps() const noexcept;

    /**
     * @brief Returns the initial warmup multiplier at step 0.
     * @return Start factor in [0.0f, 1.0f].
     */
    [[nodiscard]] float start_factor() const noexcept;

private:
    friend struct detail::CheckpointAccess;

    [[nodiscard]] float compute_group_lr(std::size_t group_index,
                                         float base_lr,
                                         std::size_t step) const override;

    std::size_t warmup_steps_;
    float start_factor_;
};

/**
 * @brief Cosine annealing scheduler decaying smoothly from `base_lr` to `min(min_lr, base_lr)`.
 *
 * Follows a half-cosine curve over `[0, total_steps]` and saturates at the group-clamped
 * floor `min(min_lr, base_lr)` for all `step >= total_steps`.
 */
class CosineAnnealingLR final : public LRScheduler {
public:
    /**
     * @brief Constructs a CosineAnnealingLR scheduler and applies step 0 rates to the optimizer.
     * @param optimizer Target optimizer whose learning rates will be scheduled.
     * @param total_steps Total number of annealing steps (must be > 0).
     * @param min_lr Minimum floor learning rate (must be finite and >= 0.0f); clamped per group
     *        to `min(min_lr, base_lr)` so frozen or lower-LR groups never increase.
     * @throws std::invalid_argument If total_steps == 0, or min_lr is non-finite or < 0.0f.
     */
    CosineAnnealingLR(Optimizer& optimizer, std::size_t total_steps, float min_lr = 0.0f);

    /**
     * @brief Returns the total number of annealing steps.
     * @return Positive total step count.
     */
    [[nodiscard]] std::size_t total_steps() const noexcept;

    /**
     * @brief Returns the configured global floor learning rate.
     * @return Finite non-negative minimum learning rate.
     */
    [[nodiscard]] float min_lr() const noexcept;

private:
    friend struct detail::CheckpointAccess;

    [[nodiscard]] float compute_group_lr(std::size_t group_index,
                                         float base_lr,
                                         std::size_t step) const override;

    std::size_t total_steps_;
    float min_lr_;
};

/**
 * @brief Combined linear warmup followed by cosine annealing decay.
 *
 * Linearly ramps from `start_factor * base_lr` to `base_lr` during `[0, warmup_steps)`,
 * then decays along a half-cosine curve to `min(min_lr, base_lr)` over
 * `[warmup_steps, total_steps]` and saturates at that floor for `step >= total_steps`
 * (or holds `base_lr` if `warmup_steps == total_steps`).
 */
class WarmupCosineLR final : public LRScheduler {
public:
    /**
     * @brief Constructs a WarmupCosineLR scheduler and applies step 0 rates to the optimizer.
     * @param optimizer Target optimizer whose learning rates will be scheduled.
     * @param warmup_steps Number of linear warmup steps (must satisfy `warmup_steps <= total_steps`).
     * @param total_steps Total schedule steps including warmup (must be > 0).
     * @param min_lr Minimum floor learning rate (must be finite and >= 0.0f); clamped per group
     *        to `min(min_lr, base_lr)`.
     * @param start_factor Initial warmup multiplier at step 0 in [0.0f, 1.0f].
     * @throws std::invalid_argument If total_steps == 0, warmup_steps > total_steps, min_lr is
     *         non-finite or < 0.0f, or start_factor is non-finite or outside [0.0f, 1.0f].
     */
    WarmupCosineLR(Optimizer& optimizer,
                   std::size_t warmup_steps,
                   std::size_t total_steps,
                   float min_lr = 0.0f,
                   float start_factor = 0.0f);

    /**
     * @brief Returns the configured number of warmup steps.
     * @return Warmup step count.
     */
    [[nodiscard]] std::size_t warmup_steps() const noexcept;

    /**
     * @brief Returns the total number of schedule steps.
     * @return Positive total step count.
     */
    [[nodiscard]] std::size_t total_steps() const noexcept;

    /**
     * @brief Returns the configured global floor learning rate.
     * @return Finite non-negative minimum learning rate.
     */
    [[nodiscard]] float min_lr() const noexcept;

    /**
     * @brief Returns the initial warmup multiplier at step 0.
     * @return Start factor in [0.0f, 1.0f].
     */
    [[nodiscard]] float start_factor() const noexcept;

private:
    friend struct detail::CheckpointAccess;

    [[nodiscard]] float compute_group_lr(std::size_t group_index,
                                         float base_lr,
                                         std::size_t step) const override;

    std::size_t warmup_steps_;
    std::size_t total_steps_;
    float min_lr_;
    float start_factor_;
};

}  // namespace ai
