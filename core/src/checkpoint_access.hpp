#pragma once

#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ai::detail {

enum class OptimizerKind : std::uint8_t { SGD = 1, Adam = 2, AdamW = 3 };

enum class SchedulerKind : std::uint8_t {
    StepLR = 1,
    LinearWarmup = 2,
    CosineAnnealingLR = 3,
    WarmupCosineLR = 4
};

struct GroupSnapshot {
    float lr{0.0f};
    float weight_decay{0.0f};
    std::uint32_t param_count{0};
};

struct OptimizerSnapshot {
    OptimizerKind kind{OptimizerKind::SGD};
    std::uint64_t step_count{0};
    float default_lr{0.0f};
    float default_weight_decay{0.0f};
    std::vector<GroupSnapshot> groups;

    // SGD fields
    float momentum{0.0f};
    bool nesterov{false};
    std::vector<Tensor> velocities;

    // Adam / AdamW fields
    float beta1{0.9f};
    float beta2{0.999f};
    float eps{1e-8f};
    std::vector<Tensor> m;
    std::vector<Tensor> v;
};

struct SchedulerSnapshot {
    SchedulerKind kind{SchedulerKind::StepLR};
    std::uint64_t step_count{0};
    std::vector<float> base_lrs;

    std::uint64_t step_size{0};
    float gamma{0.0f};
    std::uint64_t warmup_steps{0};
    std::uint64_t total_steps{0};
    float min_lr{0.0f};
    float start_factor{0.0f};
};

struct CheckpointAccess {
    [[nodiscard]] static OptimizerSnapshot snapshot_optimizer(const Optimizer& optimizer);
    static void validate_optimizer_snapshot_domain(const OptimizerSnapshot& snapshot);
    static void validate_optimizer_snapshot(const Optimizer& target,
                                            const OptimizerSnapshot& snapshot);
    static void commit_optimizer_snapshot(Optimizer& target, OptimizerSnapshot&& snapshot) noexcept;

    [[nodiscard]] static const Optimizer& scheduler_optimizer(
        const LRScheduler& scheduler) noexcept;
    [[nodiscard]] static SchedulerSnapshot snapshot_scheduler(const LRScheduler& scheduler);
    static void validate_scheduler_snapshot_domain(const SchedulerSnapshot& snapshot);
    static void validate_scheduler_snapshot(const LRScheduler& target,
                                            const SchedulerSnapshot& snapshot,
                                            const Optimizer* effective_optimizer);
    static void commit_scheduler_snapshot(LRScheduler& target,
                                          SchedulerSnapshot&& snapshot) noexcept;
};

}  // namespace ai::detail
