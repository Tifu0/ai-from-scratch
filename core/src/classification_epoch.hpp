#pragma once

#include "ai/data.hpp"
#include "ai/losses.hpp"
#include "ai/metrics.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/trainer.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace ai::detail {

template <typename LossFn>
EvaluationResult run_classification_epoch(Module& model,
                                          DataLoader& loader,
                                          LossFn& loss_fn,
                                          bool reset_loader,
                                          const char* caller_name,
                                          Optimizer* optimizer = nullptr,
                                          int epoch = 0,
                                          std::size_t* global_step = nullptr,
                                          std::size_t grad_accum_steps = 1,
                                          std::optional<double> max_grad_norm = std::nullopt,
                                          LRScheduler* scheduler = nullptr,
                                          SchedulerStepMode scheduler_step_mode =
                                              SchedulerStepMode::PerEpoch,
                                          const StepCallback& on_step = {}) {
    if (loader.num_batches() <= 0) {
        throw std::invalid_argument(
            std::string(caller_name) + " requires loader.num_batches() > 0");
    }

    if (reset_loader) {
        loader.reset();
    }

    double total_loss = 0.0;
    Eigen::Index total_samples = 0;
    Eigen::Index correct_samples = 0;
    const Reduction reduction = loss_fn.reduction();
    const std::optional<int> ignore_index = loss_fn.ignore_index();

    const std::size_t num_batches = static_cast<std::size_t>(loader.num_batches());
    const Eigen::Index batch_size = loader.batch_size();
    const Eigen::Index epoch_total_samples =
        loader.drop_last() ? (loader.num_batches() * batch_size) : loader.dataset_size();

    std::size_t batch_idx = 0;
    std::size_t window_start = 0;
    std::size_t micro_idx = 0;
    std::size_t epoch_step = 0;
    Eigen::Index window_total_samples = 0;
    Eigen::Index window_valid_samples = 0;
    double window_loss_sum = 0.0;

    while (loader.has_next()) {
        if (optimizer != nullptr && micro_idx == 0) {
            optimizer->zero_grad();
            window_start = batch_idx;
            window_valid_samples = 0;
            window_loss_sum = 0.0;
            const std::size_t window_end = std::min(window_start + grad_accum_steps, num_batches);
            const Eigen::Index end_sample =
                std::min(static_cast<Eigen::Index>(window_end) * batch_size, epoch_total_samples);
            window_total_samples =
                end_sample - static_cast<Eigen::Index>(window_start) * batch_size;
        }

        const Batch batch = loader.next();
        const Eigen::MatrixXf logits = model.forward(batch.inputs);
        const float batch_loss = loss_fn.forward(logits, batch.targets);

        const Eigen::Index batch_samples = batch.inputs.rows();
        const Eigen::Index valid_samples =
            ignore_index.has_value() ? (batch.targets.array() != *ignore_index).count()
                                     : batch_samples;

        if (optimizer != nullptr) {
            if (reduction == Reduction::Sum) {
                static_cast<void>(model.backward(loss_fn.backward()));
            } else if (!ignore_index.has_value()) {
                if (batch_samples == window_total_samples) {
                    static_cast<void>(model.backward(loss_fn.backward()));
                } else {
                    const float scale = static_cast<float>(
                        static_cast<double>(batch_samples) /
                        static_cast<double>(window_total_samples));
                    static_cast<void>(model.backward(loss_fn.backward() * scale));
                }
            } else {
                if (grad_accum_steps == 1 || valid_samples == 0) {
                    static_cast<void>(model.backward(loss_fn.backward()));
                } else {
                    const float unscale = static_cast<float>(valid_samples);
                    static_cast<void>(model.backward(loss_fn.backward() * unscale));
                }
            }
        }

        if (reduction == Reduction::Mean) {
            const double weighted = static_cast<double>(batch_loss) * static_cast<double>(valid_samples);
            total_loss += weighted;
            window_loss_sum += weighted;
        } else {
            total_loss += static_cast<double>(batch_loss);
            window_loss_sum += static_cast<double>(batch_loss);
        }

        correct_samples += count_correct(logits, batch.targets, ignore_index);
        total_samples += valid_samples;
        window_valid_samples += valid_samples;

        const bool window_complete =
            ((micro_idx + 1) == grad_accum_steps) || ((batch_idx + 1) == num_batches);
        if (optimizer != nullptr && window_complete) {
            if (ignore_index.has_value() && reduction == Reduction::Mean && grad_accum_steps > 1 &&
                window_valid_samples > 0) {
                const float inv_valid =
                    static_cast<float>(1.0 / static_cast<double>(window_valid_samples));
                for (Parameter* param : optimizer->parameters()) {
                    param->grad *= inv_valid;
                }
            }

            std::optional<double> recorded_grad_norm;
            if (max_grad_norm.has_value()) {
                recorded_grad_norm = clip_grad_norm(optimizer->parameters(), *max_grad_norm);
            }

            const float active_lr = optimizer->lr();
            optimizer->step();

            ++epoch_step;
            const std::size_t current_global_step =
                (global_step != nullptr) ? (++(*global_step)) : epoch_step;

            if (on_step) {
                const float window_mean_loss =
                    (window_valid_samples > 0)
                        ? static_cast<float>(window_loss_sum /
                                             static_cast<double>(window_valid_samples))
                        : 0.0f;
                on_step(StepMetrics{
                    epoch,
                    current_global_step,
                    epoch_step,
                    window_mean_loss,
                    active_lr,
                    recorded_grad_norm,
                });
            }

            if (scheduler != nullptr && scheduler_step_mode == SchedulerStepMode::PerStep) {
                scheduler->step();
            }

            micro_idx = 0;
        } else if (optimizer != nullptr) {
            ++micro_idx;
        }

        ++batch_idx;
    }

    if (batch_idx == 0) {
        throw std::logic_error(
            std::string(caller_name) + " processed zero batches from loader");
    }

    const float mean_loss =
        (total_samples > 0)
            ? static_cast<float>(total_loss / static_cast<double>(total_samples))
            : 0.0f;
    const float global_accuracy =
        (total_samples > 0)
            ? static_cast<float>(static_cast<double>(correct_samples) /
                                 static_cast<double>(total_samples))
            : 0.0f;

    return EvaluationResult{
        mean_loss,
        global_accuracy,
        total_samples,
        correct_samples,
    };
}

}  // namespace ai::detail
