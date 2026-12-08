#pragma once

#include "ai/data.hpp"
#include "ai/losses.hpp"
#include "ai/metrics.hpp"
#include "ai/module.hpp"
#include "ai/optimizers.hpp"

#include <Eigen/Core>
#include <stdexcept>
#include <string>

namespace ai::detail {

template <typename LossFn>
EvaluationResult run_classification_epoch(Module& model,
                                          DataLoader& loader,
                                          LossFn& loss_fn,
                                          bool reset_loader,
                                          const char* caller_name,
                                          Optimizer* optimizer = nullptr) {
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

    while (loader.has_next()) {
        const Batch batch = loader.next();
        if (optimizer != nullptr) {
            optimizer->zero_grad();
        }

        const Eigen::MatrixXf logits = model.forward(batch.inputs);
        const float batch_loss = loss_fn.forward(logits, batch.targets);

        if (optimizer != nullptr) {
            static_cast<void>(model.backward(loss_fn.backward()));
            optimizer->step();
        }

        const Eigen::Index batch_samples = batch.inputs.rows();
        if (reduction == Reduction::Mean) {
            total_loss += static_cast<double>(batch_loss) * static_cast<double>(batch_samples);
        } else {
            total_loss += static_cast<double>(batch_loss);
        }

        correct_samples += count_correct(logits, batch.targets);
        total_samples += batch_samples;
    }

    if (total_samples <= 0) {
        throw std::logic_error(
            std::string(caller_name) + " processed zero samples from loader");
    }

    const float mean_loss = static_cast<float>(total_loss / static_cast<double>(total_samples));
    const float global_accuracy =
        static_cast<float>(correct_samples) / static_cast<float>(total_samples);

    return EvaluationResult{
        mean_loss,
        global_accuracy,
        total_samples,
        correct_samples,
    };
}

}  // namespace ai::detail
