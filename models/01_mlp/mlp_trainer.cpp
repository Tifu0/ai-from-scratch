#include "mlp_trainer.hpp"

#include "ai/losses.hpp"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

namespace ai::mlp {

namespace {

void validate_eval_dataset(const ai::Dataset* dataset,
                           Eigen::Index expected_feature_dim,
                           const char* name) {
    if (dataset == nullptr) {
        return;
    }
    if (dataset->size() <= 0 || dataset->feature_dim() <= 0) {
        throw std::invalid_argument(std::string(name) + " must be non-empty");
    }
    if (dataset->feature_dim() != expected_feature_dim) {
        throw std::invalid_argument(
            std::string(name) + " feature_dim() must match train_dataset.feature_dim()");
    }
}

}  // namespace

TrainSummary train_mlp(ai::Sequential& model,
                       ai::Optimizer& optimizer,
                       const ai::Dataset& train_dataset,
                       const TrainConfig& config,
                       const ai::Dataset* val_dataset,
                       const ai::Dataset* test_dataset,
                       const EpochCallback& on_epoch) {
    if (model.empty()) {
        throw std::invalid_argument("train_mlp requires a non-empty Sequential model");
    }
    if (train_dataset.size() <= 0 || train_dataset.feature_dim() <= 0) {
        throw std::invalid_argument("train_mlp requires a non-empty train_dataset");
    }
    if (config.batch_size <= 0) {
        throw std::invalid_argument("TrainConfig::batch_size must be > 0");
    }
    if (config.epochs <= 0) {
        throw std::invalid_argument("TrainConfig::epochs must be > 0");
    }

    const Eigen::Index feature_dim = train_dataset.feature_dim();
    validate_eval_dataset(val_dataset, feature_dim, "val_dataset");
    validate_eval_dataset(test_dataset, feature_dim, "test_dataset");

    ai::DataLoader train_loader(
        train_dataset, config.batch_size, config.shuffle, config.seed, config.drop_last);
    if (train_loader.num_batches() <= 0) {
        throw std::invalid_argument(
            "train_mlp training DataLoader has zero batches (batch_size > dataset size with drop_last)");
    }

    std::unique_ptr<ai::DataLoader> val_loader;
    if (val_dataset != nullptr) {
        val_loader = std::make_unique<ai::DataLoader>(
            *val_dataset, config.batch_size, false, config.seed, false);
    }

    std::unique_ptr<ai::DataLoader> test_loader;
    if (test_dataset != nullptr) {
        test_loader = std::make_unique<ai::DataLoader>(
            *test_dataset, config.batch_size, false, config.seed, false);
    }

    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
    TrainSummary summary;
    summary.history.reserve(static_cast<std::size_t>(config.epochs));

    for (int epoch = 1; epoch <= config.epochs; ++epoch) {
        const auto epoch_start = std::chrono::steady_clock::now();
        model.set_training(true);
        if (epoch > 1) {
            train_loader.reset();
        }

        double total_loss = 0.0;
        Eigen::Index total_samples = 0;
        Eigen::Index correct_samples = 0;

        while (train_loader.has_next()) {
            const ai::Batch batch = train_loader.next();
            optimizer.zero_grad();
            const Eigen::MatrixXf logits = model.forward(batch.inputs);
            const float batch_loss = loss_fn.forward(logits, batch.targets);
            (void)model.backward(loss_fn.backward());
            optimizer.step();

            const Eigen::Index batch_samples = batch.inputs.rows();
            total_loss += static_cast<double>(batch_loss) * static_cast<double>(batch_samples);
            correct_samples += ai::count_correct(logits, batch.targets);
            total_samples += batch_samples;
        }

        if (total_samples <= 0) {
            throw std::logic_error("train_mlp processed zero samples during training epoch");
        }

        EpochMetrics metrics;
        metrics.epoch = epoch;
        metrics.train_loss = static_cast<float>(total_loss / static_cast<double>(total_samples));
        metrics.train_accuracy =
            static_cast<float>(correct_samples) / static_cast<float>(total_samples);

        if (val_loader) {
            metrics.val_metrics = ai::evaluate(model, *val_loader, loss_fn);
        }

        const auto epoch_end = std::chrono::steady_clock::now();
        metrics.elapsed_seconds =
            std::chrono::duration<double>(epoch_end - epoch_start).count();

        summary.history.push_back(metrics);
        if (on_epoch) {
            on_epoch(summary.history.back());
        }
    }

    if (test_loader) {
        summary.test_metrics = ai::evaluate(model, *test_loader, loss_fn);
    }

    return summary;
}

}  // namespace ai::mlp
