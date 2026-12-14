#include "mlp_cli.hpp"
#include "mlp_model.hpp"
#include "mlp_trainer.hpp"

#include "ai/data.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

std::string format_hidden_dims(const std::vector<Eigen::Index>& hidden_dims) {
    if (hidden_dims.empty()) {
        return "none (linear baseline)";
    }
    std::ostringstream oss;
    for (std::size_t i = 0; i < hidden_dims.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << hidden_dims[i];
    }
    return oss.str();
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        ai::mlp::CLIConfig config = ai::mlp::parse_args(argc, argv);
        if (config.show_help) {
            const std::string_view prog =
                (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "ai_mlp";
            std::cout << ai::mlp::usage_text(prog);
            return 0;
        }

        const ai::mlp::DatasetPaths paths = ai::mlp::resolve_dataset_paths(config);
        const ai::TensorDataset train_dataset = ai::MNISTLoader::load(
            paths.train_images, paths.train_labels, true, config.max_train_samples);
        const ai::TensorDataset test_dataset = ai::MNISTLoader::load(
            paths.test_images, paths.test_labels, true, config.max_test_samples);

        if (train_dataset.feature_dim() != test_dataset.feature_dim()) {
            throw std::invalid_argument(
                "Training and test IDX datasets have mismatched feature dimensions");
        }

        if (train_dataset.targets().numel() == 0) {
            throw std::invalid_argument("Training dataset must contain class labels");
        }
        const auto [train_min_it, train_max_it] = std::minmax_element(
            train_dataset.targets().data(),
            train_dataset.targets().data() + train_dataset.targets().numel());
        const std::int32_t train_min_target = *train_min_it;
        const std::int32_t train_max_target = *train_max_it;
        if (train_min_target < 0) {
            throw std::invalid_argument("Training dataset contains negative class label");
        }

        config.mlp.input_dim = train_dataset.feature_dim();
        if (config.num_classes.has_value()) {
            config.mlp.num_classes = *config.num_classes;
        } else {
            config.mlp.num_classes = static_cast<Eigen::Index>(train_max_target) + 1;
        }

        if (static_cast<Eigen::Index>(train_max_target) >= config.mlp.num_classes) {
            throw std::invalid_argument(
                "Training dataset contains class label " + std::to_string(train_max_target) +
                " outside [0, " + std::to_string(config.mlp.num_classes - 1) + "]");
        }

        if (test_dataset.targets().numel() == 0) {
            throw std::invalid_argument("Test dataset must contain class labels");
        }
        const auto [test_min_it, test_max_it] = std::minmax_element(
            test_dataset.targets().data(),
            test_dataset.targets().data() + test_dataset.targets().numel());
        const std::int32_t test_min_target = *test_min_it;
        const std::int32_t test_max_target = *test_max_it;
        if (test_min_target < 0 ||
            static_cast<Eigen::Index>(test_max_target) >= config.mlp.num_classes) {
            throw std::invalid_argument(
                "Test dataset contains unseen or out-of-range class label outside [0, " +
                std::to_string(config.mlp.num_classes - 1) + "]");
        }

        auto model = ai::mlp::build_mlp(config.mlp);
        auto optimizer = ai::mlp::build_optimizer(config.optimizer, model->parameters());

        std::cout << "=== Stage 1: Configurable MLP ===\n"
                  << "Train samples : " << train_dataset.size() << '\n'
                  << "Test samples  : " << test_dataset.size() << '\n'
                  << "Input dim     : " << config.mlp.input_dim << '\n'
                  << "Num classes   : " << config.mlp.num_classes << '\n'
                  << "Hidden dims   : " << format_hidden_dims(config.mlp.hidden_dims) << '\n'
                  << "Activation    : " << ai::mlp::to_string(config.mlp.activation) << '\n'
                  << "Dropout       : " << config.mlp.dropout << '\n'
                  << "Optimizer     : " << ai::mlp::to_string(config.optimizer.type)
                  << " (lr=" << config.optimizer.lr << ")\n"
                  << "Batch size    : " << config.train.batch_size
                  << " | Epochs: " << config.train.epochs
                  << " | Seed: " << config.train.seed << "\n\n";

        const int total_epochs = config.train.epochs;
        const ai::mlp::TrainSummary summary = ai::mlp::train_mlp(
            *model,
            *optimizer,
            train_dataset,
            config.train,
            nullptr,
            &test_dataset,
            [total_epochs](const ai::mlp::EpochMetrics& m) {
                std::cout << std::fixed << std::setprecision(4)
                          << "Epoch " << std::setw(2) << m.epoch << '/' << total_epochs
                          << " | Train Loss: " << m.train_loss
                          << " | Train Acc: " << std::setprecision(2)
                          << (m.train_accuracy * 100.0f) << '%'
                          << " | Time: " << std::setprecision(2) << m.elapsed_seconds << "s\n";
            });

        if (summary.test_metrics.has_value()) {
            const ai::EvaluationResult& test = *summary.test_metrics;
            std::cout << std::fixed << std::setprecision(4)
                      << "\n--- Final Test Evaluation ---\n"
                      << "Test Loss     : " << test.loss << '\n'
                      << "Test Accuracy : " << std::setprecision(2)
                      << (test.accuracy * 100.0f) << "% (" << test.correct_samples << '/'
                      << test.total_samples << ")\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
