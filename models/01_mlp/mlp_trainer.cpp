#include "mlp_trainer.hpp"

#include <stdexcept>

namespace ai::mlp {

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
    return ai::fit(model, optimizer, train_dataset, config, val_dataset, test_dataset, on_epoch);
}

}  // namespace ai::mlp
