#include "ai/losses.hpp"

#include <stdexcept>
#include <string>

namespace ai {

namespace {

Reduction validate_reduction(Reduction reduction, const char* class_name) {
    if (reduction != Reduction::Mean && reduction != Reduction::Sum) {
        throw std::invalid_argument(
            std::string(class_name) + ": invalid Reduction value");
    }
    return reduction;
}

void validate_classification_inputs(const Eigen::MatrixXf& matrix,
                                    const Eigen::VectorXi& targets,
                                    const char* caller_name) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw std::invalid_argument(
            std::string(caller_name) + " input matrix must have non-zero rows and columns");
    }
    if (targets.size() != matrix.rows()) {
        throw std::invalid_argument(
            std::string(caller_name) + " targets size must match input batch size");
    }
    const auto target_indices = targets.array().cast<Eigen::Index>();
    if ((target_indices < 0).any() || (target_indices >= matrix.cols()).any()) {
        throw std::invalid_argument(
            std::string(caller_name) + " target class index out of range [0, C - 1]");
    }
}

float reduction_scale(Reduction reduction, Eigen::Index count) noexcept {
    return reduction == Reduction::Mean ? 1.0f / static_cast<float>(count) : 1.0f;
}

}  // namespace

NLLLoss::NLLLoss(Reduction reduction)
    : reduction_(validate_reduction(reduction, "NLLLoss")) {}

float NLLLoss::forward(const Eigen::MatrixXf& log_probs, const Eigen::VectorXi& targets) {
    validate_classification_inputs(log_probs, targets, "NLLLoss::forward");

    const Eigen::Index batch_size = log_probs.rows();
    float loss_sum = 0.0f;
    for (Eigen::Index i = 0; i < batch_size; ++i) {
        loss_sum -= log_probs(i, static_cast<Eigen::Index>(targets(i)));
    }

    cached_targets_ = targets;
    cached_cols_ = log_probs.cols();
    return loss_sum * reduction_scale(reduction_, batch_size);
}

Eigen::MatrixXf NLLLoss::backward() const {
    if (cached_targets_.size() == 0 || cached_cols_ == 0) {
        throw std::logic_error("NLLLoss::backward called before forward");
    }

    const Eigen::Index batch_size = cached_targets_.size();
    const float scale = reduction_scale(reduction_, batch_size);
    Eigen::MatrixXf grad = Eigen::MatrixXf::Zero(batch_size, cached_cols_);
    for (Eigen::Index i = 0; i < batch_size; ++i) {
        grad(i, static_cast<Eigen::Index>(cached_targets_(i))) = -scale;
    }
    return grad;
}

Reduction NLLLoss::reduction() const noexcept {
    return reduction_;
}

CrossEntropyLoss::CrossEntropyLoss(Reduction reduction)
    : log_softmax_(),
      nll_loss_(validate_reduction(reduction, "CrossEntropyLoss")) {}

float CrossEntropyLoss::forward(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets) {
    // Validate both inputs before mutating log_softmax_ so failures preserve prior state.
    validate_classification_inputs(logits, targets, "CrossEntropyLoss::forward");
    const Eigen::MatrixXf log_probs = log_softmax_.forward(logits);
    return nll_loss_.forward(log_probs, targets);
}

Eigen::MatrixXf CrossEntropyLoss::backward() {
    const Eigen::MatrixXf d_log_probs = nll_loss_.backward();
    return log_softmax_.backward(d_log_probs);
}

Reduction CrossEntropyLoss::reduction() const noexcept {
    return nll_loss_.reduction();
}

MSELoss::MSELoss(Reduction reduction)
    : reduction_(validate_reduction(reduction, "MSELoss")) {}

float MSELoss::forward(const Eigen::MatrixXf& predictions, const Eigen::MatrixXf& targets) {
    if (predictions.rows() == 0 || predictions.cols() == 0) {
        throw std::invalid_argument(
            "MSELoss::forward predictions must have non-zero rows and columns");
    }
    if (targets.rows() != predictions.rows() || targets.cols() != predictions.cols()) {
        throw std::invalid_argument(
            "MSELoss::forward targets shape must match predictions shape");
    }

    cached_diff_ = predictions - targets;
    const float sq_sum = cached_diff_.array().square().sum();
    return sq_sum * reduction_scale(reduction_, cached_diff_.size());
}

Eigen::MatrixXf MSELoss::backward() const {
    if (cached_diff_.rows() == 0 || cached_diff_.cols() == 0) {
        throw std::logic_error("MSELoss::backward called before forward");
    }

    const float scale = reduction_scale(reduction_, cached_diff_.size());
    return (2.0f * scale) * cached_diff_;
}

Reduction MSELoss::reduction() const noexcept {
    return reduction_;
}

}  // namespace ai
