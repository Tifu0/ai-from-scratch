#include "ai/losses.hpp"
#include "validation.hpp"

#include <cmath>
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

float validate_label_smoothing(float label_smoothing) {
    if (!std::isfinite(label_smoothing) || label_smoothing < 0.0f || label_smoothing >= 1.0f) {
        throw std::invalid_argument(
            "CrossEntropyLoss: label_smoothing must be finite and in [0.0f, 1.0f)");
    }
    return label_smoothing == 0.0f ? 0.0f : label_smoothing;
}

float reduction_scale(Reduction reduction, Eigen::Index count) noexcept {
    return reduction == Reduction::Mean
               ? static_cast<float>(1.0 / static_cast<double>(count))
               : 1.0f;
}

}  // namespace

NLLLoss::NLLLoss(Reduction reduction, std::optional<int> ignore_index)
    : reduction_(validate_reduction(reduction, "NLLLoss")),
      ignore_index_(ignore_index) {}

float NLLLoss::forward_unchecked(const Eigen::MatrixXf& log_probs, const Eigen::VectorXi& targets) {
    const Eigen::Index batch_size = log_probs.rows();
    double loss_sum = 0.0;
    Eigen::Index valid_count = 0;

    if (ignore_index_.has_value()) {
        const int ignored = *ignore_index_;
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const int target = targets(i);
            if (target == ignored) {
                continue;
            }
            loss_sum -= static_cast<double>(log_probs(i, static_cast<Eigen::Index>(target)));
            ++valid_count;
        }
    } else {
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            loss_sum -= static_cast<double>(log_probs(i, static_cast<Eigen::Index>(targets(i))));
        }
        valid_count = batch_size;
    }

    cached_targets_ = targets;
    cached_cols_ = log_probs.cols();
    cached_valid_count_ = valid_count;

    if (valid_count == 0) {
        return 0.0f;
    }

    const double result = (reduction_ == Reduction::Mean)
                              ? (loss_sum / static_cast<double>(valid_count))
                              : loss_sum;
    return static_cast<float>(result);
}

float NLLLoss::forward(const Eigen::MatrixXf& log_probs, const Eigen::VectorXi& targets) {
    detail::validate_classification_inputs(
        log_probs, targets, "NLLLoss::forward", ignore_index_);
    return forward_unchecked(log_probs, targets);
}

Eigen::MatrixXf NLLLoss::backward() const {
    if (cached_targets_.size() == 0 || cached_cols_ == 0) {
        throw std::logic_error("NLLLoss::backward called before forward");
    }

    const Eigen::Index batch_size = cached_targets_.size();
    Eigen::MatrixXf grad = Eigen::MatrixXf::Zero(batch_size, cached_cols_);
    if (cached_valid_count_ == 0) {
        return grad;
    }

    const float scale = reduction_scale(reduction_, cached_valid_count_);
    if (ignore_index_.has_value()) {
        const int ignored = *ignore_index_;
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const int target = cached_targets_(i);
            if (target != ignored) {
                grad(i, static_cast<Eigen::Index>(target)) = -scale;
            }
        }
    } else {
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            grad(i, static_cast<Eigen::Index>(cached_targets_(i))) = -scale;
        }
    }
    return grad;
}

Reduction NLLLoss::reduction() const noexcept {
    return reduction_;
}

std::optional<int> NLLLoss::ignore_index() const noexcept {
    return ignore_index_;
}

CrossEntropyLoss::CrossEntropyLoss(Reduction reduction,
                                   std::optional<int> ignore_index,
                                   float label_smoothing)
    : log_softmax_(),
      nll_loss_(validate_reduction(reduction, "CrossEntropyLoss"), ignore_index),
      label_smoothing_(validate_label_smoothing(label_smoothing)) {}

float CrossEntropyLoss::forward(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets) {
    // Validate both inputs before mutating log_softmax_ or caches so failures preserve prior state.
    const std::optional<int> ignore_idx = nll_loss_.ignore_index();
    detail::validate_classification_inputs(
        logits, targets, "CrossEntropyLoss::forward", ignore_idx);
    const Eigen::MatrixXf log_probs = log_softmax_.forward_unchecked(logits);

    if (label_smoothing_ == 0.0f) {
        return nll_loss_.forward_unchecked(log_probs, targets);
    }

    const Eigen::Index batch_size = log_probs.rows();
    const Eigen::Index num_cols = log_probs.cols();
    const double eps = static_cast<double>(label_smoothing_);
    const double one_minus_eps = 1.0 - eps;
    const double eps_over_c = eps / static_cast<double>(num_cols);
    const Eigen::VectorXd row_sums = log_probs.cast<double>().rowwise().sum();

    double loss_sum = 0.0;
    Eigen::Index valid_count = 0;
    if (ignore_idx.has_value()) {
        const int ignored = *ignore_idx;
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const int target = targets(i);
            if (target == ignored) {
                continue;
            }
            const double target_lp =
                static_cast<double>(log_probs(i, static_cast<Eigen::Index>(target)));
            loss_sum -= (one_minus_eps * target_lp + eps_over_c * row_sums(i));
            ++valid_count;
        }
    } else {
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const double target_lp =
                static_cast<double>(log_probs(i, static_cast<Eigen::Index>(targets(i))));
            loss_sum -= (one_minus_eps * target_lp + eps_over_c * row_sums(i));
        }
        valid_count = batch_size;
    }

    cached_targets_ = targets;
    cached_cols_ = num_cols;
    cached_valid_count_ = valid_count;

    if (valid_count == 0) {
        return 0.0f;
    }

    const double result = (nll_loss_.reduction() == Reduction::Mean)
                              ? (loss_sum / static_cast<double>(valid_count))
                              : loss_sum;
    return static_cast<float>(result);
}

Eigen::MatrixXf CrossEntropyLoss::backward() {
    if (label_smoothing_ == 0.0f) {
        const Eigen::MatrixXf d_log_probs = nll_loss_.backward();
        return log_softmax_.backward(d_log_probs);
    }

    if (cached_targets_.size() == 0 || cached_cols_ == 0) {
        throw std::logic_error("CrossEntropyLoss::backward called before forward");
    }

    const Eigen::Index batch_size = cached_targets_.size();
    if (cached_valid_count_ == 0) {
        return Eigen::MatrixXf::Zero(batch_size, cached_cols_);
    }

    const double scale = (nll_loss_.reduction() == Reduction::Mean)
                             ? (1.0 / static_cast<double>(cached_valid_count_))
                             : 1.0;
    const double eps = static_cast<double>(label_smoothing_);
    const float smooth_val =
        static_cast<float>(-scale * (eps / static_cast<double>(cached_cols_)));
    const float target_add = static_cast<float>(-scale * (1.0 - eps));

    Eigen::MatrixXf d_log_probs(batch_size, cached_cols_);
    const std::optional<int> ignore_idx = nll_loss_.ignore_index();
    if (ignore_idx.has_value()) {
        const int ignored = *ignore_idx;
        d_log_probs.setZero();
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const int target = cached_targets_(i);
            if (target != ignored) {
                d_log_probs.row(i).setConstant(smooth_val);
                d_log_probs(i, static_cast<Eigen::Index>(target)) += target_add;
            }
        }
    } else {
        d_log_probs.setConstant(smooth_val);
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            d_log_probs(i, static_cast<Eigen::Index>(cached_targets_(i))) += target_add;
        }
    }
    return log_softmax_.backward(d_log_probs);
}

Reduction CrossEntropyLoss::reduction() const noexcept {
    return nll_loss_.reduction();
}

std::optional<int> CrossEntropyLoss::ignore_index() const noexcept {
    return nll_loss_.ignore_index();
}

float CrossEntropyLoss::label_smoothing() const noexcept {
    return label_smoothing_;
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
    const double sq_sum = cached_diff_.cast<double>().array().square().sum();
    const double result = (reduction_ == Reduction::Mean)
                              ? (sq_sum / static_cast<double>(cached_diff_.size()))
                              : sq_sum;
    return static_cast<float>(result);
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
