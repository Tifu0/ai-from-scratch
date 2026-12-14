#include "ai/losses.hpp"
#include "validation.hpp"

#include <Eigen/Core>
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

float reduction_scale(Reduction reduction, std::size_t count) noexcept {
    return reduction == Reduction::Mean
               ? static_cast<float>(1.0 / static_cast<double>(count))
               : 1.0f;
}

}  // namespace

NLLLoss::NLLLoss(Reduction reduction, std::optional<std::int32_t> ignore_index)
    : reduction_(validate_reduction(reduction, "NLLLoss")),
      ignore_index_(ignore_index) {}

float NLLLoss::forward_unchecked(const Tensor& log_probs_contig, const IntTensor& targets) {
    const auto lp_mat = log_probs_contig.flatten_last_dim();
    const IntTensor targets_c = targets.contiguous();
    const Eigen::Index batch_size = lp_mat.rows();
    const std::int32_t* t_ptr = targets_c.data();

    double loss_sum = 0.0;
    std::size_t valid_count = 0;

    if (ignore_index_.has_value()) {
        const std::int32_t ignored = *ignore_index_;
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const std::int32_t target = t_ptr[i];
            if (target == ignored) {
                continue;
            }
            loss_sum -= static_cast<double>(lp_mat(i, static_cast<Eigen::Index>(target)));
            ++valid_count;
        }
    } else {
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            loss_sum -= static_cast<double>(lp_mat(i, static_cast<Eigen::Index>(t_ptr[i])));
        }
        valid_count = static_cast<std::size_t>(batch_size);
    }

    cached_targets_.copy_from(targets_c);
    cached_input_shape_ = log_probs_contig.shape();
    cached_valid_count_ = valid_count;

    if (valid_count == 0) {
        return 0.0f;
    }

    const double result = (reduction_ == Reduction::Mean)
                              ? (loss_sum / static_cast<double>(valid_count))
                              : loss_sum;
    return static_cast<float>(result);
}

float NLLLoss::forward(const Tensor& log_probs, const IntTensor& targets) {
    detail::validate_classification_inputs(
        log_probs, targets, "NLLLoss::forward", ignore_index_);
    const Tensor lp_c = log_probs.contiguous();
    return forward_unchecked(lp_c, targets);
}

Tensor NLLLoss::backward() const {
    if (cached_targets_.empty() || cached_input_shape_.empty()) {
        throw std::logic_error("NLLLoss::backward called before forward");
    }

    Tensor grad(cached_input_shape_);
    if (cached_valid_count_ == 0) {
        return grad;
    }

    auto grad_mat = grad.flatten_last_dim();
    const Eigen::Index batch_size = grad_mat.rows();
    const std::int32_t* t_ptr = cached_targets_.data();
    const float scale = reduction_scale(reduction_, cached_valid_count_);

    if (ignore_index_.has_value()) {
        const std::int32_t ignored = *ignore_index_;
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const std::int32_t target = t_ptr[i];
            if (target != ignored) {
                grad_mat(i, static_cast<Eigen::Index>(target)) = -scale;
            }
        }
    } else {
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            grad_mat(i, static_cast<Eigen::Index>(t_ptr[i])) = -scale;
        }
    }
    return grad;
}

Reduction NLLLoss::reduction() const noexcept {
    return reduction_;
}

std::optional<std::int32_t> NLLLoss::ignore_index() const noexcept {
    return ignore_index_;
}

CrossEntropyLoss::CrossEntropyLoss(Reduction reduction,
                                   std::optional<std::int32_t> ignore_index,
                                   float label_smoothing)
    : log_softmax_(),
      nll_loss_(validate_reduction(reduction, "CrossEntropyLoss"), ignore_index),
      label_smoothing_(validate_label_smoothing(label_smoothing)) {}

float CrossEntropyLoss::forward(const Tensor& logits, const IntTensor& targets) {
    const std::optional<std::int32_t> ignore_idx = nll_loss_.ignore_index();
    detail::validate_classification_inputs(
        logits, targets, "CrossEntropyLoss::forward", ignore_idx);

    const Tensor log_probs = log_softmax_.forward_unchecked(logits);
    if (label_smoothing_ == 0.0f) {
        return nll_loss_.forward_unchecked(log_probs, targets);
    }

    const auto lp_mat = log_probs.flatten_last_dim();
    const IntTensor targets_c = targets.contiguous();
    const Eigen::Index batch_size = lp_mat.rows();
    const Eigen::Index num_cols = lp_mat.cols();
    const std::int32_t* t_ptr = targets_c.data();

    const double eps = static_cast<double>(label_smoothing_);
    const double one_minus_eps = 1.0 - eps;
    const double eps_over_c = eps / static_cast<double>(num_cols);
    const Eigen::VectorXd row_sums = lp_mat.cast<double>().rowwise().sum();

    double loss_sum = 0.0;
    std::size_t valid_count = 0;
    if (ignore_idx.has_value()) {
        const std::int32_t ignored = *ignore_idx;
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const std::int32_t target = t_ptr[i];
            if (target == ignored) {
                continue;
            }
            const double target_lp =
                static_cast<double>(lp_mat(i, static_cast<Eigen::Index>(target)));
            loss_sum -= (one_minus_eps * target_lp + eps_over_c * row_sums(i));
            ++valid_count;
        }
    } else {
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const double target_lp =
                static_cast<double>(lp_mat(i, static_cast<Eigen::Index>(t_ptr[i])));
            loss_sum -= (one_minus_eps * target_lp + eps_over_c * row_sums(i));
        }
        valid_count = static_cast<std::size_t>(batch_size);
    }

    cached_targets_.copy_from(targets_c);
    cached_input_shape_ = log_probs.shape();
    cached_valid_count_ = valid_count;

    if (valid_count == 0) {
        return 0.0f;
    }

    const double result = (nll_loss_.reduction() == Reduction::Mean)
                              ? (loss_sum / static_cast<double>(valid_count))
                              : loss_sum;
    return static_cast<float>(result);
}

Tensor CrossEntropyLoss::backward() {
    if (label_smoothing_ == 0.0f) {
        const Tensor d_log_probs = nll_loss_.backward();
        return log_softmax_.backward(d_log_probs);
    }

    if (cached_targets_.empty() || cached_input_shape_.empty()) {
        throw std::logic_error("CrossEntropyLoss::backward called before forward");
    }

    if (cached_valid_count_ == 0) {
        return Tensor(cached_input_shape_);
    }

    Tensor d_log_probs(cached_input_shape_);
    auto d_lp_mat = d_log_probs.flatten_last_dim();
    const Eigen::Index batch_size = d_lp_mat.rows();
    const Eigen::Index num_cols = d_lp_mat.cols();
    const std::int32_t* t_ptr = cached_targets_.data();

    const double scale = (nll_loss_.reduction() == Reduction::Mean)
                             ? (1.0 / static_cast<double>(cached_valid_count_))
                             : 1.0;
    const double eps = static_cast<double>(label_smoothing_);
    const float smooth_val =
        static_cast<float>(-scale * (eps / static_cast<double>(num_cols)));
    const float target_add = static_cast<float>(-scale * (1.0 - eps));

    const std::optional<std::int32_t> ignore_idx = nll_loss_.ignore_index();
    if (ignore_idx.has_value()) {
        const std::int32_t ignored = *ignore_idx;
        d_lp_mat.setZero();
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            const std::int32_t target = t_ptr[i];
            if (target != ignored) {
                d_lp_mat.row(i).setConstant(smooth_val);
                d_lp_mat(i, static_cast<Eigen::Index>(target)) += target_add;
            }
        }
    } else {
        d_lp_mat.setConstant(smooth_val);
        for (Eigen::Index i = 0; i < batch_size; ++i) {
            d_lp_mat(i, static_cast<Eigen::Index>(t_ptr[i])) += target_add;
        }
    }
    return log_softmax_.backward(d_log_probs);
}

Reduction CrossEntropyLoss::reduction() const noexcept {
    return nll_loss_.reduction();
}

std::optional<std::int32_t> CrossEntropyLoss::ignore_index() const noexcept {
    return nll_loss_.ignore_index();
}

float CrossEntropyLoss::label_smoothing() const noexcept {
    return label_smoothing_;
}

MSELoss::MSELoss(Reduction reduction)
    : reduction_(validate_reduction(reduction, "MSELoss")) {}

float MSELoss::forward(const Tensor& predictions, const Tensor& targets) {
    if (predictions.empty()) {
        throw std::invalid_argument("MSELoss::forward predictions must be non-empty");
    }
    if (targets.shape() != predictions.shape()) {
        throw std::invalid_argument(
            "MSELoss::forward targets shape must match predictions shape");
    }

    const Tensor pred_c = predictions.contiguous();
    const Tensor tgt_c = targets.contiguous();
    cached_diff_.resize_in_place(pred_c.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(pred_c.numel());
    const Eigen::Map<const Eigen::ArrayXf> pred_arr(pred_c.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> tgt_arr(tgt_c.data(), n);
    Eigen::Map<Eigen::ArrayXf> diff_arr(cached_diff_.data(), n);
    diff_arr = pred_arr - tgt_arr;

    const double sq_sum = diff_arr.cast<double>().square().sum();
    const double result = (reduction_ == Reduction::Mean)
                              ? (sq_sum / static_cast<double>(n))
                              : sq_sum;
    return static_cast<float>(result);
}

Tensor MSELoss::backward() const {
    if (cached_diff_.empty()) {
        throw std::logic_error("MSELoss::backward called before forward");
    }

    Tensor grad(cached_diff_.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(cached_diff_.numel());
    const float scale = reduction_scale(reduction_, cached_diff_.numel());
    const Eigen::Map<const Eigen::ArrayXf> diff_arr(cached_diff_.data(), n);
    Eigen::Map<Eigen::ArrayXf>(grad.data(), n) = (2.0f * scale) * diff_arr;
    return grad;
}

Reduction MSELoss::reduction() const noexcept {
    return reduction_;
}

}  // namespace ai
