/**
 * @file losses.hpp
 * @brief Batched loss functions (NLLLoss, CrossEntropyLoss, MSELoss) and reduction modes.
 */

#pragma once

#include "ai/softmax.hpp"

#include <Eigen/Core>
#include <optional>

namespace ai {

/**
 * @brief Reduction strategy applied across batch samples or matrix elements.
 */
enum class Reduction {
    Mean,  ///< Average loss over batch size B (classification) or B * D elements (MSE).
    Sum    ///< Sum loss over all samples/elements without normalization.
};

/**
 * @brief Batched Negative Log-Likelihood loss over log-probabilities and class indices.
 *
 * Maps a (B, C) matrix of log-probabilities and a length-B vector of integer class
 * indices in [0, C - 1] to a scalar float32 loss, and computes the sparse input
 * gradient d_log_probs of shape (B, C). Does not inherit from Module and is
 * non-copyable and non-movable.
 */
class NLLLoss {
public:
    /**
     * @brief Constructs an NLLLoss evaluator with the specified reduction mode and ignore index.
     * @param reduction Reduction policy (Reduction::Mean or Reduction::Sum).
     * @param ignore_index Optional target class index to exclude from loss and gradients.
     * @throws std::invalid_argument If reduction is not a valid Reduction enumerator.
     */
    explicit NLLLoss(Reduction reduction = Reduction::Mean,
                     std::optional<int> ignore_index = std::nullopt);

    NLLLoss(const NLLLoss&) = delete;
    NLLLoss& operator=(const NLLLoss&) = delete;
    NLLLoss(NLLLoss&&) = delete;
    NLLLoss& operator=(NLLLoss&&) = delete;

    /**
     * @brief Computes the reduced negative log-likelihood and caches targets for backward.
     * @param log_probs Log-probability matrix of shape (B, C) with B >= 1 and C >= 1.
     * @param targets Integer class index vector of length B with entries in [0, C - 1] or
     *        equal to ignore_index() when engaged.
     * @return Scalar float32 loss reduced over active (non-ignored) samples, or 0.0f if all
     *         samples are ignored.
     * @throws std::invalid_argument If log_probs is empty, targets.size() != B, or any
     *         non-ignored target index lies outside [0, C - 1]. Prior cached state is preserved
     *         on error.
     */
    float forward(const Eigen::MatrixXf& log_probs, const Eigen::VectorXi& targets);

    /**
     * @brief Computes the gradient with respect to log_probs from the last forward() call.
     * @return Gradient matrix of shape (B, C) with -scale at active (i, targets(i)) entries,
     *         0.0f on ignored rows, and all zeros when all samples are ignored.
     * @throws std::logic_error If called before a successful forward() call.
     */
    [[nodiscard]] Eigen::MatrixXf backward() const;

    /**
     * @brief Returns the configured loss reduction policy.
     * @return Active Reduction enumerator.
     */
    [[nodiscard]] Reduction reduction() const noexcept;

    /**
     * @brief Returns the configured ignored target class index, if any.
     * @return Optional ignored target index, or std::nullopt when no targets are ignored.
     */
    [[nodiscard]] std::optional<int> ignore_index() const noexcept;

private:
    friend class CrossEntropyLoss;

    float forward_unchecked(const Eigen::MatrixXf& log_probs, const Eigen::VectorXi& targets);

    Reduction reduction_;
    std::optional<int> ignore_index_{std::nullopt};
    Eigen::VectorXi cached_targets_;
    Eigen::Index cached_cols_{0};
    Eigen::Index cached_valid_count_{0};
};

/**
 * @brief Numerically stable batched Cross-Entropy loss over raw logits and class indices.
 *
 * Internally composes LogSoftmax and NLLLoss (or smoothed log-probability cross-entropy
 * when label_smoothing > 0.0f) without duplicating log-sum-exp stabilization. Does not
 * inherit from Module and is non-copyable and non-movable.
 */
class CrossEntropyLoss {
public:
    /**
     * @brief Constructs a CrossEntropyLoss evaluator with reduction, ignore index, and smoothing.
     * @param reduction Reduction policy (Reduction::Mean or Reduction::Sum).
     * @param ignore_index Optional target class index to exclude from loss and gradients.
     * @param label_smoothing Label smoothing factor in [0.0f, 1.0f).
     * @throws std::invalid_argument If reduction is invalid or label_smoothing is non-finite
     *         or outside [0.0f, 1.0f).
     */
    explicit CrossEntropyLoss(Reduction reduction = Reduction::Mean,
                              std::optional<int> ignore_index = std::nullopt,
                              float label_smoothing = 0.0f);

    CrossEntropyLoss(const CrossEntropyLoss&) = delete;
    CrossEntropyLoss& operator=(const CrossEntropyLoss&) = delete;
    CrossEntropyLoss(CrossEntropyLoss&&) = delete;
    CrossEntropyLoss& operator=(CrossEntropyLoss&&) = delete;

    /**
     * @brief Computes numerically stable cross-entropy loss over raw logits.
     * @param logits Raw unnormalized logit matrix of shape (B, C) with B >= 1 and C >= 1.
     * @param targets Integer class index vector of length B with entries in [0, C - 1] or
     *        equal to ignore_index() when engaged.
     * @return Scalar float32 loss reduced over active (non-ignored) samples, or 0.0f if all
     *         samples are ignored.
     * @throws std::invalid_argument If logits is empty, targets.size() != B, or any
     *         non-ignored target index lies outside [0, C - 1]. Prior cached state is preserved
     *         on error.
     */
    float forward(const Eigen::MatrixXf& logits, const Eigen::VectorXi& targets);

    /**
     * @brief Computes the gradient with respect to logits from the last forward() call.
     * @return Gradient matrix d_logits of shape (B, C), strictly 0.0f on ignored rows.
     * @throws std::logic_error If called before a successful forward() call.
     */
    Eigen::MatrixXf backward();

    /**
     * @brief Returns the configured loss reduction policy.
     * @return Active Reduction enumerator.
     */
    [[nodiscard]] Reduction reduction() const noexcept;

    /**
     * @brief Returns the configured ignored target class index, if any.
     * @return Optional ignored target index, or std::nullopt when no targets are ignored.
     */
    [[nodiscard]] std::optional<int> ignore_index() const noexcept;

    /**
     * @brief Returns the configured label smoothing factor in [0.0f, 1.0f).
     * @return Label smoothing epsilon value.
     */
    [[nodiscard]] float label_smoothing() const noexcept;

private:
    LogSoftmax log_softmax_;
    NLLLoss nll_loss_;
    float label_smoothing_{0.0f};
    Eigen::VectorXi cached_targets_;
    Eigen::Index cached_cols_{0};
    Eigen::Index cached_valid_count_{0};
};

/**
 * @brief Batched Mean Squared Error loss between continuous predictions and targets.
 *
 * Evaluates reduced squared L2 differences over (B, D) matrices. Does not inherit
 * from Module and is non-copyable and non-movable.
 */
class MSELoss {
public:
    /**
     * @brief Constructs an MSELoss evaluator with the specified reduction mode.
     * @param reduction Reduction policy (Reduction::Mean or Reduction::Sum).
     * @throws std::invalid_argument If reduction is not a valid Reduction enumerator.
     */
    explicit MSELoss(Reduction reduction = Reduction::Mean);

    MSELoss(const MSELoss&) = delete;
    MSELoss& operator=(const MSELoss&) = delete;
    MSELoss(MSELoss&&) = delete;
    MSELoss& operator=(MSELoss&&) = delete;

    /**
     * @brief Computes the reduced squared error and caches (predictions - targets).
     * @param predictions Predicted matrix of shape (B, D) with B >= 1 and D >= 1.
     * @param targets Target matrix matching predictions shape (B, D).
     * @return Scalar float32 loss reduced according to reduction().
     * @throws std::invalid_argument If predictions is empty or targets shape differs
     *         from predictions. Prior cached state is preserved on error.
     */
    float forward(const Eigen::MatrixXf& predictions, const Eigen::MatrixXf& targets);

    /**
     * @brief Computes the gradient 2 * scale * (predictions - targets) from the last forward().
     * @return Gradient matrix d_predictions of shape (B, D).
     * @throws std::logic_error If called before a successful forward() call.
     */
    [[nodiscard]] Eigen::MatrixXf backward() const;

    /**
     * @brief Returns the configured loss reduction policy.
     * @return Active Reduction enumerator.
     */
    [[nodiscard]] Reduction reduction() const noexcept;

private:
    Reduction reduction_;
    Eigen::MatrixXf cached_diff_;
};

}  // namespace ai
