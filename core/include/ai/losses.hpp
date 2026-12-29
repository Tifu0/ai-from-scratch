/**
 * @file losses.hpp
 * @brief Batched loss functions (NLLLoss, CrossEntropyLoss, MSELoss) over N-D Tensors.
 */

#pragma once

#include "ai/softmax.hpp"
#include "ai/tensor.hpp"

#include <cstdint>
#include <optional>

namespace ai {

/**
 * @brief Reduction strategy applied across active classification entries or tensor elements.
 */
enum class Reduction : std::uint8_t {
    Mean,  ///< Average loss over active samples (classification) or numel() elements (MSE).
    Sum    ///< Sum loss over all active samples/elements without normalization.
};

/**
 * @brief Batched Negative Log-Likelihood loss over N-D log-probabilities and integer class indices.
 *
 * Maps a rank >= 2 Tensor of shape (d_0, ..., d_{k-2}, C) and an IntTensor of shape
 * (d_0, ..., d_{k-2}) with class indices in [0, C - 1] (or ignore_index) to a scalar float32
 * loss, and computes the sparse gradient Tensor d_log_probs matching the input shape.
 * Does not inherit from Module and is non-copyable and non-movable.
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
                     std::optional<std::int32_t> ignore_index = std::nullopt);

    NLLLoss(const NLLLoss&) = delete;
    NLLLoss& operator=(const NLLLoss&) = delete;
    NLLLoss(NLLLoss&&) = delete;
    NLLLoss& operator=(NLLLoss&&) = delete;

    /**
     * @brief Computes the reduced negative log-likelihood and caches targets for backward.
     * @param log_probs Non-empty log-probability Tensor of rank >= 2 with shape (leading..., C).
     * @param targets IntTensor of shape (leading...) with entries in [0, C - 1] or ignore_index().
     * @return Scalar float32 loss reduced over active (non-ignored) entries, or 0.0f if all ignored.
     * @throws std::invalid_argument If shapes mismatch, rank < 2, empty, or any non-ignored
     *         target index lies outside [0, C - 1]. Prior cached state is preserved on error.
     */
    float forward(const Tensor& log_probs, const IntTensor& targets);

    /**
     * @brief Computes the gradient with respect to log_probs from the last forward() call.
     * @return Gradient Tensor matching last log_probs shape, 0.0f on ignored entries.
     * @throws std::logic_error If called before a successful forward() call.
     */
    [[nodiscard]] Tensor backward() const;

    /**
     * @brief Returns the configured loss reduction policy.
     * @return Active Reduction enumerator.
     */
    [[nodiscard]] Reduction reduction() const noexcept;

    /**
     * @brief Returns the configured ignored target class index, if any.
     * @return Optional ignored target index, or std::nullopt when no targets are ignored.
     */
    [[nodiscard]] std::optional<std::int32_t> ignore_index() const noexcept;

private:
    friend class CrossEntropyLoss;

    float forward_unchecked(const Tensor& log_probs_contig, const IntTensor& targets);

    Reduction reduction_;
    std::optional<std::int32_t> ignore_index_{std::nullopt};
    IntTensor cached_targets_;
    TensorShape cached_input_shape_;
    std::size_t cached_valid_count_{0};
};

/**
 * @brief Numerically stable batched Cross-Entropy loss over N-D raw logits and class indices.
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
                              std::optional<std::int32_t> ignore_index = std::nullopt,
                              float label_smoothing = 0.0f);

    CrossEntropyLoss(const CrossEntropyLoss&) = delete;
    CrossEntropyLoss& operator=(const CrossEntropyLoss&) = delete;
    CrossEntropyLoss(CrossEntropyLoss&&) = delete;
    CrossEntropyLoss& operator=(CrossEntropyLoss&&) = delete;

    /**
     * @brief Computes numerically stable cross-entropy loss over N-D raw logits.
     * @param logits Non-empty raw logit Tensor of rank >= 2 with shape (leading..., C).
     * @param targets IntTensor of shape (leading...) with entries in [0, C - 1] or ignore_index().
     * @return Scalar float32 loss reduced over active (non-ignored) entries, or 0.0f if all ignored.
     * @throws std::invalid_argument If shapes mismatch, rank < 2, empty, or any non-ignored
     *         target index lies outside [0, C - 1]. Prior cached state is preserved on error.
     */
    float forward(const Tensor& logits, const IntTensor& targets);

    /**
     * @brief Computes the gradient with respect to logits from the last forward() call.
     * @return Gradient Tensor d_logits matching last logits shape, strictly 0.0f on ignored entries.
     * @throws std::logic_error If called before a successful forward() call.
     */
    Tensor backward();

    /**
     * @brief Returns the configured loss reduction policy.
     * @return Active Reduction enumerator.
     */
    [[nodiscard]] Reduction reduction() const noexcept;

    /**
     * @brief Returns the configured ignored target class index, if any.
     * @return Optional ignored target index, or std::nullopt when no targets are ignored.
     */
    [[nodiscard]] std::optional<std::int32_t> ignore_index() const noexcept;

    /**
     * @brief Returns the configured label smoothing factor in [0.0f, 1.0f).
     * @return Label smoothing epsilon value.
     */
    [[nodiscard]] float label_smoothing() const noexcept;

private:
    LogSoftmax log_softmax_;
    NLLLoss nll_loss_;
    float label_smoothing_{0.0f};
    IntTensor cached_targets_;
    TensorShape cached_input_shape_;
    std::size_t cached_valid_count_{0};
};

/**
 * @brief Batched Mean Squared Error loss between N-D continuous predictions and targets.
 *
 * Evaluates reduced squared L2 differences over arbitrary matching non-empty Tensor shapes.
 * Does not inherit from Module and is non-copyable and non-movable.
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
     * @param predictions Non-empty predicted Tensor of rank >= 1.
     * @param targets Target Tensor matching predictions.shape().
     * @return Scalar float32 loss reduced according to reduction().
     * @throws std::invalid_argument If predictions is empty or targets.shape() != predictions.shape().
     *         Prior cached state is preserved on error.
     */
    float forward(const Tensor& predictions, const Tensor& targets);

    /**
     * @brief Computes the gradient 2 * scale * (predictions - targets) from the last forward().
     * @return Gradient Tensor d_predictions matching last predictions shape.
     * @throws std::logic_error If called before a successful forward() call.
     */
    [[nodiscard]] Tensor backward() const;

    /**
     * @brief Returns the configured loss reduction policy.
     * @return Active Reduction enumerator.
     */
    [[nodiscard]] Reduction reduction() const noexcept;

private:
    Reduction reduction_;
    Tensor cached_diff_;
};

}  // namespace ai
