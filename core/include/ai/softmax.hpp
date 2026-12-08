/**
 * @file softmax.hpp
 * @brief Row-wise Softmax and LogSoftmax normalization modules.
 */

#pragma once

#include "ai/module.hpp"

#include <Eigen/Core>

namespace ai {

/**
 * @brief Batched row-wise Softmax normalization layer.
 *
 * Maps a 2D logit matrix of shape (B, C) to a row-stochastic probability
 * matrix P of shape (B, C) using max-shift stabilization per row to prevent
 * exponential overflow. Inherits non-copyable, non-movable semantics and empty
 * trainable parameters from Module.
 */
class Softmax : public Module {
public:
    /**
     * @brief Computes numerically stable row-wise Softmax and caches output P.
     * @param input Input logit matrix of shape (B, C) with B >= 1 and C >= 1.
     * @return Probability matrix P of shape (B, C) whose rows sum to 1.0f.
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes row-wise Jacobian-vector product dX = P * (dY - sum(dY * P)).
     * @param grad_output Upstream gradient matrix of shape (B, C) matching last forward.
     * @return Input gradient matrix of shape (B, C).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    Eigen::MatrixXf cached_output_;
};

class CrossEntropyLoss;

/**
 * @brief Batched row-wise LogSoftmax normalization layer.
 *
 * Maps a 2D logit matrix of shape (B, C) to log-probabilities Y = log(Softmax(X))
 * via max-shifted log-sum-exp per row. Inherits non-copyable, non-movable
 * semantics and empty trainable parameters from Module.
 */
class LogSoftmax : public Module {
public:
    /**
     * @brief Computes numerically stable row-wise LogSoftmax and caches output Y.
     * @param input Input logit matrix of shape (B, C) with B >= 1 and C >= 1.
     * @return Log-probability matrix Y of shape (B, C) with entries <= 0.0f.
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Computes row-wise Jacobian-vector product dX = dY - exp(Y) * sum(dY).
     * @param grad_output Upstream gradient matrix of shape (B, C) matching last forward.
     * @return Input gradient matrix of shape (B, C).
     * @throws std::logic_error If called before a successful forward() call.
     * @throws std::invalid_argument If grad_output shape differs from last forward().
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

private:
    friend class CrossEntropyLoss;

    Eigen::MatrixXf forward_unchecked(const Eigen::MatrixXf& input);

    Eigen::MatrixXf cached_output_;
};

}  // namespace ai
