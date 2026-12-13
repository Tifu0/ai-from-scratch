#pragma once

#include <Eigen/Core>
#include <optional>
#include <stdexcept>
#include <string>

namespace ai::detail {

inline Eigen::Index require_positive_dim(Eigen::Index value, const char* message) {
    if (value <= 0) {
        throw std::invalid_argument(message);
    }
    return value;
}

inline void validate_positive_dims(Eigen::Index rows, Eigen::Index cols, const char* message) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument(message);
    }
}

inline void validate_forward_input(const Eigen::MatrixXf& input, const char* module_name) {
    if (input.rows() == 0 || input.cols() == 0) {
        throw std::invalid_argument(
            std::string(module_name) + "::forward input must have non-zero rows and columns");
    }
}

inline void validate_backward_input(Eigen::Index cached_rows,
                                    Eigen::Index cached_cols,
                                    const Eigen::MatrixXf& grad_output,
                                    const char* module_name) {
    if (cached_rows == 0 || cached_cols == 0) {
        throw std::logic_error(
            std::string(module_name) + "::backward called before forward");
    }
    if (grad_output.rows() != cached_rows || grad_output.cols() != cached_cols) {
        throw std::invalid_argument(
            std::string(module_name) + "::backward grad_output shape does not match forward output");
    }
}

inline void validate_classification_inputs(const Eigen::MatrixXf& matrix,
                                           const Eigen::VectorXi& targets,
                                           const char* caller_name,
                                           std::optional<int> ignore_index = std::nullopt) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw std::invalid_argument(
            std::string(caller_name) + " input matrix must have non-zero rows and columns");
    }
    if (targets.size() != matrix.rows()) {
        throw std::invalid_argument(
            std::string(caller_name) + " targets size must match input batch size");
    }
    if (ignore_index.has_value()) {
        const int ignored = *ignore_index;
        const Eigen::Index cols = matrix.cols();
        for (Eigen::Index i = 0; i < targets.size(); ++i) {
            const int target = targets(i);
            if (target == ignored) {
                continue;
            }
            const auto target_index = static_cast<Eigen::Index>(target);
            if (target_index < 0 || target_index >= cols) {
                throw std::invalid_argument(
                    std::string(caller_name) + " target class index out of range [0, C - 1]");
            }
        }
        return;
    }
    const auto target_indices = targets.array().cast<Eigen::Index>();
    if ((target_indices < 0).any() || (target_indices >= matrix.cols()).any()) {
        throw std::invalid_argument(
            std::string(caller_name) + " target class index out of range [0, C - 1]");
    }
}

}  // namespace ai::detail
