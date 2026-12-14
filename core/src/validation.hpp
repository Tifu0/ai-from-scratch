#pragma once

#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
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

inline void validate_forward_input(const Tensor& input,
                                   std::size_t min_rank,
                                   const char* module_name) {
    if (input.empty()) {
        throw std::invalid_argument(
            std::string(module_name) + "::forward input tensor must be non-empty");
    }
    if (input.rank() < min_rank) {
        throw std::invalid_argument(
            std::string(module_name) + "::forward input rank must be >= " +
            std::to_string(min_rank));
    }
}

inline void validate_backward_input(const TensorShape& cached_shape,
                                    const Tensor& grad_output,
                                    const char* module_name) {
    if (cached_shape.empty()) {
        throw std::logic_error(
            std::string(module_name) + "::backward called before forward");
    }
    if (grad_output.shape() != cached_shape) {
        throw std::invalid_argument(
            std::string(module_name) + "::backward grad_output shape does not match forward output");
    }
}

inline void validate_classification_inputs(const Tensor& logits,
                                           const IntTensor& targets,
                                           const char* caller_name,
                                           std::optional<std::int32_t> ignore_index = std::nullopt) {
    if (logits.empty() || logits.rank() < 2) {
        throw std::invalid_argument(
            std::string(caller_name) + " input tensor must be non-empty with rank >= 2");
    }
    if (targets.empty() || targets.rank() != logits.rank() - 1) {
        throw std::invalid_argument(
            std::string(caller_name) +
            " targets shape must match leading dimensions of input tensor");
    }
    for (std::size_t axis = 0; axis < targets.rank(); ++axis) {
        if (targets.dim(axis) != logits.dim(axis)) {
            throw std::invalid_argument(
                std::string(caller_name) +
                " targets dimensions must match leading dimensions of input tensor");
        }
    }

    const IntTensor targets_c = targets.contiguous();
    const std::size_t num_classes = logits.dim(logits.rank() - 1);
    const std::int32_t* t_ptr = targets_c.data();
    const std::size_t n = targets_c.numel();

    if (ignore_index.has_value()) {
        const std::int32_t ignored = *ignore_index;
        for (std::size_t i = 0; i < n; ++i) {
            const std::int32_t target = t_ptr[i];
            if (target == ignored) {
                continue;
            }
            if (target < 0 || static_cast<std::size_t>(target) >= num_classes) {
                throw std::invalid_argument(
                    std::string(caller_name) + " target class index out of range [0, C - 1]");
            }
        }
        return;
    }

    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t target = t_ptr[i];
        if (target < 0 || static_cast<std::size_t>(target) >= num_classes) {
            throw std::invalid_argument(
                std::string(caller_name) + " target class index out of range [0, C - 1]");
        }
    }
}

}  // namespace ai::detail
