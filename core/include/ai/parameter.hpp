/**
 * @file parameter.hpp
 * @brief Trainable N-D parameter container pairing values and accumulated gradients.
 */

#pragma once

#include "ai/tensor.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace ai {

/**
 * @brief Trainable N-dimensional Parameter pairing value and gradient Tensors.
 *
 * Modules own Parameter instances by value and expose non-owning pointers to external
 * optimizers, so parameter addresses must remain stable while referenced.
 */
struct Parameter {
    Tensor data;  ///< Contiguous Row-Major parameter values tensor.
    Tensor grad;  ///< Accumulated gradient tensor matching data.shape().

    /**
     * @brief Constructs an empty rank-0 parameter with empty data and grad tensors.
     */
    Parameter() = default;

    /**
     * @brief Allocates zero-initialized contiguous value and gradient tensors of the given shape.
     * @param shape Non-empty logical tensor shape (must satisfy !shape.empty()).
     * @throws std::invalid_argument If shape is empty (rank 0 or any extent == 0).
     */
    explicit Parameter(const TensorShape& shape);

    /**
     * @brief Wraps an exclusive contiguous clone of initial_data and allocates zero-initialized grad.
     * @param initial_data Initial parameter tensor (must be non-empty).
     * @throws std::invalid_argument If initial_data is empty.
     */
    explicit Parameter(const Tensor& initial_data);

    /**
     * @brief Returns the logical shape descriptor of data.
     * @return Const reference to data.shape().
     */
    [[nodiscard]] const TensorShape& shape() const noexcept;

    /**
     * @brief Returns the rank (number of dimensions) of data.
     * @return Tensor rank (0 when empty).
     */
    [[nodiscard]] std::size_t rank() const noexcept;

    /**
     * @brief Returns the total number of scalar elements in data.
     * @return Element count (0 when empty).
     */
    [[nodiscard]] std::size_t numel() const noexcept;

    /**
     * @brief Checks whether the parameter contains no elements.
     * @return True if data.empty().
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Checks whether data and grad share identical shapes and contiguity invariants.
     * @return True if data.shape() == grad.shape() and both tensors are contiguous.
     */
    [[nodiscard]] bool shapes_match() const noexcept;

    /**
     * @brief Resets all gradient entries to zero, repairing grad storage if mismatched.
     */
    void zero_grad();

    /**
     * @brief Accumulates an N-D Tensor gradient contribution into grad after validating shapes.
     * @param delta Gradient tensor to add; must match shape().
     * @throws std::invalid_argument If the parameter is empty or delta.shape() != shape().
     * @throws std::logic_error If !shapes_match().
     */
    void accumulate_grad(const Tensor& delta);

    /**
     * @brief Accumulates a non-aliasing Eigen matrix expression directly into grad without temporaries.
     * @tparam Derived Eigen matrix expression type.
     * @param delta Gradient expression to add (must not alias grad).
     * @throws std::invalid_argument If the parameter is empty or delta dimensions mismatch shape().
     * @throws std::logic_error If !shapes_match().
     */
    template <typename Derived>
    void accumulate_grad_noalias(const Eigen::MatrixBase<Derived>& delta) {
        validate_matrix_grad_accumulation(delta.rows(), delta.cols());
        grad.as_row_major_matrix(delta.rows(), delta.cols()).noalias() += delta;
    }

private:
    void validate_matrix_grad_accumulation(Eigen::Index delta_rows, Eigen::Index delta_cols) const;
};

}  // namespace ai
