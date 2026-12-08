/**
 * @file parameter.hpp
 * @brief Trainable parameter container pairing values and accumulated gradients.
 */

#pragma once

#include <Eigen/Core>

namespace ai {

/**
 * @brief Trainable parameter matrix paired with its accumulated gradient.
 *
 * Modules own Parameter instances and expose non-owning pointers to external
 * optimizers, so parameter addresses must remain stable while referenced.
 */
struct Parameter {
    Eigen::MatrixXf data;  ///< Parameter values matrix.
    Eigen::MatrixXf grad;  ///< Accumulated gradient matrix matching data dimensions.

    /**
     * @brief Constructs an empty (0 x 0) parameter with empty value and gradient matrices.
     */
    Parameter() = default;

    /**
     * @brief Allocates zero-initialized value and gradient matrices of shape (rows, cols).
     * @param rows Number of matrix rows (must be > 0).
     * @param cols Number of matrix columns (must be > 0).
     * @throws std::invalid_argument If rows <= 0 or cols <= 0.
     */
    Parameter(Eigen::Index rows, Eigen::Index cols);

    /**
     * @brief Wraps an initial value matrix and allocates a matching zero gradient matrix.
     * @param initial_data Initial parameter values (moved into data; must be non-empty).
     * @throws std::invalid_argument If initial_data has zero rows or columns.
     */
    explicit Parameter(Eigen::MatrixXf initial_data);

    /**
     * @brief Returns the number of rows in data.
     * @return Row count of the parameter matrix.
     */
    [[nodiscard]] Eigen::Index rows() const noexcept;

    /**
     * @brief Returns the number of columns in data.
     * @return Column count of the parameter matrix.
     */
    [[nodiscard]] Eigen::Index cols() const noexcept;

    /**
     * @brief Returns the total number of scalar elements in data.
     * @return Element count (rows * cols).
     */
    [[nodiscard]] Eigen::Index size() const noexcept;

    /**
     * @brief Checks whether the parameter contains no elements.
     * @return True if data has size zero.
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Checks whether data and grad currently share identical dimensions.
     * @return True if data and grad have equal row and column counts.
     */
    [[nodiscard]] bool shapes_match() const noexcept;

    /**
     * @brief Resets all gradient entries to zero, restoring grad dimensions if mismatched.
     */
    void zero_grad();

    /**
     * @brief Accumulates a gradient contribution into grad after validating shapes.
     * @tparam Derived Eigen matrix expression type.
     * @param delta Gradient expression to add; must match (rows(), cols()).
     * @throws std::invalid_argument If the parameter is empty or delta dimensions mismatch.
     * @throws std::logic_error If the internal data and grad dimensions do not match.
     */
    template <typename Derived>
    void accumulate_grad(const Eigen::MatrixBase<Derived>& delta) {
        validate_grad_accumulation(delta.rows(), delta.cols());
        grad += delta;
    }

    /**
     * @brief Accumulates a non-aliasing gradient expression directly into grad without temporaries.
     * @tparam Derived Eigen matrix expression type.
     * @param delta Gradient expression to add (must not alias grad); must match (rows(), cols()).
     * @throws std::invalid_argument If the parameter is empty or delta dimensions mismatch.
     * @throws std::logic_error If the internal data and grad dimensions do not match.
     */
    template <typename Derived>
    void accumulate_grad_noalias(const Eigen::MatrixBase<Derived>& delta) {
        validate_grad_accumulation(delta.rows(), delta.cols());
        grad.noalias() += delta;
    }

private:
    void validate_grad_accumulation(Eigen::Index delta_rows, Eigen::Index delta_cols) const;
};

}  // namespace ai
