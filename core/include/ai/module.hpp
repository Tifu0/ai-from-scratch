/**
 * @file module.hpp
 * @brief Polymorphic base class for neural network layers, activations, and blocks.
 */

#pragma once

#include "ai/parameter.hpp"

#include <Eigen/Core>
#include <vector>

namespace ai {

/**
 * @brief Abstract base interface for differentiable neural network modules.
 *
 * Subclasses implement batched forward and backward passes over Eigen matrices
 * and expose trainable Parameter instances via non-owning pointers. Copying and
 * moving are disabled to prevent object slicing and preserve Parameter address
 * stability across external optimizers.
 */
class Module {
public:
    /**
     * @brief Constructs a module initialized in training mode.
     */
    Module() = default;

    /**
     * @brief Virtual destructor enabling safe polymorphic deletion.
     */
    virtual ~Module() = default;

    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Module(Module&&) = delete;
    Module& operator=(Module&&) = delete;

    /**
     * @brief Computes the batched forward pass from input activations.
     * @param input Input batch matrix, typically of shape (B, D_in).
     * @return Output batch matrix, typically of shape (B, D_out).
     */
    virtual Eigen::MatrixXf forward(const Eigen::MatrixXf& input) = 0;

    /**
     * @brief Computes input gradients and accumulates parameter gradients.
     * @param grad_output Upstream gradient matrix matching forward output shape.
     * @return Gradient matrix with respect to the module input.
     */
    virtual Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) = 0;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return Vector of Parameter pointers; empty by default for stateless modules.
     */
    [[nodiscard]] virtual std::vector<Parameter*> parameters();

    /**
     * @brief Resets gradients to zero across all parameters returned by parameters().
     * @throws std::logic_error If any entry returned by parameters() is nullptr.
     */
    void zero_grad();

    /**
     * @brief Switches the module between training and evaluation modes.
     * @param training True for training behavior; false for evaluation/inference.
     */
    virtual void set_training(bool training);

    /**
     * @brief Reports whether the module is currently in training mode.
     * @return True if in training mode; false if in evaluation mode.
     */
    [[nodiscard]] bool is_training() const noexcept;

private:
    bool training_{true};
};

}  // namespace ai
