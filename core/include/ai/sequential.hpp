/**
 * @file sequential.hpp
 * @brief Composite feed-forward module container owning an ordered sequence of layers.
 */

#pragma once

#include "ai/module.hpp"

#include <Eigen/Core>
#include <concepts>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace ai {

/**
 * @brief Ordered composite Module that executes child modules sequentially.
 *
 * Owns child modules exclusively via std::unique_ptr<Module> and inherits
 * non-copyable, non-movable semantics from Module so Parameter addresses
 * exposed to external optimizers remain stable across the container's lifetime.
 */
class Sequential : public Module {
public:
    /**
     * @brief Constructs an empty Sequential container initialized in training mode.
     */
    Sequential() = default;

    /**
     * @brief Constructs a Sequential container taking ownership of existing layers.
     * @param layers Ordered vector of non-null module pointers to own.
     * @throws std::invalid_argument If any entry in layers is nullptr, leaving no partial state.
     */
    explicit Sequential(std::vector<std::unique_ptr<Module>> layers);

    /**
     * @brief Appends an existing module to the end of the sequence.
     * @param module Non-null unique pointer to the module to own.
     * @throws std::invalid_argument If module is nullptr.
     */
    void add(std::unique_ptr<Module> module);

    /**
     * @brief Constructs and appends a concrete Module subclass in place.
     * @tparam ModuleT Concrete module type derived from ai::Module.
     * @tparam Args Constructor argument types forwarded to ModuleT.
     * @param args Arguments forwarded to ModuleT's constructor.
     * @return Mutable reference to the newly inserted ModuleT instance.
     */
    template <typename ModuleT, typename... Args>
        requires std::derived_from<ModuleT, Module>
    ModuleT& add(Args&&... args) {
        auto module = std::make_unique<ModuleT>(std::forward<Args>(args)...);
        ModuleT& ref = *module;
        add(std::move(module));
        return ref;
    }

    /**
     * @brief Returns the number of child modules in the container.
     * @return Count of owned child modules.
     */
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * @brief Reports whether the container holds zero child modules.
     * @return True if size() == 0; false otherwise.
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Returns a mutable reference to the child module at index with bounds checking.
     * @param index Zero-based position of the child module.
     * @return Mutable reference to the child Module.
     * @throws std::out_of_range If index >= size().
     */
    [[nodiscard]] Module& at(std::size_t index);

    /**
     * @brief Returns a read-only reference to the child module at index with bounds checking.
     * @param index Zero-based position of the child module.
     * @return Const reference to the child Module.
     * @throws std::out_of_range If index >= size().
     */
    [[nodiscard]] const Module& at(std::size_t index) const;

    /**
     * @brief Returns a mutable reference to the child module at index without bounds checking.
     * @param index Zero-based position of the child module (must satisfy index < size()).
     * @return Mutable reference to the child Module.
     */
    [[nodiscard]] Module& operator[](std::size_t index);

    /**
     * @brief Returns a read-only reference to the child module at index without bounds checking.
     * @param index Zero-based position of the child module (must satisfy index < size()).
     * @return Const reference to the child Module.
     */
    [[nodiscard]] const Module& operator[](std::size_t index) const;

    /**
     * @brief Runs forward propagation sequentially across all child modules from 0 to size() - 1.
     * @param input Non-empty 2D input batch matrix.
     * @return Output matrix produced by the final child module.
     * @throws std::logic_error If the container is empty.
     * @throws std::invalid_argument If input has zero rows or zero columns.
     */
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override;

    /**
     * @brief Propagates upstream gradients in reverse order from size() - 1 down to 0.
     * @param grad_output Upstream gradient matrix matching the last successful forward() output shape.
     * @return Gradient matrix with respect to the container input.
     * @throws std::logic_error If the container is empty or no prior forward() succeeded.
     * @throws std::invalid_argument If grad_output shape differs from the last forward() output shape.
     */
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override;

    /**
     * @brief Collects non-owning pointers to all trainable parameters across child modules in order.
     * @return Concatenated vector of Parameter pointers from index 0 to size() - 1.
     * @throws std::logic_error If any child module returns a nullptr Parameter pointer.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Updates the container training mode and propagates it to all child modules.
     * @param training True for training mode; false for evaluation/inference mode.
     */
    void set_training(bool training) override;

private:
    std::vector<std::unique_ptr<Module>> layers_;
    Eigen::Index last_output_rows_{0};
    Eigen::Index last_output_cols_{0};
};

}  // namespace ai
