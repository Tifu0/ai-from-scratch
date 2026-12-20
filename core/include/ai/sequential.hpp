/**
 * @file sequential.hpp
 * @brief Structural module containers (ModuleList, Sequential, Residual) owning child modules.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/tensor.hpp"

#include <concepts>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace ai {

/**
 * @brief Indexed, iterable container owning child Module instances without a fixed forward graph.
 *
 * Intentionally does not inherit from Module because it imposes no implicit execution order.
 * Non-copyable and non-movable to preserve child module and Parameter address stability.
 */
class ModuleList final {
public:
    /// Iterator type over owned child module pointers.
    using iterator = std::vector<std::unique_ptr<Module>>::iterator;
    /// Const iterator type over owned child module pointers.
    using const_iterator = std::vector<std::unique_ptr<Module>>::const_iterator;

    /**
     * @brief Constructs an empty ModuleList initialized in training mode.
     */
    ModuleList() = default;

    /**
     * @brief Constructs a ModuleList taking ownership of existing non-null child modules.
     * @param modules Ordered vector of non-null module pointers to own.
     * @throws std::invalid_argument If any entry in modules is nullptr, leaving no partial state.
     */
    explicit ModuleList(std::vector<std::unique_ptr<Module>> modules);

    ModuleList(const ModuleList&) = delete;
    ModuleList& operator=(const ModuleList&) = delete;
    ModuleList(ModuleList&&) = delete;
    ModuleList& operator=(ModuleList&&) = delete;

    /**
     * @brief Appends an existing module to the end of the list and syncs training mode.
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
     * @brief Returns the number of child modules in the list.
     * @return Count of owned child modules.
     */
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * @brief Reports whether the list holds zero child modules.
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
     * @brief Returns an iterator to the beginning of the owned module sequence.
     * @return Mutable begin iterator.
     */
    [[nodiscard]] iterator begin() noexcept;

    /**
     * @brief Returns an iterator to the end of the owned module sequence.
     * @return Mutable end iterator.
     */
    [[nodiscard]] iterator end() noexcept;

    /**
     * @brief Returns a const iterator to the beginning of the owned module sequence.
     * @return Const begin iterator.
     */
    [[nodiscard]] const_iterator begin() const noexcept;

    /**
     * @brief Returns a const iterator to the end of the owned module sequence.
     * @return Const end iterator.
     */
    [[nodiscard]] const_iterator end() const noexcept;

    /**
     * @brief Returns a const iterator to the beginning of the owned module sequence.
     * @return Const begin iterator.
     */
    [[nodiscard]] const_iterator cbegin() const noexcept;

    /**
     * @brief Returns a const iterator to the end of the owned module sequence.
     * @return Const end iterator.
     */
    [[nodiscard]] const_iterator cend() const noexcept;

    /**
     * @brief Collects deduplicated non-owning Parameter pointers across all children in order.
     * @return Deduplicated vector of Parameter pointers preserving first-appearance order.
     * @throws std::logic_error If any child module returns a nullptr Parameter pointer.
     */
    [[nodiscard]] std::vector<Parameter*> parameters();

    /**
     * @brief Collects deduplicated non-owning buffer Tensor pointers across all children in order.
     * @return Deduplicated vector of Tensor pointers preserving first-appearance order.
     * @throws std::logic_error If any child module returns a nullptr Tensor pointer.
     */
    [[nodiscard]] std::vector<Tensor*> buffers();

    /**
     * @brief Collects deduplicated named parameters prefixed by zero-based child index ("0.weight").
     * @return Deduplicated vector of NamedParameter entries preserving first-appearance order.
     * @throws std::logic_error If any child returns nullptr, an empty name, or colliding names.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters();

    /**
     * @brief Collects deduplicated named buffers prefixed by zero-based child index ("0.running_mean").
     * @return Deduplicated vector of NamedBuffer entries preserving first-appearance order.
     * @throws std::logic_error If any child returns nullptr, an empty name, or colliding names.
     */
    [[nodiscard]] std::vector<NamedBuffer> named_buffers();

    /**
     * @brief Resets gradients to zero across all unique child parameters.
     * @throws std::logic_error If any child module returns a nullptr Parameter pointer.
     */
    void zero_grad();

    /**
     * @brief Updates the list training mode and propagates it to all child modules.
     * @param training True for training mode; false for evaluation/inference mode.
     */
    void set_training(bool training);

    /**
     * @brief Reports whether the list is currently in training mode.
     * @return True if in training mode; false otherwise.
     */
    [[nodiscard]] bool is_training() const noexcept;

private:
    std::vector<std::unique_ptr<Module>> modules_;
    bool training_{true};
};

/**
 * @brief Ordered composite Module that executes child modules sequentially.
 *
 * Composes an internal ModuleList to own child modules exclusively via
 * std::unique_ptr<Module> and inherits non-copyable, non-movable semantics from
 * Module so Parameter addresses exposed to external optimizers remain stable.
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
        return modules_.add<ModuleT>(std::forward<Args>(args)...);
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
     * @brief Runs forward propagation sequentially across all child modules on an N-D Tensor.
     * @param input Non-empty input Tensor.
     * @return Output Tensor produced by the final child module.
     * @throws std::logic_error If the container is empty.
     * @throws std::invalid_argument If input is empty.
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Propagates upstream gradients in reverse order across all child modules.
     * @param grad_output Upstream gradient Tensor matching the last forward() output shape.
     * @return Gradient Tensor with respect to the container input.
     * @throws std::logic_error If the container is empty or no prior forward() succeeded.
     * @throws std::invalid_argument If grad_output shape differs from the last forward() output shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Collects deduplicated non-owning pointers to trainable parameters across children.
     * @return Deduplicated vector of Parameter pointers preserving first-appearance order.
     * @throws std::logic_error If any child module returns a nullptr Parameter pointer.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Collects deduplicated non-owning buffer Tensor pointers across children.
     * @return Deduplicated vector of Tensor pointers preserving first-appearance order.
     * @throws std::logic_error If any child module returns a nullptr Tensor pointer.
     */
    [[nodiscard]] std::vector<Tensor*> buffers() override;

    /**
     * @brief Collects deduplicated named parameters prefixed by zero-based child index.
     * @return Deduplicated vector of NamedParameter entries preserving first-appearance order.
     * @throws std::logic_error If any child returns nullptr, an empty name, or colliding names.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Collects deduplicated named buffers prefixed by zero-based child index.
     * @return Deduplicated vector of NamedBuffer entries preserving first-appearance order.
     * @throws std::logic_error If any child returns nullptr, an empty name, or colliding names.
     */
    [[nodiscard]] std::vector<NamedBuffer> named_buffers() override;

    /**
     * @brief Updates the container training mode and propagates it to all child modules.
     * @param training True for training mode; false for evaluation/inference mode.
     */
    void set_training(bool training) override;

private:
    ModuleList modules_;
    TensorShape last_output_shape_;
};

/**
 * @brief Residual skip-connection Module computing Y = X + block(X) with shape verification.
 *
 * Owns a single inner Module via std::unique_ptr<Module>, enforces exact output shape
 * agreement with the input, propagates dX = dY + d_block(X) during backward(), deduplicates
 * exposed Parameter pointers, and respects NoGradGuard caching rules.
 */
class Residual final : public Module {
public:
    /**
     * @brief Constructs a Residual wrapper taking ownership of block.
     * @param block Non-null unique pointer to the residual sub-module F(x).
     * @throws std::invalid_argument If block is nullptr.
     */
    explicit Residual(std::unique_ptr<Module> block);

    /**
     * @brief Returns a mutable reference to the wrapped residual sub-module.
     * @return Mutable reference to the inner Module.
     */
    [[nodiscard]] Module& block() noexcept;

    /**
     * @brief Returns a read-only reference to the wrapped residual sub-module.
     * @return Const reference to the inner Module.
     */
    [[nodiscard]] const Module& block() const noexcept;

    /**
     * @brief Computes Y = X + block(X) after validating non-empty input and shape equality.
     * @param input Non-empty input Tensor.
     * @return Sum Tensor X + block(X) with shape equal to input.shape().
     * @throws std::invalid_argument If input is empty or block(input).shape() != input.shape().
     */
    Tensor forward(const Tensor& input) override;

    /**
     * @brief Computes dX = grad_output + block().backward(grad_output).
     * @param grad_output Upstream gradient Tensor matching the last forward() shape.
     * @return Combined input gradient Tensor matching the last forward() shape.
     * @throws std::logic_error If called before forward() or if block backward changes shape.
     * @throws std::invalid_argument If grad_output.shape() differs from last forward() shape.
     */
    Tensor backward(const Tensor& grad_output) override;

    /**
     * @brief Collects deduplicated non-owning Parameter pointers from the wrapped block.
     * @return Deduplicated vector of Parameter pointers preserving first-appearance order.
     * @throws std::logic_error If the inner block returns any nullptr Parameter pointer.
     */
    [[nodiscard]] std::vector<Parameter*> parameters() override;

    /**
     * @brief Collects deduplicated non-owning buffer Tensor pointers from the wrapped block.
     * @return Deduplicated vector of Tensor pointers preserving first-appearance order.
     * @throws std::logic_error If the inner block returns any nullptr Tensor pointer.
     */
    [[nodiscard]] std::vector<Tensor*> buffers() override;

    /**
     * @brief Collects deduplicated named parameters from the wrapped block prefixed with "block.".
     * @return Deduplicated vector of NamedParameter entries preserving first-appearance order.
     * @throws std::logic_error If the inner block returns nullptr, an empty name, or collisions.
     */
    [[nodiscard]] std::vector<NamedParameter> named_parameters() override;

    /**
     * @brief Collects deduplicated named buffers from the wrapped block prefixed with "block.".
     * @return Deduplicated vector of NamedBuffer entries preserving first-appearance order.
     * @throws std::logic_error If the inner block returns nullptr, an empty name, or collisions.
     */
    [[nodiscard]] std::vector<NamedBuffer> named_buffers() override;

    /**
     * @brief Updates the Residual training mode and propagates it to the wrapped block.
     * @param training True for training mode; false for evaluation/inference mode.
     */
    void set_training(bool training) override;

private:
    std::unique_ptr<Module> block_;
    TensorShape last_shape_;
};

}  // namespace ai
