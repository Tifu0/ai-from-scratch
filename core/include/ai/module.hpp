/**
 * @file module.hpp
 * @brief Polymorphic base class for neural network layers, activations, and blocks.
 */

#pragma once

#include "ai/parameter.hpp"
#include "ai/tensor.hpp"

#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ai {

/// Pairs a canonical hierarchical dotted name with a non-owning Parameter pointer.
using NamedParameter = std::pair<std::string, Parameter*>;

/// Pairs a canonical hierarchical dotted name with a non-owning buffer Tensor pointer.
using NamedBuffer = std::pair<std::string, Tensor*>;

/**
 * @brief Abstract base interface for differentiable neural network modules.
 *
 * Subclasses implement batched forward and backward passes over N-D Row-Major
 * ai::Tensor inputs and expose trainable Parameter instances via non-owning pointers.
 * Copying and moving are disabled to prevent object slicing and preserve Parameter
 * address stability across external optimizers.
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
     * @brief Computes the batched forward pass from N-D Tensor input activations.
     * @param input Input activation tensor.
     * @return Output activation tensor.
     */
    virtual Tensor forward(const Tensor& input) = 0;

    /**
     * @brief Computes input gradients and accumulates parameter gradients for N-D Tensors.
     * @param grad_output Upstream gradient tensor matching the forward output shape.
     * @return Gradient tensor with respect to the module input.
     */
    virtual Tensor backward(const Tensor& grad_output) = 0;

    /**
     * @brief Returns mutable non-owning pointers to owned trainable parameters.
     * @return Vector of Parameter pointers; empty by default for stateless modules.
     */
    [[nodiscard]] virtual std::vector<Parameter*> parameters();

    /**
     * @brief Returns mutable non-owning pointers to persistent non-trainable state buffers.
     * @return Vector of Tensor pointers; empty by default for modules without buffers.
     */
    [[nodiscard]] virtual std::vector<Tensor*> buffers();

    /**
     * @brief Returns deduplicated (name, Parameter*) pairs with deterministic dotted paths.
     *
     * The default implementation wraps parameters() using zero-based string indices ("0", "1",
     * ...) so custom subclasses overriding only parameters() remain serializable.
     *
     * @return Deduplicated vector of NamedParameter entries in first-appearance order.
     * @throws std::logic_error If any entry contains nullptr or an empty/colliding name.
     */
    [[nodiscard]] virtual std::vector<NamedParameter> named_parameters();

    /**
     * @brief Returns deduplicated (name, Tensor*) pairs for persistent non-trainable buffers.
     *
     * The default implementation wraps buffers() using zero-based string indices ("0", "1", ...).
     *
     * @return Deduplicated vector of NamedBuffer entries in first-appearance order.
     * @throws std::logic_error If any entry contains nullptr or an empty/colliding name.
     */
    [[nodiscard]] virtual std::vector<NamedBuffer> named_buffers();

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

/**
 * @brief Deduplicates parameter pointers while validating non-null entries and preserving order.
 * @param params Non-owning span of Parameter pointers collected from child modules.
 * @return Vector containing each unique Parameter* in deterministic first-appearance order.
 * @throws std::logic_error If any pointer in params is nullptr.
 */
[[nodiscard]] std::vector<Parameter*> collect_unique_parameters(
    std::span<Parameter* const> params);

/**
 * @brief Deduplicates buffer Tensor pointers while validating non-null entries and preserving order.
 * @param buffers Non-owning span of buffer Tensor pointers collected from child modules.
 * @return Vector containing each unique Tensor* in deterministic first-appearance order.
 * @throws std::logic_error If any pointer in buffers is nullptr.
 */
[[nodiscard]] std::vector<Tensor*> collect_unique_buffers(std::span<Tensor* const> buffers);

/**
 * @brief Deduplicates named parameter entries by pointer while retaining canonical first names.
 *
 * Shared/tied Parameter pointers appearing more than once are emitted once under their
 * first-appearance dotted path.
 *
 * @param params Non-owning span of NamedParameter entries collected from a module tree.
 * @return Deduplicated vector of NamedParameter entries preserving first-appearance order.
 * @throws std::logic_error If any pointer is nullptr, any name is empty, or two distinct
 *         Parameter pointers share the same name.
 */
[[nodiscard]] std::vector<NamedParameter> collect_unique_named_parameters(
    std::span<const NamedParameter> params);

/**
 * @brief Deduplicates named buffer entries by pointer while retaining canonical first names.
 *
 * Shared Tensor buffers appearing more than once are emitted once under their
 * first-appearance dotted path.
 *
 * @param buffers Non-owning span of NamedBuffer entries collected from a module tree.
 * @return Deduplicated vector of NamedBuffer entries preserving first-appearance order.
 * @throws std::logic_error If any pointer is nullptr, any name is empty, or two distinct
 *         Tensor pointers share the same name.
 */
[[nodiscard]] std::vector<NamedBuffer> collect_unique_named_buffers(
    std::span<const NamedBuffer> buffers);

/**
 * @brief RAII scope guard that temporarily switches a Module's training/evaluation mode.
 *
 * Captures `model.is_training()` on construction, invokes `model.set_training(target_training)`,
 * and restores the captured mode on scope exit or stack unwinding. The destructor swallows any
 * exception thrown by `set_training()` to remain `noexcept` and avoid `std::terminate()`.
 * Copying and moving are disabled to enforce lexical scope ownership.
 */
class [[nodiscard]] TrainingModeGuard final {
public:
    /**
     * @brief Saves the module's current training mode and switches it to @p target_training.
     * @param model Target Module whose mode is scoped to this guard's lifetime.
     * @param target_training Training flag to apply for the duration of the scope.
     */
    explicit TrainingModeGuard(Module& model, bool target_training);

    /**
     * @brief Restores the module's previous training mode without throwing.
     */
    ~TrainingModeGuard() noexcept;

    TrainingModeGuard(const TrainingModeGuard&) = delete;
    TrainingModeGuard& operator=(const TrainingModeGuard&) = delete;
    TrainingModeGuard(TrainingModeGuard&&) = delete;
    TrainingModeGuard& operator=(TrainingModeGuard&&) = delete;

private:
    Module& model_;
    bool prev_training_;
};

/**
 * @brief Reports whether backward activation caching is enabled on the current thread.
 * @return True if gradient caching is enabled (default); false inside a NoGradGuard scope.
 */
[[nodiscard]] bool is_grad_enabled() noexcept;

/**
 * @brief Thread-local RAII scope guard that temporarily disables backward activation caching.
 *
 * Constructing a NoGradGuard increments a thread-local nesting counter so
 * is_grad_enabled() returns false for the lifetime of the guard, and its
 * destructor decrements the counter to restore the previous state on scope exit
 * or stack unwinding. Copying and moving are disabled to enforce lexical scope
 * ownership.
 */
class [[nodiscard]] NoGradGuard final {
public:
    /**
     * @brief Enters a no-grad scope on the current thread.
     */
    NoGradGuard() noexcept;

    /**
     * @brief Exits the no-grad scope and restores prior thread-local gradient state.
     */
    ~NoGradGuard() noexcept;

    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;
    NoGradGuard(NoGradGuard&&) = delete;
    NoGradGuard& operator=(NoGradGuard&&) = delete;
};

}  // namespace ai
