/**
 * @file optimizers.hpp
 * @brief Decoupled parameter optimizers (Optimizer, SGD, Adam, AdamW).
 */

#pragma once

#include "ai/parameter.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <vector>

namespace ai {

namespace detail {
struct AdamEngine;
}  // namespace detail

/**
 * @brief Abstract polymorphic base class for decoupled parameter optimizers.
 *
 * Operates over non-owning Parameter pointers exposed by Module instances.
 * Copying and moving are deleted to preserve internal optimization state
 * integrity and prevent object slicing.
 */
class Optimizer {
public:
    /**
     * @brief Virtual destructor enabling safe polymorphic deletion.
     */
    virtual ~Optimizer() = default;

    Optimizer(const Optimizer&) = delete;
    Optimizer& operator=(const Optimizer&) = delete;
    Optimizer(Optimizer&&) = delete;
    Optimizer& operator=(Optimizer&&) = delete;

    /**
     * @brief Applies one optimization step to all registered parameters without mutating gradients.
     * @throws std::logic_error If any registered parameter is externally corrupted (empty,
     *         mismatched data/grad shapes, or resized relative to optimizer buffers), leaving all
     *         parameters and optimizer state unchanged.
     */
    virtual void step() = 0;

    /**
     * @brief Resets gradients to zero across all registered parameters.
     * @throws std::logic_error If any registered parameter pointer is null.
     */
    void zero_grad();

    /**
     * @brief Returns the active learning rate.
     * @return Finite non-negative learning rate.
     */
    [[nodiscard]] float lr() const noexcept;

    /**
     * @brief Updates the active learning rate after validation.
     * @param lr New learning rate (must be finite and >= 0.0f).
     * @throws std::invalid_argument If lr is non-finite or < 0.0f, preserving the prior rate.
     */
    void set_lr(float lr);

    /**
     * @brief Returns non-owning pointers to the registered trainable parameters.
     * @return Const reference to the ordered parameter pointer vector.
     */
    [[nodiscard]] const std::vector<Parameter*>& parameters() const noexcept;

protected:
    /**
     * @brief Constructs an Optimizer after validating learning rate and parameter pointers.
     * @param parameters Non-owning Parameter pointers (may be empty for parameterless modules).
     * @param lr Initial learning rate (must be finite and >= 0.0f).
     * @throws std::invalid_argument If lr is non-finite or < 0.0f, or if parameters contains
     *         nullptr, an empty Parameter, a Parameter with !shapes_match(), or duplicates.
     */
    explicit Optimizer(std::vector<Parameter*> parameters, float lr);

    /**
     * @brief Validates that every registered parameter remains non-empty and shape-consistent.
     * @throws std::logic_error If any parameter is null, empty, or fails shapes_match().
     */
    void validate_parameters_for_step() const;

private:
    std::vector<Parameter*> parameters_;
    float lr_;
};

/**
 * @brief Stochastic Gradient Descent optimizer with optional momentum, Nesterov, and L2 decay.
 *
 * Implements vanilla SGD (momentum == 0.0f), classical momentum (nesterov == false),
 * Nesterov accelerated gradient (nesterov == true), and coupled L2 weight decay.
 */
class SGD final : public Optimizer {
public:
    /**
     * @brief Constructs an SGD optimizer over the supplied parameter list.
     * @param parameters Non-owning Parameter pointers (may be empty).
     * @param lr Learning rate (must be finite and >= 0.0f).
     * @param momentum Momentum factor (must be finite and >= 0.0f).
     * @param weight_decay Coupled L2 penalty coefficient (must be finite and >= 0.0f).
     * @param nesterov Enables Nesterov accelerated momentum when true (requires momentum > 0.0f).
     * @throws std::invalid_argument If any hyperparameter or parameter entry is invalid, or if
     *         nesterov is true while momentum <= 0.0f.
     */
    SGD(std::vector<Parameter*> parameters,
        float lr,
        float momentum = 0.0f,
        float weight_decay = 0.0f,
        bool nesterov = false);

    /**
     * @brief Advances all parameters by one SGD step while leaving gradients untouched.
     * @throws std::logic_error Atomically if any parameter was corrupted or resized externally.
     */
    void step() override;

    /**
     * @brief Returns the configured momentum factor.
     * @return Finite non-negative momentum coefficient.
     */
    [[nodiscard]] float momentum() const noexcept;

    /**
     * @brief Returns the configured coupled L2 weight-decay coefficient.
     * @return Finite non-negative weight decay coefficient.
     */
    [[nodiscard]] float weight_decay() const noexcept;

    /**
     * @brief Reports whether Nesterov accelerated momentum is enabled.
     * @return True if Nesterov momentum is active; false otherwise.
     */
    [[nodiscard]] bool nesterov() const noexcept;

private:
    float momentum_;
    float weight_decay_;
    bool nesterov_;
    std::vector<Eigen::MatrixXf> velocities_;
};

/**
 * @brief Adaptive Moment Estimation (Adam) optimizer with coupled L2 weight decay.
 *
 * Maintains per-parameter first and second moment estimates with bias correction.
 * When weight_decay > 0.0f, lambda * data is added to the gradient entering both moments.
 */
class Adam final : public Optimizer {
public:
    /**
     * @brief Constructs an Adam optimizer over the supplied parameter list.
     * @param parameters Non-owning Parameter pointers (may be empty).
     * @param lr Learning rate (must be finite and >= 0.0f).
     * @param beta1 Exponential decay rate for first moment in [0.0f, 1.0f).
     * @param beta2 Exponential decay rate for second moment in [0.0f, 1.0f).
     * @param eps Numerical stability constant in denominator (must be finite and > 0.0f).
     * @param weight_decay Coupled L2 penalty coefficient (must be finite and >= 0.0f).
     * @throws std::invalid_argument If any hyperparameter or parameter entry violates its bounds.
     */
    explicit Adam(std::vector<Parameter*> parameters,
                  float lr = 1e-3f,
                  float beta1 = 0.9f,
                  float beta2 = 0.999f,
                  float eps = 1e-8f,
                  float weight_decay = 0.0f);

    /**
     * @brief Destroys the Adam optimizer and its internal moment buffers.
     */
    ~Adam() override;

    /**
     * @brief Advances moments, step_count(), and parameters by one Adam step.
     * @throws std::logic_error Atomically if any parameter was corrupted or resized externally.
     */
    void step() override;

    /**
     * @brief Returns the first-moment exponential decay rate.
     * @return Beta1 coefficient in [0.0f, 1.0f).
     */
    [[nodiscard]] float beta1() const noexcept;

    /**
     * @brief Returns the second-moment exponential decay rate.
     * @return Beta2 coefficient in [0.0f, 1.0f).
     */
    [[nodiscard]] float beta2() const noexcept;

    /**
     * @brief Returns the denominator numerical stability epsilon.
     * @return Positive finite epsilon value.
     */
    [[nodiscard]] float eps() const noexcept;

    /**
     * @brief Returns the configured coupled L2 weight-decay coefficient.
     * @return Finite non-negative weight decay coefficient.
     */
    [[nodiscard]] float weight_decay() const noexcept;

    /**
     * @brief Returns the number of optimization steps completed on non-empty parameters.
     * @return Completed step count (initialized to 0).
     */
    [[nodiscard]] std::size_t step_count() const noexcept;

private:
    std::unique_ptr<detail::AdamEngine> engine_;
};

/**
 * @brief AdamW optimizer with decoupled weight decay.
 *
 * Maintains bias-corrected first and second moments exclusively from parameter gradients
 * and applies multiplicative weight decay (1 - lr * weight_decay) directly to parameter
 * values prior to the adaptive step.
 */
class AdamW final : public Optimizer {
public:
    /**
     * @brief Constructs an AdamW optimizer over the supplied parameter list.
     * @param parameters Non-owning Parameter pointers (may be empty).
     * @param lr Learning rate (must be finite and >= 0.0f).
     * @param beta1 Exponential decay rate for first moment in [0.0f, 1.0f).
     * @param beta2 Exponential decay rate for second moment in [0.0f, 1.0f).
     * @param eps Numerical stability constant in denominator (must be finite and > 0.0f).
     * @param weight_decay Decoupled weight-decay coefficient (must be finite and >= 0.0f).
     * @throws std::invalid_argument If any hyperparameter or parameter entry violates its bounds.
     */
    explicit AdamW(std::vector<Parameter*> parameters,
                   float lr = 1e-3f,
                   float beta1 = 0.9f,
                   float beta2 = 0.999f,
                   float eps = 1e-8f,
                   float weight_decay = 0.0f);

    /**
     * @brief Destroys the AdamW optimizer and its internal moment buffers.
     */
    ~AdamW() override;

    /**
     * @brief Advances moments, step_count(), and parameters by one AdamW step.
     * @throws std::logic_error Atomically if any parameter was corrupted or resized externally.
     */
    void step() override;

    /**
     * @brief Returns the first-moment exponential decay rate.
     * @return Beta1 coefficient in [0.0f, 1.0f).
     */
    [[nodiscard]] float beta1() const noexcept;

    /**
     * @brief Returns the second-moment exponential decay rate.
     * @return Beta2 coefficient in [0.0f, 1.0f).
     */
    [[nodiscard]] float beta2() const noexcept;

    /**
     * @brief Returns the denominator numerical stability epsilon.
     * @return Positive finite epsilon value.
     */
    [[nodiscard]] float eps() const noexcept;

    /**
     * @brief Returns the configured decoupled weight-decay coefficient.
     * @return Finite non-negative weight decay coefficient.
     */
    [[nodiscard]] float weight_decay() const noexcept;

    /**
     * @brief Returns the number of optimization steps completed on non-empty parameters.
     * @return Completed step count (initialized to 0).
     */
    [[nodiscard]] std::size_t step_count() const noexcept;

private:
    std::unique_ptr<detail::AdamEngine> engine_;
};

}  // namespace ai
