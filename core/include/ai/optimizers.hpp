/**
 * @file optimizers.hpp
 * @brief Decoupled parameter optimizers (Optimizer, SGD, Adam, AdamW).
 */

#pragma once

#include "ai/parameter.hpp"
#include "ai/tensor.hpp"

#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace ai {

namespace detail {
struct AdamEngine;
struct CheckpointAccess;
}  // namespace detail

/**
 * @brief Parameter group pairing trainable parameter pointers with optional overrides.
 *
 * Any optional field left as std::nullopt inherits the optimizer's global default
 * at construction time.
 */
struct ParamGroup {
    std::vector<Parameter*> parameters;      ///< Non-owning Parameter pointers in this group.
    std::optional<float> lr{std::nullopt};   ///< Optional per-group learning rate override.
    std::optional<float> weight_decay{std::nullopt};  ///< Optional weight decay override.
};

/**
 * @brief Explicit wrapper over a sequence of ParamGroup definitions.
 *
 * Accepts one or more ParamGroup arguments or `from_vector()` without matching empty `{}`
 * brace-lists, preventing overload ambiguity against legacy `std::vector<Parameter*>`
 * optimizer constructors.
 */
struct ParamGroups {
    std::vector<ParamGroup> items;  ///< Ordered list of parameter groups.

    /**
     * @brief Constructs a ParamGroups wrapper from one or more ParamGroup arguments.
     * @tparam Groups Argument types convertible/identical to ParamGroup (at least one required).
     * @param groups One or more ParamGroup entries moved/copied into items.
     */
    template <typename... Groups>
        requires(sizeof...(Groups) >= 1 &&
                 (std::same_as<std::remove_cvref_t<Groups>, ParamGroup> && ...))
    explicit ParamGroups(Groups&&... groups) {
        items.reserve(sizeof...(Groups));
        (items.emplace_back(std::forward<Groups>(groups)), ...);
    }

    /**
     * @brief Constructs a ParamGroups wrapper from an arbitrary (possibly empty) vector.
     * @param list Vector of ParamGroup entries moved into items.
     * @return Constructed ParamGroups instance owning list.
     */
    [[nodiscard]] static ParamGroups from_vector(std::vector<ParamGroup> list);

private:
    struct PrivateTag {};
    ParamGroups(PrivateTag, std::vector<ParamGroup> list);
};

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
     *
     * Returns the first parameter group's learning rate, or the global default
     * learning rate when param_groups() is empty.
     * @return Finite non-negative learning rate.
     */
    [[nodiscard]] float lr() const noexcept;

    /**
     * @brief Updates the global default and all parameter group learning rates after validation.
     * @param lr New learning rate (must be finite and >= 0.0f).
     * @throws std::invalid_argument If lr is non-finite or < 0.0f, preserving prior rates.
     */
    void set_lr(float lr);

    /**
     * @brief Returns the number of registered parameter groups.
     * @return Parameter group count.
     */
    [[nodiscard]] std::size_t num_param_groups() const noexcept;

    /**
     * @brief Returns read-only access to the resolved parameter groups.
     *
     * Every group returned has both lr and weight_decay optionals populated.
     * @return Const reference to the ordered parameter group vector.
     */
    [[nodiscard]] const std::vector<ParamGroup>& param_groups() const noexcept;

    /**
     * @brief Updates the learning rate of a specific parameter group after validation.
     * @param group_index Zero-based index into param_groups().
     * @param lr New learning rate for the selected group (must be finite and >= 0.0f).
     * @throws std::out_of_range If group_index >= num_param_groups().
     * @throws std::invalid_argument If lr is non-finite or < 0.0f, preserving prior rates.
     */
    void set_group_lr(std::size_t group_index, float lr);

    /**
     * @brief Returns non-owning pointers to all registered trainable parameters across groups.
     * @return Const reference to the flattened ordered parameter pointer vector.
     */
    [[nodiscard]] const std::vector<Parameter*>& parameters() const noexcept;

protected:
    /**
     * @brief Constructs an Optimizer with a single group after validating lr and parameters.
     * @param parameters Non-owning Parameter pointers (may be empty for parameterless modules).
     * @param lr Initial learning rate (must be finite and >= 0.0f).
     * @throws std::invalid_argument If lr is non-finite or < 0.0f, or if parameters contains
     *         nullptr, an empty Parameter, a Parameter with !shapes_match(), or duplicates.
     */
    explicit Optimizer(std::vector<Parameter*> parameters, float lr);

    /**
     * @brief Constructs an Optimizer from parameter groups and global hyperparameter defaults.
     * @param param_groups Explicit ParamGroups definition (may contain zero groups).
     * @param default_lr Default learning rate applied to groups with lr == std::nullopt
     *        (must be finite and >= 0.0f).
     * @param default_weight_decay Default weight decay applied to groups with
     *        weight_decay == std::nullopt (must be finite and >= 0.0f).
     * @throws std::invalid_argument If default_lr, default_weight_decay, or any group override
     *         is non-finite or < 0.0f, or if parameters across all groups contain nullptr,
     *         empty Parameter instances, !shapes_match(), or duplicate pointers.
     */
    Optimizer(ParamGroups param_groups, float default_lr, float default_weight_decay = 0.0f);

    /**
     * @brief Returns the optimizer's global default weight decay coefficient.
     * @return Finite non-negative default weight decay.
     */
    [[nodiscard]] float default_weight_decay() const noexcept;

    /**
     * @brief Validates that every registered parameter remains non-empty and shape-consistent.
     * @throws std::logic_error If any parameter is null, empty, or fails shapes_match().
     */
    void validate_parameters_for_step() const;

private:
    friend struct detail::CheckpointAccess;

    std::vector<ParamGroup> param_groups_;
    std::vector<Parameter*> parameters_;
    float lr_;
    float default_weight_decay_;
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
     * @brief Constructs an SGD optimizer over explicit parameter groups with global defaults.
     * @param param_groups Parameter groups with optional per-group lr and weight_decay overrides.
     * @param lr Default learning rate (must be finite and >= 0.0f).
     * @param momentum Momentum factor shared across groups (must be finite and >= 0.0f).
     * @param weight_decay Default coupled L2 penalty coefficient (must be finite and >= 0.0f).
     * @param nesterov Enables Nesterov accelerated momentum when true (requires momentum > 0.0f).
     * @throws std::invalid_argument If any hyperparameter, group override, or parameter entry is
     *         invalid, or if nesterov is true while momentum <= 0.0f.
     */
    SGD(ParamGroups param_groups,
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
    friend struct detail::CheckpointAccess;

    float momentum_;
    bool nesterov_;
    std::vector<Tensor> velocities_;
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
     * @brief Constructs an Adam optimizer over explicit parameter groups with global defaults.
     * @param param_groups Parameter groups with optional per-group lr and weight_decay overrides.
     * @param lr Default learning rate (must be finite and >= 0.0f).
     * @param beta1 Exponential decay rate for first moment in [0.0f, 1.0f).
     * @param beta2 Exponential decay rate for second moment in [0.0f, 1.0f).
     * @param eps Numerical stability constant in denominator (must be finite and > 0.0f).
     * @param weight_decay Default coupled L2 penalty coefficient (must be finite and >= 0.0f).
     * @throws std::invalid_argument If any hyperparameter, group override, or parameter entry
     *         violates its bounds.
     */
    explicit Adam(ParamGroups param_groups,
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
    friend struct detail::CheckpointAccess;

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
     * @brief Constructs an AdamW optimizer over explicit parameter groups with global defaults.
     * @param param_groups Parameter groups with optional per-group lr and weight_decay overrides.
     * @param lr Default learning rate (must be finite and >= 0.0f).
     * @param beta1 Exponential decay rate for first moment in [0.0f, 1.0f).
     * @param beta2 Exponential decay rate for second moment in [0.0f, 1.0f).
     * @param eps Numerical stability constant in denominator (must be finite and > 0.0f).
     * @param weight_decay Default decoupled weight-decay coefficient (must be finite and >= 0.0f).
     * @throws std::invalid_argument If any hyperparameter, group override, or parameter entry
     *         violates its bounds.
     */
    explicit AdamW(ParamGroups param_groups,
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
    friend struct detail::CheckpointAccess;

    std::unique_ptr<detail::AdamEngine> engine_;
};

/**
 * @brief Clips gradient norm across parameters in place using double-precision accumulation.
 *
 * Computes the total pre-clip Lp norm (or L-infinity norm when norm_type == +infinity) over
 * all parameter gradients. If total_norm is finite and exceeds max_norm, all gradients are
 * scaled in place by max_norm / total_norm. Zero gradients and non-finite total norms (NaN or
 * +infinity) leave all gradients untouched.
 *
 * @param parameters Non-owning Parameter pointers whose grad matrices are clipped.
 * @param max_norm Maximum allowed total gradient norm (must be finite and > 0.0).
 * @param norm_type Norm order p > 0.0 (finite or +infinity).
 * @return Pre-clip total gradient norm in double precision (0.0 if parameters is empty).
 * @throws std::invalid_argument If max_norm is non-finite or <= 0.0, norm_type is NaN or <= 0.0,
 *         or parameters contains nullptr, an empty Parameter, or !shapes_match().
 */
[[nodiscard]] double clip_grad_norm(const std::vector<Parameter*>& parameters,
                                    double max_norm,
                                    double norm_type = 2.0);

/**
 * @brief Clamps all gradient entries element-wise in place to [-clip_value, +clip_value].
 *
 * Finite and infinite entries are clamped symmetrically to [-clip_value, +clip_value],
 * while NaN entries are preserved unmodified.
 *
 * @param parameters Non-owning Parameter pointers whose grad matrices are clamped.
 * @param clip_value Non-negative finite clamping bound.
 * @throws std::invalid_argument If clip_value is non-finite or < 0.0f, or if parameters
 *         contains nullptr, an empty Parameter, or !shapes_match().
 */
void clip_grad_value(const std::vector<Parameter*>& parameters, float clip_value);

}  // namespace ai
