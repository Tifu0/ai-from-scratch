#include "ai/optimizers.hpp"
#include "checkpoint_access.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ai {

namespace {

using ArrayMap = Eigen::Map<Eigen::ArrayXf>;
using ConstArrayMap = Eigen::Map<const Eigen::ArrayXf>;

float validate_non_negative_finite(float value, const char* name) {
    if (!std::isfinite(value) || value < 0.0f) {
        throw std::invalid_argument(
            std::string("Optimizer ") + name + " must be finite and non-negative");
    }
    return value;
}

float validate_beta(float beta, const char* name) {
    if (!std::isfinite(beta) || beta < 0.0f || beta >= 1.0f) {
        throw std::invalid_argument(
            std::string("Optimizer ") + name + " must be finite and in [0.0, 1.0)");
    }
    return beta;
}

float validate_positive_finite(float value, const char* name) {
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::invalid_argument(
            std::string("Optimizer ") + name + " must be finite and strictly positive");
    }
    return value;
}

void validate_clip_parameters(const std::vector<Parameter*>& parameters, const char* caller) {
    for (const Parameter* param : parameters) {
        if (param == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + " parameter list must not contain nullptr");
        }
        if (param->empty()) {
            throw std::invalid_argument(
                std::string(caller) + " parameter list must not contain empty Parameter");
        }
        if (!param->shapes_match()) {
            throw std::invalid_argument(
                std::string(caller) + " parameter data and grad shapes must match");
        }
    }
}

void validate_buffer_shapes(const std::vector<Parameter*>& params,
                            const std::vector<Tensor>& buffers,
                            const char* buffer_name) {
    if (buffers.size() != params.size()) {
        throw std::logic_error(
            std::string(buffer_name) + " buffer count does not match registered parameters");
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (params[i]->shape() != buffers[i].shape() || !buffers[i].is_contiguous()) {
            throw std::logic_error(
                std::string(buffer_name) + " buffer shape no longer matches Parameter shape");
        }
    }
}

double bias_correction_denominator(float beta, std::size_t step) noexcept {
    if (beta == 0.0f) {
        return 1.0;
    }
    const double beta_d = static_cast<double>(beta);
    return -std::expm1(static_cast<double>(step) * std::log1p(beta_d - 1.0));
}

}  // namespace

namespace detail {

enum class WeightDecayMode : std::uint8_t {
    Coupled,
    Decoupled
};

struct AdamEngine {
    WeightDecayMode mode;
    float beta1;
    float beta2;
    float eps;
    std::size_t step_count{0};
    std::vector<Tensor> m;
    std::vector<Tensor> v;

    AdamEngine(const std::vector<Parameter*>& params,
               WeightDecayMode wd_mode,
               float b1,
               float b2,
               float epsilon)
        : mode(wd_mode),
          beta1(validate_beta(b1, "beta1")),
          beta2(validate_beta(b2, "beta2")),
          eps(validate_positive_finite(epsilon, "eps")) {
        m.reserve(params.size());
        v.reserve(params.size());
        for (const Parameter* param : params) {
            m.emplace_back(param->shape());
            v.emplace_back(param->shape());
        }
    }

    void step(const std::vector<Parameter*>& params, const std::vector<ParamGroup>& groups) {
        if (params.empty()) {
            return;
        }
        validate_buffer_shapes(params, m, "Adam first-moment");
        validate_buffer_shapes(params, v, "Adam second-moment");

        ++step_count;
        const double bc1_d = bias_correction_denominator(beta1, step_count);
        const double bc2_d = bias_correction_denominator(beta2, step_count);
        const double sqrt_bc2_d = std::sqrt(bc2_d);
        const float eps_scaled = static_cast<float>(static_cast<double>(eps) * sqrt_bc2_d);
        const float one_minus_beta1 = 1.0f - beta1;
        const float one_minus_beta2 = 1.0f - beta2;

        auto update_param = [&](Parameter* param,
                                const auto& g_eff_array,
                                std::size_t index,
                                float step_size,
                                bool apply_decoupled_decay,
                                float decay_factor) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            ArrayMap p_data(param->data.data(), n);
            ArrayMap m_arr(m[index].data(), n);
            ArrayMap v_arr(v[index].data(), n);

            m_arr = beta1 * m_arr + one_minus_beta1 * g_eff_array;
            v_arr = beta2 * v_arr + one_minus_beta2 * g_eff_array.square();

            const auto adaptive_step = step_size * (m_arr / (v_arr.sqrt() + eps_scaled));
            if (apply_decoupled_decay) {
                p_data = decay_factor * p_data - adaptive_step;
            } else {
                p_data -= adaptive_step;
            }
        };

        std::size_t flat_idx = 0;
        for (const ParamGroup& group : groups) {
            if (!group.lr.has_value() || !group.weight_decay.has_value()) {
                throw std::logic_error(
                    "Optimizer param group is missing resolved lr or weight_decay");
            }
            const float group_lr = *group.lr;
            const float group_wd = *group.weight_decay;
            const float step_size =
                static_cast<float>(static_cast<double>(group_lr) * sqrt_bc2_d / bc1_d);
            const bool apply_decoupled_decay =
                (mode == WeightDecayMode::Decoupled && group_wd > 0.0f);
            const float decay_factor =
                apply_decoupled_decay ? (1.0f - group_lr * group_wd) : 1.0f;

            for (Parameter* param : group.parameters) {
                const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
                const ConstArrayMap p_grad(param->grad.data(), n);
                if (mode == WeightDecayMode::Coupled && group_wd > 0.0f) {
                    const ConstArrayMap p_data(param->data.data(), n);
                    update_param(param,
                                 p_grad + group_wd * p_data,
                                 flat_idx,
                                 step_size,
                                 apply_decoupled_decay,
                                 decay_factor);
                } else {
                    update_param(param,
                                 p_grad,
                                 flat_idx,
                                 step_size,
                                 apply_decoupled_decay,
                                 decay_factor);
                }
                ++flat_idx;
            }
        }
    }
};

}  // namespace detail

ParamGroups::ParamGroups(PrivateTag, std::vector<ParamGroup> list) : items(std::move(list)) {}

ParamGroups ParamGroups::from_vector(std::vector<ParamGroup> list) {
    return ParamGroups(PrivateTag{}, std::move(list));
}

Optimizer::Optimizer(std::vector<Parameter*> parameters, float lr)
    : Optimizer(ParamGroups(ParamGroup{std::move(parameters), std::nullopt, std::nullopt}),
                lr,
                0.0f) {}

Optimizer::Optimizer(ParamGroups param_groups, float default_lr, float default_weight_decay)
    : lr_(validate_non_negative_finite(default_lr, "learning rate")),
      default_weight_decay_(validate_non_negative_finite(default_weight_decay, "weight_decay")) {
    std::size_t total_params = 0;
    for (const ParamGroup& group : param_groups.items) {
        total_params += group.parameters.size();
    }

    param_groups_.reserve(param_groups.items.size());
    parameters_.reserve(total_params);
    std::unordered_set<const Parameter*> seen;
    seen.reserve(total_params);

    for (ParamGroup& group : param_groups.items) {
        const float resolved_lr =
            group.lr.has_value()
                ? validate_non_negative_finite(*group.lr, "learning rate")
                : lr_;
        const float resolved_wd =
            group.weight_decay.has_value()
                ? validate_non_negative_finite(*group.weight_decay, "weight_decay")
                : default_weight_decay_;

        for (Parameter* param : group.parameters) {
            if (param == nullptr) {
                throw std::invalid_argument("Optimizer parameter list must not contain nullptr");
            }
            if (param->empty()) {
                throw std::invalid_argument(
                    "Optimizer parameter list must not contain empty Parameter");
            }
            if (!param->shapes_match()) {
                throw std::invalid_argument(
                    "Optimizer parameter data and grad dimensions must match");
            }
            if (!seen.insert(param).second) {
                throw std::invalid_argument(
                    "Optimizer parameter list must not contain duplicate Parameter pointers");
            }
            parameters_.push_back(param);
        }

        param_groups_.push_back(
            ParamGroup{std::move(group.parameters), resolved_lr, resolved_wd});
    }
}

void Optimizer::zero_grad() {
    for (Parameter* param : parameters_) {
        if (param == nullptr) {
            throw std::logic_error("Optimizer contains a null Parameter pointer");
        }
        param->zero_grad();
    }
}

float Optimizer::lr() const noexcept {
    return param_groups_.empty() ? lr_ : param_groups_.front().lr.value_or(lr_);
}

void Optimizer::set_lr(float lr) {
    const float validated_lr = validate_non_negative_finite(lr, "learning rate");
    lr_ = validated_lr;
    for (ParamGroup& group : param_groups_) {
        group.lr = validated_lr;
    }
}

std::size_t Optimizer::num_param_groups() const noexcept {
    return param_groups_.size();
}

const std::vector<ParamGroup>& Optimizer::param_groups() const noexcept {
    return param_groups_;
}

void Optimizer::set_group_lr(std::size_t group_index, float lr) {
    if (group_index >= param_groups_.size()) {
        throw std::out_of_range("Optimizer parameter group index out of range");
    }
    param_groups_[group_index].lr = validate_non_negative_finite(lr, "learning rate");
}

const std::vector<Parameter*>& Optimizer::parameters() const noexcept {
    return parameters_;
}

float Optimizer::default_weight_decay() const noexcept {
    return default_weight_decay_;
}

void Optimizer::validate_parameters_for_step() const {
    for (const Parameter* param : parameters_) {
        if (param == nullptr) {
            throw std::logic_error("Optimizer contains a null Parameter pointer");
        }
        if (param->empty()) {
            throw std::logic_error("Optimizer cannot step on an empty Parameter");
        }
        if (!param->shapes_match()) {
            throw std::logic_error("Optimizer Parameter data and grad shapes do not match");
        }
    }
}

SGD::SGD(std::vector<Parameter*> parameters,
         float lr,
         float momentum,
         float weight_decay,
         bool nesterov)
    : SGD(ParamGroups(ParamGroup{std::move(parameters), std::nullopt, std::nullopt}),
          lr,
          momentum,
          weight_decay,
          nesterov) {}

SGD::SGD(ParamGroups param_groups,
         float lr,
         float momentum,
         float weight_decay,
         bool nesterov)
    : Optimizer(std::move(param_groups), lr, weight_decay),
      momentum_(validate_non_negative_finite(momentum, "momentum")),
      nesterov_(nesterov) {
    if (nesterov_ && momentum_ <= 0.0f) {
        throw std::invalid_argument("SGD with Nesterov momentum requires momentum > 0");
    }
    if (momentum_ > 0.0f) {
        const auto& params = this->parameters();
        velocities_.reserve(params.size());
        for (const Parameter* param : params) {
            velocities_.emplace_back(param->shape());
        }
    }
}

void SGD::step() {
    validate_parameters_for_step();
    const auto& params = parameters();
    if (params.empty()) {
        return;
    }
    if (momentum_ > 0.0f) {
        validate_buffer_shapes(params, velocities_, "SGD velocity");
    }

    auto apply_update = [&](Parameter* param,
                            const auto& g_eff_array,
                            std::size_t index,
                            float learning_rate) {
        const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
        ArrayMap p_data(param->data.data(), n);
        if (momentum_ == 0.0f) {
            p_data -= learning_rate * g_eff_array;
            return;
        }
        ArrayMap v_arr(velocities_[index].data(), n);
        v_arr = momentum_ * v_arr + g_eff_array;
        if (nesterov_) {
            p_data -= learning_rate * (g_eff_array + momentum_ * v_arr);
        } else {
            p_data -= learning_rate * v_arr;
        }
    };

    std::size_t flat_idx = 0;
    for (const ParamGroup& group : param_groups()) {
        if (!group.lr.has_value() || !group.weight_decay.has_value()) {
            throw std::logic_error("Optimizer param group is missing resolved lr or weight_decay");
        }
        const float group_lr = *group.lr;
        const float group_wd = *group.weight_decay;
        for (Parameter* param : group.parameters) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            const ConstArrayMap p_grad(param->grad.data(), n);
            if (group_wd > 0.0f) {
                const ConstArrayMap p_data(param->data.data(), n);
                apply_update(param, p_grad + group_wd * p_data, flat_idx, group_lr);
            } else {
                apply_update(param, p_grad, flat_idx, group_lr);
            }
            ++flat_idx;
        }
    }
}

float SGD::momentum() const noexcept {
    return momentum_;
}

float SGD::weight_decay() const noexcept {
    return param_groups().empty()
               ? default_weight_decay()
               : param_groups().front().weight_decay.value_or(default_weight_decay());
}

bool SGD::nesterov() const noexcept {
    return nesterov_;
}

Adam::Adam(std::vector<Parameter*> parameters,
           float lr,
           float beta1,
           float beta2,
           float eps,
           float weight_decay)
    : Adam(ParamGroups(ParamGroup{std::move(parameters), std::nullopt, std::nullopt}),
           lr,
           beta1,
           beta2,
           eps,
           weight_decay) {}

Adam::Adam(ParamGroups param_groups,
           float lr,
           float beta1,
           float beta2,
           float eps,
           float weight_decay)
    : Optimizer(std::move(param_groups), lr, weight_decay),
      engine_(std::make_unique<detail::AdamEngine>(
          this->parameters(), detail::WeightDecayMode::Coupled, beta1, beta2, eps)) {}

Adam::~Adam() = default;

void Adam::step() {
    validate_parameters_for_step();
    engine_->step(parameters(), param_groups());
}

float Adam::beta1() const noexcept {
    return engine_->beta1;
}

float Adam::beta2() const noexcept {
    return engine_->beta2;
}

float Adam::eps() const noexcept {
    return engine_->eps;
}

float Adam::weight_decay() const noexcept {
    return param_groups().empty()
               ? default_weight_decay()
               : param_groups().front().weight_decay.value_or(default_weight_decay());
}

std::size_t Adam::step_count() const noexcept {
    return engine_->step_count;
}

AdamW::AdamW(std::vector<Parameter*> parameters,
             float lr,
             float beta1,
             float beta2,
             float eps,
             float weight_decay)
    : AdamW(ParamGroups(ParamGroup{std::move(parameters), std::nullopt, std::nullopt}),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay) {}

AdamW::AdamW(ParamGroups param_groups,
             float lr,
             float beta1,
             float beta2,
             float eps,
             float weight_decay)
    : Optimizer(std::move(param_groups), lr, weight_decay),
      engine_(std::make_unique<detail::AdamEngine>(
          this->parameters(), detail::WeightDecayMode::Decoupled, beta1, beta2, eps)) {}

AdamW::~AdamW() = default;

void AdamW::step() {
    validate_parameters_for_step();
    engine_->step(parameters(), param_groups());
}

float AdamW::beta1() const noexcept {
    return engine_->beta1;
}

float AdamW::beta2() const noexcept {
    return engine_->beta2;
}

float AdamW::eps() const noexcept {
    return engine_->eps;
}

float AdamW::weight_decay() const noexcept {
    return param_groups().empty()
               ? default_weight_decay()
               : param_groups().front().weight_decay.value_or(default_weight_decay());
}

std::size_t AdamW::step_count() const noexcept {
    return engine_->step_count;
}

double clip_grad_norm(const std::vector<Parameter*>& parameters,
                      double max_norm,
                      double norm_type) {
    if (!std::isfinite(max_norm) || max_norm <= 0.0) {
        throw std::invalid_argument("clip_grad_norm max_norm must be finite and > 0");
    }
    if (std::isnan(norm_type) || norm_type <= 0.0) {
        throw std::invalid_argument(
            "clip_grad_norm norm_type must be > 0 (finite or +infinity)");
    }
    validate_clip_parameters(parameters, "clip_grad_norm");
    if (parameters.empty()) {
        return 0.0;
    }

    for (const Parameter* param : parameters) {
        const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
        if (ConstArrayMap(param->grad.data(), n).isNaN().any()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }

    double total_norm = 0.0;
    if (std::isinf(norm_type)) {
        for (const Parameter* param : parameters) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            const double param_max =
                static_cast<double>(ConstArrayMap(param->grad.data(), n).abs().maxCoeff());
            if (param_max > total_norm) {
                total_norm = param_max;
            }
        }
    } else if (norm_type == 2.0) {
        double sum_sq = 0.0;
        for (const Parameter* param : parameters) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            sum_sq += ConstArrayMap(param->grad.data(), n).cast<double>().square().sum();
        }
        total_norm = std::sqrt(sum_sq);
    } else if (norm_type == 1.0) {
        for (const Parameter* param : parameters) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            total_norm += ConstArrayMap(param->grad.data(), n).cast<double>().abs().sum();
        }
    } else {
        double max_abs = 0.0;
        for (const Parameter* param : parameters) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            const double param_max =
                static_cast<double>(ConstArrayMap(param->grad.data(), n).abs().maxCoeff());
            if (param_max > max_abs) {
                max_abs = param_max;
            }
        }
        if (max_abs == 0.0 || !std::isfinite(max_abs)) {
            total_norm = max_abs;
        } else {
            double sum_scaled = 0.0;
            for (const Parameter* param : parameters) {
                const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
                sum_scaled +=
                    (ConstArrayMap(param->grad.data(), n).cast<double>().abs() / max_abs)
                        .pow(norm_type)
                        .sum();
            }
            total_norm = max_abs * std::pow(sum_scaled, 1.0 / norm_type);
        }
    }

    if (!std::isfinite(total_norm) || total_norm == 0.0) {
        return total_norm;
    }

    if (total_norm > max_norm) {
        const float scale = static_cast<float>(max_norm / total_norm);
        for (Parameter* param : parameters) {
            const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
            ArrayMap(param->grad.data(), n) *= scale;
        }
    }
    return total_norm;
}

void clip_grad_value(const std::vector<Parameter*>& parameters, float clip_value) {
    if (!std::isfinite(clip_value) || clip_value < 0.0f) {
        throw std::invalid_argument("clip_grad_value clip_value must be finite and >= 0");
    }
    validate_clip_parameters(parameters, "clip_grad_value");
    if (parameters.empty()) {
        return;
    }

    for (Parameter* param : parameters) {
        const Eigen::Index n = static_cast<Eigen::Index>(param->numel());
        ArrayMap g(param->grad.data(), n);
        g = g.isNaN().select(g, g.max(-clip_value).min(clip_value));
    }
}

namespace detail {

namespace {

float validate_ckpt_non_negative_finite(float value, const char* name) {
    if (!std::isfinite(value) || value < 0.0f) {
        throw std::runtime_error(std::string("Checkpoint optimizer ") + name +
                                 " must be finite and non-negative");
    }
    return value;
}

float validate_ckpt_beta(float value, const char* name) {
    if (!std::isfinite(value) || value < 0.0f || value >= 1.0f) {
        throw std::runtime_error(std::string("Checkpoint optimizer ") + name +
                                 " must be finite and in [0.0, 1.0)");
    }
    return value;
}

float validate_ckpt_positive_finite(float value, const char* name) {
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::runtime_error(std::string("Checkpoint optimizer ") + name +
                                 " must be finite and strictly positive");
    }
    return value;
}

void validate_ckpt_tensor_list(const std::vector<Parameter*>& params,
                               const std::vector<Tensor>& buffers,
                               const char* label) {
    if (buffers.size() != params.size()) {
        throw std::invalid_argument(std::string("Checkpoint ") + label +
                                    " buffer count does not match optimizer parameters");
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (params[i] == nullptr || params[i]->empty()) {
            throw std::logic_error("Optimizer contains a null or empty Parameter pointer");
        }
        if (!buffers[i].is_contiguous() || buffers[i].shape() != params[i]->shape()) {
            throw std::invalid_argument(std::string("Checkpoint ") + label +
                                        " buffer shape does not match optimizer Parameter shape");
        }
    }
}

std::vector<Tensor> clone_contiguous_tensors(const std::vector<Tensor>& src) {
    std::vector<Tensor> out;
    out.reserve(src.size());
    for (const Tensor& t : src) {
        out.push_back(t.clone());
    }
    return out;
}

}  // namespace

OptimizerSnapshot CheckpointAccess::snapshot_optimizer(const Optimizer& optimizer) {
    OptimizerSnapshot snap;
    snap.default_lr = optimizer.lr_;
    snap.default_weight_decay = optimizer.default_weight_decay_;
    snap.groups.reserve(optimizer.param_groups_.size());
    for (const ParamGroup& group : optimizer.param_groups_) {
        if (group.parameters.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("Optimizer parameter group exceeds uint32_t count limit");
        }
        snap.groups.push_back(
            GroupSnapshot{group.lr.value_or(optimizer.lr_),
                          group.weight_decay.value_or(optimizer.default_weight_decay_),
                          static_cast<std::uint32_t>(group.parameters.size())});
    }

    if (const auto* sgd = dynamic_cast<const SGD*>(&optimizer); sgd != nullptr) {
        snap.kind = OptimizerKind::SGD;
        snap.step_count = 0;
        snap.momentum = sgd->momentum_;
        snap.nesterov = sgd->nesterov_;
        snap.velocities = clone_contiguous_tensors(sgd->velocities_);
        return snap;
    }
    if (const auto* adam = dynamic_cast<const Adam*>(&optimizer); adam != nullptr) {
        snap.kind = OptimizerKind::Adam;
        snap.step_count = static_cast<std::uint64_t>(adam->engine_->step_count);
        snap.beta1 = adam->engine_->beta1;
        snap.beta2 = adam->engine_->beta2;
        snap.eps = adam->engine_->eps;
        snap.m = clone_contiguous_tensors(adam->engine_->m);
        snap.v = clone_contiguous_tensors(adam->engine_->v);
        return snap;
    }
    if (const auto* adamw = dynamic_cast<const AdamW*>(&optimizer); adamw != nullptr) {
        snap.kind = OptimizerKind::AdamW;
        snap.step_count = static_cast<std::uint64_t>(adamw->engine_->step_count);
        snap.beta1 = adamw->engine_->beta1;
        snap.beta2 = adamw->engine_->beta2;
        snap.eps = adamw->engine_->eps;
        snap.m = clone_contiguous_tensors(adamw->engine_->m);
        snap.v = clone_contiguous_tensors(adamw->engine_->v);
        return snap;
    }
    throw std::invalid_argument("Unsupported Optimizer subclass for checkpoint serialization");
}

void CheckpointAccess::validate_optimizer_snapshot_domain(const OptimizerSnapshot& snapshot) {
    static_cast<void>(validate_ckpt_non_negative_finite(snapshot.default_lr, "default_lr"));
    static_cast<void>(
        validate_ckpt_non_negative_finite(snapshot.default_weight_decay, "default_weight_decay"));

    if (snapshot.step_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("Checkpoint optimizer step_count exceeds std::size_t range");
    }

    for (const GroupSnapshot& group : snapshot.groups) {
        static_cast<void>(validate_ckpt_non_negative_finite(group.lr, "group.lr"));
        static_cast<void>(
            validate_ckpt_non_negative_finite(group.weight_decay, "group.weight_decay"));
    }

    switch (snapshot.kind) {
        case OptimizerKind::SGD: {
            if (snapshot.step_count != 0) {
                throw std::runtime_error("Checkpoint SGD step_count must be 0");
            }
            static_cast<void>(validate_ckpt_non_negative_finite(snapshot.momentum, "momentum"));
            if (snapshot.nesterov && snapshot.momentum <= 0.0f) {
                throw std::runtime_error(
                    "Checkpoint SGD with Nesterov momentum requires momentum > 0");
            }
            if (snapshot.momentum == 0.0f && !snapshot.velocities.empty()) {
                throw std::runtime_error(
                    "Checkpoint vanilla SGD must not contain velocity buffers");
            }
            return;
        }
        case OptimizerKind::Adam:
        case OptimizerKind::AdamW: {
            static_cast<void>(validate_ckpt_beta(snapshot.beta1, "beta1"));
            static_cast<void>(validate_ckpt_beta(snapshot.beta2, "beta2"));
            static_cast<void>(validate_ckpt_positive_finite(snapshot.eps, "eps"));
            if (snapshot.m.size() != snapshot.v.size()) {
                throw std::runtime_error("Checkpoint Adam moment buffer counts must match");
            }
            for (std::size_t i = 0; i < snapshot.m.size(); ++i) {
                if (!snapshot.m[i].is_contiguous() || !snapshot.v[i].is_contiguous() ||
                    snapshot.m[i].shape() != snapshot.v[i].shape()) {
                    throw std::runtime_error(
                        "Checkpoint Adam moment buffers must be contiguous with matching shapes");
                }
            }
            return;
        }
    }
    throw std::runtime_error("Unsupported optimizer kind in checkpoint");
}

void CheckpointAccess::validate_optimizer_snapshot(const Optimizer& target,
                                                   const OptimizerSnapshot& snapshot) {
    validate_optimizer_snapshot_domain(snapshot);

    if (snapshot.groups.size() != target.param_groups_.size()) {
        throw std::invalid_argument(
            "Checkpoint optimizer parameter group count does not match target optimizer");
    }
    for (std::size_t i = 0; i < snapshot.groups.size(); ++i) {
        if (static_cast<std::size_t>(snapshot.groups[i].param_count) !=
            target.param_groups_[i].parameters.size()) {
            throw std::invalid_argument(
                "Checkpoint optimizer group parameter count does not match target optimizer");
        }
    }

    switch (snapshot.kind) {
        case OptimizerKind::SGD: {
            if (dynamic_cast<const SGD*>(&target) == nullptr) {
                throw std::invalid_argument(
                    "Checkpoint optimizer kind (SGD) does not match target optimizer");
            }
            if (snapshot.momentum != 0.0f) {
                validate_ckpt_tensor_list(target.parameters_, snapshot.velocities, "SGD velocity");
            }
            return;
        }
        case OptimizerKind::Adam:
        case OptimizerKind::AdamW: {
            const bool is_adam = (dynamic_cast<const Adam*>(&target) != nullptr);
            const bool is_adamw = (dynamic_cast<const AdamW*>(&target) != nullptr);
            if ((snapshot.kind == OptimizerKind::Adam && !is_adam) ||
                (snapshot.kind == OptimizerKind::AdamW && !is_adamw)) {
                throw std::invalid_argument(
                    "Checkpoint optimizer kind does not match target optimizer");
            }
            validate_ckpt_tensor_list(target.parameters_, snapshot.m, "Adam first-moment");
            validate_ckpt_tensor_list(target.parameters_, snapshot.v, "Adam second-moment");
            return;
        }
    }
    throw std::runtime_error("Unsupported optimizer kind in checkpoint");
}

void CheckpointAccess::commit_optimizer_snapshot(Optimizer& target,
                                                 OptimizerSnapshot&& snapshot) noexcept {
    target.lr_ = snapshot.default_lr;
    target.default_weight_decay_ = snapshot.default_weight_decay;
    for (std::size_t i = 0; i < snapshot.groups.size(); ++i) {
        target.param_groups_[i].lr = snapshot.groups[i].lr;
        target.param_groups_[i].weight_decay = snapshot.groups[i].weight_decay;
    }

    if (snapshot.kind == OptimizerKind::SGD) {
        auto* sgd = static_cast<SGD*>(&target);
        sgd->momentum_ = snapshot.momentum;
        sgd->nesterov_ = snapshot.nesterov;
        sgd->velocities_ = std::move(snapshot.velocities);
        return;
    }
    AdamEngine* engine = (snapshot.kind == OptimizerKind::Adam)
                             ? static_cast<Adam*>(&target)->engine_.get()
                             : static_cast<AdamW*>(&target)->engine_.get();
    engine->beta1 = snapshot.beta1;
    engine->beta2 = snapshot.beta2;
    engine->eps = snapshot.eps;
    engine->step_count = static_cast<std::size_t>(snapshot.step_count);
    engine->m = std::move(snapshot.m);
    engine->v = std::move(snapshot.v);
}

}  // namespace detail

}  // namespace ai
