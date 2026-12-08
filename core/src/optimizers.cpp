#include "ai/optimizers.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ai {

namespace {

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

void validate_initial_parameters(const std::vector<Parameter*>& parameters) {
    if (parameters.empty()) {
        return;
    }

    std::unordered_set<const Parameter*> seen;
    seen.reserve(parameters.size());

    for (const Parameter* param : parameters) {
        if (param == nullptr) {
            throw std::invalid_argument("Optimizer parameter list must not contain nullptr");
        }
        if (param->empty()) {
            throw std::invalid_argument("Optimizer parameter list must not contain empty Parameter");
        }
        if (!param->shapes_match()) {
            throw std::invalid_argument(
                "Optimizer parameter data and grad dimensions must match");
        }
        if (!seen.insert(param).second) {
            throw std::invalid_argument(
                "Optimizer parameter list must not contain duplicate Parameter pointers");
        }
    }
}

void validate_buffer_shapes(const std::vector<Parameter*>& params,
                            const std::vector<Eigen::MatrixXf>& buffers,
                            const char* buffer_name) {
    if (buffers.size() != params.size()) {
        throw std::logic_error(
            std::string(buffer_name) + " buffer count does not match registered parameters");
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (params[i]->rows() != buffers[i].rows() ||
            params[i]->cols() != buffers[i].cols()) {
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
    float weight_decay;
    std::size_t step_count{0};
    std::vector<Eigen::MatrixXf> m;
    std::vector<Eigen::MatrixXf> v;

    AdamEngine(const std::vector<Parameter*>& params,
               WeightDecayMode wd_mode,
               float b1,
               float b2,
               float epsilon,
               float wd)
        : mode(wd_mode),
          beta1(validate_beta(b1, "beta1")),
          beta2(validate_beta(b2, "beta2")),
          eps(validate_positive_finite(epsilon, "eps")),
          weight_decay(validate_non_negative_finite(wd, "weight_decay")) {
        m.reserve(params.size());
        v.reserve(params.size());
        for (const Parameter* param : params) {
            m.push_back(Eigen::MatrixXf::Zero(param->rows(), param->cols()));
            v.push_back(Eigen::MatrixXf::Zero(param->rows(), param->cols()));
        }
    }

    void step(const std::vector<Parameter*>& params, float learning_rate) {
        if (params.empty()) {
            return;
        }
        validate_buffer_shapes(params, m, "Adam first-moment");
        validate_buffer_shapes(params, v, "Adam second-moment");

        ++step_count;
        const double bc1_d = bias_correction_denominator(beta1, step_count);
        const double bc2_d = bias_correction_denominator(beta2, step_count);
        const double sqrt_bc2_d = std::sqrt(bc2_d);
        const float step_size =
            static_cast<float>(static_cast<double>(learning_rate) * sqrt_bc2_d / bc1_d);
        const float eps_scaled = static_cast<float>(static_cast<double>(eps) * sqrt_bc2_d);
        const float one_minus_beta1 = 1.0f - beta1;
        const float one_minus_beta2 = 1.0f - beta2;
        const bool apply_decoupled_decay =
            (mode == WeightDecayMode::Decoupled && weight_decay > 0.0f);
        const float decay_factor =
            apply_decoupled_decay ? (1.0f - learning_rate * weight_decay) : 1.0f;

        auto update_param = [&](Parameter* param, const auto& g_eff_array, std::size_t index) {
            Eigen::MatrixXf& m_buf = m[index];
            Eigen::MatrixXf& v_buf = v[index];
            m_buf.array() = beta1 * m_buf.array() + one_minus_beta1 * g_eff_array;
            v_buf.array() = beta2 * v_buf.array() + one_minus_beta2 * g_eff_array.square();

            const auto adaptive_step =
                step_size * (m_buf.array() / (v_buf.array().sqrt() + eps_scaled));
            if (apply_decoupled_decay) {
                param->data.array() = decay_factor * param->data.array() - adaptive_step;
            } else {
                param->data.array() -= adaptive_step;
            }
        };

        for (std::size_t i = 0; i < params.size(); ++i) {
            Parameter* param = params[i];
            if (mode == WeightDecayMode::Coupled && weight_decay > 0.0f) {
                update_param(param, param->grad.array() + weight_decay * param->data.array(), i);
            } else {
                update_param(param, param->grad.array(), i);
            }
        }
    }
};

}  // namespace detail

Optimizer::Optimizer(std::vector<Parameter*> parameters, float lr)
    : parameters_(std::move(parameters)),
      lr_(validate_non_negative_finite(lr, "learning rate")) {
    validate_initial_parameters(parameters_);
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
    return lr_;
}

void Optimizer::set_lr(float lr) {
    lr_ = validate_non_negative_finite(lr, "learning rate");
}

const std::vector<Parameter*>& Optimizer::parameters() const noexcept {
    return parameters_;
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
    : Optimizer(std::move(parameters), lr),
      momentum_(validate_non_negative_finite(momentum, "momentum")),
      weight_decay_(validate_non_negative_finite(weight_decay, "weight_decay")),
      nesterov_(nesterov) {
    if (nesterov_ && momentum_ <= 0.0f) {
        throw std::invalid_argument("SGD with Nesterov momentum requires momentum > 0");
    }
    if (momentum_ > 0.0f) {
        const auto& params = this->parameters();
        velocities_.reserve(params.size());
        for (const Parameter* param : params) {
            velocities_.push_back(Eigen::MatrixXf::Zero(param->rows(), param->cols()));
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

    const float learning_rate = lr();
    auto apply_update = [&](Parameter* param, const auto& g_eff_array, std::size_t index) {
        if (momentum_ == 0.0f) {
            param->data.array() -= learning_rate * g_eff_array;
            return;
        }
        Eigen::MatrixXf& v = velocities_[index];
        v.array() = momentum_ * v.array() + g_eff_array;
        if (nesterov_) {
            param->data.array() -= learning_rate * (g_eff_array + momentum_ * v.array());
        } else {
            param->data.array() -= learning_rate * v.array();
        }
    };

    for (std::size_t i = 0; i < params.size(); ++i) {
        Parameter* param = params[i];
        if (weight_decay_ > 0.0f) {
            apply_update(param, param->grad.array() + weight_decay_ * param->data.array(), i);
        } else {
            apply_update(param, param->grad.array(), i);
        }
    }
}

float SGD::momentum() const noexcept {
    return momentum_;
}

float SGD::weight_decay() const noexcept {
    return weight_decay_;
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
    : Optimizer(std::move(parameters), lr),
      engine_(std::make_unique<detail::AdamEngine>(this->parameters(),
                                                 detail::WeightDecayMode::Coupled,
                                                 beta1,
                                                 beta2,
                                                 eps,
                                                 weight_decay)) {}

Adam::~Adam() = default;

void Adam::step() {
    validate_parameters_for_step();
    engine_->step(parameters(), lr());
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
    return engine_->weight_decay;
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
    : Optimizer(std::move(parameters), lr),
      engine_(std::make_unique<detail::AdamEngine>(this->parameters(),
                                                 detail::WeightDecayMode::Decoupled,
                                                 beta1,
                                                 beta2,
                                                 eps,
                                                 weight_decay)) {}

AdamW::~AdamW() = default;

void AdamW::step() {
    validate_parameters_for_step();
    engine_->step(parameters(), lr());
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
    return engine_->weight_decay;
}

std::size_t AdamW::step_count() const noexcept {
    return engine_->step_count;
}

}  // namespace ai
