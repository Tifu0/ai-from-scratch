#include "ai/sequential.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/optimizers.hpp"
#include "ai/softmax.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::Sequential>,
              "ai::Sequential must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::Sequential>,
              "ai::Sequential must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Sequential>,
              "ai::Sequential must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Sequential>,
              "ai::Sequential must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Sequential>,
              "ai::Sequential must not be move-assignable");
static_assert(!std::is_base_of_v<ai::Module, ai::ModuleList>,
              "ai::ModuleList must not inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::ModuleList>,
              "ai::ModuleList must not be copy-constructible");
static_assert(!std::is_move_constructible_v<ai::ModuleList>,
              "ai::ModuleList must not be move-constructible");
static_assert(std::is_base_of_v<ai::Module, ai::Residual>,
              "ai::Residual must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::Residual>,
              "ai::Residual must not be copy-constructible");
static_assert(!std::is_move_constructible_v<ai::Residual>,
              "ai::Residual must not be move-constructible");

template <typename ExceptionType, typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        threw = true;
    }
    AI_CHECK_MSG(threw, message);
}

bool approx_equal(float a, float b, float abs_tol, float rel_tol) {
    const float diff = std::abs(a - b);
    const float scale = std::max(std::abs(a), std::abs(b));
    return diff <= abs_tol || diff <= rel_tol * scale;
}

float weighted_loss(const Eigen::MatrixXf& output, const Eigen::MatrixXf& weights) {
    return (output.array() * weights.array()).sum();
}

class TraceAffineModule final : public ai::Module {
public:
    TraceAffineModule(std::string name,
                      float scale,
                      float shift,
                      std::vector<std::string>* trace,
                      bool* destroyed_flag = nullptr)
        : name_(std::move(name)),
          shift_(shift),
          weight_(Eigen::MatrixXf::Constant(1, 1, scale)),
          trace_(trace),
          destroyed_flag_(destroyed_flag) {}

    ~TraceAffineModule() override {
        if (destroyed_flag_ != nullptr) {
            *destroyed_flag_ = true;
        }
    }

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        if (trace_ != nullptr) {
            trace_->push_back(name_ + ":forward");
        }
        return input * weight_.data(0, 0) + Eigen::MatrixXf::Constant(input.rows(), input.cols(), shift_);
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        if (trace_ != nullptr) {
            trace_->push_back(name_ + ":backward");
        }
        weight_.accumulate_grad(Eigen::MatrixXf::Constant(1, 1, grad_output.sum()));
        return grad_output * weight_.data(0, 0);
    }

    std::vector<ai::Parameter*> parameters() override {
        return {&weight_};
    }

    const std::string& name() const noexcept { return name_; }
    const ai::Parameter& weight() const noexcept { return weight_; }

private:
    std::string name_;
    float shift_;
    ai::Parameter weight_;
    std::vector<std::string>* trace_;
    bool* destroyed_flag_;
};

class ModeSensitiveModule final : public ai::Module {
public:
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        return is_training() ? (input * 2.0f) : input;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return is_training() ? (grad_output * 2.0f) : grad_output;
    }
};

class NullParamModule final : public ai::Module {
public:
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        return input;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return grad_output;
    }

    std::vector<ai::Parameter*> parameters() override {
        return {nullptr};
    }
};

class ThrowingForwardModule final : public ai::Module {
public:
    bool should_throw{true};

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        if (should_throw) {
            throw std::runtime_error("intentional child forward failure");
        }
        return input;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return grad_output;
    }
};

void test_construction_registration_and_inspection() {
    ai::Sequential empty_seq;
    AI_CHECK_MSG(empty_seq.empty(), "default Sequential must be empty");
    AI_CHECK_MSG(empty_seq.size() == 0, "default Sequential size must be 0");
    AI_CHECK_MSG(empty_seq.is_training(), "default Sequential must be in training mode");
    AI_CHECK_MSG(empty_seq.parameters().empty(), "empty Sequential parameters() must be empty");
    empty_seq.zero_grad();

    expect_throws<std::out_of_range>(
        [&]() { (void)empty_seq.at(0); },
        "at(0) on empty Sequential must throw std::out_of_range");
    const ai::Sequential& const_empty_seq = empty_seq;
    expect_throws<std::out_of_range>(
        [&]() { (void)const_empty_seq.at(0); },
        "const at(0) on empty Sequential must throw std::out_of_range");

    // Reject nullptr in add(std::unique_ptr<Module>) without mutating size.
    expect_throws<std::invalid_argument>(
        [&]() { empty_seq.add(nullptr); },
        "add(nullptr) must throw std::invalid_argument");
    AI_CHECK_MSG(empty_seq.empty(), "failed add(nullptr) must not mutate container");

    // In-place add<ModuleT>(args...) returns typed reference without dynamic_cast.
    ai::Linear& lin1 = empty_seq.add<ai::Linear>(3, 4, ai::InitStrategy::He, 11U, true);
    AI_CHECK_MSG(empty_seq.size() == 1, "size must be 1 after first add<ModuleT>");
    AI_CHECK_MSG(!empty_seq.empty(), "Sequential must not be empty after add");
    AI_CHECK_MSG(lin1.in_features() == 3 && lin1.out_features() == 4,
          "returned reference from add<Linear> must expose Linear interface directly");
    AI_CHECK_MSG(&empty_seq.at(0) == &lin1, "at(0) must reference the first inserted module");
    AI_CHECK_MSG(&empty_seq[0] == &lin1, "operator[](0) must reference the first inserted module");

    auto relu = std::make_unique<ai::ReLU>();
    ai::Module* raw_relu = relu.get();
    empty_seq.add(std::move(relu));
    AI_CHECK_MSG(empty_seq.size() == 2, "size must be 2 after add(unique_ptr)");
    AI_CHECK_MSG(&empty_seq.at(1) == raw_relu, "at(1) must reference second inserted module");
    AI_CHECK_MSG(&empty_seq[1] == raw_relu, "operator[](1) must reference second inserted module");

    const ai::Sequential& const_seq = empty_seq;
    AI_CHECK_MSG(&const_seq.at(0) == &lin1, "const at(0) mismatch");
    AI_CHECK_MSG(&const_seq[1] == raw_relu, "const operator[](1) mismatch");
    expect_throws<std::out_of_range>(
        [&]() { (void)empty_seq.at(2); },
        "at(size()) must throw std::out_of_range");
    expect_throws<std::out_of_range>(
        [&]() { (void)const_seq.at(2); },
        "const at(size()) must throw std::out_of_range");

    // Vector constructor: valid ownership and nullptr rejection.
    bool destroyed_first = false;
    bool destroyed_second = false;
    {
        std::vector<std::unique_ptr<ai::Module>> valid_layers;
        valid_layers.push_back(std::make_unique<TraceAffineModule>(
            "first", 2.0f, 0.0f, nullptr, &destroyed_first));
        valid_layers.push_back(std::make_unique<TraceAffineModule>(
            "second", 3.0f, 1.0f, nullptr, &destroyed_second));

        ai::Sequential vec_seq(std::move(valid_layers));
        AI_CHECK_MSG(vec_seq.size() == 2, "vector-constructed Sequential size mismatch");
        AI_CHECK_MSG(!destroyed_first && !destroyed_second,
              "owned layers must remain alive during Sequential lifetime");
    }
    AI_CHECK_MSG(destroyed_first && destroyed_second,
          "Sequential destructor must destroy all owned child modules");

    bool valid_destroyed_on_throw = false;
    expect_throws<std::invalid_argument>(
        [&]() {
            std::vector<std::unique_ptr<ai::Module>> invalid_layers;
            invalid_layers.push_back(std::make_unique<TraceAffineModule>(
                "valid", 1.0f, 0.0f, nullptr, &valid_destroyed_on_throw));
            invalid_layers.push_back(nullptr);
            ai::Sequential bad_seq(std::move(invalid_layers));
        },
        "Sequential(vector) containing nullptr must throw std::invalid_argument");
    AI_CHECK_MSG(valid_destroyed_on_throw,
          "clean-up must destroy valid modules if vector constructor throws");
}

void test_forward_backward_execution_order() {
    std::vector<std::string> trace;
    ai::Sequential seq;
    seq.add<TraceAffineModule>("layer0", 2.0f, 1.0f, &trace);
    seq.add<TraceAffineModule>("layer1", 3.0f, -2.0f, &trace);
    seq.add<TraceAffineModule>("layer2", -0.5f, 4.0f, &trace);

    Eigen::MatrixXf x(2, 2);
    x << 1.0f, -1.0f,
         0.5f,  2.0f;

    // y = ((-0.5) * (3 * (2 * x + 1) - 2) + 4) = -3 * x + 3.5
    const Eigen::MatrixXf y = seq.forward(x);
    const Eigen::MatrixXf expected_y = -3.0f * x + Eigen::MatrixXf::Constant(2, 2, 3.5f);
    AI_CHECK_MSG(y.isApprox(expected_y, 1e-6f), "Sequential forward composition mismatch");

    Eigen::MatrixXf dy(2, 2);
    dy << 1.0f,  2.0f,
         -1.0f,  0.5f;
    const Eigen::MatrixXf dx = seq.backward(dy);
    const Eigen::MatrixXf expected_dx = dy * (2.0f * 3.0f * -0.5f);
    AI_CHECK_MSG(dx.isApprox(expected_dx, 1e-6f), "Sequential backward chain mismatch");

    const std::vector<std::string> expected_trace = {
        "layer0:forward",
        "layer1:forward",
        "layer2:forward",
        "layer2:backward",
        "layer1:backward",
        "layer0:backward",
    };
    AI_CHECK_MSG(trace == expected_trace,
          "forward must run 0..N-1 and backward must run N-1..0");
}

void test_parameters_aggregation_and_zero_grad() {
    ai::Sequential seq;
    auto& lin1 = seq.add<ai::Linear>(2, 3, ai::InitStrategy::Xavier, 7U, true);
    seq.add<ai::ReLU>();
    auto& lin2 = seq.add<ai::Linear>(3, 2, ai::InitStrategy::He, 19U, false);
    seq.add<ai::Identity>();
    auto& lin3 = seq.add<ai::Linear>(2, 2, ai::InitStrategy::Xavier, 23U, true);

    const std::vector<ai::Parameter*> params = seq.parameters();
    AI_CHECK_MSG(params.size() == 5,
          "parameters() must aggregate all child parameters in exact order");
    AI_CHECK_MSG(params[0] == &lin1.weight(), "params[0] must be lin1.weight()");
    AI_CHECK_MSG(params[1] == &lin1.bias(), "params[1] must be lin1.bias()");
    AI_CHECK_MSG(params[2] == &lin2.weight(), "params[2] must be lin2.weight()");
    AI_CHECK_MSG(params[3] == &lin3.weight(), "params[3] must be lin3.weight()");
    AI_CHECK_MSG(params[4] == &lin3.bias(), "params[4] must be lin3.bias()");

    Eigen::MatrixXf x(2, 2);
    x << 1.0f, -0.5f,
         0.5f,  1.5f;
    const Eigen::MatrixXf y = seq.forward(x);
    const Eigen::MatrixXf dy = Eigen::MatrixXf::Ones(y.rows(), y.cols());
    (void)seq.backward(dy);

    bool any_nonzero = false;
    for (const ai::Parameter* param : params) {
        if (!param->grad.isZero(0.0f)) {
            any_nonzero = true;
            break;
        }
    }
    AI_CHECK_MSG(any_nonzero, "backward() must populate child parameter gradients");

    seq.zero_grad();
    for (const ai::Parameter* param : params) {
        AI_CHECK_MSG(param->grad.isZero(0.0f),
              "Sequential::zero_grad() must reset all child parameter gradients to zero");
    }

    ai::Sequential broken_seq;
    broken_seq.add<NullParamModule>();
    expect_throws<std::logic_error>(
        [&]() { (void)broken_seq.parameters(); },
        "parameters() must throw std::logic_error if a child returns nullptr");
}

void test_training_mode_propagation() {
    ai::Sequential root;
    auto& child1 = root.add<ModeSensitiveModule>();
    auto& nested = root.add<ai::Sequential>();
    auto& nested_child = nested.add<ModeSensitiveModule>();

    AI_CHECK_MSG(root.is_training() && child1.is_training() &&
              nested.is_training() && nested_child.is_training(),
          "all modules in hierarchy must start in training mode");

    Eigen::MatrixXf x(2, 2);
    x << 1.0f, -2.0f,
         3.0f,  0.5f;

    // Training mode: 2 * 2 = 4x
    AI_CHECK_MSG(root.forward(x).isApprox(x * 4.0f, 1e-6f),
          "training mode forward across nested Sequential mismatch");

    root.set_training(false);
    AI_CHECK_MSG(!root.is_training(), "root must be in eval mode");
    AI_CHECK_MSG(!child1.is_training(), "direct child must propagate eval mode");
    AI_CHECK_MSG(!nested.is_training(), "nested Sequential must propagate eval mode");
    AI_CHECK_MSG(!nested_child.is_training(),
          "grandchild inside nested Sequential must propagate eval mode");
    AI_CHECK_MSG(root.forward(x).isApprox(x, 1e-6f),
          "eval mode forward across nested Sequential mismatch");

    // Modules added while container is in eval mode must synchronize automatically.
    auto& added_in_eval = root.add<ModeSensitiveModule>();
    AI_CHECK_MSG(!added_in_eval.is_training(),
          "add<ModuleT>() must sync new module with container eval mode");

    auto extra_ptr = std::make_unique<ModeSensitiveModule>();
    extra_ptr->set_training(true);
    ModeSensitiveModule* raw_extra = extra_ptr.get();
    root.add(std::move(extra_ptr));
    AI_CHECK_MSG(!raw_extra->is_training(),
          "add(unique_ptr) must sync new module with container eval mode");

    root.set_training(true);
    AI_CHECK_MSG(root.is_training() && child1.is_training() && nested.is_training() &&
              nested_child.is_training() && added_in_eval.is_training() &&
              raw_extra->is_training(),
          "set_training(true) must re-enable training mode across entire hierarchy");
    AI_CHECK_MSG(root.forward(x).isApprox(x * 16.0f, 1e-6f),
          "re-enabled training mode forward across 4 modules mismatch");
}

void test_error_handling() {
    ai::Sequential empty_seq;
    expect_throws<std::logic_error>(
        [&]() { (void)empty_seq.forward(Eigen::MatrixXf::Ones(2, 2)); },
        "forward() on empty Sequential must throw std::logic_error");
    expect_throws<std::logic_error>(
        [&]() { (void)empty_seq.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "backward() on empty Sequential must throw std::logic_error");

    ai::Sequential seq;
    seq.add<ai::Linear>(3, 2, ai::InitStrategy::Xavier, 5U);

    expect_throws<std::logic_error>(
        [&]() { (void)seq.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "backward() before forward() must throw std::logic_error");

    expect_throws<std::invalid_argument>(
        [&]() { (void)seq.forward(Eigen::MatrixXf(0, 3)); },
        "forward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)seq.forward(Eigen::MatrixXf(2, 0)); },
        "forward() with 0 cols must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)seq.forward(Eigen::MatrixXf(0, 0)); },
        "forward() with (0, 0) must throw std::invalid_argument");

    // Failed forward must not unlock backward().
    ai::Sequential throwing_seq;
    throwing_seq.add<ai::Identity>();
    auto& toggle_throw = throwing_seq.add<ThrowingForwardModule>();
    expect_throws<std::runtime_error>(
        [&]() { (void)throwing_seq.forward(Eigen::MatrixXf::Ones(2, 2)); },
        "child forward failure must propagate");
    expect_throws<std::logic_error>(
        [&]() { (void)throwing_seq.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "backward() after failed forward() must throw std::logic_error");

    // Basic exception guarantee: if a prior forward succeeded and a later forward fails,
    // backward() is safely locked again until a full forward chain completes.
    toggle_throw.should_throw = false;
    (void)throwing_seq.forward(Eigen::MatrixXf::Ones(2, 2));
    toggle_throw.should_throw = true;
    expect_throws<std::runtime_error>(
        [&]() { (void)throwing_seq.forward(Eigen::MatrixXf::Ones(2, 2)); },
        "subsequent child forward failure must propagate");
    expect_throws<std::logic_error>(
        [&]() { (void)throwing_seq.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "backward() after a failed subsequent forward() must throw std::logic_error");

    // Valid forward followed by mismatched backward() shapes.
    const Eigen::MatrixXf y = seq.forward(Eigen::MatrixXf::Ones(2, 3));
    AI_CHECK_MSG(y.rows() == 2 && y.cols() == 2, "valid forward shape check failed");

    expect_throws<std::invalid_argument>(
        [&]() { (void)seq.backward(Eigen::MatrixXf(0, 2)); },
        "backward() with 0 rows must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)seq.backward(Eigen::MatrixXf::Ones(3, 2)); },
        "backward() with row mismatch must throw std::invalid_argument");
    expect_throws<std::invalid_argument>(
        [&]() { (void)seq.backward(Eigen::MatrixXf::Ones(2, 3)); },
        "backward() with col mismatch must throw std::invalid_argument");
}

void check_param_finite_diff(ai::Sequential& net,
                             const Eigen::MatrixXf& x,
                             const Eigen::MatrixXf& upstream,
                             ai::Parameter& param,
                             const Eigen::MatrixXf& analytic_grad,
                             float eps,
                             float abs_tol,
                             float rel_tol,
                             const char* message) {
    for (Eigen::Index r = 0; r < param.rows(); ++r) {
        for (Eigen::Index c = 0; c < param.cols(); ++c) {
            const float orig = param.data(r, c);
            param.data(r, c) = orig + eps;
            const float l_plus = weighted_loss(net.forward(x), upstream);
            param.data(r, c) = orig - eps;
            const float l_minus = weighted_loss(net.forward(x), upstream);
            param.data(r, c) = orig;
            const float num_grad = (l_plus - l_minus) / (2.0f * eps);
            AI_CHECK_MSG(approx_equal(analytic_grad(r, c), num_grad, abs_tol, rel_tol),
                  message);
        }
    }
}

template <typename HiddenActivationT, typename... ActArgs>
void run_end_to_end_finite_difference_check(const char* label, ActArgs&&... act_args) {
    constexpr Eigen::Index kBatch = 3;
    constexpr Eigen::Index kIn = 3;
    constexpr Eigen::Index kHidden = 4;
    constexpr Eigen::Index kOut = 3;
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 2e-4f;
    constexpr float kRelTol = 2e-3f;

    ai::Sequential net;
    auto& fc1 = net.add<ai::Linear>(kIn, kHidden, ai::InitStrategy::He, 101U, true);
    net.add<HiddenActivationT>(std::forward<ActArgs>(act_args)...);
    auto& fc2 = net.add<ai::Linear>(kHidden, kOut, ai::InitStrategy::Xavier, 202U, true);
    net.add<ai::LogSoftmax>();

    // Set deterministic parameters and inputs so ReLU pre-activations stay away from 0.
    std::vector<ai::Parameter*> params = net.parameters();
    AI_CHECK_MSG(params.size() == 4, "expected 4 parameters (W1, b1, W2, b2)");
    params[0]->data <<  0.60f, -0.40f,  0.35f,
                       -0.50f,  0.70f,  0.25f,
                        0.30f,  0.55f, -0.65f,
                       -0.45f, -0.35f,  0.80f;
    params[1]->data <<  0.40f, -0.35f,  0.30f, -0.25f;
    params[2]->data <<  0.50f, -0.30f,  0.40f,  0.20f,
                       -0.25f,  0.60f, -0.35f,  0.45f,
                        0.35f,  0.25f,  0.55f, -0.50f;
    params[3]->data << -0.20f, 0.15f, 0.35f;

    Eigen::MatrixXf x(kBatch, kIn);
    x <<  0.65f, -0.40f,  0.30f,
         -0.55f,  0.75f, -0.25f,
          0.45f,  0.35f, -0.60f;

    // Ensure hidden pre-activations stay well clear of 0 so ReLU is differentiable everywhere in [x-eps, x+eps].
    const Eigen::MatrixXf hidden_pre = fc1.forward(x);
    if constexpr (std::is_same_v<HiddenActivationT, ai::ReLU>) {
        AI_CHECK_MSG((hidden_pre.array().abs() > 0.05f).all(),
              "test setup requires ReLU pre-activations away from 0");
    }

    Eigen::MatrixXf upstream(kBatch, kOut);
    upstream <<  0.40f, -0.35f,  0.25f,
                -0.30f,  0.55f, -0.20f,
                 0.50f,  0.15f, -0.45f;

    net.zero_grad();
    const Eigen::MatrixXf y = net.forward(x);
    AI_CHECK_MSG(y.rows() == kBatch && y.cols() == kOut, label);
    const Eigen::MatrixXf analytic_dx = net.backward(upstream);

    const Eigen::MatrixXf analytic_dw1 = fc1.weight().grad;
    const Eigen::MatrixXf analytic_db1 = fc1.bias().grad;
    const Eigen::MatrixXf analytic_dw2 = fc2.weight().grad;
    const Eigen::MatrixXf analytic_db2 = fc2.bias().grad;

    // Finite-difference check wrt X.
    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        for (Eigen::Index c = 0; c < x.cols(); ++c) {
            Eigen::MatrixXf x_plus = x;
            Eigen::MatrixXf x_minus = x;
            x_plus(r, c) += kEps;
            x_minus(r, c) -= kEps;
            const float l_plus = weighted_loss(net.forward(x_plus), upstream);
            const float l_minus = weighted_loss(net.forward(x_minus), upstream);
            const float num_grad = (l_plus - l_minus) / (2.0f * kEps);
            AI_CHECK_MSG(approx_equal(analytic_dx(r, c), num_grad, kAbsTol, kRelTol),
                  "end-to-end finite-difference mismatch for dX");
        }
    }

    check_param_finite_diff(net, x, upstream, *params[0], analytic_dw1,
                            kEps, kAbsTol, kRelTol,
                            "end-to-end finite-difference mismatch for W1");
    check_param_finite_diff(net, x, upstream, *params[1], analytic_db1,
                            kEps, kAbsTol, kRelTol,
                            "end-to-end finite-difference mismatch for b1");
    check_param_finite_diff(net, x, upstream, *params[2], analytic_dw2,
                            kEps, kAbsTol, kRelTol,
                            "end-to-end finite-difference mismatch for W2");
    check_param_finite_diff(net, x, upstream, *params[3], analytic_db2,
                            kEps, kAbsTol, kRelTol,
                            "end-to-end finite-difference mismatch for b2");
}

void test_end_to_end_finite_difference_gradients() {
    run_end_to_end_finite_difference_check<ai::ReLU>(
        "Linear -> ReLU -> Linear -> LogSoftmax forward shape mismatch");
    run_end_to_end_finite_difference_check<ai::GELU>(
        "Linear -> GELU -> Linear -> LogSoftmax forward shape mismatch",
        ai::GeluApproximation::Exact);
}

void test_no_grad_guard_skips_cache_mutation() {
    ai::Sequential seq;
    seq.add<ai::Linear>(3, 4, ai::InitStrategy::He, 11U, true);
    seq.add<ai::ReLU>();
    seq.add<ai::Linear>(4, 2, ai::InitStrategy::Xavier, 22U, true);

    const Eigen::MatrixXf x1 = Eigen::MatrixXf::Random(2, 3);
    Eigen::MatrixXf y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = seq.forward(x1);
    }
    expect_throws<std::logic_error>(
        [&]() { (void)seq.backward(Eigen::MatrixXf::Ones(2, 2)); },
        "Sequential::backward() must throw std::logic_error after NoGradGuard-only forward()");

    const Eigen::MatrixXf y_grad = seq.forward(x1);
    AI_CHECK_MSG(y_no_grad.isApprox(y_grad, 0.0f),
          "Sequential::forward() under NoGradGuard must match grad-enabled output");
}

class SharedRef2DModule final : public ai::Module {
public:
    explicit SharedRef2DModule(ai::Parameter* shared_a, ai::Parameter* own_b = nullptr)
        : shared_a_(shared_a), own_b_(own_b) {}

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override { return input; }
    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override { return grad_output; }

    std::vector<ai::Parameter*> parameters() override {
        if (own_b_ != nullptr) {
            return {shared_a_, own_b_};
        }
        return {shared_a_};
    }

private:
    ai::Parameter* shared_a_;
    ai::Parameter* own_b_;
};

class Nonlinear3DTensorBlock final : public ai::Module {
public:
    explicit Nonlinear3DTensorBlock(float scale) : scale_(scale) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        if (ai::is_grad_enabled()) {
            cached_input_.copy_from(input);
        }
        const ai::Tensor ic = input.contiguous();
        ai::Tensor out(ic.shape());
        const float* pi = ic.data();
        float* po = out.data();
        for (std::size_t i = 0; i < ic.numel(); ++i) {
            po[i] = scale_ * pi[i] * pi[i];
        }
        return out;
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        if (cached_input_.empty()) {
            throw std::logic_error("Nonlinear3DTensorBlock::backward before forward");
        }
        const ai::Tensor dc = grad_output.contiguous();
        ai::Tensor dx(cached_input_.shape());
        const float* px = cached_input_.data();
        const float* pdy = dc.data();
        float* pdx = dx.data();
        for (std::size_t i = 0; i < cached_input_.numel(); ++i) {
            pdx[i] = pdy[i] * 2.0f * scale_ * px[i];
        }
        return dx;
    }

private:
    float scale_;
    ai::Tensor cached_input_;
};

class ShapeChangingTensorBlock final : public ai::Module {
public:
    ai::Tensor forward(const ai::Tensor& input) override {
        return ai::Tensor(ai::TensorShape({input.dim(0), input.dim(1) + 1}), 1.0f);
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output; }
};

void test_module_list_and_parameter_deduplication() {
    ai::ModuleList list;
    AI_CHECK_MSG(list.empty() && list.size() == 0 && list.is_training(),
                 "default ModuleList must be empty and in training mode");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { list.add(nullptr); },
        "ModuleList::add(nullptr) must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() {
            std::vector<std::unique_ptr<ai::Module>> mods;
            mods.push_back(std::make_unique<ai::ReLU>());
            mods.push_back(nullptr);
            ai::ModuleList bad(std::move(mods));
        },
        "ModuleList vector constructor with nullptr must throw");

    ai::Parameter shared_w(2, 2);
    ai::Parameter unique_w1(1, 2);
    ai::Parameter unique_w2(2, 1);

    auto& first = list.add<SharedRef2DModule>(&shared_w, &unique_w1);
    list.add<SharedRef2DModule>(&unique_w2);
    list.add<SharedRef2DModule>(&shared_w);  // duplicate reference
    AI_CHECK_MSG(list.size() == 3 && !list.empty(), "ModuleList size mismatch");
    AI_CHECK_MSG(&list.at(0) == &first && &list[0] == &first, "ModuleList indexing mismatch");

    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(list.at(3)); },
        "ModuleList::at out of range must throw");

    std::size_t iter_count = 0;
    for (const auto& mod : list) {
        AI_CHECK_MSG(mod != nullptr, "ModuleList range iteration element must not be null");
        ++iter_count;
    }
    AI_CHECK_MSG(iter_count == 3, "ModuleList range iteration count mismatch");

    const std::vector<ai::Parameter*> list_params = list.parameters();
    AI_CHECK_MSG(list_params.size() == 3, "ModuleList::parameters() must deduplicate shared Parameter*");
    AI_CHECK_MSG(list_params[0] == &shared_w && list_params[1] == &unique_w1 &&
                     list_params[2] == &unique_w2,
                 "ModuleList::parameters() must preserve first-appearance order");

    // Must construct Optimizer cleanly without duplicate Parameter* exception
    ai::SGD opt(list_params, 0.1f);
    AI_CHECK_MSG(opt.parameters().size() == 3, "Optimizer bound to deduplicated ModuleList failed");

    shared_w.grad.setConstant(3.0f);
    list.zero_grad();
    AI_CHECK_MSG(shared_w.grad.isZero(0.0f), "ModuleList::zero_grad must reset parameters");

    list.set_training(false);
    AI_CHECK_MSG(!list.is_training() && !list[0].is_training() && !list[2].is_training(),
                 "ModuleList::set_training(false) must propagate");
    list.add<ai::ReLU>();
    AI_CHECK_MSG(!list[3].is_training(), "ModuleList::add must sync training mode");

    // Sequential deduplication test
    ai::Sequential seq;
    seq.add<SharedRef2DModule>(&shared_w, &unique_w1);
    seq.add<SharedRef2DModule>(&shared_w, &unique_w2);
    const std::vector<ai::Parameter*> seq_params = seq.parameters();
    AI_CHECK_MSG(seq_params.size() == 3 && seq_params[0] == &shared_w &&
                     seq_params[1] == &unique_w1 && seq_params[2] == &unique_w2,
                 "Sequential::parameters() must deduplicate in first-appearance order");
}

void test_residual_nd_and_finite_diff() {
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Residual bad(nullptr); },
        "Residual(nullptr) must throw");

    ai::Residual bad_shape_res(std::make_unique<ShapeChangingTensorBlock>());
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(
                bad_shape_res.forward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f)));
        },
        "Residual::forward must throw when block output shape differs from input shape");
    ai::test::expect_throws<std::logic_error>(
        [&]() {
            static_cast<void>(
                bad_shape_res.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f)));
        },
        "Residual::backward after failed forward must throw std::logic_error");

    // 3D Tensor Residual forward/backward + finite-diff verifying dL/dx = dL/dy + dF/dx
    ai::Residual res(std::make_unique<Nonlinear3DTensorBlock>(0.5f));
    ai::Tensor x(ai::TensorShape({2, 3, 4}),
                 std::vector<float>{
                     -0.8f, 0.2f, 0.5f, -0.3f, 0.7f, -0.4f, 0.1f, 0.9f,
                     -0.2f, 0.6f, -0.7f, 0.3f, 0.4f, -0.5f, 0.8f, -0.1f,
                     0.3f, -0.9f, 0.2f, 0.6f, -0.4f, 0.7f, -0.2f, 0.5f});
    ai::Tensor upstream(ai::TensorShape({2, 3, 4}),
                        std::vector<float>{
                            0.3f, -0.5f, 0.2f, 0.7f, -0.4f, 0.6f, -0.1f, 0.8f,
                            0.5f, -0.2f, 0.4f, -0.6f, 0.1f, 0.9f, -0.3f, 0.2f,
                            -0.7f, 0.4f, 0.3f, -0.5f, 0.6f, -0.8f, 0.1f, 0.4f});

    // NoGradGuard check on Residual
    ai::Tensor y_ng;
    {
        ai::NoGradGuard guard;
        y_ng = res.forward(x);
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(res.backward(upstream)); },
        "Residual::backward after NoGradGuard-only forward must throw std::logic_error");

    const ai::Tensor y = res.forward(x);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y, y_ng, 1e-6f, 0.0f),
                 "Residual NoGradGuard forward output mismatch");
    const ai::Tensor dx = res.backward(upstream);
    AI_CHECK_MSG(dx.shape() == x.shape(), "Residual 3D backward shape mismatch");

    ai::test::check_finite_diff(
        x,
        dx,
        [&]() { return ai::test::weighted_loss(res.forward(x), upstream); },
        1e-3f,
        1e-3f,
        2e-3f,
        "Residual 3D finite-difference mismatch (dL/dx != dL/dy + dF/dx)");

    // Error paths on Residual backward
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(res.backward(ai::Tensor(ai::TensorShape({2, 3, 5}), 1.0f)));
        },
        "Residual::backward with mismatched grad_output shape must throw");

    // Residual wrapping Linear + training propagation + parameter deduplication
    ai::Residual linear_res(
        std::make_unique<ai::Linear>(3, 3, ai::InitStrategy::Xavier, 42U, true));
    AI_CHECK_MSG(linear_res.parameters().size() == 2, "Residual::parameters() mismatch");
    linear_res.set_training(false);
    AI_CHECK_MSG(!linear_res.is_training() && !linear_res.block().is_training(),
                 "Residual::set_training(false) must propagate to child block");

    const ai::Tensor x2d(ai::TensorShape({2, 3}),
                         std::vector<float>{0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f});
    const ai::Tensor y2d = linear_res.forward(x2d);
    AI_CHECK_MSG(y2d.shape() == ai::TensorShape({2, 3}), "Residual(Linear) 2D forward shape mismatch");
    const ai::Tensor dx2d = linear_res.backward(
        ai::Tensor(ai::TensorShape({2, 3}), std::vector<float>{1, 1, 1, 1, 1, 1}));
    AI_CHECK_MSG(dx2d.shape() == ai::TensorShape({2, 3}), "Residual(Linear) 2D backward shape mismatch");
}

}  // namespace

int main() {
    test_construction_registration_and_inspection();
    test_forward_backward_execution_order();
    test_parameters_aggregation_and_zero_grad();
    test_training_mode_propagation();
    test_error_handling();
    test_end_to_end_finite_difference_gradients();
    test_no_grad_guard_skips_cache_mutation();
    test_module_list_and_parameter_deduplication();
    test_residual_nd_and_finite_diff();

    std::cout << "Sequential tests passed.\n";
    return 0;
}
