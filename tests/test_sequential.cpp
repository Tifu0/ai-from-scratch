#include "ai/sequential.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/optimizers.hpp"
#include "ai/softmax.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <iostream>
#include <memory>
#include <numeric>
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

ai::Tensor affine_scale_shift(const ai::Tensor& t, float scale, float shift) {
    const ai::Tensor tc = t.contiguous();
    ai::Tensor out(tc.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(tc.numel());
    Eigen::Map<Eigen::ArrayXf>(out.data(), n) =
        Eigen::Map<const Eigen::ArrayXf>(tc.data(), n) * scale + shift;
    return out;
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
          weight_(ai::Tensor(ai::TensorShape({1, 1}), scale)),
          trace_(trace),
          destroyed_flag_(destroyed_flag) {}

    ~TraceAffineModule() override {
        if (destroyed_flag_ != nullptr) {
            *destroyed_flag_ = true;
        }
    }

    ai::Tensor forward(const ai::Tensor& input) override {
        if (trace_ != nullptr) {
            trace_->push_back(name_ + ":forward");
        }
        return affine_scale_shift(input, weight_.data.data()[0], shift_);
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        if (trace_ != nullptr) {
            trace_->push_back(name_ + ":backward");
        }
        const ai::Tensor dc = grad_output.contiguous();
        const double sum = Eigen::Map<const Eigen::ArrayXf>(
                               dc.data(), static_cast<Eigen::Index>(dc.numel()))
                               .cast<double>()
                               .sum();
        weight_.accumulate_grad(ai::Tensor(ai::TensorShape({1, 1}), static_cast<float>(sum)));
        return affine_scale_shift(dc, weight_.data.data()[0], 0.0f);
    }

    std::vector<ai::Parameter*> parameters() override { return {&weight_}; }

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
    ai::Tensor forward(const ai::Tensor& input) override {
        return is_training() ? affine_scale_shift(input, 2.0f, 0.0f) : input.clone();
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return is_training() ? affine_scale_shift(grad_output, 2.0f, 0.0f) : grad_output.clone();
    }
};

class NullParamModule final : public ai::Module {
public:
    ai::Tensor forward(const ai::Tensor& input) override { return input.clone(); }
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }
    std::vector<ai::Parameter*> parameters() override { return {nullptr}; }
};

class ThrowingForwardModule final : public ai::Module {
public:
    bool should_throw{true};

    ai::Tensor forward(const ai::Tensor& input) override {
        if (should_throw) {
            throw std::runtime_error("intentional child forward failure");
        }
        return input.clone();
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }
};

class SharedRefTensorModule final : public ai::Module {
public:
    explicit SharedRefTensorModule(ai::Parameter* shared_a, ai::Parameter* own_b = nullptr)
        : shared_a_(shared_a), own_b_(own_b) {}

    ai::Tensor forward(const ai::Tensor& input) override { return input.clone(); }
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }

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
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }
};

class NamedStateModule final : public ai::Module {
public:
    NamedStateModule(ai::Parameter* p_a,
                     ai::Parameter* p_b,
                     ai::Tensor* b_mean,
                     ai::Tensor* b_var = nullptr)
        : p_a_(p_a), p_b_(p_b), b_mean_(b_mean), b_var_(b_var) {}

    ai::Tensor forward(const ai::Tensor& input) override { return input.clone(); }
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }

    std::vector<ai::Parameter*> parameters() override {
        if (p_b_ != nullptr) {
            return {p_a_, p_b_};
        }
        return {p_a_};
    }

    std::vector<ai::NamedParameter> named_parameters() override {
        if (p_b_ != nullptr) {
            return {{"w", p_a_}, {"b", p_b_}};
        }
        return {{"w", p_a_}};
    }

    std::vector<ai::Tensor*> buffers() override {
        if (b_var_ != nullptr) {
            return {b_mean_, b_var_};
        }
        return {b_mean_};
    }

    std::vector<ai::NamedBuffer> named_buffers() override {
        if (b_var_ != nullptr) {
            return {{"running_mean", b_mean_}, {"running_var", b_var_}};
        }
        return {{"running_mean", b_mean_}};
    }

private:
    ai::Parameter* p_a_;
    ai::Parameter* p_b_;
    ai::Tensor* b_mean_;
    ai::Tensor* b_var_;
};

class NullBufferModule final : public ai::Module {
public:
    ai::Tensor forward(const ai::Tensor& input) override { return input.clone(); }
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }
    std::vector<ai::Tensor*> buffers() override { return {nullptr}; }
};

void test_construction_registration_and_inspection() {
    ai::Sequential empty_seq;
    AI_CHECK_MSG(empty_seq.empty(), "default Sequential must be empty");
    AI_CHECK_MSG(empty_seq.size() == 0, "default Sequential size must be 0");
    AI_CHECK_MSG(empty_seq.is_training(), "default Sequential must be in training mode");
    AI_CHECK_MSG(empty_seq.parameters().empty(), "empty Sequential parameters() must be empty");
    empty_seq.zero_grad();

    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(empty_seq.at(0)); },
        "at(0) on empty Sequential must throw std::out_of_range");
    const ai::Sequential& const_empty_seq = empty_seq;
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(const_empty_seq.at(0)); },
        "const at(0) on empty Sequential must throw std::out_of_range");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { empty_seq.add(nullptr); },
        "add(nullptr) must throw std::invalid_argument");
    AI_CHECK_MSG(empty_seq.empty(), "failed add(nullptr) must not mutate container");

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
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(empty_seq.at(2)); },
        "at(size()) must throw std::out_of_range");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(const_seq.at(2)); },
        "const at(size()) must throw std::out_of_range");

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
    ai::test::expect_throws<std::invalid_argument>(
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

    const ai::Tensor x(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -1.0f, 0.5f, 2.0f});
    // y = ((-0.5) * (3 * (2 * x + 1) - 2) + 4) = -3 * x + 3.5
    const ai::Tensor y = seq.forward(x);
    const ai::Tensor expected_y = affine_scale_shift(x, -3.0f, 3.5f);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y, expected_y, 1e-6f, 0.0f),
                 "Sequential forward composition mismatch");

    const ai::Tensor dy(ai::TensorShape({2, 2}), std::vector<float>{1.0f, 2.0f, -1.0f, 0.5f});
    const ai::Tensor dx = seq.backward(dy);
    const ai::Tensor expected_dx = affine_scale_shift(dy, 2.0f * 3.0f * -0.5f, 0.0f);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx, expected_dx, 1e-6f, 0.0f),
                 "Sequential backward chain mismatch");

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

    const ai::Tensor x(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -0.5f, 0.5f, 1.5f});
    const ai::Tensor y = seq.forward(x);
    const ai::Tensor dy(y.shape(), 1.0f);
    static_cast<void>(seq.backward(dy));

    bool any_nonzero = false;
    for (const ai::Parameter* param : params) {
        for (std::size_t i = 0; i < param->numel(); ++i) {
            if (param->grad.data()[i] != 0.0f) {
                any_nonzero = true;
                break;
            }
        }
    }
    AI_CHECK_MSG(any_nonzero, "backward() must populate child parameter gradients");

    seq.zero_grad();
    for (const ai::Parameter* param : params) {
        for (std::size_t i = 0; i < param->numel(); ++i) {
            AI_CHECK_MSG(param->grad.data()[i] == 0.0f,
                         "Sequential::zero_grad() must reset all child parameter gradients to zero");
        }
    }

    ai::Sequential broken_seq;
    broken_seq.add<NullParamModule>();
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(broken_seq.parameters()); },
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

    const ai::Tensor x(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -2.0f, 3.0f, 0.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(root.forward(x), affine_scale_shift(x, 4.0f, 0.0f),
                                                1e-6f, 0.0f),
                 "training mode forward across nested Sequential mismatch");

    root.set_training(false);
    AI_CHECK_MSG(!root.is_training(), "root must be in eval mode");
    AI_CHECK_MSG(!child1.is_training(), "direct child must propagate eval mode");
    AI_CHECK_MSG(!nested.is_training(), "nested Sequential must propagate eval mode");
    AI_CHECK_MSG(!nested_child.is_training(),
                 "grandchild inside nested Sequential must propagate eval mode");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(root.forward(x), x, 1e-6f, 0.0f),
                 "eval mode forward across nested Sequential mismatch");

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
    AI_CHECK_MSG(ai::test::tensors_approx_equal(root.forward(x), affine_scale_shift(x, 16.0f, 0.0f),
                                                1e-6f, 0.0f),
                 "re-enabled training mode forward across 4 modules mismatch");
}

void test_error_handling() {
    ai::Sequential empty_seq;
    const ai::Tensor ones22(ai::TensorShape({2, 2}), 1.0f);
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(empty_seq.forward(ones22)); },
        "forward() on empty Sequential must throw std::logic_error");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(empty_seq.backward(ones22)); },
        "backward() on empty Sequential must throw std::logic_error");

    ai::Sequential seq;
    seq.add<ai::Linear>(3, 2, ai::InitStrategy::Xavier, 5U);

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(seq.backward(ones22)); },
        "backward() before forward() must throw std::logic_error");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(seq.forward(ai::Tensor(ai::TensorShape({0, 3})))); },
        "forward() with 0 rows must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(seq.forward(ai::Tensor(ai::TensorShape({2, 0})))); },
        "forward() with 0 cols must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(seq.forward(ai::Tensor{})); },
        "forward() with empty Tensor must throw std::invalid_argument");

    ai::Sequential throwing_seq;
    throwing_seq.add<ai::Identity>();
    auto& toggle_throw = throwing_seq.add<ThrowingForwardModule>();
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(throwing_seq.forward(ones22)); },
        "child forward failure must propagate");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(throwing_seq.backward(ones22)); },
        "backward() after failed forward() must throw std::logic_error");

    toggle_throw.should_throw = false;
    static_cast<void>(throwing_seq.forward(ones22));
    toggle_throw.should_throw = true;
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(throwing_seq.forward(ones22)); },
        "subsequent child forward failure must propagate");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(throwing_seq.backward(ones22)); },
        "backward() after a failed subsequent forward() must throw std::logic_error");

    const ai::Tensor y = seq.forward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK_MSG(y.shape() == ai::TensorShape({2, 2}), "valid forward shape check failed");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(seq.backward(ai::Tensor(ai::TensorShape({0, 2})))); },
        "backward() with 0 rows must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(seq.backward(ai::Tensor(ai::TensorShape({3, 2}), 1.0f))); },
        "backward() with row mismatch must throw std::invalid_argument");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(seq.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f))); },
        "backward() with col mismatch must throw std::invalid_argument");
}

template <typename HiddenActivationT, typename... ActArgs>
void run_end_to_end_finite_difference_check(const ai::TensorShape& input_shape,
                                            const char* label,
                                            ActArgs&&... act_args) {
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

    const std::vector<ai::Parameter*> params = net.parameters();
    AI_CHECK_MSG(params.size() == 4, "expected 4 parameters in 2-layer Sequential");

    ai::Tensor x(input_shape);
    {
        const std::vector<float> seed_vals = {
            0.65f, -0.40f, 0.30f, -0.55f, 0.75f, -0.25f, 0.45f, 0.35f, -0.60f};
        for (std::size_t i = 0; i < x.numel(); ++i) {
            x.data()[i] = seed_vals[i % seed_vals.size()] *
                          (1.0f + 0.05f * static_cast<float>(i / seed_vals.size()));
        }
    }

    const ai::Tensor hidden_pre = fc1.forward(x);
    if constexpr (std::is_same_v<HiddenActivationT, ai::ReLU>) {
        const ai::Tensor hc = hidden_pre.contiguous();
        for (std::size_t i = 0; i < hc.numel(); ++i) {
            AI_CHECK_MSG(std::abs(hc.data()[i]) > 0.05f,
                         "test setup requires ReLU pre-activations away from 0");
        }
    }

    ai::TensorShape out_shape = input_shape;
    std::array<std::size_t, ai::kMaxTensorRank> out_dims{};
    for (std::size_t a = 0; a + 1 < input_shape.rank(); ++a) {
        out_dims[a] = input_shape[a];
    }
    out_dims[input_shape.rank() - 1] = static_cast<std::size_t>(kOut);
    out_shape = ai::TensorShape(std::span<const std::size_t>(out_dims.data(), input_shape.rank()));

    ai::Tensor upstream(out_shape);
    {
        const std::vector<float> u_seed = {
            0.40f, -0.35f, 0.25f, -0.30f, 0.55f, -0.20f, 0.50f, 0.15f, -0.45f};
        for (std::size_t i = 0; i < upstream.numel(); ++i) {
            upstream.data()[i] = u_seed[i % u_seed.size()];
        }
    }

    net.zero_grad();
    const ai::Tensor y = net.forward(x);
    AI_CHECK_MSG(y.shape() == out_shape, label);
    const ai::Tensor analytic_dx = net.backward(upstream);

    const ai::Tensor analytic_dw1 = fc1.weight().grad.clone();
    const ai::Tensor analytic_db1 = fc1.bias().grad.clone();
    const ai::Tensor analytic_dw2 = fc2.weight().grad.clone();
    const ai::Tensor analytic_db2 = fc2.bias().grad.clone();

    ai::test::check_finite_diff(
        x,
        analytic_dx,
        [&]() { return ai::test::weighted_loss(net.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "end-to-end finite-difference mismatch for dX");

    ai::test::check_finite_diff(
        params[0]->data,
        analytic_dw1,
        [&]() { return ai::test::weighted_loss(net.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "end-to-end finite-difference mismatch for W1");
    ai::test::check_finite_diff(
        params[1]->data,
        analytic_db1,
        [&]() { return ai::test::weighted_loss(net.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "end-to-end finite-difference mismatch for b1");
    ai::test::check_finite_diff(
        params[2]->data,
        analytic_dw2,
        [&]() { return ai::test::weighted_loss(net.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "end-to-end finite-difference mismatch for W2");
    ai::test::check_finite_diff(
        params[3]->data,
        analytic_db2,
        [&]() { return ai::test::weighted_loss(net.forward(x), upstream); },
        kEps,
        kAbsTol,
        kRelTol,
        "end-to-end finite-difference mismatch for b2");
}

void test_end_to_end_finite_difference_gradients() {
    run_end_to_end_finite_difference_check<ai::ReLU>(
        ai::TensorShape({3, 3}),
        "2D Linear -> ReLU -> Linear -> LogSoftmax forward shape mismatch");
    run_end_to_end_finite_difference_check<ai::GELU>(
        ai::TensorShape({2, 2, 3}),
        "3D Linear -> GELU -> Linear -> LogSoftmax forward shape mismatch",
        ai::GeluApproximation::Exact);
}

void test_no_grad_guard_skips_cache_mutation() {
    ai::Sequential seq;
    seq.add<ai::Linear>(3, 4, ai::InitStrategy::He, 11U, true);
    seq.add<ai::ReLU>();
    seq.add<ai::Linear>(4, 2, ai::InitStrategy::Xavier, 22U, true);

    const ai::Tensor x1(ai::TensorShape({2, 3}),
                        std::vector<float>{0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f});
    ai::Tensor y_no_grad;
    {
        ai::NoGradGuard guard;
        y_no_grad = seq.forward(x1);
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(seq.backward(ai::Tensor(ai::TensorShape({2, 2}), 1.0f))); },
        "Sequential::backward() must throw std::logic_error after NoGradGuard-only forward()");

    const ai::Tensor y_grad = seq.forward(x1);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y_no_grad, y_grad, 1e-6f, 0.0f),
                 "Sequential::forward() under NoGradGuard must match grad-enabled output");
}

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

    ai::Parameter shared_w(ai::TensorShape({2, 2}));
    ai::Parameter unique_w1(ai::TensorShape({1, 2}));
    ai::Parameter unique_w2(ai::TensorShape({2, 1}));

    auto& first = list.add<SharedRefTensorModule>(&shared_w, &unique_w1);
    list.add<SharedRefTensorModule>(&unique_w2);
    list.add<SharedRefTensorModule>(&shared_w);  // duplicate reference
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
    AI_CHECK_MSG(list_params.size() == 3,
                 "ModuleList::parameters() must deduplicate shared Parameter*");
    AI_CHECK_MSG(list_params[0] == &shared_w && list_params[1] == &unique_w1 &&
                     list_params[2] == &unique_w2,
                 "ModuleList::parameters() must preserve first-appearance order");

    ai::SGD opt(list_params, 0.1f);
    AI_CHECK_MSG(opt.parameters().size() == 3,
                 "Optimizer bound to deduplicated ModuleList failed");

    shared_w.grad.fill(3.0f);
    list.zero_grad();
    for (std::size_t i = 0; i < shared_w.numel(); ++i) {
        AI_CHECK_MSG(shared_w.grad.data()[i] == 0.0f,
                     "ModuleList::zero_grad must reset parameters");
    }

    list.set_training(false);
    AI_CHECK_MSG(!list.is_training() && !list[0].is_training() && !list[2].is_training(),
                 "ModuleList::set_training(false) must propagate");
    list.add<ai::ReLU>();
    AI_CHECK_MSG(!list[3].is_training(), "ModuleList::add must sync training mode");

    ai::Sequential seq;
    seq.add<SharedRefTensorModule>(&shared_w, &unique_w1);
    seq.add<SharedRefTensorModule>(&shared_w, &unique_w2);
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

    ai::Residual res(std::make_unique<Nonlinear3DTensorBlock>(0.5f));
    ai::Tensor x(ai::TensorShape({2, 3, 4}),
                 std::vector<float>{
                     -0.8f, 0.2f, 0.5f, -0.3f, 0.7f, -0.4f, 0.1f, 0.9f,
                     -0.2f, 0.6f, -0.7f, 0.3f, 0.4f, -0.5f, 0.8f, -0.1f,
                     0.3f, -0.9f, 0.2f, 0.6f, -0.4f, 0.7f, -0.2f, 0.5f});
    const ai::Tensor upstream(ai::TensorShape({2, 3, 4}),
                              std::vector<float>{
                                  0.3f, -0.5f, 0.2f, 0.7f, -0.4f, 0.6f, -0.1f, 0.8f,
                                  0.5f, -0.2f, 0.4f, -0.6f, 0.1f, 0.9f, -0.3f, 0.2f,
                                  -0.7f, 0.4f, 0.3f, -0.5f, 0.6f, -0.8f, 0.1f, 0.4f});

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

    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            static_cast<void>(res.backward(ai::Tensor(ai::TensorShape({2, 3, 5}), 1.0f)));
        },
        "Residual::backward with mismatched grad_output shape must throw");

    ai::Residual linear_res(
        std::make_unique<ai::Linear>(3, 3, ai::InitStrategy::Xavier, 42U, true));
    AI_CHECK_MSG(linear_res.parameters().size() == 2, "Residual::parameters() mismatch");
    linear_res.set_training(false);
    AI_CHECK_MSG(!linear_res.is_training() && !linear_res.block().is_training(),
                 "Residual::set_training(false) must propagate to child block");

    const ai::Tensor x2d(ai::TensorShape({2, 3}),
                         std::vector<float>{0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f});
    const ai::Tensor y2d = linear_res.forward(x2d);
    AI_CHECK_MSG(y2d.shape() == ai::TensorShape({2, 3}),
                 "Residual(Linear) 2D forward shape mismatch");
    const ai::Tensor dx2d = linear_res.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK_MSG(dx2d.shape() == ai::TensorShape({2, 3}),
                 "Residual(Linear) 2D backward shape mismatch");
}

void test_hierarchical_names_and_buffers() {
    ai::Linear lin_bias(3, 4, ai::InitStrategy::He, 1U, true);
    const auto lin_named = lin_bias.named_parameters();
    AI_CHECK_MSG(lin_named.size() == 2 &&
                     lin_named[0].first == "weight" && lin_named[0].second == &lin_bias.weight() &&
                     lin_named[1].first == "bias" && lin_named[1].second == &lin_bias.bias(),
                 "Linear named_parameters() with bias mismatch");
    AI_CHECK_MSG(lin_bias.buffers().empty() && lin_bias.named_buffers().empty(),
                 "Linear must expose zero buffers");

    ai::Linear lin_no_bias(3, 4, ai::InitStrategy::He, 2U, false);
    const auto lin_nb_named = lin_no_bias.named_parameters();
    AI_CHECK_MSG(lin_nb_named.size() == 1 &&
                     lin_nb_named[0].first == "weight" &&
                     lin_nb_named[0].second == &lin_no_bias.weight(),
                 "Linear named_parameters() without bias mismatch");

    ai::Sequential seq;
    auto& fc0 = seq.add<ai::Linear>(2, 3, ai::InitStrategy::He, 3U, true);
    seq.add<ai::ReLU>();
    auto& fc2 = seq.add<ai::Linear>(3, 2, ai::InitStrategy::Xavier, 4U, false);
    auto& nested = seq.add<ai::Sequential>();
    auto& nested_fc0 = nested.add<ai::Linear>(2, 2, ai::InitStrategy::Xavier, 5U, true);

    const auto seq_named = seq.named_parameters();
    const auto seq_params = seq.parameters();
    AI_CHECK_MSG(seq_named.size() == 5 && seq_params.size() == 5,
                 "nested Sequential named_parameters() count mismatch");
    AI_CHECK_MSG(seq_named[0].first == "0.weight" && seq_named[0].second == seq_params[0] &&
                     seq_named[0].second == &fc0.weight(),
                 "seq_named[0] mismatch");
    AI_CHECK_MSG(seq_named[1].first == "0.bias" && seq_named[1].second == &fc0.bias(),
                 "seq_named[1] mismatch");
    AI_CHECK_MSG(seq_named[2].first == "2.weight" && seq_named[2].second == &fc2.weight(),
                 "seq_named[2] mismatch");
    AI_CHECK_MSG(seq_named[3].first == "3.0.weight" && seq_named[3].second == &nested_fc0.weight(),
                 "seq_named[3] mismatch");
    AI_CHECK_MSG(seq_named[4].first == "3.0.bias" && seq_named[4].second == &nested_fc0.bias(),
                 "seq_named[4] mismatch");

    ai::Parameter shared_w(ai::TensorShape({2, 2}));
    ai::Parameter own_b(ai::TensorShape({2}));
    ai::Tensor shared_mean(ai::TensorShape({2}), 0.25f);
    ai::Tensor own_var(ai::TensorShape({2}), 1.5f);

    ai::ModuleList shared_list;
    shared_list.add<NamedStateModule>(&shared_w, &own_b, &shared_mean, &own_var);
    shared_list.add<NamedStateModule>(&shared_w, nullptr, &shared_mean, nullptr);
    const auto list_named_p = shared_list.named_parameters();
    const auto list_p = shared_list.parameters();
    AI_CHECK_MSG(list_named_p.size() == 2 && list_p.size() == 2 &&
                     list_named_p[0].first == "0.w" && list_named_p[0].second == &shared_w &&
                     list_named_p[1].first == "0.b" && list_named_p[1].second == &own_b,
                 "ModuleList::named_parameters() must deduplicate tied pointers");
    const auto list_named_b = shared_list.named_buffers();
    const auto list_b = shared_list.buffers();
    AI_CHECK_MSG(list_named_b.size() == 2 && list_b.size() == 2 &&
                     list_named_b[0].first == "0.running_mean" &&
                     list_named_b[0].second == &shared_mean &&
                     list_named_b[1].first == "0.running_var" &&
                     list_named_b[1].second == &own_var,
                 "ModuleList::named_buffers() must deduplicate tied buffers");

    auto res_inner = std::make_unique<ai::Sequential>();
    auto& res_fc = res_inner->add<ai::Linear>(2, 2, ai::InitStrategy::Xavier, 6U, true);
    res_inner->add<NamedStateModule>(&shared_w, nullptr, &shared_mean, &own_var);
    ai::Residual res(std::move(res_inner));
    const auto res_named_p = res.named_parameters();
    AI_CHECK_MSG(res_named_p.size() == 3 &&
                     res_named_p[0].first == "block.0.weight" &&
                     res_named_p[0].second == &res_fc.weight() &&
                     res_named_p[1].first == "block.0.bias" &&
                     res_named_p[1].second == &res_fc.bias() &&
                     res_named_p[2].first == "block.1.w" &&
                     res_named_p[2].second == &shared_w,
                 "Residual::named_parameters() prefix mismatch");
    const auto res_named_b = res.named_buffers();
    AI_CHECK_MSG(res_named_b.size() == 2 &&
                     res_named_b[0].first == "block.1.running_mean" &&
                     res_named_b[0].second == &shared_mean &&
                     res_named_b[1].first == "block.1.running_var" &&
                     res_named_b[1].second == &own_var,
                 "Residual::named_buffers() prefix mismatch");

    ai::Sequential bad_buf_seq;
    bad_buf_seq.add<NullBufferModule>();
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(bad_buf_seq.buffers()); },
        "Sequential::buffers() must throw std::logic_error on nullptr");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(bad_buf_seq.named_buffers()); },
        "Sequential::named_buffers() must throw std::logic_error on nullptr");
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
    test_hierarchical_names_and_buffers();

    std::cout << "Sequential tests passed.\n";
    return 0;
}
