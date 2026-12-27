#include "ai/module.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_abstract_v<ai::Module>, "ai::Module must be abstract");
static_assert(std::has_virtual_destructor_v<ai::Module>,
              "ai::Module must have a virtual destructor");
static_assert(!std::is_copy_constructible_v<ai::Module>,
              "ai::Module must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Module>,
              "ai::Module must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Module>,
              "ai::Module must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Module>,
              "ai::Module must not be move-assignable");

ai::Tensor scale_tensor(const ai::Tensor& t, float factor) {
    const ai::Tensor tc = t.contiguous();
    ai::Tensor out(tc.shape());
    const Eigen::Index n = static_cast<Eigen::Index>(tc.numel());
    Eigen::Map<Eigen::ArrayXf>(out.data(), n) =
        Eigen::Map<const Eigen::ArrayXf>(tc.data(), n) * factor;
    return out;
}

class StatelessScaleModule final : public ai::Module {
public:
    explicit StatelessScaleModule(float scale, bool* destroyed_flag = nullptr)
        : scale_(scale), destroyed_flag_(destroyed_flag) {}

    ~StatelessScaleModule() override {
        if (destroyed_flag_ != nullptr) {
            *destroyed_flag_ = true;
        }
    }

    ai::Tensor forward(const ai::Tensor& input) override { return scale_tensor(input, scale_); }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return scale_tensor(grad_output, scale_);
    }

private:
    float scale_;
    bool* destroyed_flag_;
};

class ParameterizedAffineModule final : public ai::Module {
public:
    explicit ParameterizedAffineModule(std::size_t features)
        : weight_(ai::Tensor(ai::TensorShape({1, features}), 2.0f)),
          bias_(ai::Tensor(ai::TensorShape({1, features}), 1.0f)) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        last_input_.copy_from(input);
        const auto x_mat = last_input_.flatten_last_dim();
        ai::Tensor out(last_input_.shape());
        auto out_mat = out.flatten_last_dim();
        const Eigen::Index cols = static_cast<Eigen::Index>(weight_.shape()[1]);
        const auto w_row = Eigen::Map<const Eigen::RowVectorXf>(weight_.data.data(), cols);
        const auto b_row = Eigen::Map<const Eigen::RowVectorXf>(bias_.data.data(), cols);
        out_mat = (x_mat.array().rowwise() * w_row.array()).matrix();
        out_mat.rowwise() += b_row;
        return out;
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        const ai::Tensor dy_c = grad_output.contiguous();
        const auto dy_mat = dy_c.flatten_last_dim();
        const auto x_mat = last_input_.flatten_last_dim();
        const Eigen::Index cols = static_cast<Eigen::Index>(weight_.shape()[1]);

        weight_.accumulate_grad_noalias(
            (dy_mat.array() * x_mat.array()).colwise().sum().matrix());
        bias_.accumulate_grad_noalias(dy_mat.colwise().sum());

        ai::Tensor dx(dy_c.shape());
        const auto w_row = Eigen::Map<const Eigen::RowVectorXf>(weight_.data.data(), cols);
        dx.flatten_last_dim() = (dy_mat.array().rowwise() * w_row.array()).matrix();
        return dx;
    }

    std::vector<ai::Parameter*> parameters() override { return {&weight_, &bias_}; }

    const ai::Parameter& weight() const noexcept { return weight_; }
    const ai::Parameter& bias() const noexcept { return bias_; }

private:
    ai::Parameter weight_;
    ai::Parameter bias_;
    ai::Tensor last_input_;
};

class TrainingModeModule final : public ai::Module {
public:
    ai::Tensor forward(const ai::Tensor& input) override {
        return is_training() ? scale_tensor(input, 2.0f) : input.clone();
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return is_training() ? scale_tensor(grad_output, 2.0f) : grad_output.clone();
    }
};

class BrokenNullParamModule final : public ai::Module {
public:
    BrokenNullParamModule() : valid_param_(ai::TensorShape({1, 2})) {}

    ai::Tensor forward(const ai::Tensor& input) override { return input.clone(); }
    ai::Tensor backward(const ai::Tensor& grad_output) override { return grad_output.clone(); }

    std::vector<ai::Parameter*> parameters() override { return {&valid_param_, nullptr}; }

private:
    ai::Parameter valid_param_;
};

class FallbackBuffersAndParamsModule final : public ai::Module {
public:
    FallbackBuffersAndParamsModule()
        : p0_(ai::TensorShape({2, 2})),
          p1_(ai::TensorShape({2})),
          b0_(ai::TensorShape({2}), 1.0f),
          b1_(ai::TensorShape({2}), 2.0f) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        return input.clone();
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output.clone();
    }

    std::vector<ai::Parameter*> parameters() override {
        return {&p0_, &p1_, &p0_};
    }
    std::vector<ai::Tensor*> buffers() override {
        return {&b0_, &b1_, &b0_};
    }

    ai::Parameter& p0() noexcept {
        return p0_;
    }
    ai::Parameter& p1() noexcept {
        return p1_;
    }
    ai::Tensor& b0() noexcept {
        return b0_;
    }
    ai::Tensor& b1() noexcept {
        return b1_;
    }

private:
    ai::Parameter p0_;
    ai::Parameter p1_;
    ai::Tensor b0_;
    ai::Tensor b1_;
};

void test_polymorphic_destruction_and_stateless_defaults() {
    bool destroyed = false;
    {
        std::unique_ptr<ai::Module> mod =
            std::make_unique<StatelessScaleModule>(3.0f, &destroyed);

        AI_CHECK_MSG(mod->parameters().empty(),
                     "default parameters() should return an empty vector");
        AI_CHECK_MSG(mod->buffers().empty(), "default buffers() should return an empty vector");
        AI_CHECK_MSG(mod->named_parameters().empty(),
                     "default named_parameters() should return an empty vector");
        AI_CHECK_MSG(mod->named_buffers().empty(),
                     "default named_buffers() should return an empty vector");
        mod->zero_grad();

        const ai::Tensor x(ai::TensorShape({2, 3}),
                           std::vector<float>{1.0f, -2.0f, 0.5f, 3.0f, 0.0f, -1.0f});
        const ai::Tensor y = mod->forward(x);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(y, scale_tensor(x, 3.0f), 1e-6f, 0.0f),
                     "polymorphic forward mismatch");

        const ai::Tensor dy(ai::TensorShape({2, 3}), 1.0f);
        const ai::Tensor dx = mod->backward(dy);
        AI_CHECK_MSG(ai::test::tensors_approx_equal(dx, scale_tensor(dy, 3.0f), 1e-6f, 0.0f),
                     "polymorphic backward mismatch");
        AI_CHECK_MSG(!destroyed, "module must not be destroyed before unique_ptr reset");
    }
    AI_CHECK_MSG(destroyed, "virtual destructor must run when deleting via unique_ptr<Module>");
}

void test_parameterized_forward_backward_and_zero_grad() {
    auto affine = std::make_unique<ParameterizedAffineModule>(2);
    ParameterizedAffineModule* raw_affine = affine.get();
    std::unique_ptr<ai::Module> mod = std::move(affine);

    const std::vector<ai::Parameter*> params = mod->parameters();
    AI_CHECK_MSG(params.size() == 2, "parameterized module should expose 2 parameters");
    AI_CHECK_MSG(params[0] == &raw_affine->weight(), "first parameter pointer mismatch");
    AI_CHECK_MSG(params[1] == &raw_affine->bias(), "second parameter pointer mismatch");

    // Verify 3D N-D Tensor input (2, 1, 2) through polymorphic Module
    const ai::Tensor x(ai::TensorShape({2, 1, 2}), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    const ai::Tensor y = mod->forward(x);
    const ai::Tensor expected_y(ai::TensorShape({2, 1, 2}),
                                std::vector<float>{3.0f, 5.0f, 7.0f, 9.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(y, expected_y, 1e-6f, 0.0f),
                 "batched 3D affine forward mismatch");

    const ai::Tensor dy(ai::TensorShape({2, 1, 2}), std::vector<float>{1.0f, -1.0f, 0.5f, 2.0f});
    const ai::Tensor dx = mod->backward(dy);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(dx, scale_tensor(dy, 2.0f), 1e-6f, 0.0f),
                 "batched 3D affine backward dx mismatch");

    const ai::Tensor expected_dw(ai::TensorShape({1, 2}), std::vector<float>{2.5f, 6.0f});
    const ai::Tensor expected_db(ai::TensorShape({1, 2}), std::vector<float>{1.5f, 1.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(raw_affine->weight().grad, expected_dw, 1e-6f, 0.0f),
                 "weight grad accumulation mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(raw_affine->bias().grad, expected_db, 1e-6f, 0.0f),
                 "bias grad accumulation mismatch");

    mod->zero_grad();
    for (std::size_t i = 0; i < raw_affine->weight().numel(); ++i) {
        AI_CHECK_MSG(raw_affine->weight().grad.data()[i] == 0.0f,
                     "Module::zero_grad() must clear weight grad");
        AI_CHECK_MSG(raw_affine->bias().grad.data()[i] == 0.0f,
                     "Module::zero_grad() must clear bias grad");
    }
}

void test_training_mode_switching() {
    std::unique_ptr<ai::Module> mod = std::make_unique<TrainingModeModule>();
    AI_CHECK_MSG(mod->is_training(), "Module must default to training mode (true)");

    const ai::Tensor x(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -2.0f, 3.0f, 4.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(mod->forward(x), scale_tensor(x, 2.0f), 1e-6f, 0.0f),
                 "training mode forward mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(mod->backward(x), scale_tensor(x, 2.0f), 1e-6f, 0.0f),
                 "training mode backward mismatch");

    mod->set_training(false);
    AI_CHECK_MSG(!mod->is_training(), "set_training(false) must disable training mode");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(mod->forward(x), x, 1e-6f, 0.0f),
                 "eval mode forward mismatch");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(mod->backward(x), x, 1e-6f, 0.0f),
                 "eval mode backward mismatch");

    mod->set_training(true);
    AI_CHECK_MSG(mod->is_training(), "set_training(true) must re-enable training mode");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(mod->forward(x), scale_tensor(x, 2.0f), 1e-6f, 0.0f),
                 "re-enabled training mode forward mismatch");
}

void test_null_parameter_pointer_error() {
    std::unique_ptr<ai::Module> broken = std::make_unique<BrokenNullParamModule>();
    ai::test::expect_throws<std::logic_error>(
        [&]() { broken->zero_grad(); },
        "zero_grad() must throw std::logic_error when parameters() contains nullptr");
}

void test_training_mode_guard_restoration_and_exceptions() {
    static_assert(!std::is_copy_constructible_v<ai::TrainingModeGuard>,
                  "ai::TrainingModeGuard must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<ai::TrainingModeGuard>,
                  "ai::TrainingModeGuard must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<ai::TrainingModeGuard>,
                  "ai::TrainingModeGuard must not be move-constructible");
    static_assert(!std::is_move_assignable_v<ai::TrainingModeGuard>,
                  "ai::TrainingModeGuard must not be move-assignable");

    TrainingModeModule mod;
    AI_CHECK(mod.is_training());
    {
        ai::TrainingModeGuard eval_guard(mod, false);
        AI_CHECK_MSG(!mod.is_training(), "TrainingModeGuard(false) must enter eval mode");
        {
            ai::TrainingModeGuard train_guard(mod, true);
            AI_CHECK_MSG(mod.is_training(), "nested TrainingModeGuard(true) must enter train");
        }
        AI_CHECK_MSG(!mod.is_training(), "exiting nested guard must restore eval mode");
    }
    AI_CHECK_MSG(mod.is_training(), "exiting outer guard must restore train mode");

    bool caught = false;
    try {
        ai::TrainingModeGuard eval_guard(mod, false);
        AI_CHECK(!mod.is_training());
        throw std::runtime_error("simulated eval error");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    AI_CHECK(caught);
    AI_CHECK_MSG(mod.is_training(), "TrainingModeGuard must restore mode on exception unwind");

    class ThrowOnRestoreModule final : public ai::Module {
    public:
        ai::Tensor forward(const ai::Tensor& input) override {
            return input;
        }
        ai::Tensor backward(const ai::Tensor& grad_output) override {
            return grad_output;
        }
        void set_training(bool training) override {
            if (throw_next) {
                throw std::runtime_error("set_training failure");
            }
            ai::Module::set_training(training);
        }
        bool throw_next{false};
    };

    ThrowOnRestoreModule throwing_mod;
    {
        ai::TrainingModeGuard guard(throwing_mod, false);
        throwing_mod.throw_next = true;
    }
}

void test_no_grad_guard_nesting_exceptions_and_threads() {
    static_assert(!std::is_copy_constructible_v<ai::NoGradGuard>,
                  "ai::NoGradGuard must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<ai::NoGradGuard>,
                  "ai::NoGradGuard must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<ai::NoGradGuard>,
                  "ai::NoGradGuard must not be move-constructible");
    static_assert(!std::is_move_assignable_v<ai::NoGradGuard>,
                  "ai::NoGradGuard must not be move-assignable");

    AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be enabled by default");
    {
        ai::NoGradGuard outer;
        AI_CHECK_MSG(!ai::is_grad_enabled(), "NoGradGuard must disable grad");
        {
            ai::NoGradGuard inner;
            AI_CHECK_MSG(!ai::is_grad_enabled(), "nested NoGradGuard must keep grad disabled");
        }
        AI_CHECK_MSG(!ai::is_grad_enabled(), "exiting inner NoGradGuard must keep outer disabled");

        bool other_thread_grad_enabled = false;
        std::thread worker([&]() {
            other_thread_grad_enabled = ai::is_grad_enabled();
            ai::NoGradGuard worker_guard;
            AI_CHECK_MSG(!ai::is_grad_enabled(), "worker NoGradGuard must disable grad on worker");
        });
        worker.join();
        AI_CHECK_MSG(other_thread_grad_enabled, "NoGradGuard must be thread_local");
        AI_CHECK_MSG(!ai::is_grad_enabled(), "worker thread must not alter caller grad state");
    }
    AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be restored after outer NoGradGuard");

    bool caught = false;
    try {
        ai::NoGradGuard guard;
        AI_CHECK_MSG(!ai::is_grad_enabled(), "grad must be disabled before throw");
        throw std::runtime_error("simulated error");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    AI_CHECK_MSG(caught, "expected simulated exception");
    AI_CHECK_MSG(ai::is_grad_enabled(), "grad must be restored across exception unwinding");
}

void test_collect_unique_parameters_deduplication_and_null_error() {
    ai::Parameter p1(ai::TensorShape({2, 2}));
    ai::Parameter p2(ai::TensorShape({1, 3}));
    ai::Parameter p3(ai::TensorShape({3, 1}));

    std::vector<ai::Parameter*> raw = {&p2, &p1, &p2, &p3, &p1};
    const std::vector<ai::Parameter*> unique = ai::collect_unique_parameters(raw);
    AI_CHECK_MSG(unique.size() == 3, "collect_unique_parameters must deduplicate");
    AI_CHECK_MSG(unique[0] == &p2 && unique[1] == &p1 && unique[2] == &p3,
                 "collect_unique_parameters must preserve first-appearance order");

    const std::vector<ai::Parameter*> with_null = {&p1, nullptr, &p2};
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::collect_unique_parameters(with_null)); },
        "collect_unique_parameters must throw std::logic_error on nullptr");
}

void test_collect_unique_buffers_and_named_helpers() {
    FallbackBuffersAndParamsModule mod;
    const auto named_params = mod.named_parameters();
    AI_CHECK_MSG(named_params.size() == 2,
                 "default named_parameters() must deduplicate fallback parameters");
    AI_CHECK_MSG(named_params[0].first == "0" && named_params[0].second == &mod.p0(),
                 "default named_parameters()[0] mismatch");
    AI_CHECK_MSG(named_params[1].first == "1" && named_params[1].second == &mod.p1(),
                 "default named_parameters()[1] mismatch");

    const auto named_bufs = mod.named_buffers();
    AI_CHECK_MSG(named_bufs.size() == 2,
                 "default named_buffers() must deduplicate fallback buffers");
    AI_CHECK_MSG(named_bufs[0].first == "0" && named_bufs[0].second == &mod.b0(),
                 "default named_buffers()[0] mismatch");
    AI_CHECK_MSG(named_bufs[1].first == "1" && named_bufs[1].second == &mod.b1(),
                 "default named_buffers()[1] mismatch");

    ai::Tensor b1(ai::TensorShape({2}));
    ai::Tensor b2(ai::TensorShape({3}));
    const std::vector<ai::Tensor*> raw_bufs = {&b2, &b1, &b2};
    const auto unique_bufs = ai::collect_unique_buffers(raw_bufs);
    AI_CHECK_MSG(unique_bufs.size() == 2 && unique_bufs[0] == &b2 && unique_bufs[1] == &b1,
                 "collect_unique_buffers must deduplicate in first-appearance order");

    const std::vector<ai::Tensor*> null_bufs = {&b1, nullptr};
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::collect_unique_buffers(null_bufs)); },
        "collect_unique_buffers must throw std::logic_error on nullptr");

    ai::Parameter p1(ai::TensorShape({2}));
    ai::Parameter p2(ai::TensorShape({2}));
    const std::vector<ai::NamedParameter> raw_named_params = {
        {"first", &p1}, {"second", &p2}, {"alias", &p1}};
    const auto unique_named_params = ai::collect_unique_named_parameters(raw_named_params);
    AI_CHECK_MSG(unique_named_params.size() == 2 && unique_named_params[0].first == "first" &&
                     unique_named_params[0].second == &p1 &&
                     unique_named_params[1].first == "second" &&
                     unique_named_params[1].second == &p2,
                 "collect_unique_named_parameters must keep first-appearance canonical name");

    const std::vector<ai::NamedParameter> empty_name_params = {{"", &p1}};
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::collect_unique_named_parameters(empty_name_params)); },
        "collect_unique_named_parameters must reject empty name");

    const std::vector<ai::NamedParameter> null_named_params = {{"w", nullptr}};
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::collect_unique_named_parameters(null_named_params)); },
        "collect_unique_named_parameters must reject nullptr");

    const std::vector<ai::NamedParameter> colliding_params = {{"w", &p1}, {"w", &p2}};
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::collect_unique_named_parameters(colliding_params)); },
        "collect_unique_named_parameters must reject duplicate name for distinct pointers");

    const std::vector<ai::NamedBuffer> raw_named_bufs = {
        {"running_mean", &b1}, {"running_var", &b2}, {"alias_mean", &b1}};
    const auto unique_named_bufs = ai::collect_unique_named_buffers(raw_named_bufs);
    AI_CHECK_MSG(unique_named_bufs.size() == 2 && unique_named_bufs[0].first == "running_mean" &&
                     unique_named_bufs[0].second == &b1 &&
                     unique_named_bufs[1].first == "running_var" &&
                     unique_named_bufs[1].second == &b2,
                 "collect_unique_named_buffers must keep first-appearance canonical name");

    const std::vector<ai::NamedBuffer> colliding_bufs = {{"buf", &b1}, {"buf", &b2}};
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(ai::collect_unique_named_buffers(colliding_bufs)); },
        "collect_unique_named_buffers must reject duplicate name for distinct pointers");
}

}  // namespace

int main() {
    test_polymorphic_destruction_and_stateless_defaults();
    test_parameterized_forward_backward_and_zero_grad();
    test_training_mode_switching();
    test_null_parameter_pointer_error();
    test_training_mode_guard_restoration_and_exceptions();
    test_no_grad_guard_nesting_exceptions_and_threads();
    test_collect_unique_parameters_deduplication_and_null_error();
    test_collect_unique_buffers_and_named_helpers();

    std::cout << "Module tests passed.\n";
    return 0;
}
