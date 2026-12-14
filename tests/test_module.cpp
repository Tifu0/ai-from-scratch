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

class StatelessScaleModule final : public ai::Module {
public:
    explicit StatelessScaleModule(float scale, bool* destroyed_flag = nullptr)
        : scale_(scale), destroyed_flag_(destroyed_flag) {}

    ~StatelessScaleModule() override {
        if (destroyed_flag_ != nullptr) {
            *destroyed_flag_ = true;
        }
    }

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        return input * scale_;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return grad_output * scale_;
    }

private:
    float scale_;
    bool* destroyed_flag_;
};

class ParameterizedAffineModule final : public ai::Module {
public:
    explicit ParameterizedAffineModule(Eigen::Index features)
        : weight_(Eigen::MatrixXf::Constant(1, features, 2.0f)),
          bias_(Eigen::MatrixXf::Constant(1, features, 1.0f)) {}

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        last_input_ = input;
        Eigen::MatrixXf output = input.array().rowwise() * weight_.data.row(0).array();
        output.array().rowwise() += bias_.data.row(0).array();
        return output;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        const Eigen::MatrixXf d_weight =
            (grad_output.array() * last_input_.array()).colwise().sum().matrix();
        const Eigen::MatrixXf d_bias = grad_output.colwise().sum();
        weight_.accumulate_grad(d_weight);
        bias_.accumulate_grad(d_bias);
        return (grad_output.array().rowwise() * weight_.data.row(0).array()).matrix();
    }

    std::vector<ai::Parameter*> parameters() override {
        return {&weight_, &bias_};
    }

    const ai::Parameter& weight() const noexcept { return weight_; }
    const ai::Parameter& bias() const noexcept { return bias_; }

private:
    ai::Parameter weight_;
    ai::Parameter bias_;
    Eigen::MatrixXf last_input_;
};

class TrainingModeModule final : public ai::Module {
public:
    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        return is_training() ? (input * 2.0f) : input;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return is_training() ? (grad_output * 2.0f) : grad_output;
    }
};

class BrokenNullParamModule final : public ai::Module {
public:
    BrokenNullParamModule() : valid_param_(1, 2) {}

    Eigen::MatrixXf forward(const Eigen::MatrixXf& input) override {
        return input;
    }

    Eigen::MatrixXf backward(const Eigen::MatrixXf& grad_output) override {
        return grad_output;
    }

    std::vector<ai::Parameter*> parameters() override {
        return {&valid_param_, nullptr};
    }

private:
    ai::Parameter valid_param_;
};

void test_polymorphic_destruction_and_stateless_defaults() {
    bool destroyed = false;
    {
        std::unique_ptr<ai::Module> mod =
            std::make_unique<StatelessScaleModule>(3.0f, &destroyed);

        AI_CHECK_MSG(mod->parameters().empty(),
              "default parameters() should return an empty vector");
        mod->zero_grad();

        Eigen::MatrixXf x(2, 3);
        x << 1.0f, -2.0f, 0.5f,
             3.0f,  0.0f, -1.0f;

        const Eigen::MatrixXf y = mod->forward(x);
        AI_CHECK_MSG(y.isApprox(x * 3.0f, 1e-6f), "polymorphic forward mismatch");

        const Eigen::MatrixXf dy = Eigen::MatrixXf::Ones(2, 3);
        const Eigen::MatrixXf dx = mod->backward(dy);
        AI_CHECK_MSG(dx.isApprox(dy * 3.0f, 1e-6f), "polymorphic backward mismatch");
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

    Eigen::MatrixXf x(2, 2);
    x << 1.0f, 2.0f,
         3.0f, 4.0f;

    const Eigen::MatrixXf y = mod->forward(x);
    Eigen::MatrixXf expected_y(2, 2);
    expected_y << 3.0f, 5.0f,
                  7.0f, 9.0f;
    AI_CHECK_MSG(y.isApprox(expected_y, 1e-6f), "batched affine forward mismatch");

    Eigen::MatrixXf dy(2, 2);
    dy << 1.0f, -1.0f,
          0.5f,  2.0f;

    const Eigen::MatrixXf dx = mod->backward(dy);
    const Eigen::MatrixXf expected_dx = dy * 2.0f;
    AI_CHECK_MSG(dx.isApprox(expected_dx, 1e-6f), "batched affine backward dx mismatch");

    Eigen::MatrixXf expected_dw(1, 2);
    expected_dw << 2.5f, 6.0f;
    Eigen::MatrixXf expected_db(1, 2);
    expected_db << 1.5f, 1.0f;
    AI_CHECK_MSG(raw_affine->weight().grad.isApprox(expected_dw, 1e-6f),
          "weight grad accumulation mismatch");
    AI_CHECK_MSG(raw_affine->bias().grad.isApprox(expected_db, 1e-6f),
          "bias grad accumulation mismatch");

    mod->zero_grad();
    AI_CHECK_MSG(raw_affine->weight().grad.isZero(0.0f),
          "Module::zero_grad() must clear weight grad");
    AI_CHECK_MSG(raw_affine->bias().grad.isZero(0.0f),
          "Module::zero_grad() must clear bias grad");
}

void test_training_mode_switching() {
    std::unique_ptr<ai::Module> mod = std::make_unique<TrainingModeModule>();
    AI_CHECK_MSG(mod->is_training(), "Module must default to training mode (true)");

    Eigen::MatrixXf x(2, 2);
    x << 1.0f, -2.0f,
         3.0f,  4.0f;

    AI_CHECK_MSG(mod->forward(x).isApprox(x * 2.0f, 1e-6f),
          "training mode forward mismatch");
    AI_CHECK_MSG(mod->backward(x).isApprox(x * 2.0f, 1e-6f),
          "training mode backward mismatch");

    mod->set_training(false);
    AI_CHECK_MSG(!mod->is_training(), "set_training(false) must disable training mode");
    AI_CHECK_MSG(mod->forward(x).isApprox(x, 1e-6f),
          "eval mode forward mismatch");
    AI_CHECK_MSG(mod->backward(x).isApprox(x, 1e-6f),
          "eval mode backward mismatch");

    mod->set_training(true);
    AI_CHECK_MSG(mod->is_training(), "set_training(true) must re-enable training mode");
    AI_CHECK_MSG(mod->forward(x).isApprox(x * 2.0f, 1e-6f),
          "re-enabled training mode forward mismatch");
}

void test_null_parameter_pointer_error() {
    std::unique_ptr<ai::Module> broken = std::make_unique<BrokenNullParamModule>();
    expect_throws<std::logic_error>(
        [&]() { broken->zero_grad(); },
        "zero_grad() must throw std::logic_error when parameters() contains nullptr");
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
    ai::Parameter p1(2, 2);
    ai::Parameter p2(1, 3);
    ai::Parameter p3(3, 1);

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

}  // namespace

int main() {
    test_polymorphic_destruction_and_stateless_defaults();
    test_parameterized_forward_backward_and_zero_grad();
    test_training_mode_switching();
    test_null_parameter_pointer_error();
    test_no_grad_guard_nesting_exceptions_and_threads();
    test_collect_unique_parameters_deduplication_and_null_error();

    std::cout << "Module tests passed.\n";
    return 0;
}
