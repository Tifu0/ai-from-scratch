#include "ai/blocks.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::ResidualBlock>,
              "ai::ResidualBlock must inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::ResidualBlock>,
              "ai::ResidualBlock must not be copy-constructible");
static_assert(!std::is_move_constructible_v<ai::ResidualBlock>,
              "ai::ResidualBlock must not be move-constructible");

ai::Tensor make_patterned(const ai::TensorShape& shape, float scale, float offset) {
    ai::Tensor t(shape);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        const int v = static_cast<int>(i % 13) - 6;
        t.data()[i] = offset + scale * static_cast<float>(v);
    }
    return t;
}

void test_identity_and_projection_topology() {
    ai::ResidualBlock id_block(4, 4, 42U, 1, ai::ActivationType::SiLU);
    AI_CHECK_MSG(
        id_block.in_channels() == 4 && id_block.out_channels() == 4 && id_block.stride() == 1,
        "identity block metadata mismatch");
    AI_CHECK_MSG(!id_block.has_projection(), "same-shape stride=1 must not create projection");
    // conv1.w, bn1.g, bn1.b, conv2.w, bn2.g, bn2.b
    AI_CHECK_MSG(id_block.named_parameters().size() == 6,
                 "identity block must expose 6 named parameters");
    AI_CHECK_MSG(id_block.named_buffers().size() == 4,
                 "identity block must expose 4 named buffers");

    ai::ResidualBlock proj_block(4, 6, 42U, 2, ai::ActivationType::SiLU);
    AI_CHECK_MSG(proj_block.has_projection(), "channel/stride change must create projection");
    // + downsample.conv.w, downsample.bn.g, downsample.bn.b
    AI_CHECK_MSG(proj_block.named_parameters().size() == 9,
                 "projected block must expose 9 named parameters");
    AI_CHECK_MSG(proj_block.named_buffers().size() == 6,
                 "projected block must expose 6 named buffers");

    const ai::Tensor x_odd = make_patterned(ai::TensorShape({2, 4, 5, 5}), 0.1f, 0.05f);
    const ai::Tensor y_proj = proj_block.forward(x_odd);
    AI_CHECK_MSG(y_proj.shape() == ai::TensorShape({2, 6, 3, 3}),
                 "stride=2 projection on 5x5 must yield 3x3");

    proj_block.set_training(false);
    AI_CHECK_MSG(!proj_block.is_training(), "set_training(false) must update block mode");
    const ai::Tensor y_eval = proj_block.forward(x_odd);
    AI_CHECK_MSG(y_eval.shape() == ai::TensorShape({2, 6, 3, 3}), "eval forward shape mismatch");
}

void run_block_grad_check(Eigen::Index c_in,
                          Eigen::Index c_out,
                          Eigen::Index stride,
                          const ai::TensorShape& shape,
                          const char* msg) {
    constexpr float kEps = 1e-3f;
    constexpr float kAbsTol = 2e-3f;
    constexpr float kRelTol = 5e-3f;

    // Use smooth SiLU activation so finite differences never cross ReLU kinks.
    ai::ResidualBlock block(c_in, c_out, 314U, stride, ai::ActivationType::SiLU, 1e-3f, 0.1f);
    auto named = block.named_parameters();
    const std::size_t expected_params = block.has_projection() ? 9U : 6U;
    AI_CHECK_MSG(named.size() == expected_params, "unexpected ResidualBlock parameter count");

    // Assign non-trivial affine parameters to every BatchNorm2D child before checking gradients.
    for (std::size_t idx = 0; idx < named.size(); ++idx) {
        const auto& [name, param] = named[idx];
        if (name.ends_with(".gamma")) {
            param->data =
                make_patterned(param->shape(), 0.2f, 0.9f + 0.05f * static_cast<float>(idx));
        } else if (name.ends_with(".beta")) {
            param->data =
                make_patterned(param->shape(), 0.15f, -0.1f + 0.03f * static_cast<float>(idx));
        }
    }

    ai::Tensor x = make_patterned(shape, 0.15f, 0.1f);
    block.zero_grad();
    const ai::Tensor y = block.forward(x);
    const ai::Tensor up = make_patterned(y.shape(), 0.1f, -0.02f);
    const ai::Tensor dx = block.backward(up);

    // Check input gradient and every trainable parameter gradient (including optional downsample branch).
    ai::test::check_finite_diff(
        x,
        dx,
        [&]() { return ai::test::weighted_loss(block.forward(x), up); },
        kEps,
        kAbsTol,
        kRelTol,
        msg);

    for (auto& [name, param] : named) {
        const ai::Tensor analytic_grad = param->grad.clone();
        const std::string param_msg = std::string(msg) + " (" + name + ")";
        ai::test::check_finite_diff(
            param->data,
            analytic_grad,
            [&]() { return ai::test::weighted_loss(block.forward(x), up); },
            kEps,
            kAbsTol,
            kRelTol,
            param_msg.c_str());
    }
}

void test_finite_difference_gradients() {
    run_block_grad_check(
        2, 2, 1, ai::TensorShape({2, 2, 3, 3}), "ResidualBlock identity finite-diff mismatch");
    run_block_grad_check(2,
                         3,
                         2,
                         ai::TensorShape({2, 2, 4, 4}),
                         "ResidualBlock projected stride=2 finite-diff mismatch");
}

void test_checkpoint_no_grad_and_errors() {
    ai::test::TempDirGuard tmp("blocks");
    const auto path = tmp.path() / "resblock.aicp";

    ai::ResidualBlock src(2, 4, 99U, 2, ai::ActivationType::ReLU);
    const ai::Tensor x = make_patterned(ai::TensorShape({2, 2, 4, 4}), 0.2f, 0.3f);
    static_cast<void>(src.forward(x));
    src.set_training(false);
    ai::io::save_checkpoint(path, src);

    ai::ResidualBlock dst(2, 4, 1U, 2, ai::ActivationType::ReLU);
    ai::io::load_checkpoint(path, dst);
    dst.set_training(false);
    AI_CHECK_MSG(ai::test::tensors_approx_equal(src.forward(x), dst.forward(x), 0.0f, 0.0f),
                 "reloaded ResidualBlock eval output must match bitwise");

    ai::ResidualBlock fresh(2, 2, 7U, 1);
    {
        ai::NoGradGuard guard;
        static_cast<void>(fresh.forward(x));
    }
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(fresh.backward(x)); },
        "ResidualBlock backward after NoGradGuard-only forward must throw");

    ai::test::expect_throws<std::invalid_argument>([]() { ai::ResidualBlock(0, 4, 1U); },
                                                   "in_channels == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([]() { ai::ResidualBlock(4, 4, 1U, 0); },
                                                   "stride == 0 must throw");
}

}  // namespace

int main() {
    test_identity_and_projection_topology();
    test_finite_difference_gradients();
    test_checkpoint_no_grad_and_errors();

    std::cout << "ResidualBlock tests passed.\n";
    return 0;
}
