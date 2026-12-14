#include "ai/parameter.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void test_default_construction() {
    ai::Parameter param;
    AI_CHECK_MSG(param.empty(), "default parameter should be empty");
    AI_CHECK_MSG(param.rank() == 0, "default parameter rank should be 0");
    AI_CHECK_MSG(param.numel() == 0, "default parameter numel should be 0");
    AI_CHECK_MSG(param.shapes_match(), "default parameter shapes should match");
}

void test_sized_nd_construction() {
    const ai::TensorShape shape_2d({3, 4});
    ai::Parameter param2d(shape_2d);
    AI_CHECK_MSG(!param2d.empty(), "sized 2D parameter should not be empty");
    AI_CHECK_MSG(param2d.rank() == 2 && param2d.shape() == shape_2d,
                 "sized 2D parameter shape mismatch");
    AI_CHECK_MSG(param2d.numel() == 12, "sized 2D parameter numel mismatch");
    AI_CHECK_MSG(param2d.shapes_match(), "sized 2D parameter shapes should match");
    for (std::size_t i = 0; i < param2d.numel(); ++i) {
        AI_CHECK_MSG(param2d.data.data()[i] == 0.0f, "sized parameter data should be zero");
        AI_CHECK_MSG(param2d.grad.data()[i] == 0.0f, "sized parameter grad should be zero");
    }

    // 1D, 3D, and 4D parameter shapes (biases, embeddings/norms, conv kernels)
    const ai::Parameter p1d(ai::TensorShape({16}));
    AI_CHECK_MSG(p1d.rank() == 1 && p1d.numel() == 16 && p1d.shapes_match(),
                 "1D parameter shape mismatch");
    const ai::Parameter p3d(ai::TensorShape({2, 3, 4}));
    AI_CHECK_MSG(p3d.rank() == 3 && p3d.numel() == 24 && p3d.shapes_match(),
                 "3D parameter shape mismatch");
    const ai::Parameter p4d(ai::TensorShape({4, 2, 3, 3}));
    AI_CHECK_MSG(p4d.rank() == 4 && p4d.numel() == 72 && p4d.shapes_match(),
                 "4D parameter shape mismatch");
}

void test_initial_data_construction_and_isolation() {
    ai::Tensor raw(ai::TensorShape({3, 2}),
                   std::vector<float>{1.5f, -2.0f, 3.25f, 0.0f, 4.0f, -1.25f});
    ai::Tensor transposed = raw.permute({1, 0});  // non-contiguous (2, 3)

    ai::Parameter param(transposed);
    AI_CHECK_MSG(!param.empty(), "initial_data parameter should not be empty");
    AI_CHECK_MSG(param.shape() == ai::TensorShape({2, 3}), "initial_data shape mismatch");
    AI_CHECK_MSG(param.data.is_contiguous() && param.grad.is_contiguous(),
                 "Parameter data and grad must be contiguous");
    AI_CHECK_MSG(param.data.data() != transposed.data(),
                 "Parameter(Tensor) must own isolated storage");
    AI_CHECK_MSG(ai::test::tensors_approx_equal(param.data, transposed.contiguous(), 1e-6f, 0.0f),
                 "initial_data values mismatch");

    // Mutating raw must not mutate param.data
    raw.at({0, 0}) = 999.0f;
    AI_CHECK_MSG(ai::test::approx_equal(param.data.at({0, 0}), 1.5f, 1e-6f),
                 "Parameter(Tensor) must remain isolated from source view mutations");
}

void test_zero_grad_and_accumulate() {
    ai::Parameter param(ai::TensorShape({2, 2}));

    const ai::Tensor g1(ai::TensorShape({2, 2}), std::vector<float>{1.0f, -2.0f, 0.5f, 3.5f});
    const ai::Tensor g2(ai::TensorShape({2, 2}), std::vector<float>{-0.5f, 4.0f, 1.5f, -1.5f});

    param.accumulate_grad(g1);
    param.accumulate_grad(g2);

    const ai::Tensor expected(ai::TensorShape({2, 2}), std::vector<float>{0.5f, 2.0f, 2.0f, 2.0f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(param.grad, expected, 1e-6f, 0.0f),
                 "accumulated grad mismatch");

    // Accumulate a non-contiguous permuted Tensor
    const ai::Tensor g_noncontig = g1.permute({1, 0});
    param.accumulate_grad(g_noncontig);
    const ai::Tensor expected2(ai::TensorShape({2, 2}),
                               std::vector<float>{1.5f, 2.5f, 0.0f, 5.5f});
    AI_CHECK_MSG(ai::test::tensors_approx_equal(param.grad, expected2, 1e-6f, 0.0f),
                 "non-contiguous accumulate_grad mismatch");

    // Accumulate a matrix product via accumulate_grad_noalias
    ai::RowMajorMatrixXf a(3, 2);
    a << 1.0f, -0.5f,
         2.0f,  1.5f,
        -1.0f,  0.5f;
    ai::RowMajorMatrixXf b(3, 2);
    b << 0.5f,  1.0f,
        -1.0f,  2.0f,
         1.5f, -0.5f;
    param.zero_grad();
    param.accumulate_grad_noalias(a.transpose() * b);
    const ai::RowMajorMatrixXf expected_prod = a.transpose() * b;
    AI_CHECK_MSG(param.grad.as_row_major_matrix(2, 2).isApprox(expected_prod, 1e-6f),
                 "accumulate_grad_noalias GEMM mismatch");

    // Accumulate a rowwise/colwise reduction expression into 1D bias parameter (2)
    ai::Parameter bias_param(ai::TensorShape({2}));
    bias_param.accumulate_grad_noalias(a.colwise().sum());
    const Eigen::RowVectorXf expected_colsum = a.colwise().sum();
    AI_CHECK_MSG(bias_param.grad.as_row_major_matrix(1, 2).isApprox(expected_colsum, 1e-6f),
                 "accumulate_grad_noalias colwise sum into 1D bias mismatch");

    // In-place zero_grad preserves exclusive buffer pointer
    const float* grad_ptr_before = param.grad.data();
    param.zero_grad();
    AI_CHECK_MSG(param.grad.data() == grad_ptr_before,
                 "zero_grad must reset in place when shapes_match()");
    for (std::size_t i = 0; i < param.numel(); ++i) {
        AI_CHECK_MSG(param.grad.data()[i] == 0.0f, "zero_grad should clear grad");
    }

    // 3D parameter accumulate_grad
    ai::Parameter param3d(ai::TensorShape({2, 2, 2}));
    const ai::Tensor g3d(ai::TensorShape({2, 2, 2}), 1.25f);
    param3d.accumulate_grad(g3d);
    param3d.accumulate_grad(g3d);
    for (std::size_t i = 0; i < param3d.numel(); ++i) {
        AI_CHECK_MSG(ai::test::approx_equal(param3d.grad.data()[i], 2.5f, 1e-6f),
                     "3D accumulate_grad mismatch");
    }

    // Simulate an external shape mismatch on grad and verify zero_grad repairs it
    param.grad = ai::Tensor(ai::TensorShape({1, 1}), 1.0f);
    AI_CHECK_MSG(!param.shapes_match(), "external resize should break shape match");
    param.zero_grad();
    AI_CHECK_MSG(param.shapes_match(), "zero_grad should repair mismatched grad shape");
    for (std::size_t i = 0; i < param.numel(); ++i) {
        AI_CHECK_MSG(param.grad.data()[i] == 0.0f, "repaired grad should be zero");
    }
}

void test_error_handling() {
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Parameter(ai::TensorShape{}); }, "empty shape must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Parameter(ai::TensorShape({0, 4})); }, "zero extent shape must throw");
    ai::test::expect_throws<std::invalid_argument>(
        []() { ai::Parameter(ai::Tensor{}); }, "empty Tensor must throw");

    ai::Parameter empty_param;
    const ai::Tensor delta(ai::TensorShape({2, 2}), 1.0f);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { empty_param.accumulate_grad(delta); },
        "accumulating on empty param must throw");

    ai::Parameter param(ai::TensorShape({2, 3}));
    const ai::Tensor wrong_delta(ai::TensorShape({3, 2}), 1.0f);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { param.accumulate_grad(wrong_delta); }, "delta shape mismatch must throw");

    param.grad = ai::Tensor(ai::TensorShape({1, 1}), 0.0f);
    const ai::Tensor right_delta(ai::TensorShape({2, 3}), 1.0f);
    ai::test::expect_throws<std::logic_error>(
        [&]() { param.accumulate_grad(right_delta); },
        "broken internal shape invariant must throw");

    const ai::RowMajorMatrixXf m_delta = ai::RowMajorMatrixXf::Ones(2, 2);
    const ai::RowMajorMatrixXf m_wrong = ai::RowMajorMatrixXf::Ones(3, 2);
    const ai::RowMajorMatrixXf m_right = ai::RowMajorMatrixXf::Ones(2, 3);
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { empty_param.accumulate_grad_noalias(m_delta); },
        "accumulate_grad_noalias on empty param must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() {
            ai::Parameter p(ai::TensorShape({2, 3}));
            p.accumulate_grad_noalias(m_wrong);
        },
        "accumulate_grad_noalias delta shape mismatch must throw");
    ai::test::expect_throws<std::logic_error>(
        [&]() { param.accumulate_grad_noalias(m_right); },
        "accumulate_grad_noalias broken internal shape invariant must throw");
}

}  // namespace

int main() {
    test_default_construction();
    test_sized_nd_construction();
    test_initial_data_construction_and_isolation();
    test_zero_grad_and_accumulate();
    test_error_handling();

    std::cout << "Parameter tests passed.\n";
    return 0;
}
