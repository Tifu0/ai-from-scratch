#include "ai/positional.hpp"
#include "ai/tensor.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

ai::Tensor make_random_tensor(const ai::TensorShape& shape, std::uint32_t seed) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dist(rng);
    }
    return t;
}

double vector_l2_norm(const ai::Tensor& t, std::size_t b, std::size_t h, std::size_t s) {
    const std::size_t d = t.dim(3);
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
        const double v = static_cast<double>(t.at({b, h, s, i}));
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq);
}

double vector_dot(const ai::Tensor& a,
                  std::size_t ba,
                  std::size_t ha,
                  std::size_t sa,
                  const ai::Tensor& b,
                  std::size_t bb,
                  std::size_t hb,
                  std::size_t sb) {
    const std::size_t d = a.dim(3);
    double dot = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
        dot +=
            static_cast<double>(a.at({ba, ha, sa, i})) * static_cast<double>(b.at({bb, hb, sb, i}));
    }
    return dot;
}

void test_sinusoidal_even_odd_and_offsets() {
    for (Eigen::Index d_model : {Eigen::Index{8}, Eigen::Index{7}}) {
        ai::SinusoidalPositionalEncoding pe(d_model, 16, 10000.0f);
        AI_CHECK(pe.d_model() == d_model);
        AI_CHECK(pe.max_len() == 16);
        AI_CHECK(ai::test::approx_equal(pe.base(), 10000.0f, 1e-6f));
        AI_CHECK(pe.parameters().empty());
        AI_CHECK(pe.buffers().empty());
        AI_CHECK(pe.table().shape() == ai::TensorShape({16, static_cast<std::size_t>(d_model)}));

        // Verify reference formula at position 5
        const double log_base = std::log(10000.0);
        for (std::size_t col = 0; col < static_cast<std::size_t>(d_model); ++col) {
            const std::size_t pair = col / 2;
            const double omega =
                std::exp(-static_cast<double>(2 * pair) * log_base / static_cast<double>(d_model));
            const double angle = 5.0 * omega;
            const float expected =
                static_cast<float>((col % 2 == 0) ? std::sin(angle) : std::cos(angle));
            AI_CHECK(ai::test::approx_equal(pe.table().at({5, col}), expected, 1e-6f));
        }

        const ai::Tensor x =
            make_random_tensor(ai::TensorShape({2, 4, static_cast<std::size_t>(d_model)}), 101U);
        const ai::Tensor y0 = pe.forward(x);
        const ai::Tensor y_off = pe.forward(x, 12);  // boundary: 12 + 4 == 16
        for (std::size_t b = 0; b < 2; ++b) {
            for (std::size_t t = 0; t < 4; ++t) {
                for (std::size_t d = 0; d < static_cast<std::size_t>(d_model); ++d) {
                    AI_CHECK(ai::test::approx_equal(
                        y0.at({b, t, d}), x.at({b, t, d}) + pe.table().at({t, d}), 1e-6f));
                    AI_CHECK(ai::test::approx_equal(
                        y_off.at({b, t, d}), x.at({b, t, d}) + pe.table().at({12 + t, d}), 1e-6f));
                }
            }
        }

        ai::Tensor dy =
            make_random_tensor(ai::TensorShape({2, 4, static_cast<std::size_t>(d_model)}), 102U);
        const ai::Tensor dx = pe.backward(dy);
        AI_CHECK(ai::test::tensors_approx_equal(dx, dy, 0.0f, 0.0f));
        dy.data()[0] += 10.0f;
        AI_CHECK(dx.data()[0] != dy.data()[0]);  // isolated clone

        // Non-contiguous input and upstream gradient parity + isolation
        const ai::Tensor raw_x =
            make_random_tensor(ai::TensorShape({2, static_cast<std::size_t>(d_model), 4}), 103U);
        const ai::Tensor x_view = raw_x.permute({0, 2, 1});
        AI_CHECK(!x_view.is_contiguous());
        const ai::Tensor y_view = pe.forward(x_view, 4);
        const ai::Tensor y_contig = pe.forward(x_view.contiguous(), 4);
        AI_CHECK(y_view.is_contiguous());
        AI_CHECK(ai::test::tensors_approx_equal(y_view, y_contig, 0.0f, 0.0f));

        const ai::Tensor raw_dy =
            make_random_tensor(ai::TensorShape({2, static_cast<std::size_t>(d_model), 4}), 104U);
        const ai::Tensor dy_view = raw_dy.permute({0, 2, 1});
        AI_CHECK(!dy_view.is_contiguous());
        const ai::Tensor dx_view = pe.backward(dy_view);
        AI_CHECK(dx_view.is_contiguous());
        AI_CHECK(ai::test::tensors_approx_equal(dx_view, dy_view.contiguous(), 0.0f, 0.0f));
    }
}

void test_sinusoidal_finite_difference_gradients() {
    for (Eigen::Index d_model : {Eigen::Index{8}, Eigen::Index{7}}) {
        ai::SinusoidalPositionalEncoding pe(d_model, 16, 10000.0f);
        const ai::TensorShape shape({2, 3, static_cast<std::size_t>(d_model)});
        ai::Tensor x = make_random_tensor(shape, 151U + static_cast<std::uint32_t>(d_model));
        const ai::Tensor weights =
            make_random_tensor(shape, 161U + static_cast<std::uint32_t>(d_model));
        constexpr std::size_t kOffset = 5;

        static_cast<void>(pe.forward(x, kOffset));
        const ai::Tensor dx = pe.backward(weights);
        auto eval_loss = [&]() {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(pe.forward(x, kOffset), weights);
        };
        ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 1e-3f, 2e-3f, "SinusoidalPE dX");
    }
}

void test_sinusoidal_errors_and_no_grad() {
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::SinusoidalPositionalEncoding pe(0, 16); }, "d_model <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::SinusoidalPositionalEncoding pe(8, 0); }, "max_len <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::SinusoidalPositionalEncoding pe(8, 16, 1.0f); }, "base <= 1 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::SinusoidalPositionalEncoding pe(8, 16, std::numeric_limits<float>::quiet_NaN()); },
        "NaN base must throw");

    ai::SinusoidalPositionalEncoding pe(8, 10);
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({2, 8})))); },
        "rank != 3 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({2, 3, 6})))); },
        "wrong d_model must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 11, 8})))); },
        "T > max_len must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 1, 8})), 10)); },
        "offset == max_len must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 4, 8})), 7)); },
        "offset + T > max_len must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] {
            static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 1, 8})),
                                         std::numeric_limits<std::size_t>::max()));
        },
        "max size_t position_offset must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] {
            static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 4, 8})),
                                         std::numeric_limits<std::size_t>::max() - 2));
        },
        "wrap-around overflow position_offset must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] {
            static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 4, 8})),
                                         std::numeric_limits<std::size_t>::max() - 1));
        },
        "overflow position_offset must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(pe.forward(ai::Tensor())); }, "empty input must throw");
    {
        ai::NoGradGuard guard;
        static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 4, 8}))));
    }
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(pe.backward(ai::Tensor(ai::TensorShape({1, 4, 8})))); },
        "backward after NoGradGuard must throw");
    static_cast<void>(pe.forward(ai::Tensor(ai::TensorShape({1, 4, 8}))));
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(pe.backward(ai::Tensor(ai::TensorShape({1, 3, 8})))); },
        "backward shape mismatch must throw");
}

void test_rope_exact_values_and_errors() {
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::RotaryPositionalEmbedding rope(0, 16); }, "head_dim <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::RotaryPositionalEmbedding rope(7, 16); }, "odd head_dim must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::RotaryPositionalEmbedding rope(8, 0); },
                                                   "max_seq_len <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [] { ai::RotaryPositionalEmbedding rope(8, 16, 1.0f); }, "base <= 1 must throw");

    ai::RotaryPositionalEmbedding rope(8, 32, 10000.0f);
    AI_CHECK(rope.head_dim() == 8);
    AI_CHECK(rope.max_seq_len() == 32);
    AI_CHECK(rope.cos_table().shape() == ai::TensorShape({32, 4}));
    AI_CHECK(rope.sin_table().shape() == ai::TensorShape({32, 4}));

    const ai::Tensor x = make_random_tensor(ai::TensorShape({2, 3, 5, 8}), 201U);
    const ai::Tensor y = rope.forward(x, 27);  // boundary: 27 + 5 == 32
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t h = 0; h < 3; ++h) {
            for (std::size_t t = 0; t < 5; ++t) {
                const std::size_t pos = 27 + t;
                for (std::size_t i = 0; i < 4; ++i) {
                    const double theta = static_cast<double>(pos) *
                                         std::pow(10000.0, -static_cast<double>(2 * i) / 8.0);
                    const double c = std::cos(theta);
                    const double s = std::sin(theta);
                    const double x0 = static_cast<double>(x.at({b, h, t, 2 * i}));
                    const double x1 = static_cast<double>(x.at({b, h, t, 2 * i + 1}));
                    AI_CHECK(ai::test::approx_equal(
                        y.at({b, h, t, 2 * i}), static_cast<float>(x0 * c - x1 * s), 1e-5f));
                    AI_CHECK(ai::test::approx_equal(
                        y.at({b, h, t, 2 * i + 1}), static_cast<float>(x0 * s + x1 * c), 1e-5f));
                }
            }
        }
    }

    // Non-contiguous input/grad & T == 1 decode offset
    const ai::Tensor raw = make_random_tensor(ai::TensorShape({2, 4, 3, 8}), 202U);
    const ai::Tensor view = raw.permute({0, 2, 1, 3});
    AI_CHECK(!view.is_contiguous());
    AI_CHECK(ai::test::tensors_approx_equal(
        rope.forward(view, 3), rope.forward(view.contiguous(), 3), 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        rope.backward(view, 3), rope.backward(view.contiguous(), 3), 0.0f, 0.0f));
    const ai::Tensor single = make_random_tensor(ai::TensorShape({2, 1, 1, 8}), 203U);
    AI_CHECK(rope.forward(single, 31).shape() == single.shape());

    // Bounds & overflow errors (forward)
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(rope.forward(single, 32)); },
                                               "offset == max_seq_len must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(rope.forward(x, 29)); },
                                               "offset + T > max_seq_len must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(rope.forward(single, std::numeric_limits<std::size_t>::max())); },
        "max size_t position_offset must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(rope.forward(x, std::numeric_limits<std::size_t>::max() - 4)); },
        "wrap-around overflow position_offset must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(rope.forward(x, std::numeric_limits<std::size_t>::max() - 2)); },
        "overflow position_offset must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rope.forward(ai::Tensor(ai::TensorShape({2, 3, 8})))); },
        "rank != 4 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rope.forward(ai::Tensor(ai::TensorShape({2, 3, 4, 6})))); },
        "wrong head_dim must throw");

    // Bounds, overflow & validation errors (backward)
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(rope.backward(single, 32)); },
        "backward offset == max_seq_len must throw");
    ai::test::expect_throws<std::out_of_range>([&] { static_cast<void>(rope.backward(x, 29)); },
                                               "backward offset + T > max_seq_len must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(rope.backward(single, std::numeric_limits<std::size_t>::max())); },
        "backward max size_t position_offset must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&] { static_cast<void>(rope.backward(x, std::numeric_limits<std::size_t>::max() - 4)); },
        "backward wrap-around overflow position_offset must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rope.backward(ai::Tensor(ai::TensorShape({2, 3, 8})))); },
        "backward rank != 4 must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rope.backward(ai::Tensor(ai::TensorShape({2, 3, 4, 6})))); },
        "backward wrong head_dim must throw");
}

void test_rope_properties() {
    ai::RotaryPositionalEmbedding rope(16, 64, 10000.0f);
    const ai::Tensor x = make_random_tensor(ai::TensorShape({2, 4, 8, 16}), 301U);
    const ai::Tensor y = rope.forward(x, 11);

    // Property 1: L2 norm preservation
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t h = 0; h < 4; ++h) {
            for (std::size_t t = 0; t < 8; ++t) {
                const double n_before = vector_l2_norm(x, b, h, t);
                const double n_after = vector_l2_norm(y, b, h, t);
                AI_CHECK(ai::test::approx_equal_double(n_before, n_after, 1e-5, 1e-5));
            }
        }
    }

    // Property 2: Orthogonality / inverse round-trip
    const ai::Tensor rec = rope.backward(y, 11);
    AI_CHECK(ai::test::tensors_approx_equal(x, rec, 1e-5f, 1e-5f));

    // Property 3: Relative distance dot-product invariance across random (m, n, delta)
    const ai::Tensor q = make_random_tensor(ai::TensorShape({1, 1, 1, 16}), 302U);
    const ai::Tensor k = make_random_tensor(ai::TensorShape({1, 1, 1, 16}), 303U);
    std::mt19937 rng(304U);
    std::uniform_int_distribution<std::size_t> pos_dist(0, 30);
    std::uniform_int_distribution<std::size_t> shift_dist(1, 30);
    for (int trial = 0; trial < 20; ++trial) {
        const std::size_t m = pos_dist(rng);
        const std::size_t n = pos_dist(rng);
        const std::size_t delta = shift_dist(rng);
        const double d1 = vector_dot(rope.forward(q, m), 0, 0, 0, rope.forward(k, n), 0, 0, 0);
        const double d2 =
            vector_dot(rope.forward(q, m + delta), 0, 0, 0, rope.forward(k, n + delta), 0, 0, 0);
        AI_CHECK(ai::test::approx_equal_double(d1, d2, 1e-4, 1e-4));
    }
}

void test_rope_finite_difference_gradients() {
    ai::RotaryPositionalEmbedding rope(6, 20, 10000.0f);
    const ai::TensorShape shape({2, 2, 4, 6});
    ai::Tensor x = make_random_tensor(shape, 401U);
    const ai::Tensor weights = make_random_tensor(shape, 402U);
    constexpr std::size_t kOffset = 7;

    const ai::Tensor dx = rope.backward(weights, kOffset);
    auto eval_loss = [&]() { return ai::test::weighted_loss(rope.forward(x, kOffset), weights); };
    ai::test::check_finite_diff(x, dx, eval_loss, 1e-3f, 1e-3f, 2e-3f, "RoPE dX");
}

}  // namespace

int main() {
    test_sinusoidal_even_odd_and_offsets();
    test_sinusoidal_finite_difference_gradients();
    test_sinusoidal_errors_and_no_grad();
    test_rope_exact_values_and_errors();
    test_rope_properties();
    test_rope_finite_difference_gradients();
    return 0;
}
