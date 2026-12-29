#include "ai/embedding.hpp"
#include "ai/module.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(!std::is_base_of_v<ai::Module, ai::Embedding>,
              "ai::Embedding must not inherit from ai::Module");
static_assert(!std::is_copy_constructible_v<ai::Embedding>,
              "ai::Embedding must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<ai::Embedding>,
              "ai::Embedding must not be copy-assignable");
static_assert(!std::is_move_constructible_v<ai::Embedding>,
              "ai::Embedding must not be move-constructible");
static_assert(!std::is_move_assignable_v<ai::Embedding>,
              "ai::Embedding must not be move-assignable");

struct EmbeddingModule final : ai::Module {
    ai::Embedding emb;

    EmbeddingModule(Eigen::Index v, Eigen::Index d, std::uint32_t seed, std::int32_t pad_idx)
        : emb(v, d, seed, pad_idx) {}

    ai::Tensor forward(const ai::Tensor&) override {
        throw std::logic_error("unused");
    }

    ai::Tensor backward(const ai::Tensor&) override {
        throw std::logic_error("unused");
    }

    std::vector<ai::Parameter*> parameters() override {
        return emb.parameters();
    }

    std::vector<ai::NamedParameter> named_parameters() override {
        std::vector<ai::NamedParameter> out;
        for (const auto& [name, ptr] : emb.named_parameters()) {
            out.emplace_back("emb." + name, ptr);
        }
        return out;
    }
};

void test_construction_determinism_and_padding_init() {
    ai::Embedding e1(10, 4, 123U, 0);
    ai::Embedding e2(10, 4, 123U, 0);
    ai::Embedding e3(10, 4, 456U, 0);

    AI_CHECK(e1.num_embeddings() == 10);
    AI_CHECK(e1.embedding_dim() == 4);
    const auto pad_idx = e1.padding_idx();
    AI_CHECK(pad_idx.has_value());
    if (pad_idx.has_value()) {
        AI_CHECK(*pad_idx == 0);
    }
    AI_CHECK(e1.weight().shape() == ai::TensorShape({10, 4}));
    AI_CHECK(e1.parameters().size() == 1);
    AI_CHECK(e1.parameters()[0] == &e1.weight());
    AI_CHECK(e1.named_parameters().size() == 1);
    AI_CHECK(e1.named_parameters()[0].first == "weight");
    AI_CHECK(ai::test::tensors_approx_equal(e1.weight().data, e2.weight().data, 0.0f, 0.0f));
    AI_CHECK(!ai::test::tensors_approx_equal(e1.weight().data, e3.weight().data, 1e-6f, 0.0f));

    for (std::size_t c = 0; c < 4; ++c) {
        AI_CHECK_MSG(e1.weight().data.at({0, c}) == 0.0f, "padding row must be initialized to 0");
    }

    ai::test::expect_throws<std::invalid_argument>([] { ai::Embedding bad(0, 4, 1U); },
                                                   "num_embeddings == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::Embedding bad(4, 0, 1U); },
                                                   "embedding_dim == 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::Embedding bad(4, 4, 1U, -1); },
                                                   "negative padding_idx must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::Embedding bad(4, 4, 1U, 4); },
                                                   "padding_idx >= V must throw");
}

void test_forward_shapes_and_non_contiguous() {
    ai::Embedding emb(6, 3, 7U, 0);
    const ai::IntTensor ids_1d(ai::TensorShape({4}), {3, 0, 5, 3});
    const ai::Tensor out_1d = emb.forward(ids_1d);
    AI_CHECK(out_1d.shape() == ai::TensorShape({4, 3}));
    for (std::size_t i = 0; i < 4; ++i) {
        const std::size_t row = static_cast<std::size_t>(ids_1d.at({i}));
        for (std::size_t d = 0; d < 3; ++d) {
            AI_CHECK(out_1d.at({i, d}) == emb.weight().data.at({row, d}));
        }
    }

    const ai::IntTensor base(ai::TensorShape({3, 2}), {1, 2, 0, 4, 5, 1});
    const ai::IntTensor perm = base.permute({1, 0});
    AI_CHECK(!perm.is_contiguous());
    const ai::Tensor out_2d = emb.forward(perm);
    AI_CHECK(out_2d.shape() == ai::TensorShape({2, 3, 3}));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t < 3; ++t) {
            const std::size_t row = static_cast<std::size_t>(perm.at({b, t}));
            for (std::size_t d = 0; d < 3; ++d) {
                AI_CHECK(out_2d.at({b, t, d}) == emb.weight().data.at({row, d}));
            }
        }
    }
}

void test_scatter_add_repeated_indices_and_padding_zero_grad() {
    ai::Embedding emb(5, 3, 19U, 0);
    const ai::IntTensor ids(ai::TensorShape({2, 3}), {2, 0, 2, 4, 2, 0});
    const ai::Tensor out = emb.forward(ids);
    AI_CHECK(out.shape() == ai::TensorShape({2, 3, 3}));

    ai::Tensor dy(ai::TensorShape({2, 3, 3}),
                  {1.0f,
                   2.0f,
                   3.0f,  // idx 2
                   9.0f,
                   9.0f,
                   9.0f,  // idx 0 (pad)
                   4.0f,
                   5.0f,
                   6.0f,  // idx 2
                   -1.0f,
                   0.5f,
                   2.0f,  // idx 4
                   7.0f,
                   8.0f,
                   9.0f,  // idx 2
                   5.0f,
                   -5.0f,
                   1.0f});  // idx 0 (pad)

    // Poison padding gradient row before backward to verify it is forced strictly to 0.
    const_cast<ai::Parameter&>(emb.weight()).grad.at({0, 0}) = 42.0f;
    const_cast<ai::Parameter&>(emb.weight()).grad.at({0, 1}) = -7.0f;
    const_cast<ai::Parameter&>(emb.weight()).grad.at({0, 2}) = 3.5f;

    emb.backward(dy);

    // Row 0 (pad) strictly 0, row 1 untouched (0), row 2 = (12, 15, 18), row 3 = 0, row 4 = (-1, 0.5, 2)
    for (std::size_t d = 0; d < 3; ++d) {
        AI_CHECK(emb.weight().grad.at({0, d}) == 0.0f);
        AI_CHECK(emb.weight().grad.at({1, d}) == 0.0f);
        AI_CHECK(emb.weight().grad.at({3, d}) == 0.0f);
    }
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({2, 0}), 12.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({2, 1}), 15.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({2, 2}), 18.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({4, 0}), -1.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({4, 1}), 0.5f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({4, 2}), 2.0f, 1e-6f));

    // Repeated backward accumulates non-pad rows and keeps pad row strictly 0.
    emb.backward(dy);
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({2, 0}), 24.0f, 1e-6f));
    for (std::size_t d = 0; d < 3; ++d) {
        AI_CHECK(emb.weight().grad.at({0, d}) == 0.0f);
    }

    emb.zero_grad();
    for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t d = 0; d < 3; ++d) {
            AI_CHECK(emb.weight().grad.at({r, d}) == 0.0f);
        }
    }
}

void test_error_paths_no_grad_and_cache_preservation() {
    ai::Embedding fresh(5, 3, 1U);
    ai::test::expect_throws<std::logic_error>(
        [&] { fresh.backward(ai::Tensor(ai::TensorShape({1, 3}), 1.0f)); },
        "backward before forward must throw");

    {
        ai::NoGradGuard guard;
        const ai::IntTensor ids(ai::TensorShape({2}), {1, 2});
        const ai::Tensor out = fresh.forward(ids);
        AI_CHECK(out.shape() == ai::TensorShape({2, 3}));
    }
    ai::test::expect_throws<std::logic_error>(
        [&] { fresh.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f)); },
        "backward after NoGradGuard forward must throw");

    ai::Embedding emb(5, 3, 2U, 0);
    const ai::IntTensor valid(ai::TensorShape({2}), {1, 3});
    static_cast<void>(emb.forward(valid));

    const ai::IntTensor neg_idx(ai::TensorShape({2}), {1, -1});
    const ai::IntTensor oob_idx(ai::TensorShape({2}), {0, 5});
    ai::test::expect_throws<std::invalid_argument>([&] { static_cast<void>(emb.forward(neg_idx)); },
                                                   "negative index must throw");
    ai::test::expect_throws<std::invalid_argument>([&] { static_cast<void>(emb.forward(oob_idx)); },
                                                   "index >= V must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(emb.forward(ai::IntTensor())); }, "empty indices must throw");

    // Cache from prior valid forward must still work after failed forward calls.
    emb.backward(ai::Tensor(ai::TensorShape({2, 3}), 1.0f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({1, 0}), 1.0f, 1e-6f));
    AI_CHECK(ai::test::approx_equal(emb.weight().grad.at({3, 2}), 1.0f, 1e-6f));

    ai::test::expect_throws<std::invalid_argument>(
        [&] { emb.backward(ai::Tensor(ai::TensorShape({3, 3}), 1.0f)); },
        "mismatched grad_output shape must throw");
}

void test_corrupted_weight_atomic_and_checkpoint_roundtrip() {
    ai::Embedding emb(4, 2, 11U, 0);
    const ai::IntTensor ids(ai::TensorShape({2}), {1, 2});
    static_cast<void>(emb.forward(ids));
    auto* w = emb.parameters()[0];
    const ai::Tensor saved_grad = w->grad.clone();
    w->grad = ai::Tensor(ai::TensorShape({3, 2}), 0.0f);
    ai::test::expect_throws<std::logic_error>(
        [&] { emb.backward(ai::Tensor(ai::TensorShape({2, 2}), 1.0f)); },
        "corrupted weight grad shape must throw logic_error");
    w->grad = saved_grad;

    EmbeddingModule m1(6, 4, 99U, 0);
    EmbeddingModule m2(6, 4, 1U, 0);
    ai::test::TempDirGuard tmp("embedding_ckpt");
    const std::filesystem::path ckpt = tmp.file("embedding.aicp");
    ai::io::save_checkpoint(ckpt, m1);
    ai::io::load_checkpoint(ckpt, m2);
    AI_CHECK(
        ai::test::tensors_approx_equal(m1.emb.weight().data, m2.emb.weight().data, 0.0f, 0.0f));
}

void test_finite_difference() {
    ai::Embedding emb(6, 4, 314U, 0);
    const ai::IntTensor ids_no_pad(ai::TensorShape({2, 3}), {1, 2, 5, 2, 4, 3});
    const ai::IntTensor ids_with_pad(ai::TensorShape({2, 3}), {0, 2, 5, 2, 0, 3});
    const ai::Tensor upstream(
        ai::TensorShape({2, 3, 4}),
        {0.5f,  -1.2f, 0.3f,  0.8f, -0.4f, 1.1f, -0.7f, 0.2f,  1.5f, -0.6f, 0.9f, -1.3f,
         0.25f, 0.75f, -0.5f, 1.0f, -0.9f, 0.4f, 0.6f,  -0.2f, 0.1f, -0.8f, 1.2f, 0.3f});

    // Full weight finite-difference check (including repeated index 2).
    emb.zero_grad();
    static_cast<void>(emb.forward(ids_no_pad));
    emb.backward(upstream);
    const ai::Tensor analytic_no_pad = emb.weight().grad.clone();

    auto* w = emb.parameters()[0];
    ai::test::check_finite_diff(
        w->data,
        analytic_no_pad,
        [&] {
            ai::NoGradGuard guard;
            return ai::test::weighted_loss(emb.forward(ids_no_pad), upstream);
        },
        1e-3f,
        2e-4f,
        1e-3f,
        "Embedding finite-difference mismatch");

    // Verify padding_idx row 0 stays strictly 0 while non-pad rows match the reference.
    emb.zero_grad();
    static_cast<void>(emb.forward(ids_with_pad));
    emb.backward(upstream);
    const ai::Tensor analytic_with_pad = emb.weight().grad.clone();
    for (std::size_t d = 0; d < 4; ++d) {
        AI_CHECK(analytic_with_pad.at({0, d}) == 0.0f);
        AI_CHECK(analytic_with_pad.at({1, d}) == 0.0f);
        AI_CHECK(analytic_with_pad.at({4, d}) == 0.0f);
        AI_CHECK(analytic_with_pad.at({2, d}) == analytic_no_pad.at({2, d}));
        AI_CHECK(analytic_with_pad.at({3, d}) == analytic_no_pad.at({3, d}));
        AI_CHECK(analytic_with_pad.at({5, d}) == analytic_no_pad.at({5, d}));
    }
}

}  // namespace

int main() {
    test_construction_determinism_and_padding_init();
    test_forward_shapes_and_non_contiguous();
    test_scatter_add_repeated_indices_and_padding_zero_grad();
    test_error_paths_no_grad_and_cache_preservation();
    test_corrupted_weight_atomic_and_checkpoint_roundtrip();
    test_finite_difference();
    return 0;
}
