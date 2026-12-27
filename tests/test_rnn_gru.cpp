#include "ai/rnn.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_base_of_v<ai::Module, ai::RNN>, "RNN must inherit from Module");
static_assert(std::is_base_of_v<ai::Module, ai::GRU>, "GRU must inherit from Module");
static_assert(!std::is_copy_constructible_v<ai::RNNCell>);
static_assert(!std::is_copy_constructible_v<ai::GRUCell>);
static_assert(!std::is_copy_constructible_v<ai::RNN>);
static_assert(!std::is_copy_constructible_v<ai::GRU>);

ai::Tensor make_random_tensor(const ai::TensorShape& shape,
                              std::uint32_t seed,
                              float scale = 0.5f) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    float* p = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(rng);
    }
    return t;
}

template <typename LayerT, typename CellT>
void verify_seq_matches_cell(std::uint32_t seed, bool use_bias) {
    const Eigen::Index B = 2;
    const Eigen::Index T = 4;
    const Eigen::Index D = 3;
    const Eigen::Index H = 5;

    LayerT seq(D, H, seed, true, use_bias);
    CellT cell(D, H, seed, use_bias);
    AI_CHECK(
        ai::test::tensors_approx_equal(seq.weight_ih().data, cell.weight_ih().data, 0.0f, 0.0f));
    AI_CHECK(
        ai::test::tensors_approx_equal(seq.weight_hh().data, cell.weight_hh().data, 0.0f, 0.0f));

    const ai::Tensor x = make_random_tensor(ai::TensorShape({B, T, D}), 101U);
    const ai::Tensor h0 = make_random_tensor(ai::TensorShape({B, H}), 202U);
    const ai::RNNOutput out = seq.forward_seq(x, h0);
    AI_CHECK(out.output.shape() == ai::TensorShape({B, T, H}));
    AI_CHECK(out.h_n.shape() == ai::TensorShape({B, H}));

    ai::Tensor h = h0.clone();
    for (std::size_t t = 0; t < static_cast<std::size_t>(T); ++t) {
        ai::Tensor x_t(ai::TensorShape({B, D}));
        for (std::size_t b = 0; b < static_cast<std::size_t>(B); ++b) {
            for (std::size_t d = 0; d < static_cast<std::size_t>(D); ++d) {
                x_t.at({b, d}) = x.at({b, t, d});
            }
        }
        h = cell.forward(x_t, h);
        for (std::size_t b = 0; b < static_cast<std::size_t>(B); ++b) {
            for (std::size_t k = 0; k < static_cast<std::size_t>(H); ++k) {
                AI_CHECK(
                    ai::test::approx_equal(out.output.at({b, t, k}), h.at({b, k}), 1e-5f, 1e-5f));
            }
        }
    }
    AI_CHECK(ai::test::tensors_approx_equal(out.h_n, h, 1e-5f, 1e-5f));
}

template <typename CellT>
void check_cell_grad(std::uint32_t seed, bool use_bias, const char* label) {
    const Eigen::Index B = 2;
    const Eigen::Index D = 3;
    const Eigen::Index H = 4;
    CellT cell(D, H, seed, use_bias);
    ai::Tensor x = make_random_tensor(ai::TensorShape({B, D}), 11U);
    ai::Tensor h0 = make_random_tensor(ai::TensorShape({B, H}), 22U);
    const ai::Tensor gh = make_random_tensor(ai::TensorShape({B, H}), 33U, 0.8f);

    cell.zero_grad();
    static_cast<void>(cell.forward(x, h0));
    const ai::RNNCellBackward grads = cell.backward(gh);

    std::vector<ai::Tensor> param_grads;
    for (ai::Parameter* p : cell.parameters()) {
        param_grads.push_back(p->grad.clone());
    }

    ai::test::check_finite_diff(
        x,
        grads.grad_input,
        [&] {
            ai::NoGradGuard g;
            return ai::test::weighted_loss(cell.forward(x, h0), gh);
        },
        1e-3f,
        2e-3f,
        3e-3f,
        label);
    ai::test::check_finite_diff(
        h0,
        grads.grad_h,
        [&] {
            ai::NoGradGuard g;
            return ai::test::weighted_loss(cell.forward(x, h0), gh);
        },
        1e-3f,
        2e-3f,
        3e-3f,
        label);

    auto params = cell.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
        ai::test::check_finite_diff(
            params[i]->data,
            param_grads[i],
            [&] {
                ai::NoGradGuard g;
                return ai::test::weighted_loss(cell.forward(x, h0), gh);
            },
            1e-3f,
            2e-3f,
            3e-3f,
            label);
    }
}

template <typename LayerT>
void check_seq_grad(std::uint32_t seed, bool return_sequences, bool use_bias, const char* label) {
    const Eigen::Index B = 2;
    const Eigen::Index T = 4;
    const Eigen::Index D = 3;
    const Eigen::Index H = 4;

    LayerT layer(D, H, seed, return_sequences, use_bias);
    ai::Tensor x = make_random_tensor(ai::TensorShape({B, T, D}), 41U);
    ai::Tensor h0 = make_random_tensor(ai::TensorShape({B, H}), 52U);
    const ai::TensorShape out_shape =
        return_sequences ? ai::TensorShape({B, T, H}) : ai::TensorShape({B, H});
    const ai::Tensor w_out = make_random_tensor(out_shape, 63U, 0.7f);
    const ai::Tensor w_hn = make_random_tensor(ai::TensorShape({B, H}), 74U, 0.7f);

    layer.zero_grad();
    const ai::RNNOutput fwd = layer.forward_seq(x, h0);
    if (!return_sequences) {
        AI_CHECK(fwd.output.data() != fwd.h_n.data());
        AI_CHECK(ai::test::tensors_approx_equal(fwd.output, fwd.h_n, 0.0f, 0.0f));
    }
    const ai::RNNBackward grads = layer.backward_seq(w_out, w_hn);

    std::vector<ai::Tensor> param_grads;
    for (ai::Parameter* p : layer.parameters()) {
        param_grads.push_back(p->grad.clone());
    }

    auto eval_loss = [&] {
        ai::NoGradGuard g;
        const ai::RNNOutput o = layer.forward_seq(x, h0);
        return ai::test::weighted_loss(o.output, w_out) + ai::test::weighted_loss(o.h_n, w_hn);
    };

    ai::test::check_finite_diff(x, grads.grad_input, eval_loss, 1e-3f, 3e-3f, 4e-3f, label);
    ai::test::check_finite_diff(h0, grads.grad_h0, eval_loss, 1e-3f, 3e-3f, 4e-3f, label);
    auto params = layer.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
        ai::test::check_finite_diff(
            params[i]->data, param_grads[i], eval_loss, 1e-3f, 3e-3f, 4e-3f, label);
    }
}

template <typename Fn>
void expect_overflow_invalid_argument(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        const std::string msg(e.what());
        AI_CHECK_MSG(msg.find("overflow") != std::string::npos, label);
        return;
    } catch (...) {
        ai::test::fail(__FILE__, __LINE__, label, "expected std::invalid_argument");
    }
    ai::test::fail(__FILE__, __LINE__, label, "expected std::invalid_argument, nothing thrown");
}

template <typename LayerT>
void test_no_grad_equivalence(
    std::uint32_t seed, bool return_sequences, bool use_bias, std::size_t T, bool with_h0) {
    const std::size_t B = 2;
    const Eigen::Index D = 3;
    const Eigen::Index H = 5;

    LayerT layer(D, H, seed, return_sequences, use_bias);
    const ai::Tensor x =
        make_random_tensor(ai::TensorShape({B, T, static_cast<std::size_t>(D)}), seed + 101U);
    std::optional<ai::Tensor> h0 = std::nullopt;
    if (with_h0) {
        const ai::Tensor h0_base =
            make_random_tensor(ai::TensorShape({static_cast<std::size_t>(H), B}), seed + 202U);
        h0 = h0_base.permute({1, 0});
    }

    const ai::RNNOutput ref = layer.forward_seq(x, h0);

    LayerT eval_layer(D, H, seed, return_sequences, use_bias);
    ai::RNNOutput eval;
    {
        ai::NoGradGuard guard;
        eval = eval_layer.forward_seq(x, h0);
    }

    AI_CHECK(eval.output.shape() == ref.output.shape());
    AI_CHECK(eval.h_n.shape() == ref.h_n.shape());
    if (!return_sequences) {
        AI_CHECK(eval.output.data() != eval.h_n.data());
    }
    AI_CHECK(ai::test::tensors_approx_equal(eval.output, ref.output, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(eval.h_n, ref.h_n, 0.0f, 0.0f));

    const ai::TensorShape out_shape = return_sequences
                                          ? ai::TensorShape({B, T, static_cast<std::size_t>(H)})
                                          : ai::TensorShape({B, static_cast<std::size_t>(H)});
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(eval_layer.backward_seq(ai::Tensor(out_shape, 1.0f))); },
        "backward_seq after NoGradGuard forward_seq must throw");
}

void test_hidden_size_overflow() {
    constexpr Eigen::Index kMaxHalf = std::numeric_limits<Eigen::Index>::max() / 2;
    constexpr Eigen::Index kMaxThirdPlusOne = std::numeric_limits<Eigen::Index>::max() / 3 + 1;

    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::RNNCell(3, kMaxHalf, 1U)); },
        "RNNCell extreme hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::RNN(3, kMaxHalf, 1U)); },
        "RNN extreme hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::GRUCell(1, kMaxHalf, 1U)); },
        "GRUCell max/2 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::GRUCell(1, kMaxThirdPlusOne, 1U)); },
        "GRUCell max/3+1 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument([] { static_cast<void>(ai::GRU(1, kMaxHalf, 1U)); },
                                     "GRU max/2 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::GRU(1, kMaxThirdPlusOne, 1U)); },
        "GRU max/3+1 hidden_size must throw overflow invalid_argument");
}

void test_edge_cases_errors_and_serialization() {
    ai::test::expect_throws<std::invalid_argument>([] { ai::RNN bad(0, 4, 1U); },
                                                   "RNN input_size <= 0 must throw");
    ai::test::expect_throws<std::invalid_argument>([] { ai::GRU bad(3, 0, 1U); },
                                                   "GRU hidden_size <= 0 must throw");

    ai::RNN rnn(3, 4, 9U, true, true);
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(rnn.backward(ai::Tensor(ai::TensorShape({2, 3, 4}), 1.0f))); },
        "RNN backward before forward must throw");

    // Non-contiguous input, B = 1, T = 1, NoGradGuard.
    const ai::Tensor base = make_random_tensor(ai::TensorShape({3, 2, 1}), 88U);
    const ai::Tensor perm = base.permute({2, 1, 0});
    {
        ai::NoGradGuard guard;
        const ai::Tensor out = rnn.forward(perm);
        AI_CHECK(out.shape() == ai::TensorShape({1, 2, 4}));
    }
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(rnn.backward(ai::Tensor(ai::TensorShape({1, 2, 4}), 1.0f))); },
        "RNN backward after NoGradGuard must throw");

    const ai::Tensor x11 = make_random_tensor(ai::TensorShape({1, 1, 3}), 17U);
    const ai::RNNOutput o11 = rnn.forward_seq(x11, std::nullopt);
    AI_CHECK(o11.output.shape() == ai::TensorShape({1, 1, 4}));
    AI_CHECK(o11.h_n.shape() == ai::TensorShape({1, 4}));
    const ai::RNNBackward b11 = rnn.backward_seq(ai::Tensor(ai::TensorShape({1, 1, 4}), 1.0f));
    AI_CHECK(b11.grad_h0.shape() == ai::TensorShape({1, 4}));

    ai::test::expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(rnn.forward_seq(x11, ai::Tensor(ai::TensorShape({2, 4}), 0.0f))); },
        "wrong h0 batch must throw");

    // Atomic corrupted parameter check.
    auto* p0 = rnn.parameters()[0];
    const ai::Tensor orig_g = p0->grad.clone();
    p0->grad = ai::Tensor(ai::TensorShape({1, 1}), 0.0f);
    ai::test::expect_throws<std::logic_error>(
        [&] { static_cast<void>(rnn.backward(ai::Tensor(ai::TensorShape({1, 1, 4}), 1.0f))); },
        "corrupted weight_ih grad must throw");
    p0->grad = orig_g;

    // Checkpoint round-trip for GRU.
    ai::GRU g1(3, 4, 55U, true, true);
    ai::GRU g2(3, 4, 77U, true, true);
    ai::test::TempDirGuard tmp("gru_ckpt");
    const std::filesystem::path ckpt = tmp.file("gru.aicp");
    ai::io::save_checkpoint(ckpt, g1);
    ai::io::load_checkpoint(ckpt, g2);
    AI_CHECK(ai::test::tensors_approx_equal(g1.weight_ih().data, g2.weight_ih().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(g1.bias_hh().data, g2.bias_hh().data, 0.0f, 0.0f));
}

}  // namespace

int main() {
    verify_seq_matches_cell<ai::RNN, ai::RNNCell>(7U, true);
    verify_seq_matches_cell<ai::RNN, ai::RNNCell>(8U, false);
    verify_seq_matches_cell<ai::GRU, ai::GRUCell>(13U, true);
    verify_seq_matches_cell<ai::GRU, ai::GRUCell>(14U, false);

    check_cell_grad<ai::RNNCell>(21U, true, "RNNCell grad (bias)");
    check_cell_grad<ai::RNNCell>(22U, false, "RNNCell grad (no bias)");
    check_cell_grad<ai::GRUCell>(23U, true, "GRUCell grad (bias)");
    check_cell_grad<ai::GRUCell>(24U, false, "GRUCell grad (no bias)");

    check_seq_grad<ai::RNN>(31U, true, true, "RNN seq grad (ret_seq, bias)");
    check_seq_grad<ai::RNN>(32U, false, false, "RNN seq grad (last, no bias)");
    check_seq_grad<ai::GRU>(33U, true, true, "GRU seq grad (ret_seq, bias)");
    check_seq_grad<ai::GRU>(34U, false, false, "GRU seq grad (last, no bias)");

    test_no_grad_equivalence<ai::RNN>(41U, true, true, 5, true);
    test_no_grad_equivalence<ai::RNN>(42U, false, true, 5, true);
    test_no_grad_equivalence<ai::RNN>(43U, true, false, 1, false);
    test_no_grad_equivalence<ai::RNN>(44U, false, false, 5, false);
    test_no_grad_equivalence<ai::GRU>(51U, true, true, 5, true);
    test_no_grad_equivalence<ai::GRU>(52U, false, true, 5, true);
    test_no_grad_equivalence<ai::GRU>(53U, true, false, 1, false);
    test_no_grad_equivalence<ai::GRU>(54U, false, false, 5, false);

    test_hidden_size_overflow();
    test_edge_cases_errors_and_serialization();
    return 0;
}
