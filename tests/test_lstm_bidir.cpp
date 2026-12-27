#include "ai/rnn.hpp"
#include "ai/serialization.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <array>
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

static_assert(std::is_base_of_v<ai::Module, ai::LSTM>);
static_assert(std::is_base_of_v<ai::Module, ai::Bidirectional<ai::RNN>>);
static_assert(std::is_base_of_v<ai::Module, ai::Bidirectional<ai::GRU>>);
static_assert(std::is_base_of_v<ai::Module, ai::Bidirectional<ai::LSTM>>);
static_assert(!std::is_copy_constructible_v<ai::LSTMCell>);
static_assert(!std::is_copy_constructible_v<ai::LSTM>);
static_assert(!std::is_copy_constructible_v<ai::Bidirectional<ai::LSTM>>);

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

ai::Tensor reverse_time(const ai::Tensor& x) {
    const std::size_t B = x.dim(0);
    const std::size_t T = x.dim(1);
    const std::size_t D = x.dim(2);
    ai::Tensor r(x.shape());
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t d = 0; d < D; ++d) {
                r.at({b, t, d}) = x.at({b, T - 1 - t, d});
            }
        }
    }
    return r;
}

void test_lstm_forget_bias_and_cell_equivalence() {
    ai::LSTM lstm_b(3, 5, 42U, true, true);
    ai::LSTMCell cell_b(3, 5, 42U, true);
    for (std::size_t k = 0; k < 20; ++k) {
        const float expected = (k >= 5 && k < 10) ? 1.0f : 0.0f;
        AI_CHECK(lstm_b.bias_ih().data.at({k}) == expected);
        AI_CHECK(cell_b.bias_ih().data.at({k}) == expected);
        AI_CHECK(lstm_b.bias_hh().data.at({k}) == 0.0f);
        AI_CHECK(cell_b.bias_hh().data.at({k}) == 0.0f);
    }

    ai::LSTM lstm_nb(3, 5, 42U, true, false);
    ai::LSTMCell cell_nb(3, 5, 42U, false);
    AI_CHECK(lstm_nb.parameters().size() == 2 && lstm_nb.bias_ih().empty());
    AI_CHECK(cell_nb.parameters().size() == 2 && cell_nb.bias_ih().empty());

    const ai::Tensor x = make_random_tensor(ai::TensorShape({2, 4, 3}), 10U);
    const ai::LSTMState s0{make_random_tensor(ai::TensorShape({2, 5}), 11U),
                           make_random_tensor(ai::TensorShape({2, 5}), 12U)};
    const ai::LSTMOutput out = lstm_b.forward_seq(x, s0);
    ai::LSTMState st{s0.h.clone(), s0.c.clone()};
    for (std::size_t t = 0; t < 4; ++t) {
        ai::Tensor x_t(ai::TensorShape({2, 3}));
        for (std::size_t b = 0; b < 2; ++b) {
            for (std::size_t d = 0; d < 3; ++d) {
                x_t.at({b, d}) = x.at({b, t, d});
            }
        }
        st = cell_b.forward(x_t, st);
        for (std::size_t b = 0; b < 2; ++b) {
            for (std::size_t h = 0; h < 5; ++h) {
                AI_CHECK(ai::test::approx_equal(
                    out.output.at({b, t, h}), st.h.at({b, h}), 1e-5f, 1e-5f));
            }
        }
    }
    AI_CHECK(ai::test::tensors_approx_equal(out.state.h, st.h, 1e-5f, 1e-5f));
    AI_CHECK(ai::test::tensors_approx_equal(out.state.c, st.c, 1e-5f, 1e-5f));
}

void test_lstm_and_cell_finite_diff() {
    const Eigen::Index B = 2;
    const Eigen::Index T = 4;
    const Eigen::Index D = 3;
    const Eigen::Index H = 3;

    // LSTMCell finite-diff
    ai::LSTMCell cell(D, H, 71U, true);
    ai::Tensor xc = make_random_tensor(ai::TensorShape({B, D}), 72U);
    ai::LSTMState sc0{make_random_tensor(ai::TensorShape({B, H}), 73U),
                      make_random_tensor(ai::TensorShape({B, H}), 74U)};
    const ai::LSTMState gsc{make_random_tensor(ai::TensorShape({B, H}), 75U, 0.7f),
                            make_random_tensor(ai::TensorShape({B, H}), 76U, 0.7f)};
    cell.zero_grad();
    static_cast<void>(cell.forward(xc, sc0));
    const ai::LSTMCellBackward cgrads = cell.backward(gsc);
    std::vector<ai::Tensor> c_pgrads;
    for (ai::Parameter* p : cell.parameters()) {
        c_pgrads.push_back(p->grad.clone());
    }
    auto eval_cell = [&] {
        ai::NoGradGuard g;
        const ai::LSTMState s = cell.forward(xc, sc0);
        return ai::test::weighted_loss(s.h, gsc.h) + ai::test::weighted_loss(s.c, gsc.c);
    };
    ai::test::check_finite_diff(
        xc, cgrads.grad_input, eval_cell, 1e-3f, 3e-3f, 4e-3f, "LSTMCell dX");
    ai::test::check_finite_diff(
        sc0.h, cgrads.grad_state.h, eval_cell, 1e-3f, 3e-3f, 4e-3f, "LSTMCell dh");
    ai::test::check_finite_diff(
        sc0.c, cgrads.grad_state.c, eval_cell, 1e-3f, 3e-3f, 4e-3f, "LSTMCell dc");
    for (std::size_t i = 0; i < cell.parameters().size(); ++i) {
        ai::test::check_finite_diff(cell.parameters()[i]->data,
                                    c_pgrads[i],
                                    eval_cell,
                                    1e-3f,
                                    3e-3f,
                                    4e-3f,
                                    "LSTMCell param");
    }

    // LSTM sequence finite-diff (ret_seq=true/bias=true and ret_seq=false/bias=false)
    for (bool ret_seq : {true, false}) {
        ai::LSTM lstm(D, H, ret_seq ? 81U : 82U, ret_seq, ret_seq);
        ai::Tensor x = make_random_tensor(ai::TensorShape({B, T, D}), 83U);
        ai::LSTMState s0{make_random_tensor(ai::TensorShape({B, H}), 84U),
                         make_random_tensor(ai::TensorShape({B, H}), 85U)};
        const ai::TensorShape oshape =
            ret_seq ? ai::TensorShape({B, T, H}) : ai::TensorShape({B, H});
        const ai::Tensor wo = make_random_tensor(oshape, 86U, 0.7f);
        const ai::LSTMState ws{make_random_tensor(ai::TensorShape({B, H}), 87U, 0.7f),
                               make_random_tensor(ai::TensorShape({B, H}), 88U, 0.7f)};
        lstm.zero_grad();
        const ai::LSTMOutput out = lstm.forward_seq(x, s0);
        if (!ret_seq) {
            AI_CHECK(out.output.data() != out.state.h.data());
            AI_CHECK(ai::test::tensors_approx_equal(out.output, out.state.h, 0.0f, 0.0f));
        }
        const ai::LSTMBackward grads = lstm.backward_seq(wo, ws);
        std::vector<ai::Tensor> pgrads;
        for (ai::Parameter* p : lstm.parameters()) {
            pgrads.push_back(p->grad.clone());
        }
        auto eval_lstm = [&] {
            ai::NoGradGuard g;
            const ai::LSTMOutput o = lstm.forward_seq(x, s0);
            return ai::test::weighted_loss(o.output, wo) +
                   ai::test::weighted_loss(o.state.h, ws.h) +
                   ai::test::weighted_loss(o.state.c, ws.c);
        };
        ai::test::check_finite_diff(x, grads.grad_input, eval_lstm, 1e-3f, 3e-3f, 4e-3f, "LSTM dX");
        ai::test::check_finite_diff(
            s0.h, grads.grad_state0.h, eval_lstm, 1e-3f, 3e-3f, 4e-3f, "LSTM dh0");
        ai::test::check_finite_diff(
            s0.c, grads.grad_state0.c, eval_lstm, 1e-3f, 3e-3f, 4e-3f, "LSTM dc0");
        for (std::size_t i = 0; i < lstm.parameters().size(); ++i) {
            ai::test::check_finite_diff(lstm.parameters()[i]->data,
                                        pgrads[i],
                                        eval_lstm,
                                        1e-3f,
                                        3e-3f,
                                        4e-3f,
                                        "LSTM param");
        }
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

void test_lstm_hidden_size_overflow() {
    constexpr Eigen::Index kMaxHalf = std::numeric_limits<Eigen::Index>::max() / 2;
    constexpr Eigen::Index kMaxHalfPlusOne = kMaxHalf + 1;
    constexpr Eigen::Index kMaxQuarterPlusOne = std::numeric_limits<Eigen::Index>::max() / 4 + 1;

    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::LSTMCell(1, kMaxHalf, 1U)); },
        "LSTMCell max/2 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::LSTMCell(1, kMaxHalfPlusOne, 1U)); },
        "LSTMCell max/2+1 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::LSTMCell(1, kMaxQuarterPlusOne, 1U)); },
        "LSTMCell max/4+1 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument([] { static_cast<void>(ai::LSTM(1, kMaxHalf, 1U)); },
                                     "LSTM max/2 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::LSTM(1, kMaxHalfPlusOne, 1U)); },
        "LSTM max/2+1 hidden_size must throw overflow invalid_argument");
    expect_overflow_invalid_argument(
        [] { static_cast<void>(ai::LSTM(1, kMaxQuarterPlusOne, 1U)); },
        "LSTM max/4+1 hidden_size must throw overflow invalid_argument");
}

std::array<std::uint32_t, 2> derive_expected_seed_pair(std::uint32_t seed) {
    std::mt19937 seed_rng(seed);
    const std::uint32_t fwd_seed = static_cast<std::uint32_t>(seed_rng());
    std::uint32_t bwd_seed = static_cast<std::uint32_t>(seed_rng());
    if (bwd_seed == fwd_seed) {
        bwd_seed ^= 0x9E3779B9U;
    }
    return {fwd_seed, bwd_seed};
}

void check_bi_lstm_finite_diff(ai::Bidirectional<ai::LSTM>& bi_lstm,
                               ai::Tensor& x,
                               ai::Tensor& h0,
                               ai::Tensor& c0,
                               const ai::Tensor& wo,
                               const ai::LSTMState& ws,
                               const char* label) {
    bi_lstm.zero_grad();
    static_cast<void>(bi_lstm.forward_seq(x, ai::LSTMState{h0, c0}));
    const ai::LSTMBackward grads = bi_lstm.backward_seq(wo, ws);
    auto params = bi_lstm.parameters();
    AI_CHECK(params.size() == 8U);
    std::vector<ai::Tensor> pgrads;
    pgrads.reserve(params.size());
    for (ai::Parameter* p : params) {
        pgrads.push_back(p->grad.clone());
    }
    auto eval_bi = [&] {
        ai::NoGradGuard g;
        const ai::LSTMOutput o = bi_lstm.forward_seq(x, ai::LSTMState{h0, c0});
        return ai::test::weighted_loss(o.output, wo) + ai::test::weighted_loss(o.state.h, ws.h) +
               ai::test::weighted_loss(o.state.c, ws.c);
    };
    ai::test::check_finite_diff(x, grads.grad_input, eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    ai::test::check_finite_diff(h0, grads.grad_state0.h, eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    ai::test::check_finite_diff(c0, grads.grad_state0.c, eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    for (std::size_t i = 0; i < params.size(); ++i) {
        ai::test::check_finite_diff(
            params[i]->data, pgrads[i], eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    }
}

template <typename LayerT>
void check_bi_rnn_or_gru_alignment_seeds_and_grads(std::uint32_t seed,
                                                   bool return_sequences,
                                                   const char* label) {
    const Eigen::Index B = 2;
    const Eigen::Index T = 4;
    const Eigen::Index D = 3;
    const Eigen::Index H = 3;
    const std::size_t b_sz = static_cast<std::size_t>(B);
    const std::size_t t_sz = static_cast<std::size_t>(T);
    const std::size_t h_sz = static_cast<std::size_t>(H);

    // Distinct deterministic child seeds matching Bidirectional's seed-pair derivation
    const std::array<std::uint32_t, 2> expected_seeds = derive_expected_seed_pair(seed);
    const LayerT expected_fwd(D, H, expected_seeds[0], return_sequences, true);
    const LayerT expected_bwd(D, H, expected_seeds[1], return_sequences, true);

    ai::Bidirectional<LayerT> bi(D, H, seed, return_sequences, true);
    AI_CHECK(ai::test::tensors_approx_equal(
        bi.forward_layer().weight_ih().data, expected_fwd.weight_ih().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        bi.forward_layer().weight_hh().data, expected_fwd.weight_hh().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        bi.backward_layer().weight_ih().data, expected_bwd.weight_ih().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        bi.backward_layer().weight_hh().data, expected_bwd.weight_hh().data, 0.0f, 0.0f));
    AI_CHECK(!ai::test::tensors_approx_equal(
        bi.forward_layer().weight_ih().data, bi.backward_layer().weight_ih().data, 1e-6f, 0.0f));
    AI_CHECK(bi.named_parameters()[0].first.rfind("fwd.", 0) == 0);

    ai::Tensor x = make_random_tensor(ai::TensorShape({B, T, D}), seed + 1U);
    ai::Tensor h0 = make_random_tensor(ai::TensorShape({B, 2 * H}), seed + 2U);
    const ai::RNNOutput bi_out = bi.forward_seq(x, h0);
    const ai::TensorShape oshape =
        return_sequences ? ai::TensorShape({B, T, 2 * H}) : ai::TensorShape({B, 2 * H});
    AI_CHECK(bi_out.output.shape() == oshape);
    AI_CHECK(bi_out.h_n.shape() == ai::TensorShape({B, 2 * H}));

    // Verify exact directional alignment and time-reversal against independent fwd/bwd passes
    LayerT fwd_ref(D, H, 1U, return_sequences, true);
    LayerT bwd_ref(D, H, 2U, return_sequences, true);
    fwd_ref.parameters()[0]->data.copy_from(bi.forward_layer().weight_ih().data);
    fwd_ref.parameters()[1]->data.copy_from(bi.forward_layer().weight_hh().data);
    fwd_ref.parameters()[2]->data.copy_from(bi.forward_layer().bias_ih().data);
    fwd_ref.parameters()[3]->data.copy_from(bi.forward_layer().bias_hh().data);
    bwd_ref.parameters()[0]->data.copy_from(bi.backward_layer().weight_ih().data);
    bwd_ref.parameters()[1]->data.copy_from(bi.backward_layer().weight_hh().data);
    bwd_ref.parameters()[2]->data.copy_from(bi.backward_layer().bias_ih().data);
    bwd_ref.parameters()[3]->data.copy_from(bi.backward_layer().bias_hh().data);

    ai::Tensor h0_f(ai::TensorShape({B, H}));
    ai::Tensor h0_b(ai::TensorShape({B, H}));
    for (std::size_t b = 0; b < b_sz; ++b) {
        for (std::size_t h = 0; h < h_sz; ++h) {
            h0_f.at({b, h}) = h0.at({b, h});
            h0_b.at({b, h}) = h0.at({b, h + h_sz});
        }
    }
    const ai::RNNOutput o_f = fwd_ref.forward_seq(x, h0_f);
    const ai::RNNOutput o_b = bwd_ref.forward_seq(reverse_time(x), h0_b);
    for (std::size_t b = 0; b < b_sz; ++b) {
        if (return_sequences) {
            for (std::size_t t = 0; t < t_sz; ++t) {
                for (std::size_t h = 0; h < h_sz; ++h) {
                    AI_CHECK(ai::test::approx_equal(
                        bi_out.output.at({b, t, h}), o_f.output.at({b, t, h}), 1e-5f, 1e-5f));
                    AI_CHECK(ai::test::approx_equal(bi_out.output.at({b, t, h + h_sz}),
                                                    o_b.output.at({b, t_sz - 1 - t, h}),
                                                    1e-5f,
                                                    1e-5f));
                }
            }
        }
        for (std::size_t h = 0; h < h_sz; ++h) {
            AI_CHECK(ai::test::approx_equal(bi_out.h_n.at({b, h}), o_f.h_n.at({b, h}), 1e-5f));
            AI_CHECK(
                ai::test::approx_equal(bi_out.h_n.at({b, h + h_sz}), o_b.h_n.at({b, h}), 1e-5f));
        }
    }
    if (!return_sequences) {
        AI_CHECK(bi_out.output.data() != bi_out.h_n.data());
        AI_CHECK(ai::test::tensors_approx_equal(bi_out.output, bi_out.h_n, 0.0f, 0.0f));
    }

    // Central finite-difference check over dX, dh0, and all trainable parameters
    const ai::Tensor wo = make_random_tensor(oshape, seed + 3U, 0.6f);
    const ai::Tensor w_hn = make_random_tensor(ai::TensorShape({B, 2 * H}), seed + 4U, 0.6f);
    bi.zero_grad();
    static_cast<void>(bi.forward_seq(x, h0));
    const ai::RNNBackward grads = bi.backward_seq(wo, w_hn);
    auto params = bi.parameters();
    AI_CHECK(params.size() == 8U);
    std::vector<ai::Tensor> pgrads;
    pgrads.reserve(params.size());
    for (ai::Parameter* p : params) {
        pgrads.push_back(p->grad.clone());
    }
    auto eval_bi = [&] {
        ai::NoGradGuard g;
        const ai::RNNOutput o = bi.forward_seq(x, h0);
        return ai::test::weighted_loss(o.output, wo) + ai::test::weighted_loss(o.h_n, w_hn);
    };
    ai::test::check_finite_diff(x, grads.grad_input, eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    ai::test::check_finite_diff(h0, grads.grad_h0, eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    for (std::size_t i = 0; i < params.size(); ++i) {
        ai::test::check_finite_diff(
            params[i]->data, pgrads[i], eval_bi, 1e-3f, 3e-3f, 4e-3f, label);
    }
}

void test_bidirectional_alignment_seeds_and_grads() {
    const Eigen::Index B = 2;
    const Eigen::Index T = 4;
    const Eigen::Index D = 3;
    const Eigen::Index H = 3;

    // Distinct deterministic seeds between fwd and bwd matching derive_two_seeds(123U)
    const std::array<std::uint32_t, 2> expected_seeds = derive_expected_seed_pair(123U);
    const ai::LSTM expected_fwd(D, H, expected_seeds[0], true, true);
    const ai::LSTM expected_bwd(D, H, expected_seeds[1], true, true);

    ai::Bidirectional<ai::LSTM> bi_lstm(D, H, 123U, true, true);
    AI_CHECK(ai::test::tensors_approx_equal(
        bi_lstm.forward_layer().weight_ih().data, expected_fwd.weight_ih().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        bi_lstm.forward_layer().weight_hh().data, expected_fwd.weight_hh().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        bi_lstm.backward_layer().weight_ih().data, expected_bwd.weight_ih().data, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(
        bi_lstm.backward_layer().weight_hh().data, expected_bwd.weight_hh().data, 0.0f, 0.0f));
    AI_CHECK(!ai::test::tensors_approx_equal(bi_lstm.forward_layer().weight_ih().data,
                                             bi_lstm.backward_layer().weight_ih().data,
                                             1e-6f,
                                             0.0f));
    AI_CHECK(bi_lstm.named_parameters()[0].first.rfind("fwd.", 0) == 0);

    const ai::Tensor x = make_random_tensor(ai::TensorShape({B, T, D}), 91U);
    ai::Tensor h0 = make_random_tensor(ai::TensorShape({B, 2 * H}), 92U);
    ai::Tensor c0 = make_random_tensor(ai::TensorShape({B, 2 * H}), 93U);
    const ai::LSTMOutput bi_out = bi_lstm.forward_seq(x, ai::LSTMState{h0, c0});
    AI_CHECK(bi_out.output.shape() == ai::TensorShape({B, T, 2 * H}));
    AI_CHECK(bi_out.state.h.shape() == ai::TensorShape({B, 2 * H}));
    AI_CHECK(bi_out.state.c.shape() == ai::TensorShape({B, 2 * H}));

    // Verify exact directional alignment against independent fwd/bwd passes
    ai::LSTM fwd_ref(D, H, 1U, true, true);
    ai::LSTM bwd_ref(D, H, 2U, true, true);
    fwd_ref.parameters()[0]->data.copy_from(bi_lstm.forward_layer().weight_ih().data);
    fwd_ref.parameters()[1]->data.copy_from(bi_lstm.forward_layer().weight_hh().data);
    fwd_ref.parameters()[2]->data.copy_from(bi_lstm.forward_layer().bias_ih().data);
    fwd_ref.parameters()[3]->data.copy_from(bi_lstm.forward_layer().bias_hh().data);
    bwd_ref.parameters()[0]->data.copy_from(bi_lstm.backward_layer().weight_ih().data);
    bwd_ref.parameters()[1]->data.copy_from(bi_lstm.backward_layer().weight_hh().data);
    bwd_ref.parameters()[2]->data.copy_from(bi_lstm.backward_layer().bias_ih().data);
    bwd_ref.parameters()[3]->data.copy_from(bi_lstm.backward_layer().bias_hh().data);

    ai::Tensor h0_f(ai::TensorShape({B, H})), h0_b(ai::TensorShape({B, H}));
    ai::Tensor c0_f(ai::TensorShape({B, H})), c0_b(ai::TensorShape({B, H}));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t h = 0; h < 3; ++h) {
            h0_f.at({b, h}) = h0.at({b, h});
            h0_b.at({b, h}) = h0.at({b, h + 3});
            c0_f.at({b, h}) = c0.at({b, h});
            c0_b.at({b, h}) = c0.at({b, h + 3});
        }
    }
    const ai::LSTMOutput o_f = fwd_ref.forward_seq(x, ai::LSTMState{h0_f, c0_f});
    const ai::LSTMOutput o_b = bwd_ref.forward_seq(reverse_time(x), ai::LSTMState{h0_b, c0_b});
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t t = 0; t < 4; ++t) {
            for (std::size_t h = 0; h < 3; ++h) {
                AI_CHECK(ai::test::approx_equal(
                    bi_out.output.at({b, t, h}), o_f.output.at({b, t, h}), 1e-5f, 1e-5f));
                AI_CHECK(ai::test::approx_equal(
                    bi_out.output.at({b, t, h + 3}), o_b.output.at({b, 3 - t, h}), 1e-5f, 1e-5f));
            }
        }
        for (std::size_t h = 0; h < 3; ++h) {
            AI_CHECK(
                ai::test::approx_equal(bi_out.state.h.at({b, h}), o_f.state.h.at({b, h}), 1e-5f));
            AI_CHECK(ai::test::approx_equal(
                bi_out.state.h.at({b, h + 3}), o_b.state.h.at({b, h}), 1e-5f));
            AI_CHECK(
                ai::test::approx_equal(bi_out.state.c.at({b, h}), o_f.state.c.at({b, h}), 1e-5f));
            AI_CHECK(ai::test::approx_equal(
                bi_out.state.c.at({b, h + 3}), o_b.state.c.at({b, h}), 1e-5f));
        }
    }

    // return_sequences = false outputs [h_fwd[T-1], h_bwd[0]] matching h_n, and c_n in (B, 2*H)
    ai::Bidirectional<ai::LSTM> bi_last(D, H, 123U, false, true);
    const ai::LSTMOutput bl_out = bi_last.forward_seq(x, ai::LSTMState{h0, c0});
    AI_CHECK(bl_out.output.shape() == ai::TensorShape({B, 2 * H}));
    AI_CHECK(bl_out.state.h.shape() == ai::TensorShape({B, 2 * H}));
    AI_CHECK(bl_out.state.c.shape() == ai::TensorShape({B, 2 * H}));
    AI_CHECK(bl_out.output.data() != bl_out.state.h.data());
    AI_CHECK(ai::test::tensors_approx_equal(bl_out.output, bl_out.state.h, 0.0f, 0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(bl_out.state.h, bi_out.state.h, 1e-5f, 1e-5f));
    AI_CHECK(ai::test::tensors_approx_equal(bl_out.state.c, bi_out.state.c, 1e-5f, 1e-5f));

    // Finite-diff for Bidirectional<LSTM> (ret_seq=true and ret_seq=false)
    const ai::Tensor wo = make_random_tensor(ai::TensorShape({B, T, 2 * H}), 94U, 0.6f);
    const ai::LSTMState ws{make_random_tensor(ai::TensorShape({B, 2 * H}), 95U, 0.6f),
                           make_random_tensor(ai::TensorShape({B, 2 * H}), 96U, 0.6f)};
    ai::Tensor x_fd = x.clone();
    check_bi_lstm_finite_diff(bi_lstm, x_fd, h0, c0, wo, ws, "BiLSTM (ret_seq=true)");
    const ai::Tensor wo_last = make_random_tensor(ai::TensorShape({B, 2 * H}), 97U, 0.6f);
    check_bi_lstm_finite_diff(bi_last, x_fd, h0, c0, wo_last, ws, "BiLSTM (ret_seq=false)");

    // Alignment, seed determinism, and finite-diff for Bidirectional<GRU> and Bidirectional<RNN>
    check_bi_rnn_or_gru_alignment_seeds_and_grads<ai::GRU>(130U, true, "BiGRU (ret_seq=true)");
    check_bi_rnn_or_gru_alignment_seeds_and_grads<ai::GRU>(135U, false, "BiGRU (ret_seq=false)");
    check_bi_rnn_or_gru_alignment_seeds_and_grads<ai::RNN>(140U, true, "BiRNN (ret_seq=true)");
    check_bi_rnn_or_gru_alignment_seeds_and_grads<ai::RNN>(145U, false, "BiRNN (ret_seq=false)");

    // Checkpoint round-trip + set_training propagation
    bi_lstm.set_training(false);
    AI_CHECK(!bi_lstm.forward_layer().is_training() && !bi_lstm.backward_layer().is_training());
    ai::Bidirectional<ai::LSTM> bi_loaded(D, H, 999U, true, true);
    ai::test::TempDirGuard tmp("bilstm_ckpt");
    const std::filesystem::path ckpt = tmp.file("bilstm.aicp");
    ai::io::save_checkpoint(ckpt, bi_lstm);
    ai::io::load_checkpoint(ckpt, bi_loaded);
    AI_CHECK(ai::test::tensors_approx_equal(bi_lstm.forward_layer().weight_ih().data,
                                            bi_loaded.forward_layer().weight_ih().data,
                                            0.0f,
                                            0.0f));
    AI_CHECK(ai::test::tensors_approx_equal(bi_lstm.backward_layer().bias_ih().data,
                                            bi_loaded.backward_layer().bias_ih().data,
                                            0.0f,
                                            0.0f));

    // NoGradGuard & backward-before-forward
    ai::Bidirectional<ai::RNN> bi_rnn(D, H, 150U, true, true);
    const ai::Tensor xg = make_random_tensor(ai::TensorShape({B, T, D}), 151U);
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(bi_rnn.backward(wo)); },
                                              "BiRNN backward before forward");
    {
        ai::NoGradGuard g;
        static_cast<void>(bi_rnn.forward(xg));
    }
    ai::test::expect_throws<std::logic_error>([&] { static_cast<void>(bi_rnn.backward(wo)); },
                                              "BiRNN backward after NoGradGuard");
}

}  // namespace

int main() {
    test_lstm_hidden_size_overflow();
    test_lstm_forget_bias_and_cell_equivalence();
    test_lstm_and_cell_finite_diff();
    test_bidirectional_alignment_seeds_and_grads();
    return 0;
}
