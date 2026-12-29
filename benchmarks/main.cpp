#include "ai/activations.hpp"
#include "ai/attention.hpp"
#include "ai/conv2d.hpp"
#include "ai/data.hpp"
#include "ai/embedding.hpp"
#include "ai/kv_cache.hpp"
#include "ai/linear.hpp"
#include "ai/losses.hpp"
#include "ai/mha.hpp"
#include "ai/normalization.hpp"
#include "ai/optimizers.hpp"
#include "ai/positional.hpp"
#include "ai/rnn.hpp"
#include "ai/sequential.hpp"
#include "ai/spatial.hpp"
#include "ai/tensor.hpp"
#include "ai/transformer.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kLabelWidth = 40;
constexpr int kDefaultRuns = 3;

double median_ms(std::vector<double> samples_ms) {
    std::sort(samples_ms.begin(), samples_ms.end());
    const std::size_t n = samples_ms.size();
    if (n == 0U) {
        return 0.0;
    }
    if (n % 2U == 1U) {
        return samples_ms[n / 2U];
    }
    return 0.5 * (samples_ms[n / 2U - 1U] + samples_ms[n / 2U]);
}

template <typename Fn>
double benchmark_median_ms(int warmup_iters, int timed_iters, Fn&& fn) {
    for (int i = 0; i < warmup_iters; ++i) {
        fn();
    }
    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(timed_iters));
    for (int i = 0; i < timed_iters; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        const std::chrono::duration<double, std::milli> elapsed = t1 - t0;
        samples_ms.push_back(elapsed.count());
    }
    return median_ms(samples_ms);
}

template <typename SetupFn, typename Fn>
double benchmark_median_ms_with_setup(int warmup_iters, int timed_iters, SetupFn&& setup, Fn&& fn) {
    for (int i = 0; i < warmup_iters; ++i) {
        setup();
        fn();
    }
    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(timed_iters));
    for (int i = 0; i < timed_iters; ++i) {
        setup();
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        const std::chrono::duration<double, std::milli> elapsed = t1 - t0;
        samples_ms.push_back(elapsed.count());
    }
    return median_ms(samples_ms);
}

enum class MetricKind : std::uint8_t { Flops, Rate };

struct BenchEntry {
    std::string label;
    MetricKind kind{MetricKind::Flops};
    double metric_value{0.0};
    std::string unit;
    std::vector<double> run_ms;
};

class BenchRecorder {
public:
    void record_throughput(const std::string& label, double med_ms, double flops) {
        record(label, MetricKind::Flops, flops, "GFLOPS/s", med_ms);
    }

    void record_rate(const std::string& label, double med_ms, double numer, const char* unit) {
        record(label, MetricKind::Rate, numer, unit, med_ms);
    }

    void print_summary(int runs) const {
        for (const BenchEntry& entry : entries_) {
            const double med = median_ms(entry.run_ms);
            const auto [min_it, max_it] =
                std::minmax_element(entry.run_ms.begin(), entry.run_ms.end());
            const double rate = (entry.kind == MetricKind::Flops)
                                    ? (entry.metric_value / (med * 1e-3)) * 1e-9
                                    : (entry.metric_value / (med * 1e-3));

            std::cout << std::left << std::setw(static_cast<int>(kLabelWidth)) << entry.label
                      << std::right << std::setw(10) << std::fixed << std::setprecision(4) << med
                      << " ms";
            if (runs > 1) {
                std::cout << " [" << std::fixed << std::setprecision(4) << *min_it << "-" << *max_it
                          << "]";
            }
            std::cout << " | " << std::setw(9) << std::fixed << std::setprecision(2) << rate << ' '
                      << entry.unit << '\n';
        }

        print_conv_speedup("(32,64->128,16)");
        print_conv_speedup("(16,64->16,56)");
        print_kv_cache_speedup();
    }

private:
    void record(const std::string& label,
                MetricKind kind,
                double metric_value,
                const char* unit,
                double med_ms) {
        const auto it = index_by_label_.find(label);
        if (it == index_by_label_.end()) {
            index_by_label_.emplace(label, entries_.size());
            entries_.push_back(BenchEntry{
                .label = label,
                .kind = kind,
                .metric_value = metric_value,
                .unit = unit,
                .run_ms = {med_ms},
            });
            return;
        }
        entries_[it->second].run_ms.push_back(med_ms);
    }

    [[nodiscard]] std::optional<double> median_for(const std::string& label) const {
        const auto it = index_by_label_.find(label);
        if (it == index_by_label_.end()) {
            return std::nullopt;
        }
        return median_ms(entries_[it->second].run_ms);
    }

    void print_conv_speedup(const std::string& tag) const {
        const auto fast_fwd = median_for("Conv2D 1x1 fast fwd " + tag);
        const auto fast_bwd = median_for("Conv2D 1x1 fast bwd " + tag);
        const auto im2col_fwd = median_for("Conv2D 1x1 im2col fwd " + tag);
        const auto im2col_bwd = median_for("Conv2D 1x1 im2col bwd " + tag);
        if (!fast_fwd || !fast_bwd || !im2col_fwd || !im2col_bwd) {
            return;
        }
        std::cout << "Conv2D 1x1 fast-path speedup " << tag << ": fwd=" << std::fixed
                  << std::setprecision(2) << (*im2col_fwd / *fast_fwd)
                  << "x, bwd=" << (*im2col_bwd / *fast_bwd) << "x\n";
    }

    void print_kv_cache_speedup() const {
        const auto full_ms = median_for("Decode 4xBlk full-prefix (P=64,G=128)");
        const auto kv_ms = median_for("Decode 4xBlk KVCache (P=64,G=128)");
        if (!full_ms || !kv_ms || *kv_ms <= 0.0) {
            return;
        }
        std::cout << "KVCache decode speedup (4xBlk excl. emb/head/sampler, P=64 prefill + 127 "
                     "decode = 128 tok): "
                  << std::fixed << std::setprecision(2) << (*full_ms / *kv_ms) << "x\n";
    }

    std::vector<BenchEntry> entries_;
    std::unordered_map<std::string, std::size_t> index_by_label_;
};

int parse_runs_arg(std::string_view text) {
    if (text.empty()) {
        throw std::invalid_argument("--runs requires a positive integer value");
    }
    const std::string buf(text);
    char* end = nullptr;
    errno = 0;
    const long val = std::strtol(buf.c_str(), &end, 10);
    if (errno != 0 || end != buf.c_str() + buf.size() || val < 1L ||
        val > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Invalid --runs value '" + buf + "' (expected integer >= 1)");
    }
    return static_cast<int>(val);
}

struct CliOptions {
    int runs{kDefaultRuns};
    bool show_help{false};
};

CliOptions parse_cli(int argc, char* argv[]) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return opts;
        }
        if (arg == "--runs") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --runs");
            }
            opts.runs = parse_runs_arg(argv[++i]);
        } else {
            throw std::invalid_argument("Unknown argument: " + std::string(arg));
        }
    }
    return opts;
}

void print_usage(std::string_view program_name) {
    std::cout << "Usage: " << program_name << " [--runs <N>] [-h|--help]\n"
              << "  --runs <N>   Number of full benchmark sweeps for median reporting "
                 "(default: "
              << kDefaultRuns << ", must be >= 1)\n";
}

ai::Tensor make_random_tensor(const ai::TensorShape& shape, std::uint32_t seed) {
    ai::Tensor t(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float* ptr = t.data();
    for (std::size_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dist(rng);
    }
    return t;
}

ai::IntTensor make_random_labels(std::size_t count, std::int32_t num_classes, std::uint32_t seed) {
    ai::IntTensor t(ai::TensorShape({count}));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::int32_t> dist(0, num_classes - 1);
    std::int32_t* ptr = t.data();
    for (std::size_t i = 0; i < count; ++i) {
        ptr[i] = dist(rng);
    }
    return t;
}

double touch_tensor(const ai::Tensor& t) noexcept {
    if (t.empty()) {
        return 0.0;
    }
    const float* data = t.data();
    return static_cast<double>(data[0]) + static_cast<double>(data[t.numel() - 1]);
}

ai::IntTensor make_padding_mask(std::size_t batch, std::size_t seq_len, std::uint32_t seed) {
    ai::IntTensor mask(ai::TensorShape({batch, seq_len}), 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> len_dist(seq_len / 2, seq_len);
    std::int32_t* ptr = mask.data();
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t valid_len = len_dist(rng);
        for (std::size_t t = valid_len; t < seq_len; ++t) {
            ptr[b * seq_len + t] = 1;
        }
    }
    return mask;
}

double bench_embedding(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kVocab = 10000;
    constexpr std::size_t kDim = 128;
    constexpr std::size_t kBatch = 64;
    constexpr std::size_t kSeq = 32;
    constexpr std::int32_t kPadId = 0;

    ai::Embedding emb(
        static_cast<Eigen::Index>(kVocab), static_cast<Eigen::Index>(kDim), 801U, kPadId);
    ai::IntTensor ids(ai::TensorShape({kBatch, kSeq}), kPadId);
    std::mt19937 rng(802U);
    std::uniform_int_distribution<std::size_t> len_dist(kSeq / 2, kSeq);
    std::uniform_int_distribution<std::int32_t> tok_dist(1, static_cast<std::int32_t>(kVocab) - 1);
    std::int32_t* id_ptr = ids.data();
    for (std::size_t b = 0; b < kBatch; ++b) {
        const std::size_t valid_len = len_dist(rng);
        for (std::size_t t = 0; t < valid_len; ++t) {
            id_ptr[b * kSeq + t] = tok_dist(rng);
        }
    }
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({kBatch, kSeq, kDim}), 803U);

    // Warm forward cache once before timing backward.
    static_cast<void>(emb.forward(ids));

    const double total_mtok = static_cast<double>(kBatch * kSeq) * 1e-6;
    const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
        const ai::Tensor y = emb.forward(ids);
        sink += touch_tensor(y);
    });
    recorder.record_rate("Emb fwd (64x32, V=10k, D=128)", fwd_ms, total_mtok, "Mtok/s");

    const double bwd_ms = benchmark_median_ms(10, 40, [&]() {
        emb.zero_grad();
        emb.backward(dy);
        sink += touch_tensor(emb.weight().grad);
    });
    recorder.record_rate("Emb bwd (64x32, V=10k, D=128)", bwd_ms, total_mtok, "Mtok/s");
    return sink;
}

double bench_recurrent(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kBatch = 32;
    constexpr std::size_t kSeq = 32;
    constexpr std::size_t kIn = 64;
    constexpr std::size_t kHidden = 128;

    const ai::Tensor x = make_random_tensor(ai::TensorShape({kBatch, kSeq, kIn}), 901U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({kBatch, kSeq, kHidden}), 902U);
    const double gate_base_flops = 2.0 * static_cast<double>(kBatch) * static_cast<double>(kSeq) *
                                   static_cast<double>(kHidden) *
                                   static_cast<double>(kIn + kHidden);

    {
        ai::GRU gru(
            static_cast<Eigen::Index>(kIn), static_cast<Eigen::Index>(kHidden), 911U, true, true);
        static_cast<void>(gru.forward_seq(x));

        const double fwd_ms = benchmark_median_ms(3, 10, [&]() {
            const ai::RNNOutput out = gru.forward_seq(x);
            sink += touch_tensor(out.output) + touch_tensor(out.h_n);
        });
        recorder.record_throughput("GRU fwd_seq (32,32,64->128)", fwd_ms, 3.0 * gate_base_flops);

        const double bwd_ms = benchmark_median_ms(3, 10, [&]() {
            gru.zero_grad();
            const ai::Tensor dx = gru.backward(dy);
            sink += touch_tensor(dx);
        });
        recorder.record_throughput("GRU bwd (32,32,64->128)", bwd_ms, 6.0 * gate_base_flops);
    }

    {
        ai::LSTM lstm(
            static_cast<Eigen::Index>(kIn), static_cast<Eigen::Index>(kHidden), 921U, true, true);
        static_cast<void>(lstm.forward_seq(x));

        const double fwd_ms = benchmark_median_ms(3, 10, [&]() {
            const ai::LSTMOutput out = lstm.forward_seq(x);
            sink +=
                touch_tensor(out.output) + touch_tensor(out.state.h) + touch_tensor(out.state.c);
        });
        recorder.record_throughput("LSTM fwd_seq (32,32,64->128)", fwd_ms, 4.0 * gate_base_flops);

        const double bwd_ms = benchmark_median_ms(3, 10, [&]() {
            lstm.zero_grad();
            const ai::Tensor dx = lstm.backward(dy);
            sink += touch_tensor(dx);
        });
        recorder.record_throughput("LSTM bwd (32,32,64->128)", bwd_ms, 8.0 * gate_base_flops);
    }

    return sink;
}

double bench_attention(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kBatch = 64;
    constexpr std::size_t kSrcLen = 32;
    constexpr std::size_t kDim = 128;
    constexpr std::size_t kAttn = 128;

    const ai::Tensor query = make_random_tensor(ai::TensorShape({kBatch, kDim}), 1001U);
    const ai::Tensor keys = make_random_tensor(ai::TensorShape({kBatch, kSrcLen, kDim}), 1002U);
    const ai::Tensor values = make_random_tensor(ai::TensorShape({kBatch, kSrcLen, kDim}), 1003U);
    const ai::Tensor d_context = make_random_tensor(ai::TensorShape({kBatch, kDim}), 1004U);
    const std::optional<ai::IntTensor> pad_mask = make_padding_mask(kBatch, kSrcLen, 1005U);

    const double b = static_cast<double>(kBatch);
    const double t = static_cast<double>(kSrcLen);
    const double d = static_cast<double>(kDim);
    const double a = static_cast<double>(kAttn);

    {
        ai::BahdanauAttention attn(static_cast<Eigen::Index>(kDim),
                                   static_cast<Eigen::Index>(kDim),
                                   static_cast<Eigen::Index>(kAttn),
                                   1011U);
        static_cast<void>(attn.forward(query, keys, values, pad_mask));

        const double fwd_flops = 2.0 * b * (d * a + t * d * a + t * a + t * d);
        const double fwd_ms = benchmark_median_ms(5, 20, [&]() {
            const ai::AttentionOutput out = attn.forward(query, keys, values, pad_mask);
            sink += touch_tensor(out.context) + touch_tensor(out.weights);
        });
        recorder.record_throughput("Bahdanau fwd mask (64,32,128)", fwd_ms, fwd_flops);

        const double bwd_ms = benchmark_median_ms(5, 20, [&]() {
            attn.zero_grad();
            const ai::AttentionBackward grads = attn.backward(d_context);
            sink += touch_tensor(grads.grad_query) + touch_tensor(grads.grad_keys) +
                    touch_tensor(grads.grad_values);
        });
        recorder.record_throughput("Bahdanau bwd mask (64,32,128)", bwd_ms, 2.0 * fwd_flops);
    }

    {
        ai::LuongAttention attn(static_cast<Eigen::Index>(kDim),
                                static_cast<Eigen::Index>(kDim),
                                ai::LuongScore::Dot,
                                1021U);
        static_cast<void>(attn.forward(query, keys, values, pad_mask));

        const double fwd_flops = 2.0 * b * (2.0 * t * d);
        const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
            const ai::AttentionOutput out = attn.forward(query, keys, values, pad_mask);
            sink += touch_tensor(out.context) + touch_tensor(out.weights);
        });
        recorder.record_throughput("LuongDot fwd mask (64,32,128)", fwd_ms, fwd_flops);

        const double bwd_ms = benchmark_median_ms(10, 40, [&]() {
            attn.zero_grad();
            const ai::AttentionBackward grads = attn.backward(d_context);
            sink += touch_tensor(grads.grad_query) + touch_tensor(grads.grad_keys) +
                    touch_tensor(grads.grad_values);
        });
        recorder.record_throughput("LuongDot bwd mask (64,32,128)", bwd_ms, 2.0 * fwd_flops);
    }

    {
        ai::LuongAttention attn(static_cast<Eigen::Index>(kDim),
                                static_cast<Eigen::Index>(kDim),
                                ai::LuongScore::General,
                                1031U);
        static_cast<void>(attn.forward(query, keys, values, pad_mask));

        const double fwd_flops = 2.0 * b * (d * d + 2.0 * t * d);
        const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
            const ai::AttentionOutput out = attn.forward(query, keys, values, pad_mask);
            sink += touch_tensor(out.context) + touch_tensor(out.weights);
        });
        recorder.record_throughput("LuongGen fwd mask (64,32,128)", fwd_ms, fwd_flops);

        const double bwd_ms = benchmark_median_ms(10, 40, [&]() {
            attn.zero_grad();
            const ai::AttentionBackward grads = attn.backward(d_context);
            sink += touch_tensor(grads.grad_query) + touch_tensor(grads.grad_keys) +
                    touch_tensor(grads.grad_values);
        });
        recorder.record_throughput("LuongGen bwd mask (64,32,128)", bwd_ms, 2.0 * fwd_flops);
    }

    return sink;
}

double bench_linear(BenchRecorder& recorder,
                    std::size_t batch,
                    std::size_t in_dim,
                    std::size_t out_dim) {
    double sink = 0.0;
    ai::Linear layer(static_cast<Eigen::Index>(in_dim),
                     static_cast<Eigen::Index>(out_dim),
                     ai::InitStrategy::He,
                     101U,
                     true);
    const ai::Tensor x = make_random_tensor(ai::TensorShape({batch, in_dim}), 102U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({batch, out_dim}), 103U);

    // Warm forward cache once before timing backward.
    static_cast<void>(layer.forward(x));

    const double fwd_flops = 2.0 * static_cast<double>(batch) * static_cast<double>(in_dim) *
                                 static_cast<double>(out_dim) +
                             static_cast<double>(batch) * static_cast<double>(out_dim);
    const double bwd_flops = 4.0 * static_cast<double>(batch) * static_cast<double>(in_dim) *
                                 static_cast<double>(out_dim) +
                             static_cast<double>(batch) * static_cast<double>(out_dim);

    const std::string shape_tag = "(" + std::to_string(batch) + "," + std::to_string(in_dim) +
                                  ")->(" + std::to_string(batch) + "," + std::to_string(out_dim) +
                                  ")";

    const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
        const ai::Tensor y = layer.forward(x);
        sink += touch_tensor(y);
    });
    recorder.record_throughput("Linear fwd " + shape_tag, fwd_ms, fwd_flops);

    const double bwd_ms = benchmark_median_ms(10, 40, [&]() {
        layer.zero_grad();
        const ai::Tensor dx = layer.backward(dy);
        sink += touch_tensor(dx);
    });
    recorder.record_throughput("Linear bwd " + shape_tag, bwd_ms, bwd_flops);
    return sink;
}

double bench_batched_matmul_3d(
    BenchRecorder& recorder, std::size_t b, std::size_t m, std::size_t k, std::size_t n) {
    double sink = 0.0;
    const ai::Tensor lhs = make_random_tensor(ai::TensorShape({b, m, k}), 201U);
    const ai::Tensor rhs = make_random_tensor(ai::TensorShape({b, k, n}), 202U);
    const double flops = 2.0 * static_cast<double>(b) * static_cast<double>(m) *
                         static_cast<double>(k) * static_cast<double>(n);
    const std::string label = "batched_matmul 3D (" + std::to_string(b) + "," + std::to_string(m) +
                              "," + std::to_string(k) + ")x(" + std::to_string(n) + ")";
    const double ms = benchmark_median_ms(10, 40, [&]() {
        const ai::Tensor out = ai::batched_matmul(lhs, rhs);
        sink += touch_tensor(out);
    });
    recorder.record_throughput(label, ms, flops);
    return sink;
}

double bench_batched_matmul_4d(BenchRecorder& recorder,
                               std::size_t b,
                               std::size_t h,
                               std::size_t m,
                               std::size_t k,
                               std::size_t n) {
    double sink = 0.0;
    const ai::Tensor lhs = make_random_tensor(ai::TensorShape({b, h, m, k}), 301U);
    const ai::Tensor rhs = make_random_tensor(ai::TensorShape({b, h, k, n}), 302U);
    const double flops = 2.0 * static_cast<double>(b) * static_cast<double>(h) *
                         static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
    const std::string label = "batched_matmul 4D (" + std::to_string(b) + "," + std::to_string(h) +
                              "," + std::to_string(m) + "," + std::to_string(k) + ")";
    const double ms = benchmark_median_ms(10, 40, [&]() {
        const ai::Tensor out = ai::batched_matmul(lhs, rhs);
        sink += touch_tensor(out);
    });
    recorder.record_throughput(label, ms, flops);
    return sink;
}

double bench_mlp_epoch(BenchRecorder& recorder) {
    constexpr std::size_t kSamples = 4096;
    constexpr std::size_t kIn = 784;
    constexpr std::size_t kHidden1 = 256;
    constexpr std::size_t kHidden2 = 128;
    constexpr std::size_t kClasses = 10;
    constexpr Eigen::Index kBatch = 64;

    const ai::Tensor inputs = make_random_tensor(ai::TensorShape({kSamples, kIn}), 401U);
    const ai::IntTensor targets =
        make_random_labels(kSamples, static_cast<std::int32_t>(kClasses), 402U);
    const ai::TensorDataset dataset(inputs, targets);
    ai::DataLoader loader(dataset, kBatch, true, 403U, false);

    ai::Sequential model;
    model.add<ai::Linear>(static_cast<Eigen::Index>(kIn),
                          static_cast<Eigen::Index>(kHidden1),
                          ai::InitStrategy::He,
                          411U,
                          true);
    model.add<ai::ReLU>();
    model.add<ai::Linear>(static_cast<Eigen::Index>(kHidden1),
                          static_cast<Eigen::Index>(kHidden2),
                          ai::InitStrategy::He,
                          412U,
                          true);
    model.add<ai::ReLU>();
    model.add<ai::Linear>(static_cast<Eigen::Index>(kHidden2),
                          static_cast<Eigen::Index>(kClasses),
                          ai::InitStrategy::Xavier,
                          413U,
                          true);

    ai::AdamW optimizer(model.parameters(), 1e-3f, 0.9f, 0.999f, 1e-8f, 1e-2f);
    ai::CrossEntropyLoss loss_fn(ai::Reduction::Mean);
    ai::Batch batch;
    double sink = 0.0;

    const double epoch_ms = benchmark_median_ms(1, 5, [&]() {
        loader.reset();
        double epoch_loss = 0.0;
        while (loader.has_next()) {
            loader.next(batch);
            model.zero_grad();
            const ai::Tensor logits = model.forward(batch.inputs);
            epoch_loss += static_cast<double>(loss_fn.forward(logits, batch.targets));
            static_cast<void>(model.backward(loss_fn.backward()));
            optimizer.step();
        }
        sink += epoch_loss;
    });

    recorder.record_rate("MLP epoch (N=4096, B=64, AdamW)", epoch_ms, 1.0, "epochs/s");
    return sink;
}

double bench_conv2d_1x1_vs_im2col(BenchRecorder& recorder,
                                  std::size_t batch,
                                  std::size_t c_in,
                                  std::size_t c_out,
                                  std::size_t h,
                                  std::size_t w,
                                  int warmup,
                                  int iters,
                                  std::uint32_t base_seed) {
    double sink = 0.0;
    ai::Conv2D conv_fast(static_cast<Eigen::Index>(c_in),
                         static_cast<Eigen::Index>(c_out),
                         ai::Size2D(1),
                         ai::InitStrategy::He,
                         base_seed,
                         ai::Conv2DOptions{.use_bias = true});
    const ai::Tensor x = make_random_tensor(ai::TensorShape({batch, c_in, h, w}), base_seed + 1U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({batch, c_out, h, w}), base_seed + 2U);
    static_cast<void>(conv_fast.forward(x));

    const double macs = static_cast<double>(batch) * static_cast<double>(c_out) *
                        static_cast<double>(h) * static_cast<double>(w) * static_cast<double>(c_in);
    const double bias_ops = static_cast<double>(batch) * static_cast<double>(c_out) *
                            static_cast<double>(h) * static_cast<double>(w);
    const std::string tag = "(" + std::to_string(batch) + "," + std::to_string(c_in) + "->" +
                            std::to_string(c_out) + "," + std::to_string(h) + ")";

    // Measure pure forward compute under NoGradGuard to match conv2d_forward_im2col
    // (which does not copy x into cached_input_).
    const double fast_fwd_ms = benchmark_median_ms(warmup, iters, [&]() {
        ai::NoGradGuard guard;
        const ai::Tensor y = conv_fast.forward(x);
        sink += touch_tensor(y);
    });
    recorder.record_throughput("Conv2D 1x1 fast fwd " + tag, fast_fwd_ms, 2.0 * macs + bias_ops);

    const double fast_bwd_ms = benchmark_median_ms(warmup, iters, [&]() {
        conv_fast.zero_grad();
        const ai::Tensor dx = conv_fast.backward(dy);
        sink += touch_tensor(dx);
    });
    recorder.record_throughput("Conv2D 1x1 fast bwd " + tag, fast_bwd_ms, 4.0 * macs + bias_ops);

    ai::Tensor workspace;
    ai::detail::Conv2DBackwardWorkspace grad_workspace;
    ai::Tensor dw(conv_fast.weight().shape(), 0.0f);
    ai::Tensor db(conv_fast.bias().shape(), 0.0f);
    const ai::Tensor* b_ptr = &conv_fast.bias().data;
    ai::Tensor* db_ptr = &db;

    const double im2col_fwd_ms = benchmark_median_ms(warmup, iters, [&]() {
        const ai::Tensor y = ai::detail::conv2d_forward_im2col(x,
                                                               conv_fast.weight().data,
                                                               b_ptr,
                                                               ai::Size2D(1),
                                                               ai::Size2D(0),
                                                               ai::Size2D(1),
                                                               workspace);
        sink += touch_tensor(y);
    });
    recorder.record_throughput(
        "Conv2D 1x1 im2col fwd " + tag, im2col_fwd_ms, 2.0 * macs + bias_ops);

    const double im2col_bwd_ms = benchmark_median_ms(warmup, iters, [&]() {
        dw.fill(0.0f);
        db.fill(0.0f);
        const ai::Tensor dx = ai::detail::conv2d_backward_im2col(dy,
                                                                 x,
                                                                 conv_fast.weight().data,
                                                                 dw,
                                                                 db_ptr,
                                                                 ai::Size2D(1),
                                                                 ai::Size2D(0),
                                                                 ai::Size2D(1),
                                                                 workspace,
                                                                 &grad_workspace);
        sink += touch_tensor(dx);
    });
    recorder.record_throughput(
        "Conv2D 1x1 im2col bwd " + tag, im2col_bwd_ms, 4.0 * macs + bias_ops);

    return sink;
}

double bench_conv2d(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kBatch = 32;
    constexpr std::size_t kH = 16;
    constexpr std::size_t kW = 16;

    // 3x3 padded convolution (im2col path).
    {
        constexpr std::size_t kCin = 32;
        constexpr std::size_t kCout = 64;
        ai::Conv2D conv(static_cast<Eigen::Index>(kCin),
                        static_cast<Eigen::Index>(kCout),
                        ai::Size2D(3),
                        ai::InitStrategy::He,
                        501U,
                        ai::Conv2DOptions{.padding = ai::Size2D(1), .use_bias = true});
        const ai::Tensor x = make_random_tensor(ai::TensorShape({kBatch, kCin, kH, kW}), 502U);
        const ai::Tensor dy = make_random_tensor(ai::TensorShape({kBatch, kCout, kH, kW}), 503U);
        static_cast<void>(conv.forward(x));

        const double macs = static_cast<double>(kBatch) * static_cast<double>(kCout) *
                            static_cast<double>(kH) * static_cast<double>(kW) *
                            static_cast<double>(kCin) * 9.0;
        const double bias_ops = static_cast<double>(kBatch) * static_cast<double>(kCout) *
                                static_cast<double>(kH) * static_cast<double>(kW);

        const double fwd_ms = benchmark_median_ms(5, 20, [&]() {
            const ai::Tensor y = conv.forward(x);
            sink += touch_tensor(y);
        });
        recorder.record_throughput(
            "Conv2D 3x3 im2col fwd (32,32->64,16)", fwd_ms, 2.0 * macs + bias_ops);

        const double bwd_ms = benchmark_median_ms(5, 20, [&]() {
            conv.zero_grad();
            const ai::Tensor dx = conv.backward(dy);
            sink += touch_tensor(dx);
        });
        recorder.record_throughput(
            "Conv2D 3x3 im2col bwd (32,32->64,16)", bwd_ms, 4.0 * macs + bias_ops);
    }

    // Existing 1x1 direct-GEMM fast-path vs explicit im2col case (traceability).
    sink += bench_conv2d_1x1_vs_im2col(recorder, kBatch, 64, 128, kH, kW, 10, 40, 601U);

    // High-spatial-resolution ResNet-style channel reduction (S=56x56) where im2col penalizes.
    sink += bench_conv2d_1x1_vs_im2col(recorder, 16, 64, 16, 56, 56, 5, 20, 701U);
    return sink;
}

double bench_mha_shape(BenchRecorder& recorder,
                       std::size_t batch,
                       std::size_t seq_len,
                       std::size_t dim,
                       std::size_t heads,
                       bool include_nograd,
                       std::uint32_t seed_base) {
    double sink = 0.0;
    const std::size_t head_dim = dim / heads;
    const ai::Tensor x = make_random_tensor(ai::TensorShape({batch, seq_len, dim}), seed_base);
    const ai::Tensor dy =
        make_random_tensor(ai::TensorShape({batch, seq_len, dim}), seed_base + 1U);

    const double b = static_cast<double>(batch);
    const double t = static_cast<double>(seq_len);
    const double d = static_cast<double>(dim);
    const double h = static_cast<double>(heads);
    const double dk = static_cast<double>(head_dim);
    const std::string shape_suffix =
        "(" + std::to_string(batch) + "," + std::to_string(seq_len) + "," + std::to_string(dim);

    for (std::size_t kv_heads : {heads, std::size_t{2}}) {
        const double h_kv = static_cast<double>(kv_heads);
        ai::MultiHeadAttention mha(ai::MultiHeadAttentionConfig{
            .embed_dim = static_cast<Eigen::Index>(dim),
            .n_heads = static_cast<Eigen::Index>(heads),
            .n_kv_heads = static_cast<Eigen::Index>(kv_heads),
            .is_causal = true,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(seq_len),
            .seed = seed_base + 10U + static_cast<std::uint32_t>(kv_heads),
        });
        static_cast<void>(mha.forward(x));

        const double qkv_dim = (h + 2.0 * h_kv) * dk;
        const double proj_flops = 2.0 * b * t * d * (qkv_dim + d);
        // Causal attention evaluates roughly half of the (T x T) score and context pairs.
        const double attn_flops = 2.0 * b * h * t * t * dk;
        const double fwd_flops = proj_flops + attn_flops;
        const std::string tag =
            (kv_heads == heads)
                ? ("MHA causal RoPE " + shape_suffix + ",H=" + std::to_string(heads) + ")")
                : ("GQA causal RoPE " + shape_suffix + ",H=" + std::to_string(heads) + "/" +
                   std::to_string(kv_heads) + ")");

        const double fwd_ms = benchmark_median_ms(5, 20, [&]() {
            const ai::Tensor y = mha.forward(x);
            sink += touch_tensor(y);
        });
        recorder.record_throughput(tag + " fwd", fwd_ms, fwd_flops);

        const double bwd_ms = benchmark_median_ms_with_setup(
            5,
            20,
            [&]() { mha.zero_grad(); },
            [&]() {
                const ai::Tensor dx = mha.backward(dy);
                sink += touch_tensor(dx);
            });
        recorder.record_throughput(tag + " bwd", bwd_ms, 2.0 * fwd_flops);

        if (include_nograd) {
            const std::string ng_tag =
                (kv_heads == heads)
                    ? ("MHA prefill NoGrad " + shape_suffix + ",H=" + std::to_string(heads) + ")")
                    : ("GQA prefill NoGrad " + shape_suffix + ",H=" + std::to_string(heads) + "/" +
                       std::to_string(kv_heads) + ")");
            const double ng_ms = benchmark_median_ms(5, 20, [&]() {
                ai::NoGradGuard guard;
                const ai::Tensor y = mha.forward(x);
                sink += touch_tensor(y);
            });
            recorder.record_throughput(ng_tag, ng_ms, fwd_flops);
        }
    }

    return sink;
}

double bench_mha(BenchRecorder& recorder) {
    double sink = 0.0;
    // Existing Phase 4 shape (traceability; zero_grad moved outside backward timing).
    sink += bench_mha_shape(recorder, 8, 64, 256, 8, false, 1101U);
    // Long-sequence shape with NoGradGuard prefill comparison.
    sink += bench_mha_shape(recorder, 2, 256, 256, 8, true, 1301U);
    return sink;
}

double bench_sdpa_long_and_inference(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kBatch = 2;
    constexpr std::size_t kHeads = 8;
    constexpr std::size_t kKvHeads = 2;
    constexpr std::size_t kSeq = 256;
    constexpr std::size_t kMaxCacheLen = 512;
    constexpr std::size_t kHeadDim = 32;

    const double b = static_cast<double>(kBatch);
    const double h = static_cast<double>(kHeads);
    const double t = static_cast<double>(kSeq);
    const double dk = static_cast<double>(kHeadDim);

    ai::ScaledDotProductAttention sdpa(0.0f, 1401U);

    // Long-sequence causal SDPA prefill (grad-enabled fwd/bwd + NoGradGuard fused online path).
    {
        const ai::Tensor q =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, kSeq, kHeadDim}), 1411U);
        const ai::Tensor k =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, kSeq, kHeadDim}), 1412U);
        const ai::Tensor v =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, kSeq, kHeadDim}), 1413U);
        const ai::Tensor dy =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, kSeq, kHeadDim}), 1414U);

        // Causal attention evaluates roughly half of the (T x T) score and context pairs.
        const double causal_flops = 2.0 * b * h * t * t * dk;
        static_cast<void>(sdpa.forward(q, k, v, true, std::nullopt, 0U, false));

        const double fwd_ms = benchmark_median_ms(5, 20, [&]() {
            const ai::SDPAOutput out = sdpa.forward(q, k, v, true, std::nullopt, 0U, false);
            sink += touch_tensor(out.output);
        });
        recorder.record_throughput("SDPA causal fwd (2,8,256,32)", fwd_ms, causal_flops);

        const double bwd_ms = benchmark_median_ms(5, 20, [&]() {
            const ai::SDPABackward grads = sdpa.backward(dy);
            sink += touch_tensor(grads.grad_query) + touch_tensor(grads.grad_key) +
                    touch_tensor(grads.grad_value);
        });
        recorder.record_throughput("SDPA causal bwd (2,8,256,32)", bwd_ms, 2.0 * causal_flops);

        const double ng_ms = benchmark_median_ms(5, 20, [&]() {
            ai::NoGradGuard guard;
            const ai::SDPAOutput out = sdpa.forward(q, k, v, true, std::nullopt, 0U, false);
            sink += touch_tensor(out.output);
        });
        recorder.record_throughput("SDPA prefill NoGrad (2,8,256,32)", ng_ms, causal_flops);
    }

    // Autoregressive decode under NoGradGuard: T_q=1 against T_k=256 (contiguous vs H3 strided).
    {
        const ai::Tensor q_dec =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, 1U, kHeadDim}), 1421U);
        // Full causal window is visible at query_position_offset = T_k - 1.
        const double decode_flops = 4.0 * b * h * t * dk;

        for (std::size_t kv_heads : {kHeads, kKvHeads}) {
            const ai::Tensor k_buf =
                make_random_tensor(ai::TensorShape({kBatch, kv_heads, kMaxCacheLen, kHeadDim}),
                                   1430U + static_cast<std::uint32_t>(kv_heads));
            const ai::Tensor v_buf =
                make_random_tensor(ai::TensorShape({kBatch, kv_heads, kMaxCacheLen, kHeadDim}),
                                   1440U + static_cast<std::uint32_t>(kv_heads));
            const ai::Tensor k_strided = k_buf.slice(2U, 0U, kSeq);
            const ai::Tensor v_strided = v_buf.slice(2U, 0U, kSeq);
            if (k_strided.is_contiguous() || v_strided.is_contiguous()) {
                throw std::logic_error("Expected non-contiguous H3 KVCache-style slice view");
            }
            const ai::Tensor k_contig = k_strided.contiguous();
            const ai::Tensor v_contig = v_strided.contiguous();

            const std::string tag_c = (kv_heads == kHeads) ? "SDPA dec contig NoGrad (2,8,1->256)"
                                                           : "SDPA dec GQA contig (2,8/2,1->256)";
            const std::string tag_s = (kv_heads == kHeads) ? "SDPA dec strided NoGrad (2,8,1->256)"
                                                           : "SDPA dec GQA strided (2,8/2,1->256)";

            const double contig_ms = benchmark_median_ms(10, 40, [&]() {
                ai::NoGradGuard guard;
                const ai::SDPAOutput out =
                    sdpa.forward(q_dec, k_contig, v_contig, true, std::nullopt, kSeq - 1U, false);
                sink += touch_tensor(out.output);
            });
            recorder.record_throughput(tag_c, contig_ms, decode_flops);

            const double strided_ms = benchmark_median_ms(10, 40, [&]() {
                ai::NoGradGuard guard;
                const ai::SDPAOutput out =
                    sdpa.forward(q_dec, k_strided, v_strided, true, std::nullopt, kSeq - 1U, false);
                sink += touch_tensor(out.output);
            });
            recorder.record_throughput(tag_s, strided_ms, decode_flops);
        }
    }

    return sink;
}

double bench_phase4_primitives(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kBatch = 8;
    constexpr std::size_t kSeq = 64;
    constexpr std::size_t kDim = 256;
    constexpr std::size_t kHeads = 8;
    constexpr std::size_t kHeadDim = kDim / kHeads;
    constexpr std::size_t kFfnDim = 688;

    const ai::Tensor x = make_random_tensor(ai::TensorShape({kBatch, kSeq, kDim}), 1501U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({kBatch, kSeq, kDim}), 1502U);
    const double total_mtok = static_cast<double>(kBatch * kSeq) * 1e-6;

    // LayerNorm (8, 64, 256).
    {
        ai::LayerNorm ln(static_cast<Eigen::Index>(kDim));
        static_cast<void>(ln.forward(x));

        const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
            const ai::Tensor y = ln.forward(x);
            sink += touch_tensor(y);
        });
        recorder.record_rate("LayerNorm (8,64,256) fwd", fwd_ms, total_mtok, "Mtok/s");

        const double bwd_ms = benchmark_median_ms_with_setup(
            10,
            40,
            [&]() { ln.zero_grad(); },
            [&]() {
                const ai::Tensor dx = ln.backward(dy);
                sink += touch_tensor(dx);
            });
        recorder.record_rate("LayerNorm (8,64,256) bwd", bwd_ms, total_mtok, "Mtok/s");
    }

    // RMSNorm (8, 64, 256).
    {
        ai::RMSNorm rms(static_cast<Eigen::Index>(kDim));
        static_cast<void>(rms.forward(x));

        const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
            const ai::Tensor y = rms.forward(x);
            sink += touch_tensor(y);
        });
        recorder.record_rate("RMSNorm (8,64,256) fwd", fwd_ms, total_mtok, "Mtok/s");

        const double bwd_ms = benchmark_median_ms_with_setup(
            10,
            40,
            [&]() { rms.zero_grad(); },
            [&]() {
                const ai::Tensor dx = rms.backward(dy);
                sink += touch_tensor(dx);
            });
        recorder.record_rate("RMSNorm (8,64,256) bwd", bwd_ms, total_mtok, "Mtok/s");
    }

    // RoPE (8, 8, 64, 32) — stateless, same element count as (8, 64, 256).
    {
        const ai::Tensor q =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, kSeq, kHeadDim}), 1511U);
        const ai::Tensor dq =
            make_random_tensor(ai::TensorShape({kBatch, kHeads, kSeq, kHeadDim}), 1512U);
        const ai::RotaryPositionalEmbedding rope(static_cast<Eigen::Index>(kHeadDim),
                                                 static_cast<Eigen::Index>(kSeq));

        const double fwd_ms = benchmark_median_ms(10, 40, [&]() {
            const ai::Tensor y = rope.forward(q, 0U);
            sink += touch_tensor(y);
        });
        recorder.record_rate("RoPE (8,8,64,32) fwd", fwd_ms, total_mtok, "Mtok/s");

        const double bwd_ms = benchmark_median_ms(10, 40, [&]() {
            const ai::Tensor dx = rope.backward(dq, 0U);
            sink += touch_tensor(dx);
        });
        recorder.record_rate("RoPE (8,8,64,32) bwd", bwd_ms, total_mtok, "Mtok/s");
    }

    // SwiGLU (8, 64, 256 -> 688).
    {
        ai::SwiGLU swiglu(static_cast<Eigen::Index>(kDim),
                          static_cast<Eigen::Index>(kFfnDim),
                          1521U,
                          0.0f,
                          false);
        static_cast<void>(swiglu.forward(x));

        // Three linear projections (fc_gate, fc_up, fc_down): 6 * B * T * D * d_ff FLOPs fwd.
        const double fwd_flops = 6.0 * static_cast<double>(kBatch) * static_cast<double>(kSeq) *
                                 static_cast<double>(kDim) * static_cast<double>(kFfnDim);
        const double fwd_ms = benchmark_median_ms(5, 20, [&]() {
            const ai::Tensor y = swiglu.forward(x);
            sink += touch_tensor(y);
        });
        recorder.record_throughput("SwiGLU (8,64,256->688) fwd", fwd_ms, fwd_flops);

        const double bwd_ms = benchmark_median_ms_with_setup(
            5,
            20,
            [&]() { swiglu.zero_grad(); },
            [&]() {
                const ai::Tensor dx = swiglu.backward(dy);
                sink += touch_tensor(dx);
            });
        recorder.record_throughput("SwiGLU (8,64,256->688) bwd", bwd_ms, 2.0 * fwd_flops);
    }

    return sink;
}

double bench_transformer_decoder_block(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kBatch = 8;
    constexpr std::size_t kSeq = 64;
    constexpr std::size_t kDim = 256;
    constexpr std::size_t kHeads = 8;
    constexpr std::size_t kKvHeads = 2;
    constexpr std::size_t kFfnDim = 688;

    const ai::Tensor x = make_random_tensor(ai::TensorShape({kBatch, kSeq, kDim}), 1201U);
    const ai::Tensor dy = make_random_tensor(ai::TensorShape({kBatch, kSeq, kDim}), 1202U);

    ai::TransformerDecoderBlock block(ai::TransformerBlockConfig{
        .d_model = static_cast<Eigen::Index>(kDim),
        .n_heads = static_cast<Eigen::Index>(kHeads),
        .n_kv_heads = static_cast<Eigen::Index>(kKvHeads),
        .d_ff = static_cast<Eigen::Index>(kFfnDim),
        .norm_type = ai::NormType::RMSNorm,
        .ffn_type = ai::FFNType::SwiGLU,
        .use_bias = false,
        .use_rope = true,
        .rope_max_seq_len = static_cast<Eigen::Index>(kSeq),
        .has_cross_attention = false,
        .seed = 1211U,
    });
    static_cast<void>(block.forward(x));

    const double total_ktok = static_cast<double>(kBatch * kSeq) * 1e-3;
    const double fwd_ms = benchmark_median_ms(5, 20, [&]() {
        const ai::Tensor y = block.forward(x);
        sink += touch_tensor(y);
    });
    recorder.record_rate("DecBlk RMS+RoPE+GQA+SwiGLU fwd", fwd_ms, total_ktok, "ktok/s");

    const double bwd_ms = benchmark_median_ms_with_setup(
        5,
        20,
        [&]() { block.zero_grad(); },
        [&]() {
            const ai::Tensor dx = block.backward(dy);
            sink += touch_tensor(dx);
        });
    recorder.record_rate("DecBlk RMS+RoPE+GQA+SwiGLU bwd", bwd_ms, total_ktok, "ktok/s");

    const double ng_ms = benchmark_median_ms(5, 20, [&]() {
        ai::NoGradGuard guard;
        const ai::Tensor y = block.forward(x);
        sink += touch_tensor(y);
    });
    recorder.record_rate("DecBlk RMS+RoPE+GQA+SwiGLU NoGrad", ng_ms, total_ktok, "ktok/s");
    return sink;
}

double bench_kv_cache_decode(BenchRecorder& recorder) {
    double sink = 0.0;
    constexpr std::size_t kLayers = 4;
    constexpr std::size_t kDim = 128;
    constexpr std::size_t kHeads = 4;
    constexpr std::size_t kKvHeads = 2;
    constexpr std::size_t kFfnDim = 352;
    constexpr std::size_t kPromptLen = 64;
    constexpr std::size_t kGenTokens = 128;
    // Generating G=128 tokens from a P=64 prompt requires 1 prefill of length P plus G-1=127
    // incremental steps (positions 0..190, 128 forwards total for both full-prefix and KVCache).
    constexpr std::size_t kMaxSeqLen = kPromptLen + kGenTokens - 1U;

    std::vector<std::unique_ptr<ai::TransformerDecoderBlock>> blocks;
    blocks.reserve(kLayers);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        auto blk = std::make_unique<ai::TransformerDecoderBlock>(ai::TransformerBlockConfig{
            .d_model = static_cast<Eigen::Index>(kDim),
            .n_heads = static_cast<Eigen::Index>(kHeads),
            .n_kv_heads = static_cast<Eigen::Index>(kKvHeads),
            .d_ff = static_cast<Eigen::Index>(kFfnDim),
            .norm_type = ai::NormType::RMSNorm,
            .ffn_type = ai::FFNType::SwiGLU,
            .use_bias = false,
            .use_rope = true,
            .rope_max_seq_len = static_cast<Eigen::Index>(kMaxSeqLen),
            .has_cross_attention = false,
            .seed = 1600U + static_cast<std::uint32_t>(layer * 17U),
        });
        blk->set_training(false);
        blocks.push_back(std::move(blk));
    }

    const ai::Tensor full_seq = make_random_tensor(ai::TensorShape({1U, kMaxSeqLen, kDim}), 1701U);
    std::vector<ai::Tensor> full_prefixes;
    full_prefixes.reserve(kGenTokens);
    for (std::size_t step = 0; step < kGenTokens; ++step) {
        full_prefixes.push_back(full_seq.slice(1U, 0U, kPromptLen + step).contiguous());
    }
    const ai::Tensor prompt = full_seq.slice(1U, 0U, kPromptLen).contiguous();
    std::vector<ai::Tensor> decode_steps;
    decode_steps.reserve(kGenTokens - 1U);
    for (std::size_t step = 0; step + 1U < kGenTokens; ++step) {
        decode_steps.push_back(
            full_seq.slice(1U, kPromptLen + step, kPromptLen + step + 1U).contiguous());
    }

    ai::KVCache cache(kLayers, 1U, kKvHeads, kMaxSeqLen, kDim / kHeads);
    const double gen_tokens = static_cast<double>(kGenTokens);

    const double full_ms = benchmark_median_ms(2, 5, [&]() {
        ai::NoGradGuard guard;
        for (std::size_t step = 0; step < kGenTokens; ++step) {
            ai::Tensor h = full_prefixes[step];
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                h = blocks[layer]->forward(h);
            }
            const std::size_t last_idx = h.dim(1U) - 1U;
            sink += static_cast<double>(h.at({0U, last_idx, 0U}));
        }
    });
    recorder.record_rate("Decode 4xBlk full-prefix (P=64,G=128)", full_ms, gen_tokens, "tok/s");

    const double kv_ms = benchmark_median_ms(2, 5, [&]() {
        ai::NoGradGuard guard;
        cache.reset();
        ai::Tensor h = prompt;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            h = blocks[layer]->forward_cached(h, cache, layer);
        }
        sink += static_cast<double>(h.at({0U, h.dim(1U) - 1U, 0U}));
        for (std::size_t step = 0; step + 1U < kGenTokens; ++step) {
            ai::Tensor step_h = decode_steps[step];
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                step_h = blocks[layer]->forward_cached(step_h, cache, layer);
            }
            sink += static_cast<double>(step_h.at({0U, 0U, 0U}));
        }
    });
    recorder.record_rate("Decode 4xBlk KVCache (P=64,G=128)", kv_ms, gen_tokens, "tok/s");
    return sink;
}

double run_all_benchmarks(BenchRecorder& recorder) {
    double checksum = 0.0;
    checksum += bench_linear(recorder, 64, 784, 256);
    checksum += bench_linear(recorder, 64, 1024, 1024);
    checksum += bench_batched_matmul_3d(recorder, 16, 64, 128, 64);
    checksum += bench_batched_matmul_4d(recorder, 8, 8, 64, 64, 64);
    checksum += bench_mlp_epoch(recorder);
    checksum += bench_conv2d(recorder);
    checksum += bench_embedding(recorder);
    checksum += bench_recurrent(recorder);
    checksum += bench_attention(recorder);
    checksum += bench_mha(recorder);
    checksum += bench_sdpa_long_and_inference(recorder);
    checksum += bench_phase4_primitives(recorder);
    checksum += bench_transformer_decoder_block(recorder);
    checksum += bench_kv_cache_decode(recorder);
    return checksum;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const CliOptions opts = parse_cli(argc, argv);

        if (opts.show_help) {
            const std::string_view prog =
                (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "ai_bench";
            print_usage(prog);
            return 0;
        }

        std::cout << "=== ai_bench ===\n";
#if AI_BENCH_NATIVE_ARCH
        std::cout << "native_arch: ON\n";
#else
        std::cout << "native_arch: OFF\n";
#endif
#ifdef _OPENMP
        std::cout << "openmp: ON (max_threads=" << omp_get_max_threads() << ")\n";
#else
        std::cout << "openmp: OFF\n";
#endif
        std::cout << "runs: " << opts.runs << '\n';
        std::cout << "timer: std::chrono::steady_clock (median of " << opts.runs
                  << (opts.runs == 1 ? " run" : " runs") << "; Phase 4 bwd excludes zero_grad)\n\n";

        BenchRecorder recorder;
        double first_checksum = 0.0;
        double max_checksum_delta = 0.0;
        for (int run = 0; run < opts.runs; ++run) {
            const double run_checksum = run_all_benchmarks(recorder);
            if (run == 0) {
                first_checksum = run_checksum;
            } else {
                max_checksum_delta =
                    std::max(max_checksum_delta, std::fabs(run_checksum - first_checksum));
            }
        }

        recorder.print_summary(opts.runs);
        std::cout << "\nchecksum (anti-DCE, run 1): " << std::fixed << std::setprecision(6)
                  << first_checksum;
        if (opts.runs > 1) {
            std::cout << " (max |delta| across runs: " << std::scientific << std::setprecision(2)
                      << max_checksum_delta << ')';
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Error: unknown exception\n";
        return 1;
    }
}
