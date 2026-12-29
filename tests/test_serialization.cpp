#include "ai/serialization.hpp"

#include "ai/activations.hpp"
#include "ai/linear.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"
#include "ai/sequential.hpp"
#include "grad_check.hpp"
#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kFlagHasCrc32 = 1U << 1U;
constexpr std::uint32_t kSecParams = 1U << 0U;
constexpr std::uint32_t kSecBuffers = 1U << 1U;
constexpr std::uint32_t kSecOptimizer = 1U << 2U;
constexpr std::uint32_t kSecScheduler = 1U << 3U;
constexpr std::uint32_t kSecMetadata = 1U << 4U;

[[nodiscard]] bool float_bitwise_equal(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

[[nodiscard]] bool tensors_bitwise_equal(const ai::Tensor& a, const ai::Tensor& b) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const ai::Tensor ac = a.contiguous();
    const ai::Tensor bc = b.contiguous();
    for (std::size_t i = 0; i < ac.numel(); ++i) {
        if (!float_bitwise_equal(ac.data()[i], bc.data()[i])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::uint32_t compute_crc32(const std::vector<std::uint8_t>& bytes,
                                          std::size_t length) noexcept {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < length; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void write_u32_le(std::vector<std::uint8_t>& out, std::size_t offset, std::uint32_t v) {
    out[offset + 0] = static_cast<std::uint8_t>(v & 0xFFU);
    out[offset + 1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
    out[offset + 2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
    out[offset + 3] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
}

void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFU));
    }
}

void append_f32_le(std::vector<std::uint8_t>& out, float v) {
    append_u32_le(out, std::bit_cast<std::uint32_t>(v));
}

void append_str(std::vector<std::uint8_t>& out, const std::string& s) {
    append_u32_le(out, static_cast<std::uint32_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

void append_tensor_record(std::vector<std::uint8_t>& out,
                          const std::string& name,
                          std::uint8_t dtype,
                          const std::vector<std::uint64_t>& dims,
                          const std::vector<float>& values) {
    append_str(out, name);
    out.push_back(dtype);
    out.push_back(static_cast<std::uint8_t>(dims.size()));
    for (const std::uint64_t d : dims) {
        append_u64_le(out, d);
    }
    for (const float v : values) {
        append_f32_le(out, v);
    }
}

std::vector<std::uint8_t> read_file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    AI_CHECK_MSG(in.is_open(), "failed to open test file for reading");
    const std::streamsize sz = in.tellg();
    AI_CHECK_MSG(sz >= 0, "tellg failed");
    std::vector<std::uint8_t> data(static_cast<std::size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!data.empty()) {
        in.read(reinterpret_cast<char*>(data.data()), sz);
        AI_CHECK_MSG(static_cast<bool>(in), "failed to read test file bytes");
    }
    return data;
}

void write_file_bytes(const fs::path& p, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    AI_CHECK_MSG(out.is_open(), "failed to open test file for writing");
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        AI_CHECK_MSG(static_cast<bool>(out), "failed to write test file bytes");
    }
}

std::vector<std::uint8_t> build_aicp_frame(
    std::uint32_t version,
    std::uint32_t flags,
    std::uint32_t section_mask,
    const std::vector<std::uint8_t>& payload,
    const char magic[4] = "AICP",
    std::uint64_t override_payload_size = std::numeric_limits<std::uint64_t>::max()) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(24 + payload.size() + 4);
    for (int i = 0; i < 4; ++i) {
        bytes.push_back(static_cast<std::uint8_t>(magic[i]));
    }
    append_u32_le(bytes, version);
    append_u32_le(bytes, flags);
    append_u32_le(bytes, section_mask);
    const std::uint64_t ps = (override_payload_size == std::numeric_limits<std::uint64_t>::max())
                                 ? static_cast<std::uint64_t>(payload.size())
                                 : override_payload_size;
    append_u64_le(bytes, ps);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    if ((flags & kFlagHasCrc32) != 0U) {
        const std::uint32_t crc = compute_crc32(bytes, bytes.size());
        append_u32_le(bytes, crc);
    }
    return bytes;
}

class RunningStatsModule final : public ai::Module {
public:
    explicit RunningStatsModule(std::size_t features)
        : running_mean_(ai::TensorShape({features}), 0.0f),
          running_var_(ai::TensorShape({features}), 1.0f) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        if (is_training()) {
            const auto x_mat = input.flatten_last_dim();
            const Eigen::Index cols = static_cast<Eigen::Index>(running_mean_.numel());
            Eigen::Map<Eigen::RowVectorXf> mean_map(running_mean_.data(), cols);
            Eigen::Map<Eigen::RowVectorXf> var_map(running_var_.data(), cols);
            const auto batch_mean = x_mat.colwise().mean();
            mean_map = 0.9f * mean_map + 0.1f * batch_mean;
            var_map =
                0.9f * var_map +
                0.1f * (x_mat.rowwise() - batch_mean).array().square().colwise().mean().matrix();
        }
        return input.clone();
    }

    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output.clone();
    }

    std::vector<ai::Tensor*> buffers() override {
        return {&running_mean_, &running_var_};
    }

    std::vector<ai::NamedBuffer> named_buffers() override {
        return {{"running_mean", &running_mean_}, {"running_var", &running_var_}};
    }

    ai::Tensor& running_mean() noexcept {
        return running_mean_;
    }
    ai::Tensor& running_var() noexcept {
        return running_var_;
    }

private:
    ai::Tensor running_mean_;
    ai::Tensor running_var_;
};

class StatefulNet final : public ai::Module {
public:
    StatefulNet() {
        net_.add<ai::Linear>(4, 5, ai::InitStrategy::He, 11U, true);
        net_.add<ai::ReLU>();
        net_.add<RunningStatsModule>(5);
        auto inner = std::make_unique<ai::Linear>(5, 5, ai::InitStrategy::Xavier, 22U, true);
        net_.add<ai::Residual>(std::move(inner));
        net_.add<ai::Linear>(5, 3, ai::InitStrategy::Xavier, 33U, false);
    }

    ai::Tensor forward(const ai::Tensor& input) override {
        return net_.forward(input);
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return net_.backward(grad_output);
    }
    std::vector<ai::Parameter*> parameters() override {
        return net_.parameters();
    }
    std::vector<ai::Tensor*> buffers() override {
        return net_.buffers();
    }
    std::vector<ai::NamedParameter> named_parameters() override {
        return net_.named_parameters();
    }
    std::vector<ai::NamedBuffer> named_buffers() override {
        return net_.named_buffers();
    }
    void set_training(bool training) override {
        Module::set_training(training);
        net_.set_training(training);
    }

private:
    ai::Sequential net_;
};

class StatelessModule final : public ai::Module {
public:
    ai::Tensor forward(const ai::Tensor& input) override {
        return input.clone();
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output.clone();
    }
};

class StridedBufferModule final : public ai::Module {
public:
    StridedBufferModule()
        : base_(ai::TensorShape({2, 3}), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}),
          strided_(base_.permute({1, 0})) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        return input.clone();
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output.clone();
    }
    std::vector<ai::Tensor*> buffers() override {
        return {&strided_};
    }
    std::vector<ai::NamedBuffer> named_buffers() override {
        return {{"table", &strided_}};
    }
    ai::Tensor& buffer() noexcept {
        return strided_;
    }

private:
    ai::Tensor base_;
    ai::Tensor strided_;
};

class SharedStorageModule final : public ai::Module {
public:
    explicit SharedStorageModule(ai::Tensor shared_tensor) : buf_(std::move(shared_tensor)) {}

    ai::Tensor forward(const ai::Tensor& input) override {
        return input.clone();
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return grad_output.clone();
    }
    std::vector<ai::Tensor*> buffers() override {
        return {&buf_};
    }
    std::vector<ai::NamedBuffer> named_buffers() override {
        return {{"buf", &buf_}};
    }
    ai::Tensor& buf() noexcept {
        return buf_;
    }

private:
    ai::Tensor buf_;
};

class TiedWeightsModule final : public ai::Module {
public:
    TiedWeightsModule()
        : shared_w_(
              ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{0.5f, -0.25f, 1.25f, 0.75f})) {
        seq_.add<ai::Linear>(2, 2, ai::InitStrategy::Xavier, 9U, false);
    }

    ai::Tensor forward(const ai::Tensor& input) override {
        return seq_.forward(input);
    }
    ai::Tensor backward(const ai::Tensor& grad_output) override {
        return seq_.backward(grad_output);
    }

    std::vector<ai::Parameter*> parameters() override {
        auto p = seq_.parameters();
        p.push_back(&shared_w_);
        return ai::collect_unique_parameters(p);
    }

    std::vector<ai::NamedParameter> named_parameters() override {
        std::vector<ai::NamedParameter> raw = seq_.named_parameters();
        raw.emplace_back("tied.first", &shared_w_);
        raw.emplace_back("tied.second", &shared_w_);
        return ai::collect_unique_named_parameters(raw);
    }

    ai::Parameter& shared_w() noexcept {
        return shared_w_;
    }

private:
    ai::Sequential seq_;
    ai::Parameter shared_w_;
};

struct StateSnapshot {
    std::vector<ai::Tensor> param_data;
    std::vector<ai::Tensor> param_grad;
    std::vector<ai::Tensor> buffers;
    std::vector<float> group_lrs;
    std::vector<float> group_wds;
    float opt_lr{0.0f};
    std::size_t sched_step{0};
    std::vector<float> sched_base_lrs;
    ai::io::Metadata meta;
};

StateSnapshot capture_snapshot(ai::Module& model,
                               const ai::Optimizer* opt,
                               const ai::LRScheduler* sched,
                               const ai::io::Metadata* meta) {
    StateSnapshot snap;
    for (ai::Parameter* p : model.parameters()) {
        snap.param_data.push_back(p->data.clone());
        snap.param_grad.push_back(p->grad.clone());
    }
    for (ai::Tensor* b : model.buffers()) {
        snap.buffers.push_back(b->clone());
    }
    if (opt != nullptr) {
        snap.opt_lr = opt->lr();
        for (const ai::ParamGroup& g : opt->param_groups()) {
            AI_CHECK(g.lr.has_value());
            AI_CHECK(g.weight_decay.has_value());
            if (g.lr.has_value()) {
                snap.group_lrs.push_back(*g.lr);
            }
            if (g.weight_decay.has_value()) {
                snap.group_wds.push_back(*g.weight_decay);
            }
        }
    }
    if (sched != nullptr) {
        snap.sched_step = sched->step_count();
        snap.sched_base_lrs = sched->base_lrs();
    }
    if (meta != nullptr) {
        snap.meta = *meta;
    }
    return snap;
}

void assert_snapshot_unchanged(const StateSnapshot& snap,
                               ai::Module& model,
                               const ai::Optimizer* opt,
                               const ai::LRScheduler* sched,
                               const ai::io::Metadata* meta,
                               const char* context) {
    const auto params = model.parameters();
    AI_CHECK_MSG(params.size() == snap.param_data.size(), context);
    for (std::size_t i = 0; i < params.size(); ++i) {
        AI_CHECK_MSG(tensors_bitwise_equal(params[i]->data, snap.param_data[i]), context);
        AI_CHECK_MSG(tensors_bitwise_equal(params[i]->grad, snap.param_grad[i]), context);
    }
    const auto bufs = model.buffers();
    AI_CHECK_MSG(bufs.size() == snap.buffers.size(), context);
    for (std::size_t i = 0; i < bufs.size(); ++i) {
        AI_CHECK_MSG(tensors_bitwise_equal(*bufs[i], snap.buffers[i]), context);
    }
    if (opt != nullptr) {
        AI_CHECK_MSG(float_bitwise_equal(opt->lr(), snap.opt_lr), context);
        AI_CHECK_MSG(opt->param_groups().size() == snap.group_lrs.size(), context);
        for (std::size_t i = 0; i < snap.group_lrs.size(); ++i) {
            const auto& group_lr = opt->param_groups()[i].lr;
            const auto& group_wd = opt->param_groups()[i].weight_decay;
            AI_CHECK_MSG(group_lr.has_value() && group_wd.has_value(), context);
            AI_CHECK_MSG(float_bitwise_equal(group_lr.value_or(-1.0f), snap.group_lrs[i]), context);
            AI_CHECK_MSG(float_bitwise_equal(group_wd.value_or(-1.0f), snap.group_wds[i]), context);
        }
    }
    if (sched != nullptr) {
        AI_CHECK_MSG(sched->step_count() == snap.sched_step, context);
        AI_CHECK_MSG(sched->base_lrs().size() == snap.sched_base_lrs.size(), context);
        for (std::size_t i = 0; i < snap.sched_base_lrs.size(); ++i) {
            AI_CHECK_MSG(float_bitwise_equal(sched->base_lrs()[i], snap.sched_base_lrs[i]),
                         context);
        }
    }
    if (meta != nullptr) {
        AI_CHECK_MSG(*meta == snap.meta, context);
    }
}

void run_step(ai::Module& model, ai::Optimizer& opt, ai::LRScheduler* sched, int step_idx) {
    ai::Tensor x(ai::TensorShape({2, 4}));
    ai::Tensor dy(ai::TensorShape({2, 3}));
    const float base = static_cast<float>(step_idx + 1);
    for (std::size_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = std::sin(base * 0.37f + static_cast<float>(i) * 0.51f);
    }
    for (std::size_t i = 0; i < dy.numel(); ++i) {
        dy.data()[i] = std::cos(base * 0.29f - static_cast<float>(i) * 0.43f);
    }
    model.zero_grad();
    static_cast<void>(model.forward(x));
    static_cast<void>(model.backward(dy));
    opt.step();
    if (sched != nullptr) {
        sched->step();
    }
}

ai::ParamGroups make_two_groups(ai::Module& model, float lr0, float wd0, float lr1, float wd1) {
    auto all = model.parameters();
    std::vector<ai::Parameter*> g0(all.begin(), all.begin() + 2);
    std::vector<ai::Parameter*> g1(all.begin() + 2, all.end());
    return ai::ParamGroups(ai::ParamGroup{g0, lr0, wd0}, ai::ParamGroup{g1, lr1, wd1});
}

void assert_models_bitwise_equal(ai::Module& a, ai::Module& b, const char* msg) {
    const auto pa = a.parameters();
    const auto pb = b.parameters();
    AI_CHECK_MSG(pa.size() == pb.size(), msg);
    for (std::size_t i = 0; i < pa.size(); ++i) {
        AI_CHECK_MSG(tensors_bitwise_equal(pa[i]->data, pb[i]->data), msg);
    }
    const auto ba = a.buffers();
    const auto bb = b.buffers();
    AI_CHECK_MSG(ba.size() == bb.size(), msg);
    for (std::size_t i = 0; i < ba.size(); ++i) {
        AI_CHECK_MSG(tensors_bitwise_equal(*ba[i], *bb[i]), msg);
    }
    const ai::Tensor probe(
        ai::TensorShape({3, 4}),
        std::vector<float>{
            0.1f, -0.3f, 0.7f, 0.2f, -0.5f, 0.4f, -0.8f, 0.6f, 0.9f, -0.2f, 0.3f, -0.4f});
    a.set_training(false);
    b.set_training(false);
    const ai::Tensor ya = a.forward(probe);
    const ai::Tensor yb = b.forward(probe);
    a.set_training(true);
    b.set_training(true);
    AI_CHECK_MSG(tensors_bitwise_equal(ya, yb), msg);
}

template <typename MakeOptFn, typename MakeFreshOptFn, typename MakeSchedFn>
void verify_round_trip(const fs::path& ckpt_path,
                       MakeOptFn make_ref_opt,
                       MakeFreshOptFn make_fresh_opt,
                       MakeSchedFn make_sched,
                       const char* label) {
    StatefulNet ref_net;
    auto ref_opt = make_ref_opt(ref_net);
    auto ref_sched = make_sched(*ref_opt);

    for (int s = 0; s < 3; ++s) {
        run_step(ref_net, *ref_opt, ref_sched.get(), s);
    }

    const ai::io::Metadata saved_meta{{"arch", "stateful_net"}, {"empty_value", ""}, {"step", "3"}};
    ai::io::save_checkpoint(ckpt_path, ref_net, ref_opt.get(), ref_sched.get(), saved_meta);

    StatefulNet loaded_net;
    // Perturb weights and buffers to guarantee load overwrites every scalar.
    for (ai::Parameter* p : loaded_net.parameters()) {
        p->data.fill(-123.5f);
    }
    for (ai::Tensor* b : loaded_net.buffers()) {
        b->fill(77.25f);
    }
    auto loaded_opt = make_fresh_opt(loaded_net);
    auto loaded_sched = make_sched(*loaded_opt);
    ai::io::Metadata loaded_meta{{"stale", "yes"}};

    ai::io::load_checkpoint(
        ckpt_path, loaded_net, loaded_opt.get(), loaded_sched.get(), &loaded_meta);

    AI_CHECK_MSG(loaded_meta == saved_meta, label);
    assert_models_bitwise_equal(ref_net, loaded_net, label);
    AI_CHECK_MSG(float_bitwise_equal(ref_opt->lr(), loaded_opt->lr()), label);
    AI_CHECK_MSG(ref_sched->step_count() == loaded_sched->step_count(), label);
    const auto ref_lrs = ref_sched->get_last_lr();
    const auto load_lrs = loaded_sched->get_last_lr();
    AI_CHECK_MSG(ref_lrs.size() == load_lrs.size(), label);
    for (std::size_t i = 0; i < ref_lrs.size(); ++i) {
        AI_CHECK_MSG(float_bitwise_equal(ref_lrs[i], load_lrs[i]), label);
    }

    for (int s = 3; s < 6; ++s) {
        run_step(ref_net, *ref_opt, ref_sched.get(), s);
        run_step(loaded_net, *loaded_opt, loaded_sched.get(), s);
    }
    assert_models_bitwise_equal(ref_net, loaded_net, label);
    AI_CHECK_MSG(float_bitwise_equal(ref_opt->lr(), loaded_opt->lr()), label);
    AI_CHECK_MSG(ref_sched->step_count() == loaded_sched->step_count(), label);
}

void test_bitwise_round_trip_optimizers_and_schedulers(const fs::path& dir) {
    // 1. SGD vanilla + StepLR
    verify_round_trip(
        dir / "sgd_vanilla.aicp",
        [](ai::Module& m) { return std::make_unique<ai::SGD>(m.parameters(), 0.05f, 0.0f, 1e-3f); },
        [](ai::Module& m) {
            return std::make_unique<ai::SGD>(m.parameters(), 0.9f, 0.8f, 0.1f, true);
        },
        [](ai::Optimizer& o) { return std::make_unique<ai::StepLR>(o, 2, 0.5f); },
        "SGD vanilla + StepLR bitwise round-trip failed");

    // 2. SGD momentum + LinearWarmup
    verify_round_trip(
        dir / "sgd_momentum.aicp",
        [](ai::Module& m) {
            return std::make_unique<ai::SGD>(m.parameters(), 0.05f, 0.9f, 1e-4f, false);
        },
        [](ai::Module& m) {
            return std::make_unique<ai::SGD>(m.parameters(), 0.5f, 0.0f, 0.0f, false);
        },
        [](ai::Optimizer& o) { return std::make_unique<ai::LinearWarmup>(o, 5, 0.2f); },
        "SGD momentum + LinearWarmup bitwise round-trip failed");

    // 3. SGD Nesterov + multi-group ParamGroups + CosineAnnealingLR
    verify_round_trip(
        dir / "sgd_nesterov.aicp",
        [](ai::Module& m) {
            return std::make_unique<ai::SGD>(
                make_two_groups(m, 0.04f, 1e-3f, 0.02f, 0.0f), 0.04f, 0.85f, 0.0f, true);
        },
        [](ai::Module& m) {
            return std::make_unique<ai::SGD>(
                make_two_groups(m, 0.5f, 0.5f, 0.5f, 0.5f), 0.5f, 0.0f, 0.0f, false);
        },
        [](ai::Optimizer& o) { return std::make_unique<ai::CosineAnnealingLR>(o, 8, 1e-4f); },
        "SGD Nesterov + ParamGroups + CosineAnnealingLR bitwise round-trip failed");

    // 4. Adam + ParamGroups + WarmupCosineLR
    verify_round_trip(
        dir / "adam_groups.aicp",
        [](ai::Module& m) {
            return std::make_unique<ai::Adam>(
                make_two_groups(m, 1e-2f, 1e-3f, 5e-3f, 2e-3f), 1e-2f, 0.88f, 0.995f, 1e-7f, 0.0f);
        },
        [](ai::Module& m) {
            return std::make_unique<ai::Adam>(
                make_two_groups(m, 0.2f, 0.1f, 0.3f, 0.2f), 0.2f, 0.5f, 0.6f, 1e-3f, 0.0f);
        },
        [](ai::Optimizer& o) {
            return std::make_unique<ai::WarmupCosineLR>(o, 2, 10, 1e-4f, 0.1f);
        },
        "Adam + ParamGroups + WarmupCosineLR bitwise round-trip failed");

    // 5. AdamW + default-override load + StepLR (different constructor hyperparams restored)
    verify_round_trip(
        dir / "adamw.aicp",
        [](ai::Module& m) {
            return std::make_unique<ai::AdamW>(m.parameters(), 2e-2f, 0.9f, 0.98f, 1e-8f, 1e-2f);
        },
        [](ai::Module& m) {
            return std::make_unique<ai::AdamW>(m.parameters(), 1e-4f, 0.7f, 0.8f, 1e-5f, 0.0f);
        },
        [](ai::Optimizer& o) { return std::make_unique<ai::StepLR>(o, 2, 0.25f); },
        "AdamW + StepLR bitwise round-trip failed");
}

void test_truncation_bitflips_and_trailing_garbage(const fs::path& dir) {
    StatefulNet src_net;
    ai::AdamW src_opt(src_net.parameters(), 1e-2f, 0.9f, 0.999f, 1e-8f, 1e-2f);
    ai::WarmupCosineLR src_sched(src_opt, 2, 8, 1e-4f, 0.1f);
    for (int s = 0; s < 3; ++s) {
        run_step(src_net, src_opt, &src_sched, s);
    }
    const fs::path valid_path = dir / "valid_ref.aicp";
    ai::io::save_checkpoint(valid_path, src_net, &src_opt, &src_sched, {{"k", "v"}});
    const auto valid_bytes = read_file_bytes(valid_path);
    AI_CHECK_MSG(valid_bytes.size() > 64, "checkpoint should contain header + payload + trailer");

    StatefulNet target_net;
    ai::AdamW target_opt(target_net.parameters(), 0.03f, 0.9f, 0.999f, 1e-8f, 0.0f);
    ai::WarmupCosineLR target_sched(target_opt, 1, 5, 0.0f, 0.5f);
    target_net.parameters()[0]->grad.fill(4.25f);
    ai::io::Metadata target_meta{{"keep", "me"}};
    const StateSnapshot snap =
        capture_snapshot(target_net, &target_opt, &target_sched, &target_meta);

    // Exhaustive truncation at every byte offset [0, size - 1]
    const fs::path corrupt_path = dir / "corrupt.aicp";
    for (std::size_t cut = 0; cut < valid_bytes.size(); ++cut) {
        std::vector<std::uint8_t> truncated(valid_bytes.begin(),
                                            valid_bytes.begin() + static_cast<std::ptrdiff_t>(cut));
        write_file_bytes(corrupt_path, truncated);
        ai::test::expect_throws<std::exception>(
            [&]() {
                ai::io::load_checkpoint(
                    corrupt_path, target_net, &target_opt, &target_sched, &target_meta);
            },
            "truncated checkpoint must throw");
        assert_snapshot_unchanged(snap,
                                  target_net,
                                  &target_opt,
                                  &target_sched,
                                  &target_meta,
                                  "truncated checkpoint mutated target state");
    }

    // Trailing garbage bytes past EOF
    for (const std::size_t extra : {std::size_t{1}, std::size_t{4}, std::size_t{16}}) {
        auto extended = valid_bytes;
        extended.insert(extended.end(), extra, std::uint8_t{0xAB});
        write_file_bytes(corrupt_path, extended);
        ai::test::expect_throws<std::exception>(
            [&]() {
                ai::io::load_checkpoint(
                    corrupt_path, target_net, &target_opt, &target_sched, &target_meta);
            },
            "checkpoint with trailing garbage must throw");
        assert_snapshot_unchanged(snap,
                                  target_net,
                                  &target_opt,
                                  &target_sched,
                                  &target_meta,
                                  "trailing garbage mutated target state");
    }

    // Deterministic single-bit flip property-based sweep across header, payload, and CRC trailer
    std::mt19937 rng(1337U);
    std::uniform_int_distribution<std::size_t> byte_dist(0, valid_bytes.size() - 1);
    std::uniform_int_distribution<unsigned> bit_dist(0, 7);
    for (int trial = 0; trial < 64; ++trial) {
        auto flipped = valid_bytes;
        flipped[byte_dist(rng)] ^= static_cast<std::uint8_t>(1U << bit_dist(rng));
        write_file_bytes(corrupt_path, flipped);
        ai::test::expect_throws<std::exception>(
            [&]() {
                ai::io::load_checkpoint(
                    corrupt_path, target_net, &target_opt, &target_sched, &target_meta);
            },
            "single-bit-flipped checkpoint must throw");
        assert_snapshot_unchanged(snap,
                                  target_net,
                                  &target_opt,
                                  &target_sched,
                                  &target_meta,
                                  "bit-flipped checkpoint mutated target state");
    }

    // Valid-CRC semantic corruptions (Phase 2 staging validation)
    auto expect_bad_frame = [&](const std::vector<std::uint8_t>& frame, const char* msg) {
        write_file_bytes(corrupt_path, frame);
        ai::test::expect_throws<std::exception>(
            [&]() {
                ai::io::load_checkpoint(
                    corrupt_path, target_net, &target_opt, &target_sched, &target_meta);
            },
            msg);
        assert_snapshot_unchanged(snap, target_net, &target_opt, &target_sched, &target_meta, msg);
    };

    expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, {}, "NOPE"),
                     "invalid magic must throw");
    expect_bad_frame(build_aicp_frame(2, kFlagHasCrc32, kSecParams, {}),
                     "unsupported version 2 must throw");
    expect_bad_frame(build_aicp_frame(0, kFlagHasCrc32, kSecParams, {}),
                     "unsupported version 0 must throw");
    expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32 | (1U << 2U), kSecParams, {}),
                     "unknown header flags bit must throw");
    expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams | (1U << 5U), {}),
                     "unknown section mask bit must throw");
    expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecMetadata, {}),
                     "missing parameters section bit must throw");
    expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, {0, 0, 0, 0}, "AICP", 9999ULL),
                     "header payload_size mismatch must throw");

    // Huge parameter count (0xFFFFFFFF) before allocation
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, 0xFFFFFFFFU);
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p),
                         "huge parameter count must throw before allocating");
    }

    // Overflowing tensor dimensions (2^32 x 2^32)
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, 1U);
        append_str(p, "0.weight");
        p.push_back(1U);  // float32
        p.push_back(2U);  // rank 2
        append_u64_le(p, std::uint64_t{1} << 32U);
        append_u64_le(p, std::uint64_t{1} << 32U);
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p),
                         "overflowing tensor shape must throw");
    }

    // Rank 0 and rank 9
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, 1U);
        append_str(p, "0.weight");
        p.push_back(1U);
        p.push_back(0U);
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p),
                         "rank 0 tensor must throw");
    }
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, 1U);
        append_str(p, "0.weight");
        p.push_back(1U);
        p.push_back(static_cast<std::uint8_t>(ai::kMaxTensorRank + 1));
        for (std::size_t i = 0; i < ai::kMaxTensorRank + 1; ++i) {
            append_u64_le(p, 1U);
        }
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p),
                         "rank > kMaxTensorRank must throw");
    }

    // Wrong dtype on parameter (int32 = 2)
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, 1U);
        append_tensor_record(p, "0.weight", 2U, {1}, {0.0f});
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p),
                         "int32 dtype for float32 parameter must throw");
    }

    // Duplicate metadata keys
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, 2U);
        append_str(p, "dup");
        append_str(p, "a");
        append_str(p, "dup");
        append_str(p, "b");
        append_u32_le(p, 0U);
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecMetadata | kSecParams, p),
                         "duplicate metadata key must throw");
    }

    // Missing / extra / duplicate / shape-mismatch parameter keys against simple Linear
    {
        ai::Linear lin(2, 2, ai::InitStrategy::Xavier, 5U, true);
        const ai::Tensor orig_w = lin.weight().data.clone();
        const ai::Tensor orig_b = lin.bias().data.clone();
        const auto check_lin_fail = [&](const std::vector<std::uint8_t>& frame, const char* msg) {
            write_file_bytes(corrupt_path, frame);
            ai::test::expect_throws<std::exception>(
                [&]() { ai::io::load_checkpoint(corrupt_path, lin); }, msg);
            AI_CHECK_MSG(tensors_bitwise_equal(lin.weight().data, orig_w), msg);
            AI_CHECK_MSG(tensors_bitwise_equal(lin.bias().data, orig_b), msg);
        };

        // Missing bias key
        std::vector<std::uint8_t> p_missing;
        append_u32_le(p_missing, 1U);
        append_tensor_record(p_missing, "weight", 1U, {2, 2}, {1, 2, 3, 4});
        check_lin_fail(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p_missing),
                       "missing parameter key must throw");

        // Extra key
        std::vector<std::uint8_t> p_extra;
        append_u32_le(p_extra, 3U);
        append_tensor_record(p_extra, "weight", 1U, {2, 2}, {1, 2, 3, 4});
        append_tensor_record(p_extra, "bias", 1U, {2}, {0, 0});
        append_tensor_record(p_extra, "extra", 1U, {1}, {0});
        check_lin_fail(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p_extra),
                       "extra parameter key must throw");

        // Duplicate key
        std::vector<std::uint8_t> p_dup;
        append_u32_le(p_dup, 2U);
        append_tensor_record(p_dup, "weight", 1U, {2, 2}, {1, 2, 3, 4});
        append_tensor_record(p_dup, "weight", 1U, {2, 2}, {5, 6, 7, 8});
        check_lin_fail(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p_dup),
                       "duplicate parameter key must throw");

        // Shape mismatch
        std::vector<std::uint8_t> p_shape;
        append_u32_le(p_shape, 2U);
        append_tensor_record(p_shape, "weight", 1U, {4, 1}, {1, 2, 3, 4});
        append_tensor_record(p_shape, "bias", 1U, {2}, {0, 0});
        check_lin_fail(build_aicp_frame(1, kFlagHasCrc32, kSecParams, p_shape),
                       "parameter shape mismatch must throw");

        // Non-zero CRC trailer flip without CRC flag test: trailing bytes still caught
        std::vector<std::uint8_t> p_ok;
        append_u32_le(p_ok, 2U);
        append_tensor_record(p_ok, "weight", 1U, {2, 2}, {1, 2, 3, 4});
        append_tensor_record(p_ok, "bias", 1U, {2}, {5, 6});
        auto no_crc = build_aicp_frame(1, 0U, kSecParams, p_ok);
        write_file_bytes(corrupt_path, no_crc);
        ai::io::load_checkpoint(corrupt_path, lin);
        AI_CHECK_MSG(lin.weight().data.data()[0] == 1.0f && lin.bias().data.data()[1] == 6.0f,
                     "flags=0 checkpoint without CRC trailer must load cleanly");
    }

    // Corrupt optimizer hyperparameter (NaN lr) with valid CRC
    {
        ai::Linear lin(2, 2, ai::InitStrategy::Xavier, 5U, false);
        ai::SGD sgd(lin.parameters(), 0.1f);
        const fs::path p = dir / "nan_lr.aicp";
        ai::io::save_checkpoint(p, lin, &sgd);
        auto bytes = read_file_bytes(p);
        // Replace first float32 occurrence of 0.1f inside optimizer section with NaN, then re-CRC
        const std::uint32_t target_bits = std::bit_cast<std::uint32_t>(0.1f);
        const std::uint32_t nan_bits =
            std::bit_cast<std::uint32_t>(std::numeric_limits<float>::quiet_NaN());
        bool patched = false;
        for (std::size_t i = 24; i + 4 <= bytes.size() - 4; ++i) {
            const std::uint32_t w = static_cast<std::uint32_t>(bytes[i]) |
                                    (static_cast<std::uint32_t>(bytes[i + 1]) << 8U) |
                                    (static_cast<std::uint32_t>(bytes[i + 2]) << 16U) |
                                    (static_cast<std::uint32_t>(bytes[i + 3]) << 24U);
            if (w == target_bits) {
                write_u32_le(bytes, i, nan_bits);
                patched = true;
                break;
            }
        }
        AI_CHECK_MSG(patched, "failed to locate lr float in test checkpoint");
        const std::uint32_t new_crc = compute_crc32(bytes, bytes.size() - 4);
        write_u32_le(bytes, bytes.size() - 4, new_crc);
        write_file_bytes(p, bytes);
        ai::test::expect_throws<std::exception>([&]() { ai::io::load_checkpoint(p, lin, &sgd); },
                                                "NaN optimizer lr must throw even with valid CRC");
        AI_CHECK_MSG(float_bitwise_equal(sgd.lr(), 0.1f),
                     "NaN optimizer lr must leave optimizer unchanged");

        // Same corrupt optimizer hyperparameter must also be rejected when optimizer == nullptr
        const ai::Tensor orig_w = lin.weight().data.clone();
        ai::test::expect_throws<std::runtime_error>(
            [&]() { ai::io::load_checkpoint(p, lin, nullptr, nullptr); },
            "NaN optimizer lr must throw even when optimizer pointer is nullptr");
        AI_CHECK_MSG(tensors_bitwise_equal(lin.weight().data, orig_w),
                     "NaN optimizer lr with nullptr optimizer must leave model unchanged");
    }

    // Corrupt scheduler hyperparameter (negative min_lr) rejected even when scheduler == nullptr
    {
        ai::Linear lin(2, 2, ai::InitStrategy::Xavier, 5U, false);
        ai::SGD sgd(lin.parameters(), 0.1f);
        ai::CosineAnnealingLR sched(sgd, 8U, 0.02f);
        const fs::path p = dir / "neg_min_lr.aicp";
        ai::io::save_checkpoint(p, lin, &sgd, &sched);
        auto bytes = read_file_bytes(p);
        // Locate 0.02f (min_lr) in the scheduler section near the end of payload and make it
        // negative
        const std::uint32_t target_bits = std::bit_cast<std::uint32_t>(0.02f);
        const std::uint32_t neg_bits = std::bit_cast<std::uint32_t>(-0.02f);
        bool patched = false;
        for (std::size_t i = bytes.size() - 4U; i >= 28U; --i) {
            const std::size_t off = i - 4U;
            const std::uint32_t w = static_cast<std::uint32_t>(bytes[off]) |
                                    (static_cast<std::uint32_t>(bytes[off + 1]) << 8U) |
                                    (static_cast<std::uint32_t>(bytes[off + 2]) << 16U) |
                                    (static_cast<std::uint32_t>(bytes[off + 3]) << 24U);
            if (w == target_bits) {
                write_u32_le(bytes, off, neg_bits);
                patched = true;
                break;
            }
        }
        AI_CHECK_MSG(patched, "failed to locate min_lr float in test checkpoint");
        const std::uint32_t new_crc = compute_crc32(bytes, bytes.size() - 4U);
        write_u32_le(bytes, bytes.size() - 4U, new_crc);
        write_file_bytes(p, bytes);

        const ai::Tensor orig_w = lin.weight().data.clone();
        ai::test::expect_throws<std::runtime_error>(
            [&]() { ai::io::load_checkpoint(p, lin, nullptr, nullptr); },
            "negative scheduler min_lr must throw even when scheduler pointer is nullptr");
        AI_CHECK_MSG(tensors_bitwise_equal(lin.weight().data, orig_w),
                     "negative scheduler min_lr with nullptr scheduler must leave model unchanged");
    }

    // Missing buffer key against StatefulNet
    {
        std::vector<std::uint8_t> p;
        append_u32_le(p, static_cast<std::uint32_t>(target_net.named_parameters().size()));
        for (const auto& [name, param] : target_net.named_parameters()) {
            std::vector<std::uint64_t> dims;
            for (const std::size_t d : param->shape().dims()) {
                dims.push_back(static_cast<std::uint64_t>(d));
            }
            const auto c = param->data.contiguous();
            std::vector<float> vals(c.data(), c.data() + c.numel());
            append_tensor_record(p, name, 1U, dims, vals);
        }
        append_u32_le(p, 0U);  // zero buffers instead of 2
        expect_bad_frame(build_aicp_frame(1, kFlagHasCrc32, kSecParams | kSecBuffers, p),
                         "missing buffer key must throw");
    }
}

void test_partial_load_mismatches_and_edge_cases(const fs::path& dir) {
    // 1. Weights-only inference load from full checkpoint + missing requested sections
    {
        StatefulNet src;
        ai::Adam src_opt(src.parameters(), 1e-2f);
        ai::StepLR src_sched(src_opt, 2, 0.5f);
        run_step(src, src_opt, &src_sched, 0);
        const fs::path full_path = dir / "full.aicp";
        ai::io::save_checkpoint(full_path, src, &src_opt, &src_sched);

        StatefulNet dst_inf;
        ai::io::load_checkpoint(full_path, dst_inf);
        assert_models_bitwise_equal(src, dst_inf, "weights-only load mismatch");

        // Wrong optimizer kind (Adam -> AdamW, Adam -> SGD) and wrong scheduler kind
        ai::AdamW wrong_adamw(dst_inf.parameters(), 1e-2f);
        ai::SGD wrong_sgd(dst_inf.parameters(), 1e-2f);
        ai::StepLR ok_sched(wrong_adamw, 2, 0.5f);
        ai::CosineAnnealingLR wrong_sched(src_opt, 4, 0.0f);
        const StateSnapshot snap_w = capture_snapshot(dst_inf, &wrong_adamw, &ok_sched, nullptr);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(full_path, dst_inf, &wrong_adamw, &ok_sched); },
            "loading Adam checkpoint into AdamW must throw");
        assert_snapshot_unchanged(
            snap_w, dst_inf, &wrong_adamw, &ok_sched, nullptr, "Adam->AdamW mutated state");

        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(full_path, dst_inf, &wrong_sgd); },
            "loading Adam checkpoint into SGD must throw");

        ai::Adam ok_adam(dst_inf.parameters(), 1e-2f);
        ai::CosineAnnealingLR bad_sched(ok_adam, 4, 0.0f);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(full_path, dst_inf, &ok_adam, &bad_sched); },
            "loading StepLR checkpoint into CosineAnnealingLR must throw");

        // Save weights-only, then request optimizer/scheduler on load
        const fs::path weights_only = dir / "weights_only.aicp";
        ai::io::save_checkpoint(weights_only, src);
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(weights_only, dst_inf, &ok_adam); },
            "requesting missing optimizer section must throw");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(weights_only, dst_inf, nullptr, &bad_sched); },
            "requesting missing scheduler section must throw");

        // Scheduler bound to a different optimizer rejected on save and load
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::save_checkpoint(dir / "bad_bind.aicp", src, &src_opt, &bad_sched); },
            "save_checkpoint must reject scheduler bound to a different optimizer");
        ai::test::expect_throws<std::invalid_argument>(
            [&]() { ai::io::load_checkpoint(full_path, dst_inf, &src_opt, &bad_sched); },
            "load_checkpoint must reject scheduler bound to a different optimizer");
    }

    // 2. Stateless zero-parameter model + empty-group optimizer/scheduler
    {
        StatelessModule empty_model;
        ai::SGD empty_opt(ai::ParamGroups::from_vector({}), 0.07f, 0.0f, 0.01f);
        ai::StepLR empty_sched(empty_opt, 2, 0.5f);
        empty_sched.step();
        empty_sched.step();
        const fs::path p = dir / "empty_model.aicp";
        ai::io::save_checkpoint(p, empty_model, &empty_opt, &empty_sched);

        StatelessModule empty_dst;
        ai::SGD opt_dst(ai::ParamGroups::from_vector({}), 0.99f, 0.0f, 0.0f);
        ai::StepLR sched_dst(opt_dst, 5, 0.9f);
        ai::io::load_checkpoint(p, empty_dst, &opt_dst, &sched_dst);
        AI_CHECK_MSG(float_bitwise_equal(opt_dst.lr(), empty_opt.lr()),
                     "empty-group optimizer lr mismatch");
        AI_CHECK_MSG(float_bitwise_equal(opt_dst.weight_decay(), empty_opt.weight_decay()),
                     "empty-group optimizer weight_decay mismatch");
        AI_CHECK_MSG(sched_dst.step_count() == empty_sched.step_count(),
                     "empty-group scheduler step_count mismatch");
        AI_CHECK_MSG(float_bitwise_equal(sched_dst.base_lrs()[0], empty_sched.base_lrs()[0]),
                     "empty-group scheduler base_lr mismatch");
    }

    // 3. Non-contiguous strided buffer saved without mutating source
    {
        StridedBufferModule src;
        AI_CHECK_MSG(!src.buffer().is_contiguous(), "test setup requires strided buffer");
        const fs::path p = dir / "strided.aicp";
        ai::io::save_checkpoint(p, src);
        AI_CHECK_MSG(!src.buffer().is_contiguous(), "save_checkpoint must not mutate source view");

        StridedBufferModule dst;
        dst.buffer().fill(0.0f);
        ai::io::load_checkpoint(p, dst);
        AI_CHECK_MSG(tensors_bitwise_equal(src.buffer(), dst.buffer()),
                     "strided buffer round-trip logical value mismatch");
    }

    // 4. Loading into shared-storage Tensor must not corrupt external alias view
    {
        ai::Tensor shared_buf(ai::TensorShape({2, 2}), 1.0f);
        ai::Tensor external_view = shared_buf;
        SharedStorageModule src(ai::Tensor(ai::TensorShape({2, 2}), 9.0f));
        const fs::path p = dir / "shared_buf.aicp";
        ai::io::save_checkpoint(p, src);

        SharedStorageModule dst(shared_buf);
        ai::io::load_checkpoint(p, dst);
        AI_CHECK_MSG(dst.buf().data()[0] == 9.0f, "shared target buffer must load new values");
        AI_CHECK_MSG(external_view.data()[0] == 1.0f,
                     "load_checkpoint must not mutate external shared storage alias");
    }

    // 5. Weight-tied module saves canonical name once and round-trips cleanly
    {
        TiedWeightsModule src;
        src.shared_w().data.fill(3.25f);
        const fs::path p = dir / "tied.aicp";
        ai::io::save_checkpoint(p, src);

        TiedWeightsModule dst;
        dst.shared_w().data.fill(-1.0f);
        ai::io::load_checkpoint(p, dst);
        AI_CHECK_MSG(tensors_bitwise_equal(src.shared_w().data, dst.shared_w().data),
                     "weight-tied checkpoint round-trip mismatch");
    }

    // 6. Unwritable path (existing directory) throws runtime_error
    ai::Linear lin(2, 2, ai::InitStrategy::Xavier, 7U, true);
    ai::test::expect_throws<std::runtime_error>(
        [&]() { ai::io::save_checkpoint(dir, lin); },
        "save_checkpoint to existing directory must throw std::runtime_error");
}

void test_read_checkpoint_metadata(const fs::path& dir) {
    // 1. Round-trip key-sorted metadata from a full checkpoint (params + opt + sched + meta)
    {
        ai::Linear model(3, 2, ai::InitStrategy::Xavier, 91U, true);
        ai::AdamW opt(model.parameters(), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
        ai::StepLR sched(opt, 2U, 0.5f);
        const ai::io::Metadata expected{
            {"arch", "mini_llm"},
            {"step", "7"},
            {"tokenizer_hash", "0123456789abcdef"},
        };
        const fs::path p = dir / "meta_full.aicp";
        ai::io::save_checkpoint(p, model, &opt, &sched, expected);

        const ai::io::Metadata loaded = ai::io::read_checkpoint_metadata(p);
        AI_CHECK_MSG(loaded == expected,
                     "read_checkpoint_metadata round-trip must match saved metadata");
    }

    // 2. Checkpoint without metadata section returns an empty map
    {
        ai::Linear model(2, 2, ai::InitStrategy::Xavier, 92U, false);
        const fs::path p = dir / "meta_empty.aicp";
        ai::io::save_checkpoint(p, model);

        const ai::io::Metadata loaded = ai::io::read_checkpoint_metadata(p);
        AI_CHECK_MSG(loaded.empty(),
                     "read_checkpoint_metadata must return empty map when metadata absent");
    }

    // 3. Corrupt CRC32, truncation, trailing bytes, bad magic, missing file, and directory reject
    {
        ai::Linear model(2, 2, ai::InitStrategy::Xavier, 93U, true);
        const ai::io::Metadata expected{{"k", "v"}};
        const fs::path valid = dir / "meta_valid.aicp";
        ai::io::save_checkpoint(valid, model, nullptr, nullptr, expected);
        const std::vector<std::uint8_t> good = read_file_bytes(valid);

        // Corrupt CRC32 (flip last byte)
        std::vector<std::uint8_t> bad_crc = good;
        bad_crc.back() ^= 0x01U;
        const fs::path bad_crc_path = dir / "meta_bad_crc.aicp";
        write_file_bytes(bad_crc_path, bad_crc);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::io::read_checkpoint_metadata(bad_crc_path)); },
            "read_checkpoint_metadata must reject CRC32 mismatch");

        // Truncated header
        std::vector<std::uint8_t> trunc(good.begin(), good.begin() + 10);
        const fs::path trunc_path = dir / "meta_trunc.aicp";
        write_file_bytes(trunc_path, trunc);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::io::read_checkpoint_metadata(trunc_path)); },
            "read_checkpoint_metadata must reject truncated file");

        // Trailing garbage byte
        std::vector<std::uint8_t> trailing = good;
        trailing.push_back(0xAAU);
        const fs::path trailing_path = dir / "meta_trailing.aicp";
        write_file_bytes(trailing_path, trailing);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::io::read_checkpoint_metadata(trailing_path)); },
            "read_checkpoint_metadata must reject trailing bytes");

        // Bad magic
        std::vector<std::uint8_t> bad_magic = good;
        bad_magic[0] = 'X';
        const fs::path bad_magic_path = dir / "meta_bad_magic.aicp";
        write_file_bytes(bad_magic_path, bad_magic);
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::io::read_checkpoint_metadata(bad_magic_path)); },
            "read_checkpoint_metadata must reject bad magic");

        // Missing file & directory path
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::io::read_checkpoint_metadata(dir / "missing.aicp")); },
            "read_checkpoint_metadata must reject missing file");
        ai::test::expect_throws<std::runtime_error>(
            [&]() { static_cast<void>(ai::io::read_checkpoint_metadata(dir)); },
            "read_checkpoint_metadata must reject directory path");
    }

    // 4. Valid-CRC32 semantic metadata rejections, flags == 0 (accepted per AICP v1), and
    // unknown flags rejection.
    {
        const auto expect_meta_err = [&](const std::vector<std::uint8_t>& frame,
                                         const char* name,
                                         const char* expected_substr,
                                         const char* msg) {
            const fs::path p = dir / name;
            write_file_bytes(p, frame);
            bool matched = false;
            try {
                static_cast<void>(ai::io::read_checkpoint_metadata(p));
            } catch (const std::runtime_error& err) {
                matched = (std::string(err.what()).find(expected_substr) != std::string::npos);
            }
            AI_CHECK_MSG(matched, msg);
        };

        // Valid CRC32 with duplicate metadata keys.
        std::vector<std::uint8_t> dup_payload;
        append_u32_le(dup_payload, 2U);
        append_str(dup_payload, "dup");
        append_str(dup_payload, "a");
        append_str(dup_payload, "dup");
        append_str(dup_payload, "b");
        append_u32_le(dup_payload, 0U);
        expect_meta_err(build_aicp_frame(1, kFlagHasCrc32, kSecMetadata | kSecParams, dup_payload),
                        "meta_dup.aicp",
                        "duplicate metadata key",
                        "read_checkpoint_metadata must reject duplicate metadata keys");

        // Valid CRC32 with overflowed meta_count (0xFFFFFFFF).
        std::vector<std::uint8_t> overflow_payload;
        append_u32_le(overflow_payload, 0xFFFFFFFFU);
        expect_meta_err(
            build_aicp_frame(1, kFlagHasCrc32, kSecMetadata | kSecParams, overflow_payload),
            "meta_count_overflow.aicp",
            "exceeds remaining payload",
            "read_checkpoint_metadata must reject overflowed meta_count");

        // Valid CRC32 with meta_count exceeding remaining payload bytes.
        std::vector<std::uint8_t> short_payload;
        append_u32_le(short_payload, 3U);
        append_str(short_payload, "k");
        append_str(short_payload, "v");
        append_u32_le(short_payload, 0U);
        expect_meta_err(
            build_aicp_frame(1, kFlagHasCrc32, kSecMetadata | kSecParams, short_payload),
            "meta_count_too_large.aicp",
            "exceeds remaining payload",
            "read_checkpoint_metadata must reject meta_count inconsistent with payload size");

        // Valid CRC32 where meta_count passes remaining / 8 check but payload truncates entry 2.
        std::vector<std::uint8_t> trunc_entry_payload;
        append_u32_le(trunc_entry_payload, 2U);
        append_str(trunc_entry_payload, "only");
        append_str(trunc_entry_payload, "one!");
        expect_meta_err(
            build_aicp_frame(1, kFlagHasCrc32, kSecMetadata | kSecParams, trunc_entry_payload),
            "meta_trunc_entry.aicp",
            "Unexpected end of checkpoint",
            "read_checkpoint_metadata must reject truncated metadata entry");

        // Per AICP v1 spec and core/src/serialization.cpp, flags == 0 (no CRC32 trailer) is valid
        // on read, while any bit outside kFlagHasCrc32 is rejected.
        std::vector<std::uint8_t> ok_payload;
        append_u32_le(ok_payload, 1U);
        append_str(ok_payload, "arch");
        append_str(ok_payload, "gpt");
        append_u32_le(ok_payload, 0U);
        const fs::path no_crc_path = dir / "meta_flags_zero.aicp";
        write_file_bytes(no_crc_path,
                         build_aicp_frame(1, 0U, kSecMetadata | kSecParams, ok_payload));
        const ai::io::Metadata no_crc_meta = ai::io::read_checkpoint_metadata(no_crc_path);
        AI_CHECK_MSG(no_crc_meta == (ai::io::Metadata{{"arch", "gpt"}}),
                     "flags == 0 metadata checkpoint without CRC32 must load cleanly per AICP v1");

        expect_meta_err(build_aicp_frame(1, 1U, kSecMetadata | kSecParams, ok_payload),
                        "meta_bad_flag_bit0.aicp",
                        "unsupported flags",
                        "read_checkpoint_metadata must reject unsupported flags bit 0");
        expect_meta_err(
            build_aicp_frame(1, kFlagHasCrc32 | (1U << 2U), kSecMetadata | kSecParams, ok_payload),
            "meta_bad_flag_bit2.aicp",
            "unsupported flags",
            "read_checkpoint_metadata must reject unsupported flags bit 2");
    }
}

}  // namespace

int main() {
    ai::test::TempDirGuard temp("ckpt_suite");
    test_bitwise_round_trip_optimizers_and_schedulers(temp.path());
    test_truncation_bitflips_and_trailing_garbage(temp.path());
    test_partial_load_mismatches_and_edge_cases(temp.path());
    test_read_checkpoint_metadata(temp.path());

    std::cout << "Serialization tests passed.\n";
    return 0;
}
