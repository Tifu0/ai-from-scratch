#include "ai/blocks.hpp"
#include "validation.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>

namespace ai {

namespace {

std::array<std::uint32_t, 3> derive_child_seeds(std::uint32_t seed) {
    std::mt19937 rng(seed);
    return {static_cast<std::uint32_t>(rng()),
            static_cast<std::uint32_t>(rng()),
            static_cast<std::uint32_t>(rng())};
}

template <typename Ptr>
void append_prefixed(std::vector<std::pair<std::string, Ptr*>>& dst,
                     const std::vector<std::pair<std::string, Ptr*>>& src,
                     const std::string& prefix) {
    for (const auto& [name, ptr] : src) {
        dst.emplace_back(prefix + name, ptr);
    }
}

void add_tensor_in_place(Tensor& dst, const Tensor& src) {
    const Eigen::Index n = static_cast<Eigen::Index>(dst.numel());
    Eigen::Map<Eigen::ArrayXf> dst_arr(dst.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> src_arr(src.data(), n);
    dst_arr += src_arr;
}

}  // namespace

ResidualBlock::ResidualBlock(Eigen::Index in_channels,
                             Eigen::Index out_channels,
                             std::uint32_t seed,
                             Eigen::Index stride,
                             ActivationType activation,
                             float bn_eps,
                             float bn_momentum)
    : ResidualBlock(in_channels,
                    out_channels,
                    derive_child_seeds(seed),
                    stride,
                    activation,
                    bn_eps,
                    bn_momentum) {}

ResidualBlock::ResidualBlock(Eigen::Index in_channels,
                             Eigen::Index out_channels,
                             std::array<std::uint32_t, 3> seeds,
                             Eigen::Index stride,
                             ActivationType activation,
                             float bn_eps,
                             float bn_momentum)
    : in_channels_(
          detail::require_positive_dim(in_channels, "ResidualBlock in_channels must be positive")),
      out_channels_(detail::require_positive_dim(out_channels,
                                                 "ResidualBlock out_channels must be positive")),
      stride_(detail::require_positive_dim(stride, "ResidualBlock stride must be positive")),
      has_projection_(in_channels_ != out_channels_ || stride_ != 1),
      conv1_(in_channels_,
             out_channels_,
             Size2D(3),
             recommended_init(activation),
             seeds[0],
             Conv2DOptions{.stride = Size2D(stride_), .padding = Size2D(1), .use_bias = false}),
      bn1_(out_channels_, bn_eps, bn_momentum),
      act1_(make_activation(activation)),
      conv2_(out_channels_,
             out_channels_,
             Size2D(3),
             recommended_init(activation),
             seeds[1],
             Conv2DOptions{.stride = Size2D(1), .padding = Size2D(1), .use_bias = false}),
      bn2_(out_channels_, bn_eps, bn_momentum) {
    if (has_projection_) {
        downsample_conv_ = std::make_unique<Conv2D>(
            in_channels_,
            out_channels_,
            Size2D(1),
            recommended_init(activation),
            seeds[2],
            Conv2DOptions{.stride = Size2D(stride_), .padding = Size2D(0), .use_bias = false});
        downsample_bn_ = std::make_unique<BatchNorm2D>(out_channels_, bn_eps, bn_momentum);
    }
}

Tensor ResidualBlock::forward(const Tensor& input) {
    Tensor main_out = conv1_.forward(input);
    main_out = bn1_.forward(main_out);
    main_out = act1_->forward(main_out);
    main_out = conv2_.forward(main_out);
    main_out = bn2_.forward(main_out);

    if (has_projection_) {
        Tensor skip_out = downsample_conv_->forward(input);
        skip_out = downsample_bn_->forward(skip_out);
        if (main_out.shape() != skip_out.shape()) {
            throw std::logic_error("ResidualBlock main and skip output shapes differ");
        }
        add_tensor_in_place(main_out, skip_out);
    } else {
        const Tensor input_c = input.contiguous();
        if (main_out.shape() != input_c.shape()) {
            throw std::logic_error("ResidualBlock main output shape differs from identity input");
        }
        add_tensor_in_place(main_out, input_c);
    }

    if (is_grad_enabled()) {
        last_output_shape_ = main_out.shape();
    }
    return main_out;
}

Tensor ResidualBlock::backward(const Tensor& grad_output) {
    detail::validate_backward_input(last_output_shape_, grad_output, "ResidualBlock");

    Tensor d_main = bn2_.backward(grad_output);
    d_main = conv2_.backward(d_main);
    d_main = act1_->backward(d_main);
    d_main = bn1_.backward(d_main);
    d_main = conv1_.backward(d_main);

    if (has_projection_) {
        Tensor d_skip = downsample_bn_->backward(grad_output);
        d_skip = downsample_conv_->backward(d_skip);
        add_tensor_in_place(d_main, d_skip);
        return d_main;
    }

    const Tensor dy_c = grad_output.contiguous();
    add_tensor_in_place(d_main, dy_c);
    return d_main;
}

std::vector<Parameter*> ResidualBlock::parameters() {
    std::vector<Parameter*> all;
    auto append = [&all](const std::vector<Parameter*>& src) {
        all.insert(all.end(), src.begin(), src.end());
    };
    append(conv1_.parameters());
    append(bn1_.parameters());
    append(act1_->parameters());
    append(conv2_.parameters());
    append(bn2_.parameters());
    if (has_projection_) {
        append(downsample_conv_->parameters());
        append(downsample_bn_->parameters());
    }
    return collect_unique_parameters(all);
}

std::vector<Tensor*> ResidualBlock::buffers() {
    std::vector<Tensor*> all;
    auto append = [&all](const std::vector<Tensor*>& src) {
        all.insert(all.end(), src.begin(), src.end());
    };
    append(bn1_.buffers());
    append(bn2_.buffers());
    if (has_projection_) {
        append(downsample_bn_->buffers());
    }
    return collect_unique_buffers(all);
}

std::vector<NamedParameter> ResidualBlock::named_parameters() {
    std::vector<NamedParameter> all;
    append_prefixed(all, conv1_.named_parameters(), "conv1.");
    append_prefixed(all, bn1_.named_parameters(), "bn1.");
    append_prefixed(all, act1_->named_parameters(), "act1.");
    append_prefixed(all, conv2_.named_parameters(), "conv2.");
    append_prefixed(all, bn2_.named_parameters(), "bn2.");
    if (has_projection_) {
        append_prefixed(all, downsample_conv_->named_parameters(), "downsample.conv.");
        append_prefixed(all, downsample_bn_->named_parameters(), "downsample.bn.");
    }
    return collect_unique_named_parameters(all);
}

std::vector<NamedBuffer> ResidualBlock::named_buffers() {
    std::vector<NamedBuffer> all;
    append_prefixed(all, bn1_.named_buffers(), "bn1.");
    append_prefixed(all, bn2_.named_buffers(), "bn2.");
    if (has_projection_) {
        append_prefixed(all, downsample_bn_->named_buffers(), "downsample.bn.");
    }
    return collect_unique_named_buffers(all);
}

void ResidualBlock::set_training(bool training) {
    Module::set_training(training);
    conv1_.set_training(training);
    bn1_.set_training(training);
    act1_->set_training(training);
    conv2_.set_training(training);
    bn2_.set_training(training);
    if (has_projection_) {
        downsample_conv_->set_training(training);
        downsample_bn_->set_training(training);
    }
}

Eigen::Index ResidualBlock::in_channels() const noexcept {
    return in_channels_;
}

Eigen::Index ResidualBlock::out_channels() const noexcept {
    return out_channels_;
}

Eigen::Index ResidualBlock::stride() const noexcept {
    return stride_;
}

bool ResidualBlock::has_projection() const noexcept {
    return has_projection_;
}

}  // namespace ai
