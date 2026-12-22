#include "cnn_model.hpp"

#include "ai/blocks.hpp"
#include "ai/conv2d.hpp"
#include "ai/linear.hpp"
#include "ai/normalization.hpp"
#include "ai/pooling.hpp"
#include "ai/spatial.hpp"
#include "seed_utils.hpp"

#include <limits>
#include <stdexcept>

namespace ai::cnn {

namespace {

void add_conv_bn_act(ai::Sequential& model,
                     Eigen::Index in_channels,
                     Eigen::Index out_channels,
                     ai::InitStrategy init,
                     ActivationType activation,
                     std::uint32_t seed) {
    model.add<ai::Conv2D>(in_channels,
                          out_channels,
                          ai::Size2D(3),
                          init,
                          seed,
                          ai::Conv2DOptions{.stride = ai::Size2D(1),
                                            .padding = ai::Size2D(1),
                                            .dilation = ai::Size2D(1),
                                            .use_bias = false});
    model.add<ai::BatchNorm2D>(out_channels);
    model.add(ai::make_activation(activation));
}

std::unique_ptr<ai::Sequential> build_lenet(const CNNConfig& config) {
    if (config.image_h < 12 || config.image_w < 12) {
        throw std::invalid_argument("LeNet requires image_h >= 12 and image_w >= 12");
    }

    const Eigen::Index h2 = (config.image_h / 2 - 4) / 2;
    const Eigen::Index w2 = (config.image_w / 2 - 4) / 2;
    if (h2 <= 0 || w2 <= 0) {
        throw std::invalid_argument("Computed LeNet spatial dimensions must be positive");
    }
    const Eigen::Index max_idx = std::numeric_limits<Eigen::Index>::max();
    if (h2 > max_idx / w2 || (h2 * w2) > max_idx / 16) {
        throw std::invalid_argument("LeNet flattened feature dimension overflows Eigen::Index");
    }
    const Eigen::Index flat_dim = 16 * h2 * w2;

    const ai::InitStrategy init = ai::recommended_init(config.activation);
    std::uint32_t seed_idx = 0U;
    auto model = std::make_unique<ai::Sequential>();

    model->add<ai::Conv2D>(config.in_channels,
                           6,
                           ai::Size2D(5),
                           init,
                           ai::models::derive_seed(config.seed, seed_idx++),
                           ai::Conv2DOptions{.stride = ai::Size2D(1),
                                             .padding = ai::Size2D(2),
                                             .dilation = ai::Size2D(1),
                                             .use_bias = true});
    model->add(ai::make_activation(config.activation));
    model->add<ai::AvgPool2D>(ai::Size2D(2), ai::Size2D(2));

    model->add<ai::Conv2D>(6,
                           16,
                           ai::Size2D(5),
                           init,
                           ai::models::derive_seed(config.seed, seed_idx++),
                           ai::Conv2DOptions{.stride = ai::Size2D(1),
                                             .padding = ai::Size2D(0),
                                             .dilation = ai::Size2D(1),
                                             .use_bias = true});
    model->add(ai::make_activation(config.activation));
    model->add<ai::AvgPool2D>(ai::Size2D(2), ai::Size2D(2));

    model->add<ai::Flatten>();
    model->add<ai::Linear>(
        flat_dim, 120, init, ai::models::derive_seed(config.seed, seed_idx++), true);
    model->add(ai::make_activation(config.activation));
    model->add<ai::Linear>(120, 84, init, ai::models::derive_seed(config.seed, seed_idx++), true);
    model->add(ai::make_activation(config.activation));
    model->add<ai::Linear>(84,
                           config.num_classes,
                           ai::InitStrategy::Xavier,
                           ai::models::derive_seed(config.seed, seed_idx),
                           true);
    return model;
}

std::unique_ptr<ai::Sequential> build_convnet(const CNNConfig& config) {
    if (config.image_h < 4 || config.image_w < 4) {
        throw std::invalid_argument("ConvNet requires image_h >= 4 and image_w >= 4");
    }

    const ai::InitStrategy init = ai::recommended_init(config.activation);
    std::uint32_t seed_idx = 0U;
    auto model = std::make_unique<ai::Sequential>();

    add_conv_bn_act(*model,
                    config.in_channels,
                    16,
                    init,
                    config.activation,
                    ai::models::derive_seed(config.seed, seed_idx++));
    model->add<ai::MaxPool2D>(ai::Size2D(2), ai::Size2D(2));

    add_conv_bn_act(
        *model, 16, 32, init, config.activation, ai::models::derive_seed(config.seed, seed_idx++));
    model->add<ai::MaxPool2D>(ai::Size2D(2), ai::Size2D(2));

    add_conv_bn_act(
        *model, 32, 64, init, config.activation, ai::models::derive_seed(config.seed, seed_idx++));
    model->add<ai::AdaptiveAvgPool2D>(ai::Size2D(1));
    model->add<ai::Flatten>();
    model->add<ai::Linear>(64,
                           config.num_classes,
                           ai::InitStrategy::Xavier,
                           ai::models::derive_seed(config.seed, seed_idx),
                           true);
    return model;
}

std::unique_ptr<ai::Sequential> build_mini_resnet(const CNNConfig& config) {
    const ai::InitStrategy init = ai::recommended_init(config.activation);
    std::uint32_t seed_idx = 0U;
    auto model = std::make_unique<ai::Sequential>();

    add_conv_bn_act(*model,
                    config.in_channels,
                    16,
                    init,
                    config.activation,
                    ai::models::derive_seed(config.seed, seed_idx++));

    // ResidualBlock omits post-addition activation by contract, so append activation explicitly.
    model->add<ai::ResidualBlock>(
        16, 16, ai::models::derive_seed(config.seed, seed_idx++), 1, config.activation);
    model->add(ai::make_activation(config.activation));

    model->add<ai::ResidualBlock>(
        16, 32, ai::models::derive_seed(config.seed, seed_idx++), 2, config.activation);
    model->add(ai::make_activation(config.activation));

    model->add<ai::ResidualBlock>(
        32, 64, ai::models::derive_seed(config.seed, seed_idx++), 2, config.activation);
    model->add(ai::make_activation(config.activation));

    model->add<ai::AdaptiveAvgPool2D>(ai::Size2D(1));
    model->add<ai::Flatten>();
    model->add<ai::Linear>(64,
                           config.num_classes,
                           ai::InitStrategy::Xavier,
                           ai::models::derive_seed(config.seed, seed_idx),
                           true);
    return model;
}

}  // namespace

std::string_view to_string(CNNArch arch) noexcept {
    switch (arch) {
        case CNNArch::LeNet:
            return "lenet";
        case CNNArch::ConvNet:
            return "convnet";
        case CNNArch::MiniResNet:
            return "mini_resnet";
    }
    return "unknown";
}

std::unique_ptr<ai::Sequential> build_cnn(const CNNConfig& config) {
    if (config.in_channels <= 0) {
        throw std::invalid_argument("CNNConfig::in_channels must be > 0");
    }
    if (config.image_h <= 0 || config.image_w <= 0) {
        throw std::invalid_argument("CNNConfig::image_h and image_w must be > 0");
    }
    if (config.num_classes < 1) {
        throw std::invalid_argument("CNNConfig::num_classes must be >= 1");
    }
    if (ai::to_string(config.activation) == "unknown") {
        throw std::invalid_argument("CNNConfig::activation is not a valid ActivationType");
    }

    switch (config.arch) {
        case CNNArch::LeNet:
            return build_lenet(config);
        case CNNArch::ConvNet:
            return build_convnet(config);
        case CNNArch::MiniResNet:
            return build_mini_resnet(config);
    }
    throw std::invalid_argument("CNNConfig::arch is not a valid CNNArch");
}

}  // namespace ai::cnn
