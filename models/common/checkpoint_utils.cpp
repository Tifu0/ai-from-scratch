#include "checkpoint_utils.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ai::models {

void require_metadata_match(const ai::io::Metadata& loaded,
                            const ai::io::Metadata& expected,
                            const std::string& key) {
    const auto it = loaded.find(key);
    if (it == loaded.end()) {
        throw std::invalid_argument("Resume checkpoint is missing required metadata key '" + key +
                                    "'");
    }
    const std::string& want = expected.at(key);
    if (it->second != want) {
        throw std::invalid_argument("Resume checkpoint metadata mismatch for '" + key +
                                    "' (checkpoint='" + it->second + "', cli='" + want + "')");
    }
}

void require_all_metadata_match(const ai::io::Metadata& loaded, const ai::io::Metadata& expected) {
    for (const auto& [key, value] : expected) {
        static_cast<void>(value);
        require_metadata_match(loaded, expected, key);
    }
}

ai::io::Metadata build_epoch_checkpoint_metadata(const ai::io::Metadata& base_metadata,
                                                 int epoch,
                                                 float best_loss,
                                                 std::optional<float> best_metric) {
    ai::io::Metadata meta = base_metadata;
    meta["epoch"] = std::to_string(epoch);
    meta["best_loss"] = format_float_roundtrip(best_loss);
    if (best_metric.has_value()) {
        meta["best_metric"] = format_float_roundtrip(*best_metric);
    }
    return meta;
}

bool maybe_save_best(ai::Module& model,
                     const ai::Optimizer& optimizer,
                     const ai::LRScheduler* scheduler,
                     const std::optional<std::filesystem::path>& save_path,
                     float monitored_loss,
                     float& best_loss,
                     bool& saved_checkpoint,
                     const std::function<ai::io::Metadata(float)>& build_metadata) {
    if (!std::isfinite(monitored_loss) || !(monitored_loss < best_loss)) {
        return false;
    }
    if (save_path.has_value()) {
        if (!build_metadata) {
            throw std::invalid_argument(
                "maybe_save_best requires a metadata callback when save_path is engaged");
        }
        const ai::io::Metadata meta = build_metadata(monitored_loss);
        ai::io::save_checkpoint(*save_path, model, &optimizer, scheduler, meta);
        saved_checkpoint = true;
    }
    best_loss = monitored_loss;
    return true;
}

int parse_metadata_epoch(const ai::io::Metadata& loaded) {
    const auto it = loaded.find("epoch");
    if (it == loaded.end()) {
        throw std::invalid_argument("Resume checkpoint is missing required metadata key 'epoch'");
    }
    int epoch = 0;
    const std::string_view sv(it->second);
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), epoch);
    if (ec != std::errc{} || ptr != sv.data() + sv.size() || epoch < 0) {
        throw std::invalid_argument("Resume checkpoint contains invalid 'epoch' metadata: '" +
                                    it->second + "'");
    }
    return epoch;
}

float parse_metadata_best_loss(const ai::io::Metadata& loaded) {
    const auto it = loaded.find("best_loss");
    if (it == loaded.end()) {
        return std::numeric_limits<float>::infinity();
    }
    float value = std::numeric_limits<float>::infinity();
    const std::string_view sv(it->second);
    const auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), value, std::chars_format::general);
    const bool valid_subnormal =
        (ec == std::errc::result_out_of_range && value != 0.0f && std::isfinite(value));
    if ((ec != std::errc{} && !valid_subnormal) || ptr != sv.data() + sv.size() ||
        std::isnan(value) || value == -std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("Resume checkpoint contains invalid 'best_loss' metadata: '" +
                                    it->second + "'");
    }
    return value;
}

std::string format_float_roundtrip(float value) {
    std::array<char, 64> buf{};
    const auto [ptr, ec] =
        std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::general);
    if (ec != std::errc{}) {
        throw std::runtime_error("Failed to format float metadata value");
    }
    return std::string(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
}

}  // namespace ai::models
