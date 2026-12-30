#include "ai/core.hpp"

namespace ai {

std::string_view version() noexcept {
    return "1.0.0";
}

bool backend_ready() noexcept {
    return true;
}

}  // namespace ai
