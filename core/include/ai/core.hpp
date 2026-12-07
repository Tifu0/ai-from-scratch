/**
 * @file core.hpp
 * @brief Core library metadata and backend readiness queries.
 */

#pragma once

#include <string_view>

namespace ai {

/**
 * @brief Returns the semantic version of the ai_core library.
 * @return Semantic version string view (e.g. "0.1.0").
 */
[[nodiscard]] std::string_view version() noexcept;

/**
 * @brief Checks whether the linear algebra backend is ready for use.
 * @return True if the Eigen backend is available.
 */
[[nodiscard]] bool backend_ready() noexcept;

}  // namespace ai
