/**
 * @file init.hpp
 * @brief Weight initialization strategy definitions for trainable layers.
 */

#pragma once

#include <cstdint>

namespace ai {

/**
 * @brief Weight initialization strategy for trainable linear projections.
 */
enum class InitStrategy : std::uint8_t {
    He,     ///< Kaiming normal initialization with stddev sqrt(2 / in_features).
    Xavier  ///< Glorot normal initialization with stddev sqrt(2 / (in_features + out_features)).
};

}  // namespace ai
