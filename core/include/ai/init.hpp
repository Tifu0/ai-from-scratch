/**
 * @file init.hpp
 * @brief Weight initialization strategy definitions for trainable layers.
 */

#pragma once

namespace ai {

/**
 * @brief Weight initialization strategy for trainable linear projections.
 */
enum class InitStrategy {
    He,     ///< Kaiming normal initialization with stddev sqrt(2 / in_features).
    Xavier  ///< Glorot normal initialization with stddev sqrt(2 / (in_features + out_features)).
};

}  // namespace ai
