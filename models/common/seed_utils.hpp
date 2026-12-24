/**
 * @file seed_utils.hpp
 * @brief Deterministic SplitMix32 seed mixing utilities shared across model targets.
 */

#pragma once

#include <cstdint>

namespace ai::models {

/**
 * @brief Applies the bijective SplitMix32 finalizer to a 32-bit unsigned seed state.
 * @param state Input 32-bit unsigned state value.
 * @return Mixed 32-bit unsigned seed value.
 */
[[nodiscard]] inline std::uint32_t splitmix32(std::uint32_t state) noexcept {
    state = (state ^ (state >> 16U)) * 0x85EBCA6BU;
    state = (state ^ (state >> 13U)) * 0xC2B2AE35U;
    return state ^ (state >> 16U);
}

/**
 * @brief Derives a distinct deterministic 32-bit seed from a base seed and layer index.
 *
 * Uses a Weyl sequence step followed by splitmix32() to guarantee reproducible, uncorrelated
 * child seeds across layers and modules.
 *
 * @param base_seed Base 32-bit unsigned seed.
 * @param index Zero-based sequential module or layer index.
 * @return Derived deterministic 32-bit unsigned seed.
 */
[[nodiscard]] inline std::uint32_t derive_seed(std::uint32_t base_seed,
                                               std::uint32_t index) noexcept {
    return splitmix32(base_seed + index * 0x9E3779B9U);
}

}  // namespace ai::models
