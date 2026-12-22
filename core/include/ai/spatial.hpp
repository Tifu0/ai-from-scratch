/**
 * @file spatial.hpp
 * @brief Lightweight 2D spatial extent pair shared by convolution, pooling, and crop operators.
 */

#pragma once

#include <Eigen/Core>

namespace ai {

/**
 * @brief Signed 2D spatial pair (height, width) for kernel, stride, padding, dilation, and output sizes.
 *
 * Uses Eigen::Index so negative arguments are rejected explicitly at runtime rather than wrapping
 * to large unsigned values. Supports single-value construction for square dimensions.
 */
struct Size2D {
    Eigen::Index h{1};  ///< Spatial extent along the vertical (height) axis.
    Eigen::Index w{1};  ///< Spatial extent along the horizontal (width) axis.

    /**
     * @brief Default-constructs a unit spatial pair {1, 1}.
     */
    constexpr Size2D() noexcept = default;

    /**
     * @brief Constructs a square spatial pair {hw, hw}.
     * @param hw Shared extent for both height and width axes.
     */
    constexpr Size2D(Eigen::Index hw) noexcept : h(hw), w(hw) {}

    /**
     * @brief Constructs a rectangular spatial pair {height, width}.
     * @param height Extent along the vertical axis.
     * @param width Extent along the horizontal axis.
     */
    constexpr Size2D(Eigen::Index height, Eigen::Index width) noexcept : h(height), w(width) {}

    /**
     * @brief Compares two Size2D values for exact height and width equality.
     * @param other Pair to compare against.
     * @return True if both h and w are equal; false otherwise.
     */
    [[nodiscard]] constexpr bool operator==(const Size2D& other) const noexcept = default;
};

}  // namespace ai
