/**
 * @file tensor.hpp
 * @brief Row-Major N-dimensional Tensor, type-safe IntTensor, Eigen::Map views, and batched_matmul.
 */

#pragma once

#include <Eigen/Core>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace ai {

/// Maximum supported tensor rank without heap shape allocations.
inline constexpr std::size_t kMaxTensorRank = 8;

/// Cache-line and SIMD alignment (bytes) guaranteed for owned tensor storage buffers.
inline constexpr std::size_t kTensorAlignment = 64;

namespace detail {

/**
 * @brief Minimal C++20 stateless allocator enforcing at least Alignment-byte heap alignment.
 * @tparam T Scalar element type allocated.
 * @tparam Alignment Minimum byte alignment (must be a non-zero power of two).
 */
template <typename T, std::size_t Alignment>
    requires((Alignment != 0) && ((Alignment & (Alignment - 1)) == 0))
struct AlignedAllocator {
    /// Element value type allocated by this allocator.
    using value_type = T;

    /// Default constructs the stateless allocator.
    constexpr AlignedAllocator() noexcept = default;

    /**
     * @brief Converting copy constructor supporting allocator rebinding.
     * @tparam U Source allocator element type.
     */
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    /**
     * @brief Rebinds the allocator to element type U keeping Alignment.
     * @tparam U Target element type.
     */
    template <typename U>
    struct rebind {
        /// Rebound allocator type for element U.
        using other = AlignedAllocator<U, Alignment>;
    };

    /**
     * @brief Allocates uninitialized storage aligned to at least Alignment bytes.
     * @param n Number of elements of type T to allocate.
     * @return Non-null aligned pointer to storage for n elements of type T.
     * @throws std::bad_array_new_length If n * sizeof(T) overflows std::size_t.
     * @throws std::bad_alloc If allocation fails.
     */
    [[nodiscard]] T* allocate(std::size_t n) const {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        constexpr std::size_t kEffectiveAlignment =
            (Alignment >= alignof(T)) ? Alignment : alignof(T);
        const std::size_t bytes = n * sizeof(T);
        return static_cast<T*>(::operator new(
            bytes == 0 ? std::size_t{1} : bytes, std::align_val_t{kEffectiveAlignment}));
    }

    /**
     * @brief Frees aligned storage previously allocated via allocate().
     * @param ptr Pointer previously returned by allocate().
     * @param n Element count passed to the matching allocate() call.
     */
    void deallocate(T* ptr, std::size_t n) const noexcept {
        static_cast<void>(n);
        if (ptr == nullptr) {
            return;
        }
        constexpr std::size_t kEffectiveAlignment =
            (Alignment >= alignof(T)) ? Alignment : alignof(T);
        ::operator delete(ptr, std::align_val_t{kEffectiveAlignment});
    }

    /**
     * @brief Default-initializes an element without zero-filling trivially default-constructible types.
     * @tparam U Target element type.
     * @param ptr Non-null destination address.
     */
    template <typename U>
    void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(ptr)) U;
    }

    /**
     * @brief Constructs an element in place by forwarding arguments to its constructor.
     * @tparam U Target element type.
     * @tparam Args Constructor argument types.
     * @param ptr Non-null destination address.
     * @param args Arguments forwarded to U's constructor.
     */
    template <typename U, typename... Args>
    void construct(U* ptr, Args&&... args) {
        ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
    }
};

/**
 * @brief Compares two AlignedAllocator instances of identical alignment for equality.
 * @tparam T Left element type.
 * @tparam U Right element type.
 * @tparam Alignment Byte alignment.
 * @return Always true because AlignedAllocator is stateless.
 */
template <typename T, typename U, std::size_t Alignment>
[[nodiscard]] constexpr bool operator==(const AlignedAllocator<T, Alignment>&,
                                        const AlignedAllocator<U, Alignment>&) noexcept {
    return true;
}

}  // namespace detail

/// Row-major Eigen matrix template parameterized by scalar type.
template <typename Scalar>
using RowMajorMatrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// Row-major float32 matrix type.
using RowMajorMatrixXf = RowMajorMatrix<float>;

/// Row-major int32 matrix type.
using RowMajorMatrixXi32 = RowMajorMatrix<std::int32_t>;

/**
 * @brief Stack-allocated shape descriptor supporting ranks 0 through kMaxTensorRank (8).
 *
 * Stores dimension extents inline with zero heap allocations and precomputes the
 * overflow-checked total element count.
 */
class TensorShape {
public:
    /**
     * @brief Constructs an empty rank-0 shape with zero elements.
     */
    TensorShape() noexcept = default;

    /**
     * @brief Constructs a shape from a braced list of dimension extents.
     * @param dims Dimension extents (length must not exceed kMaxTensorRank).
     * @throws std::invalid_argument If rank exceeds kMaxTensorRank or element count overflows.
     */
    TensorShape(std::initializer_list<std::size_t> dims);

    /**
     * @brief Constructs a shape from a span of dimension extents.
     * @param dims Span of dimension extents (length must not exceed kMaxTensorRank).
     * @throws std::invalid_argument If rank exceeds kMaxTensorRank or element count overflows.
     */
    explicit TensorShape(std::span<const std::size_t> dims);

    /**
     * @brief Returns the number of dimensions (0..kMaxTensorRank).
     * @return Tensor rank.
     */
    [[nodiscard]] std::size_t rank() const noexcept;

    /**
     * @brief Reports whether the shape contains zero elements (rank == 0 or any extent == 0).
     * @return True if numel() == 0; false otherwise.
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Returns the total number of scalar elements described by this shape.
     * @return Product of dimension extents (0 if rank == 0).
     */
    [[nodiscard]] std::size_t numel() const noexcept;

    /**
     * @brief Unchecked access to the extent along the specified axis.
     * @param axis Zero-based axis index (must satisfy axis < rank()).
     * @return Extent along axis.
     */
    [[nodiscard]] std::size_t operator[](std::size_t axis) const noexcept;

    /**
     * @brief Bounds-checked access to the extent along the specified axis.
     * @param axis Zero-based axis index.
     * @return Extent along axis.
     * @throws std::out_of_range If axis >= rank().
     */
    [[nodiscard]] std::size_t at(std::size_t axis) const;

    /**
     * @brief Returns a non-owning span over the active dimension extents.
     * @return Span of length rank().
     */
    [[nodiscard]] std::span<const std::size_t> dims() const noexcept;

    /**
     * @brief Computes standard compact Row-Major strides in elements for this shape.
     * @return Fixed-capacity array whose first rank() entries hold Row-Major strides.
     */
    [[nodiscard]] std::array<std::size_t, kMaxTensorRank> row_major_strides() const noexcept;

    /**
     * @brief Compares two TensorShape values for exact rank and extent equality.
     * @param other Shape to compare against.
     * @return True if both shapes have equal rank and matching extents on all axes.
     */
    [[nodiscard]] bool operator==(const TensorShape& other) const noexcept;

private:
    void init_from_span(std::span<const std::size_t> dims_span);

    std::array<std::size_t, kMaxTensorRank> dims_{};
    std::size_t rank_{0};
    std::size_t numel_{0};
};

/**
 * @brief Row-Major N-dimensional tensor supporting O(1) zero-copy views and Eigen::Map projections.
 *
 * Explicitly restricted to float (ai::Tensor) and std::int32_t (ai::IntTensor) with no
 * implicit or explicit cross-type conversions. Copy and move operations behave as lightweight
 * handles over shared storage; deep copies are performed explicitly via clone().
 *
 * @tparam Scalar Element type (strictly float or std::int32_t).
 */
template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
class BasicTensor {
public:
    /// Element scalar type stored in this tensor.
    using value_type = Scalar;
    /// Mutable Eigen::Map view over a contiguous Row-Major 2D slice.
    using MatrixMap = Eigen::Map<RowMajorMatrix<Scalar>>;
    /// Read-only Eigen::Map view over a contiguous Row-Major 2D slice.
    using ConstMatrixMap = Eigen::Map<const RowMajorMatrix<Scalar>>;
    /// Mutable Eigen::Map view over a contiguous 1D vector.
    using VectorMap = Eigen::Map<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>>;
    /// Read-only Eigen::Map view over a contiguous 1D vector.
    using ConstVectorMap = Eigen::Map<const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>>;

    /**
     * @brief Constructs an empty rank-0 tensor with null data pointer.
     */
    BasicTensor() noexcept = default;

    /**
     * @brief Allocates a zero-initialized contiguous Row-Major tensor with the given shape.
     * @param shape Logical tensor shape (may be empty).
     */
    explicit BasicTensor(const TensorShape& shape);

    /**
     * @brief Allocates a contiguous Row-Major tensor initialized to fill_value.
     * @param shape Logical tensor shape.
     * @param fill_value Scalar value written to every element.
     */
    BasicTensor(const TensorShape& shape, Scalar fill_value);

    /**
     * @brief Constructs a contiguous Row-Major tensor taking ownership of data.
     * @param shape Logical tensor shape whose numel() must match data.size().
     * @param data Row-Major flat scalar buffer moved into internal storage.
     * @throws std::invalid_argument If data.size() != shape.numel().
     */
    BasicTensor(const TensorShape& shape, std::vector<Scalar> data);

    /**
     * @brief Allocates a contiguous 64-byte-aligned Row-Major tensor without zero-initializing elements.
     *
     * Intended strictly for write-only destinations where the entire buffer is guaranteed to be
     * overwritten before any element is read. Elements contain indeterminate values until written.
     * Returns an empty tensor with data() == nullptr when shape.empty() is true.
     *
     * @param shape Logical tensor shape (may be empty).
     * @return Contiguous Row-Major tensor with uninitialized storage.
     */
    [[nodiscard]] static BasicTensor uninitialized(const TensorShape& shape);

    /**
     * @brief Returns the logical tensor shape descriptor.
     * @return Const reference to the TensorShape.
     */
    [[nodiscard]] const TensorShape& shape() const noexcept;

    /**
     * @brief Returns the number of dimensions (0..kMaxTensorRank).
     * @return Tensor rank.
     */
    [[nodiscard]] std::size_t rank() const noexcept;

    /**
     * @brief Returns the extent along the given axis with bounds checking.
     * @param axis Zero-based axis index.
     * @return Extent along axis.
     * @throws std::out_of_range If axis >= rank().
     */
    [[nodiscard]] std::size_t dim(std::size_t axis) const;

    /**
     * @brief Returns a non-owning span over the per-axis strides in scalar elements.
     * @return Span of length rank().
     */
    [[nodiscard]] std::span<const std::size_t> strides() const noexcept;

    /**
     * @brief Returns the total number of logical scalar elements.
     * @return Element count (0 if empty).
     */
    [[nodiscard]] std::size_t numel() const noexcept;

    /**
     * @brief Returns the element offset into the underlying storage buffer.
     * @return Offset in scalar elements from the start of storage.
     */
    [[nodiscard]] std::size_t storage_offset() const noexcept;

    /**
     * @brief Reports whether the tensor contains zero elements.
     * @return True if numel() == 0; false otherwise.
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Reports whether logical Row-Major traversal matches compact unit-stride memory.
     * @return True if empty or compactly laid out in Row-Major order; false otherwise.
     */
    [[nodiscard]] bool is_contiguous() const noexcept;

    /**
     * @brief Returns a mutable pointer to the first logical element in storage.
     * @return Pointer to storage + storage_offset(), or nullptr if empty().
     */
    [[nodiscard]] Scalar* data() noexcept;

    /**
     * @brief Returns a read-only pointer to the first logical element in storage.
     * @return Const pointer to storage + storage_offset(), or nullptr if empty().
     */
    [[nodiscard]] const Scalar* data() const noexcept;

    /**
     * @brief Checked mutable scalar access at multi-index, supporting strided views.
     * @param indices Multi-index span of length rank().
     * @return Mutable reference to the scalar element.
     * @throws std::invalid_argument If indices.size() != rank().
     * @throws std::out_of_range If any index >= dim(axis).
     */
    [[nodiscard]] Scalar& at(std::span<const std::size_t> indices);

    /**
     * @brief Checked read-only scalar access at multi-index, supporting strided views.
     * @param indices Multi-index span of length rank().
     * @return Const reference to the scalar element.
     * @throws std::invalid_argument If indices.size() != rank().
     * @throws std::out_of_range If any index >= dim(axis).
     */
    [[nodiscard]] const Scalar& at(std::span<const std::size_t> indices) const;

    /**
     * @brief Checked mutable scalar access from a braced multi-index list.
     * @param indices Braced multi-index list of length rank().
     * @return Mutable reference to the scalar element.
     * @throws std::invalid_argument If indices.size() != rank().
     * @throws std::out_of_range If any index >= dim(axis).
     */
    [[nodiscard]] Scalar& at(std::initializer_list<std::size_t> indices);

    /**
     * @brief Checked read-only scalar access from a braced multi-index list.
     * @param indices Braced multi-index list of length rank().
     * @return Const reference to the scalar element.
     * @throws std::invalid_argument If indices.size() != rank().
     * @throws std::out_of_range If any index >= dim(axis).
     */
    [[nodiscard]] const Scalar& at(std::initializer_list<std::size_t> indices) const;

    /**
     * @brief Projects a contiguous non-empty tensor onto an O(1) mutable Row-Major Eigen::Map.
     * @param rows Number of matrix rows (must be > 0).
     * @param cols Number of matrix columns (must be > 0, with rows * cols == numel()).
     * @return Zero-copy Eigen::Map over data().
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If empty(), rows <= 0, cols <= 0, or rows * cols != numel().
     */
    [[nodiscard]] MatrixMap as_row_major_matrix(Eigen::Index rows, Eigen::Index cols);

    /**
     * @brief Projects a contiguous non-empty tensor onto an O(1) read-only Row-Major Eigen::Map.
     * @param rows Number of matrix rows (must be > 0).
     * @param cols Number of matrix columns (must be > 0, with rows * cols == numel()).
     * @return Zero-copy const Eigen::Map over data().
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If empty(), rows <= 0, cols <= 0, or rows * cols != numel().
     */
    [[nodiscard]] ConstMatrixMap as_row_major_matrix(Eigen::Index rows, Eigen::Index cols) const;

    /**
     * @brief Collapses leading dimensions (d_0, ..., d_{k-2}, D) into an O(1) (N_leading, D) view.
     * @return Zero-copy mutable Row-Major Eigen::Map of shape (N_leading, D).
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If empty() or rank() < 2.
     */
    [[nodiscard]] MatrixMap flatten_last_dim();

    /**
     * @brief Collapses leading dimensions (d_0, ..., d_{k-2}, D) into an O(1) const (N_leading, D) view.
     * @return Zero-copy const Row-Major Eigen::Map of shape (N_leading, D).
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If empty() or rank() < 2.
     */
    [[nodiscard]] ConstMatrixMap flatten_last_dim() const;

    /**
     * @brief Projects a contiguous 1D non-empty tensor onto an O(1) mutable Eigen vector view.
     * @return Zero-copy Eigen::Map vector of length numel().
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If empty() or rank() != 1.
     */
    [[nodiscard]] VectorMap as_vector();

    /**
     * @brief Projects a contiguous 1D non-empty tensor onto an O(1) const Eigen vector view.
     * @return Zero-copy const Eigen::Map vector of length numel().
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If empty() or rank() != 1.
     */
    [[nodiscard]] ConstVectorMap as_vector() const;

    /**
     * @brief Returns a zero-copy reshaped view sharing underlying storage on contiguous tensors.
     * @param new_shape Target shape with numel() equal to this->numel().
     * @return Tensor sharing storage and data() with new_shape.
     * @throws std::logic_error If !is_contiguous().
     * @throws std::invalid_argument If new_shape.numel() != numel() or emptiness mismatches.
     */
    [[nodiscard]] BasicTensor view(const TensorShape& new_shape) const;

    /**
     * @brief Returns a tensor with new_shape, zero-copy when contiguous or materialized otherwise.
     * @param new_shape Target shape with numel() equal to this->numel().
     * @return Tensor with new_shape (zero-copy via view() if is_contiguous()).
     * @throws std::invalid_argument If new_shape.numel() != numel() or emptiness mismatches.
     */
    [[nodiscard]] BasicTensor reshape(const TensorShape& new_shape) const;

    /**
     * @brief Returns an O(1) zero-copy view with axes reordered according to axes.
     * @param axes Permutation of [0, rank() - 1] of length rank().
     * @return Strided tensor view sharing storage.
     * @throws std::invalid_argument If rank() == 0, axes.size() != rank(), or axes is not a valid permutation.
     */
    [[nodiscard]] BasicTensor permute(std::span<const std::size_t> axes) const;

    /**
     * @brief Returns an O(1) zero-copy view with axes reordered from a braced axis list.
     * @param axes Braced permutation of [0, rank() - 1] of length rank().
     * @return Strided tensor view sharing storage.
     * @throws std::invalid_argument If rank() == 0, axes.size() != rank(), or axes is not a valid permutation.
     */
    [[nodiscard]] BasicTensor permute(std::initializer_list<std::size_t> axes) const;

    /**
     * @brief Returns an O(1) zero-copy sub-range view along the specified axis.
     * @param axis Axis index in [0, rank() - 1].
     * @param start Inclusive start index along axis.
     * @param end Exclusive end index along axis (must satisfy start < end <= dim(axis)).
     * @return Sliced view sharing storage with updated storage_offset() and extent.
     * @throws std::out_of_range If axis >= rank() or end > dim(axis).
     * @throws std::invalid_argument If start >= end.
     */
    [[nodiscard]] BasicTensor slice(std::size_t axis, std::size_t start, std::size_t end) const;

    /**
     * @brief Returns a contiguous Row-Major tensor with identical logical values.
     * @return *this O(1) if is_contiguous() already holds; otherwise a newly materialized copy.
     */
    [[nodiscard]] BasicTensor contiguous() const;

    /**
     * @brief Allocates a fresh exclusive contiguous Row-Major copy of logical elements.
     * @return Deep-copied independent tensor.
     */
    [[nodiscard]] BasicTensor clone() const;

    /**
     * @brief Resizes the tensor to new_shape, reusing storage capacity when exclusively owned.
     * @param new_shape Target logical shape (contents after resize are unspecified unless empty).
     */
    void resize_in_place(const TensorShape& new_shape);

    /**
     * @brief Copies logical elements from src, reusing exclusive buffer capacity when sufficient.
     * @param src Source tensor (contiguous or strided) whose shape and values are copied.
     */
    void copy_from(const BasicTensor& src);

    /**
     * @brief Overwrites every logical element in this tensor/view with value.
     * @param value Scalar fill value.
     */
    void fill(Scalar value);

private:
    using StorageVector = std::vector<Scalar, detail::AlignedAllocator<Scalar, kTensorAlignment>>;

    std::size_t flat_offset(std::span<const std::size_t> indices) const;

    TensorShape shape_{};
    std::array<std::size_t, kMaxTensorRank> strides_{};
    std::size_t offset_{0};
    bool contiguous_{true};
    std::shared_ptr<StorageVector> storage_{};
};

extern template class BasicTensor<float>;
extern template class BasicTensor<std::int32_t>;

/// Floating-point N-dimensional Row-Major tensor used for activations, weights, and gradients.
using Tensor = BasicTensor<float>;

/// Type-safe 32-bit signed integer N-dimensional tensor for token IDs and class targets.
using IntTensor = BasicTensor<std::int32_t>;

/**
 * @brief Gradient pair returned by batched_matmul_backward().
 */
struct BatchedMatmulGrads {
    Tensor d_lhs;  ///< Gradient with respect to the left-hand operand.
    Tensor d_rhs;  ///< Gradient with respect to the right-hand operand.
};

/**
 * @brief Computes batched matrix multiplication for 3D (B, M, K) x (B, K, N) or 4D (B, H, M, K) x (B, H, K, N).
 * @param lhs Left-hand operand of rank 3 or 4.
 * @param rhs Right-hand operand matching rank and leading batch dimensions of lhs, with inner K match.
 * @return Contiguous Row-Major product tensor of shape (batch..., M, N).
 * @throws std::invalid_argument If operands are empty, ranks are not both 3 or both 4, batch
 *         dimensions differ, or lhs.dim(rank - 1) != rhs.dim(rank - 2).
 */
[[nodiscard]] Tensor batched_matmul(const Tensor& lhs, const Tensor& rhs);

/**
 * @brief Computes analytical input gradients for 3D or 4D batched_matmul().
 * @param grad_output Upstream gradient tensor of shape (batch..., M, N).
 * @param lhs Forward left-hand operand of shape (batch..., M, K).
 * @param rhs Forward right-hand operand of shape (batch..., K, N).
 * @return BatchedMatmulGrads containing d_lhs (batch..., M, K) and d_rhs (batch..., K, N).
 * @throws std::invalid_argument If any tensor is empty or shapes violate batched_matmul contracts.
 */
[[nodiscard]] BatchedMatmulGrads batched_matmul_backward(const Tensor& grad_output,
                                                         const Tensor& lhs,
                                                         const Tensor& rhs);

}  // namespace ai
