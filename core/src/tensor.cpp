#include "ai/tensor.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ai {

namespace {

std::size_t max_tensor_elements() noexcept {
    constexpr std::size_t kMaxSizeT = std::numeric_limits<std::size_t>::max();
    constexpr std::size_t kMaxEigenIndex =
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max());
    return std::min(kMaxSizeT, kMaxEigenIndex);
}

template <typename Scalar>
std::size_t compute_linear_storage_index(const TensorShape& shape,
                                         const std::array<std::size_t, kMaxTensorRank>& strides,
                                         std::size_t offset,
                                         std::span<const std::size_t> indices) {
    if (indices.size() != shape.rank()) {
        throw std::invalid_argument("Tensor::at multi-index length must match tensor rank");
    }
    std::size_t linear = offset;
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        const std::size_t idx = indices[axis];
        if (idx >= shape[axis]) {
            throw std::out_of_range("Tensor::at index out of bounds");
        }
        linear += idx * strides[axis];
    }
    return linear;
}

bool compute_is_contiguous(const TensorShape& shape,
                           const std::array<std::size_t, kMaxTensorRank>& strides) noexcept {
    if (shape.empty()) {
        return true;
    }
    std::size_t expected = 1;
    for (std::size_t rev = shape.rank(); rev > 0; --rev) {
        const std::size_t axis = rev - 1;
        const std::size_t extent = shape[axis];
        if (extent > 1) {
            if (strides[axis] != expected) {
                return false;
            }
            expected *= extent;
        }
    }
    return true;
}

template <typename Scalar>
void copy_strided_to_compact(const TensorShape& shape,
                             const std::array<std::size_t, kMaxTensorRank>& src_strides,
                             const Scalar* src_base,
                             Scalar* dst_base) {
    if (shape.empty()) {
        return;
    }

    const std::size_t rank = shape.rank();
    if (rank == 1) {
        const std::size_t n = shape[0];
        const std::size_t s = src_strides[0];
        if (s == 1) {
            std::memcpy(dst_base, src_base, n * sizeof(Scalar));
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                dst_base[i] = src_base[i * s];
            }
        }
        return;
    }

    const std::size_t inner_len = shape[rank - 1];
    const std::size_t inner_stride = src_strides[rank - 1];
    const std::size_t outer_count = shape.numel() / inner_len;

    std::array<std::size_t, kMaxTensorRank> outer_idx{};
    std::size_t src_outer_offset = 0;

    for (std::size_t outer = 0; outer < outer_count; ++outer) {
        const Scalar* src_row = src_base + src_outer_offset;
        Scalar* dst_row = dst_base + outer * inner_len;
        if (inner_stride == 1) {
            std::memcpy(dst_row, src_row, inner_len * sizeof(Scalar));
        } else {
            for (std::size_t j = 0; j < inner_len; ++j) {
                dst_row[j] = src_row[j * inner_stride];
            }
        }

        for (std::size_t rev = rank - 1; rev > 0; --rev) {
            const std::size_t axis = rev - 1;
            outer_idx[axis] += 1;
            src_outer_offset += src_strides[axis];
            if (outer_idx[axis] < shape[axis]) {
                break;
            }
            src_outer_offset -= outer_idx[axis] * src_strides[axis];
            outer_idx[axis] = 0;
        }
    }
}

void validate_batched_matmul_pair(const Tensor& lhs,
                                  const Tensor& rhs,
                                  const char* caller_name) {
    if (lhs.empty() || rhs.empty()) {
        throw std::invalid_argument(
            std::string(caller_name) + " requires non-empty input tensors");
    }
    if (lhs.rank() != rhs.rank() || (lhs.rank() != 3 && lhs.rank() != 4)) {
        throw std::invalid_argument(
            std::string(caller_name) + " supports only matching 3D or 4D tensors");
    }
    const std::size_t r = lhs.rank();
    for (std::size_t axis = 0; axis < r - 2; ++axis) {
        if (lhs.dim(axis) != rhs.dim(axis)) {
            throw std::invalid_argument(
                std::string(caller_name) + " batch dimensions must match");
        }
    }
    if (lhs.dim(r - 1) != rhs.dim(r - 2)) {
        throw std::invalid_argument(
            std::string(caller_name) + " inner matrix dimensions must match");
    }
}

#ifdef _OPENMP
int compute_batch_threads(Eigen::Index batch_count) noexcept {
    if (batch_count > 1) {
        const int max_threads = omp_get_max_threads();
        const Eigen::Index capped = static_cast<Eigen::Index>(max_threads > 0 ? max_threads : 1);
        return static_cast<int>(std::min<Eigen::Index>(batch_count, capped));
    }
    return 1;
}
#endif

}  // namespace

TensorShape::TensorShape(std::initializer_list<std::size_t> dims_list) {
    init_from_span(std::span<const std::size_t>(dims_list.begin(), dims_list.size()));
}

TensorShape::TensorShape(std::span<const std::size_t> dims_span) {
    init_from_span(dims_span);
}

void TensorShape::init_from_span(std::span<const std::size_t> dims_span) {
    if (dims_span.size() > kMaxTensorRank) {
        throw std::invalid_argument("TensorShape rank exceeds kMaxTensorRank (8)");
    }
    rank_ = dims_span.size();
    if (rank_ == 0) {
        numel_ = 0;
        return;
    }

    const std::size_t limit = max_tensor_elements();
    std::size_t product = 1;
    for (std::size_t i = 0; i < rank_; ++i) {
        const std::size_t extent = dims_span[i];
        if (extent > limit) {
            throw std::invalid_argument("TensorShape dimension exceeds Eigen::Index limit");
        }
        dims_[i] = extent;
        if (extent == 0) {
            product = 0;
        } else if (product > 0) {
            if (product > limit / extent) {
                throw std::invalid_argument("TensorShape element count overflows");
            }
            product *= extent;
        }
    }
    numel_ = product;
}

std::size_t TensorShape::rank() const noexcept {
    return rank_;
}

bool TensorShape::empty() const noexcept {
    return numel_ == 0;
}

std::size_t TensorShape::numel() const noexcept {
    return numel_;
}

std::size_t TensorShape::operator[](std::size_t axis) const noexcept {
    return dims_[axis];
}

std::size_t TensorShape::at(std::size_t axis) const {
    if (axis >= rank_) {
        throw std::out_of_range("TensorShape::at axis out of range");
    }
    return dims_[axis];
}

std::span<const std::size_t> TensorShape::dims() const noexcept {
    return std::span<const std::size_t>(dims_.data(), rank_);
}

std::array<std::size_t, kMaxTensorRank> TensorShape::row_major_strides() const noexcept {
    std::array<std::size_t, kMaxTensorRank> result{};
    if (rank_ == 0) {
        return result;
    }
    std::size_t stride = 1;
    for (std::size_t rev = rank_; rev > 0; --rev) {
        const std::size_t axis = rev - 1;
        result[axis] = stride;
        stride *= dims_[axis];
    }
    return result;
}

bool TensorShape::operator==(const TensorShape& other) const noexcept {
    if (rank_ != other.rank_) {
        return false;
    }
    return std::equal(dims_.begin(),
                      dims_.begin() + static_cast<std::ptrdiff_t>(rank_),
                      other.dims_.begin());
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar>::BasicTensor(const TensorShape& shape)
    : shape_(shape),
      strides_(shape.row_major_strides()),
      offset_(0),
      contiguous_(true),
      storage_(shape.numel() > 0 ? std::make_shared<StorageVector>(shape.numel(), Scalar{0})
                                 : nullptr) {}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar>::BasicTensor(const TensorShape& shape, Scalar fill_value)
    : shape_(shape),
      strides_(shape.row_major_strides()),
      offset_(0),
      contiguous_(true),
      storage_(shape.numel() > 0
                   ? std::make_shared<StorageVector>(shape.numel(), fill_value)
                   : nullptr) {}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar>::BasicTensor(const TensorShape& shape, std::vector<Scalar> data_vec)
    : shape_(shape),
      strides_(shape.row_major_strides()),
      offset_(0),
      contiguous_(true) {
    if (data_vec.size() != shape_.numel()) {
        throw std::invalid_argument("Tensor data vector size must match shape.numel()");
    }
    if (shape_.numel() > 0) {
        storage_ = std::make_shared<StorageVector>(data_vec.begin(), data_vec.end());
    }
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::uninitialized(const TensorShape& shape) {
    BasicTensor<Scalar> out;
    out.shape_ = shape;
    out.strides_ = shape.row_major_strides();
    out.offset_ = 0;
    out.contiguous_ = true;
    if (shape.numel() > 0) {
        out.storage_ = std::make_shared<StorageVector>(shape.numel());
    }
    return out;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
const TensorShape& BasicTensor<Scalar>::shape() const noexcept {
    return shape_;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
std::size_t BasicTensor<Scalar>::rank() const noexcept {
    return shape_.rank();
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
std::size_t BasicTensor<Scalar>::dim(std::size_t axis) const {
    return shape_.at(axis);
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
std::span<const std::size_t> BasicTensor<Scalar>::strides() const noexcept {
    return std::span<const std::size_t>(strides_.data(), shape_.rank());
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
std::size_t BasicTensor<Scalar>::numel() const noexcept {
    return shape_.numel();
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
std::size_t BasicTensor<Scalar>::storage_offset() const noexcept {
    return offset_;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
bool BasicTensor<Scalar>::empty() const noexcept {
    return shape_.empty();
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
bool BasicTensor<Scalar>::is_contiguous() const noexcept {
    return contiguous_;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
Scalar* BasicTensor<Scalar>::data() noexcept {
    if (empty() || storage_ == nullptr) {
        return nullptr;
    }
    return storage_->data() + offset_;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
const Scalar* BasicTensor<Scalar>::data() const noexcept {
    if (empty() || storage_ == nullptr) {
        return nullptr;
    }
    return storage_->data() + offset_;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
std::size_t BasicTensor<Scalar>::flat_offset(std::span<const std::size_t> indices) const {
    return compute_linear_storage_index<Scalar>(shape_, strides_, offset_, indices);
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
Scalar& BasicTensor<Scalar>::at(std::span<const std::size_t> indices) {
    const std::size_t linear = flat_offset(indices);
    return (*storage_)[linear];
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
const Scalar& BasicTensor<Scalar>::at(std::span<const std::size_t> indices) const {
    const std::size_t linear = flat_offset(indices);
    return (*storage_)[linear];
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
Scalar& BasicTensor<Scalar>::at(std::initializer_list<std::size_t> indices) {
    return at(std::span<const std::size_t>(indices.begin(), indices.size()));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
const Scalar& BasicTensor<Scalar>::at(std::initializer_list<std::size_t> indices) const {
    return at(std::span<const std::size_t>(indices.begin(), indices.size()));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
typename BasicTensor<Scalar>::MatrixMap BasicTensor<Scalar>::as_row_major_matrix(
    Eigen::Index rows, Eigen::Index cols) {
    if (!contiguous_) {
        throw std::logic_error("as_row_major_matrix requires a contiguous Tensor");
    }
    if (empty()) {
        throw std::invalid_argument("as_row_major_matrix requires a non-empty Tensor");
    }
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("as_row_major_matrix rows and cols must be positive");
    }
    const std::size_t rows_u = static_cast<std::size_t>(rows);
    const std::size_t cols_u = static_cast<std::size_t>(cols);
    if (rows_u > numel() / cols_u || rows_u * cols_u != numel()) {
        throw std::invalid_argument("as_row_major_matrix product must match Tensor numel()");
    }
    return MatrixMap(data(), rows, cols);
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
typename BasicTensor<Scalar>::ConstMatrixMap BasicTensor<Scalar>::as_row_major_matrix(
    Eigen::Index rows, Eigen::Index cols) const {
    if (!contiguous_) {
        throw std::logic_error("as_row_major_matrix requires a contiguous Tensor");
    }
    if (empty()) {
        throw std::invalid_argument("as_row_major_matrix requires a non-empty Tensor");
    }
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("as_row_major_matrix rows and cols must be positive");
    }
    const std::size_t rows_u = static_cast<std::size_t>(rows);
    const std::size_t cols_u = static_cast<std::size_t>(cols);
    if (rows_u > numel() / cols_u || rows_u * cols_u != numel()) {
        throw std::invalid_argument("as_row_major_matrix product must match Tensor numel()");
    }
    return ConstMatrixMap(data(), rows, cols);
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
typename BasicTensor<Scalar>::MatrixMap BasicTensor<Scalar>::flatten_last_dim() {
    if (!contiguous_) {
        throw std::logic_error("flatten_last_dim requires a contiguous Tensor");
    }
    if (empty() || rank() < 2) {
        throw std::invalid_argument("flatten_last_dim requires a non-empty Tensor with rank >= 2");
    }
    const std::size_t cols_u = shape_[rank() - 1];
    const std::size_t rows_u = numel() / cols_u;
    return as_row_major_matrix(static_cast<Eigen::Index>(rows_u),
                               static_cast<Eigen::Index>(cols_u));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
typename BasicTensor<Scalar>::ConstMatrixMap BasicTensor<Scalar>::flatten_last_dim() const {
    if (!contiguous_) {
        throw std::logic_error("flatten_last_dim requires a contiguous Tensor");
    }
    if (empty() || rank() < 2) {
        throw std::invalid_argument("flatten_last_dim requires a non-empty Tensor with rank >= 2");
    }
    const std::size_t cols_u = shape_[rank() - 1];
    const std::size_t rows_u = numel() / cols_u;
    return as_row_major_matrix(static_cast<Eigen::Index>(rows_u),
                               static_cast<Eigen::Index>(cols_u));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
typename BasicTensor<Scalar>::VectorMap BasicTensor<Scalar>::as_vector() {
    if (!contiguous_) {
        throw std::logic_error("as_vector requires a contiguous Tensor");
    }
    if (empty() || rank() != 1) {
        throw std::invalid_argument("as_vector requires a non-empty rank-1 Tensor");
    }
    return VectorMap(data(), static_cast<Eigen::Index>(numel()));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
typename BasicTensor<Scalar>::ConstVectorMap BasicTensor<Scalar>::as_vector() const {
    if (!contiguous_) {
        throw std::logic_error("as_vector requires a contiguous Tensor");
    }
    if (empty() || rank() != 1) {
        throw std::invalid_argument("as_vector requires a non-empty rank-1 Tensor");
    }
    return ConstVectorMap(data(), static_cast<Eigen::Index>(numel()));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::view(const TensorShape& new_shape) const {
    if (!contiguous_) {
        throw std::logic_error("Tensor::view requires a contiguous Tensor");
    }
    if (new_shape.numel() != numel()) {
        throw std::invalid_argument("Tensor::view target shape numel() must match source numel()");
    }
    if (!empty() && new_shape.empty()) {
        throw std::invalid_argument("Tensor::view target shape must not be empty");
    }
    if (empty() && !new_shape.empty()) {
        throw std::invalid_argument("Tensor::view target shape on empty Tensor must be empty");
    }
    BasicTensor result;
    result.shape_ = new_shape;
    result.strides_ = new_shape.row_major_strides();
    result.offset_ = offset_;
    result.contiguous_ = true;
    result.storage_ = storage_;
    return result;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::reshape(const TensorShape& new_shape) const {
    if (new_shape.numel() != numel()) {
        throw std::invalid_argument("Tensor::reshape target shape numel() must match source numel()");
    }
    if (!empty() && new_shape.empty()) {
        throw std::invalid_argument("Tensor::reshape target shape must not be empty");
    }
    if (contiguous_) {
        return view(new_shape);
    }
    return contiguous().view(new_shape);
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::permute(std::span<const std::size_t> axes) const {
    if (rank() == 0) {
        throw std::invalid_argument("Tensor::permute requires rank >= 1");
    }
    if (axes.size() != rank()) {
        throw std::invalid_argument("Tensor::permute axes length must match tensor rank");
    }

    std::array<bool, kMaxTensorRank> seen{};
    std::array<std::size_t, kMaxTensorRank> new_dims{};
    std::array<std::size_t, kMaxTensorRank> new_strides{};

    for (std::size_t i = 0; i < rank(); ++i) {
        const std::size_t ax = axes[i];
        if (ax >= rank()) {
            throw std::invalid_argument("Tensor::permute axis index out of range");
        }
        if (seen[ax]) {
            throw std::invalid_argument("Tensor::permute axes must not contain duplicates");
        }
        seen[ax] = true;
        new_dims[i] = shape_[ax];
        new_strides[i] = strides_[ax];
    }

    BasicTensor result;
    result.shape_ = TensorShape(std::span<const std::size_t>(new_dims.data(), rank()));
    result.strides_ = new_strides;
    result.offset_ = offset_;
    result.contiguous_ = compute_is_contiguous(result.shape_, result.strides_);
    result.storage_ = storage_;
    return result;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::permute(std::initializer_list<std::size_t> axes) const {
    return permute(std::span<const std::size_t>(axes.begin(), axes.size()));
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::slice(std::size_t axis,
                                               std::size_t start,
                                               std::size_t end) const {
    if (axis >= rank()) {
        throw std::out_of_range("Tensor::slice axis out of range");
    }
    if (end > shape_[axis]) {
        throw std::out_of_range("Tensor::slice end index out of bounds");
    }
    if (start >= end) {
        throw std::invalid_argument("Tensor::slice requires start < end");
    }

    std::array<std::size_t, kMaxTensorRank> new_dims{};
    for (std::size_t i = 0; i < rank(); ++i) {
        new_dims[i] = shape_[i];
    }
    new_dims[axis] = end - start;

    BasicTensor result;
    result.shape_ = TensorShape(std::span<const std::size_t>(new_dims.data(), rank()));
    result.strides_ = strides_;
    result.offset_ = offset_ + start * strides_[axis];
    result.contiguous_ = compute_is_contiguous(result.shape_, result.strides_);
    result.storage_ = storage_;
    return result;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::contiguous() const {
    if (contiguous_) {
        return *this;
    }
    return clone();
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
BasicTensor<Scalar> BasicTensor<Scalar>::clone() const {
    if (empty()) {
        return BasicTensor<Scalar>(shape_);
    }
    BasicTensor<Scalar> out;
    out.shape_ = shape_;
    out.strides_ = shape_.row_major_strides();
    out.offset_ = 0;
    out.contiguous_ = true;
    out.storage_ = std::make_shared<StorageVector>(shape_.numel());
    if (contiguous_) {
        std::memcpy(out.storage_->data(), data(), shape_.numel() * sizeof(Scalar));
    } else {
        copy_strided_to_compact<Scalar>(
            shape_, strides_, storage_->data() + offset_, out.storage_->data());
    }
    return out;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
void BasicTensor<Scalar>::resize_in_place(const TensorShape& new_shape) {
    const std::size_t needed = new_shape.numel();
    if (needed == 0) {
        shape_ = new_shape;
        strides_ = new_shape.row_major_strides();
        offset_ = 0;
        contiguous_ = true;
        if (storage_ != nullptr && storage_.use_count() == 1) {
            storage_->clear();
        } else {
            storage_.reset();
        }
        return;
    }

    if (storage_ != nullptr && storage_.use_count() == 1 && offset_ == 0) {
        storage_->resize(needed);
    } else {
        storage_ = std::make_shared<StorageVector>(needed);
        offset_ = 0;
    }
    shape_ = new_shape;
    strides_ = new_shape.row_major_strides();
    contiguous_ = true;
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
void BasicTensor<Scalar>::copy_from(const BasicTensor& src) {
    if (this == &src) {
        if (!contiguous_) {
            *this = clone();
        }
        return;
    }
    if (src.empty()) {
        resize_in_place(src.shape_);
        return;
    }

    const TensorShape src_shape = src.shape_;
    const std::array<std::size_t, kMaxTensorRank> src_strides = src.strides_;
    const Scalar* src_ptr = src.storage_->data() + src.offset_;
    const bool src_contig = src.contiguous_;
    const std::size_t src_numel = src.numel();

    resize_in_place(src_shape);
    if (src_contig) {
        std::memcpy(data(), src_ptr, src_numel * sizeof(Scalar));
    } else {
        copy_strided_to_compact<Scalar>(src_shape, src_strides, src_ptr, data());
    }
}

template <typename Scalar>
    requires(std::same_as<Scalar, float> || std::same_as<Scalar, std::int32_t>)
void BasicTensor<Scalar>::fill(Scalar value) {
    if (empty()) {
        return;
    }
    if (contiguous_) {
        std::fill_n(data(), numel(), value);
        return;
    }

    const std::size_t r = rank();
    const std::size_t inner_len = shape_[r - 1];
    const std::size_t inner_stride = strides_[r - 1];
    const std::size_t outer_count = numel() / inner_len;
    std::array<std::size_t, kMaxTensorRank> outer_idx{};
    Scalar* base = storage_->data() + offset_;
    std::size_t outer_off = 0;

    for (std::size_t outer = 0; outer < outer_count; ++outer) {
        Scalar* row = base + outer_off;
        if (inner_stride == 1) {
            std::fill_n(row, inner_len, value);
        } else {
            for (std::size_t j = 0; j < inner_len; ++j) {
                row[j * inner_stride] = value;
            }
        }
        for (std::size_t rev = r - 1; rev > 0; --rev) {
            const std::size_t axis = rev - 1;
            outer_idx[axis] += 1;
            outer_off += strides_[axis];
            if (outer_idx[axis] < shape_[axis]) {
                break;
            }
            outer_off -= outer_idx[axis] * strides_[axis];
            outer_idx[axis] = 0;
        }
    }
}

template class BasicTensor<float>;
template class BasicTensor<std::int32_t>;

Tensor batched_matmul(const Tensor& lhs, const Tensor& rhs) {
    validate_batched_matmul_pair(lhs, rhs, "batched_matmul");

    const Tensor a = lhs.contiguous();
    const Tensor b = rhs.contiguous();
    const std::size_t r = a.rank();
    const std::size_t m_u = a.dim(r - 2);
    const std::size_t k_u = a.dim(r - 1);
    const std::size_t n_u = b.dim(r - 1);

    std::array<std::size_t, kMaxTensorRank> out_dims{};
    std::size_t batch_count = 1;
    for (std::size_t axis = 0; axis < r - 2; ++axis) {
        out_dims[axis] = a.dim(axis);
        batch_count *= a.dim(axis);
    }
    out_dims[r - 2] = m_u;
    out_dims[r - 1] = n_u;

    Tensor out(TensorShape(std::span<const std::size_t>(out_dims.data(), r)));

    const Eigen::Index m = static_cast<Eigen::Index>(m_u);
    const Eigen::Index k = static_cast<Eigen::Index>(k_u);
    const Eigen::Index n = static_cast<Eigen::Index>(n_u);
    const std::size_t a_step = m_u * k_u;
    const std::size_t b_step = k_u * n_u;
    const std::size_t out_step = m_u * n_u;

    const float* a_ptr = a.data();
    const float* b_ptr = b.data();
    float* out_ptr = out.data();
    const Eigen::Index batch_count_i = static_cast<Eigen::Index>(batch_count);

    // Parallelize over batch so Eigen skips nested OpenMP inside small per-slice GEMMs.
#ifdef _OPENMP
    const int num_threads = compute_batch_threads(batch_count_i);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index batch = 0; batch < batch_count_i; ++batch) {
        const std::size_t batch_u = static_cast<std::size_t>(batch);
        const Eigen::Map<const RowMajorMatrixXf> a_mat(a_ptr + batch_u * a_step, m, k);
        const Eigen::Map<const RowMajorMatrixXf> b_mat(b_ptr + batch_u * b_step, k, n);
        Eigen::Map<RowMajorMatrixXf> out_mat(out_ptr + batch_u * out_step, m, n);
        out_mat.noalias() = a_mat * b_mat;
    }

    return out;
}

BatchedMatmulGrads batched_matmul_backward(const Tensor& grad_output,
                                           const Tensor& lhs,
                                           const Tensor& rhs) {
    validate_batched_matmul_pair(lhs, rhs, "batched_matmul_backward");
    if (grad_output.empty()) {
        throw std::invalid_argument("batched_matmul_backward grad_output must not be empty");
    }

    const std::size_t r = lhs.rank();
    if (grad_output.rank() != r) {
        throw std::invalid_argument(
            "batched_matmul_backward grad_output rank must match operands");
    }
    for (std::size_t axis = 0; axis < r - 2; ++axis) {
        if (grad_output.dim(axis) != lhs.dim(axis)) {
            throw std::invalid_argument(
                "batched_matmul_backward grad_output batch dimensions must match");
        }
    }
    if (grad_output.dim(r - 2) != lhs.dim(r - 2) || grad_output.dim(r - 1) != rhs.dim(r - 1)) {
        throw std::invalid_argument(
            "batched_matmul_backward grad_output matrix dimensions must match (M, N)");
    }

    const Tensor dy = grad_output.contiguous();
    const Tensor a = lhs.contiguous();
    const Tensor b = rhs.contiguous();

    const std::size_t m_u = a.dim(r - 2);
    const std::size_t k_u = a.dim(r - 1);
    const std::size_t n_u = b.dim(r - 1);
    std::size_t batch_count = 1;
    for (std::size_t axis = 0; axis < r - 2; ++axis) {
        batch_count *= a.dim(axis);
    }

    BatchedMatmulGrads grads{Tensor(a.shape()), Tensor(b.shape())};

    const Eigen::Index m = static_cast<Eigen::Index>(m_u);
    const Eigen::Index k = static_cast<Eigen::Index>(k_u);
    const Eigen::Index n = static_cast<Eigen::Index>(n_u);
    const std::size_t dy_step = m_u * n_u;
    const std::size_t a_step = m_u * k_u;
    const std::size_t b_step = k_u * n_u;

    const float* dy_ptr = dy.data();
    const float* a_ptr = a.data();
    const float* b_ptr = b.data();
    float* da_ptr = grads.d_lhs.data();
    float* db_ptr = grads.d_rhs.data();
    const Eigen::Index batch_count_i = static_cast<Eigen::Index>(batch_count);

    // Parallelize over batch so Eigen skips nested OpenMP inside small per-slice GEMMs.
#ifdef _OPENMP
    const int num_threads = compute_batch_threads(batch_count_i);
#pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
#endif
    for (Eigen::Index batch = 0; batch < batch_count_i; ++batch) {
        const std::size_t batch_u = static_cast<std::size_t>(batch);
        const Eigen::Map<const RowMajorMatrixXf> dy_mat(dy_ptr + batch_u * dy_step, m, n);
        const Eigen::Map<const RowMajorMatrixXf> a_mat(a_ptr + batch_u * a_step, m, k);
        const Eigen::Map<const RowMajorMatrixXf> b_mat(b_ptr + batch_u * b_step, k, n);
        Eigen::Map<RowMajorMatrixXf> da_mat(da_ptr + batch_u * a_step, m, k);
        Eigen::Map<RowMajorMatrixXf> db_mat(db_ptr + batch_u * b_step, k, n);

        da_mat.noalias() = dy_mat * b_mat.transpose();
        db_mat.noalias() = a_mat.transpose() * dy_mat;
    }

    return grads;
}

#ifdef _OPENMP
int compute_batch_threads(Eigen::Index batch_count) noexcept {
    if (batch_count > 1) {
        const int max_threads = omp_get_max_threads();
        const Eigen::Index capped = static_cast<Eigen::Index>(max_threads > 0 ? max_threads : 1);
        return static_cast<int>(std::min<Eigen::Index>(batch_count, capped));
    }
    return 1;
}
#endif

}  // namespace ai
