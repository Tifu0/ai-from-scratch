#include "ai/embedding.hpp"
#include "validation.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>

namespace ai {

namespace {

std::optional<std::int32_t> validate_padding_idx(std::optional<std::int32_t> padding_idx,
                                                 Eigen::Index num_embeddings) {
    if (padding_idx.has_value()) {
        const std::int32_t idx = *padding_idx;
        if (idx < 0 || static_cast<Eigen::Index>(idx) >= num_embeddings) {
            throw std::invalid_argument("Embedding padding_idx must be in [0, num_embeddings - 1]");
        }
    }
    return padding_idx;
}

TensorShape append_dim(const TensorShape& shape, std::size_t extra_dim) {
    if (shape.rank() >= kMaxTensorRank) {
        throw std::invalid_argument("Embedding output rank exceeds kMaxTensorRank");
    }
    std::array<std::size_t, kMaxTensorRank> dims{};
    for (std::size_t i = 0; i < shape.rank(); ++i) {
        dims[i] = shape[i];
    }
    dims[shape.rank()] = extra_dim;
    return TensorShape(std::span<const std::size_t>(dims.data(), shape.rank() + 1));
}

void validate_weight_invariant(const Parameter& weight,
                               Eigen::Index num_embeddings,
                               Eigen::Index embedding_dim,
                               const char* caller_name) {
    const TensorShape expected_shape(
        {static_cast<std::size_t>(num_embeddings), static_cast<std::size_t>(embedding_dim)});
    if (weight.empty() || !weight.shapes_match() || weight.shape() != expected_shape) {
        throw std::logic_error(std::string(caller_name) + " weight Parameter invariant violated");
    }
}

}  // namespace

Embedding::Embedding(Eigen::Index num_embeddings,
                     Eigen::Index embedding_dim,
                     std::uint32_t seed,
                     std::optional<std::int32_t> padding_idx)
    : num_embeddings_(detail::require_positive_dim(num_embeddings,
                                                   "Embedding num_embeddings must be positive")),
      embedding_dim_(
          detail::require_positive_dim(embedding_dim, "Embedding embedding_dim must be positive")),
      padding_idx_(validate_padding_idx(padding_idx, num_embeddings_)),
      weight_(TensorShape(
          {static_cast<std::size_t>(num_embeddings_), static_cast<std::size_t>(embedding_dim_)})) {
    const float stddev = static_cast<float>(1.0 / std::sqrt(static_cast<double>(embedding_dim_)));
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);

    auto w_mat = weight_.data.as_row_major_matrix(num_embeddings_, embedding_dim_);
    for (Eigen::Index row = 0; row < num_embeddings_; ++row) {
        for (Eigen::Index col = 0; col < embedding_dim_; ++col) {
            w_mat(row, col) = dist(rng);
        }
    }
    if (padding_idx_.has_value()) {
        w_mat.row(static_cast<Eigen::Index>(*padding_idx_)).setZero();
    }
}

Tensor Embedding::forward(const IntTensor& indices) {
    if (indices.empty() || indices.rank() < 1) {
        throw std::invalid_argument(
            "Embedding::forward indices tensor must be non-empty with rank >= 1");
    }
    validate_weight_invariant(weight_, num_embeddings_, embedding_dim_, "Embedding::forward");

    const std::size_t dim = static_cast<std::size_t>(embedding_dim_);
    const TensorShape out_shape = append_dim(indices.shape(), dim);

    const IntTensor ids_c = indices.contiguous();
    const std::int32_t* ids_ptr = ids_c.data();
    const std::size_t num_tokens = ids_c.numel();
    for (std::size_t i = 0; i < num_tokens; ++i) {
        const std::int32_t idx = ids_ptr[i];
        if (idx < 0 || static_cast<Eigen::Index>(idx) >= num_embeddings_) {
            throw std::invalid_argument(
                "Embedding::forward token index out of range [0, num_embeddings - 1]");
        }
    }

    if (is_grad_enabled()) {
        cached_indices_.copy_from(ids_c);
    }

    Tensor output = Tensor::uninitialized(out_shape);
    const float* w_ptr = weight_.data.data();
    float* out_ptr = output.data();
    const std::size_t row_bytes = dim * sizeof(float);
    for (std::size_t i = 0; i < num_tokens; ++i) {
        const std::size_t row = static_cast<std::size_t>(ids_ptr[i]);
        std::memcpy(out_ptr + i * dim, w_ptr + row * dim, row_bytes);
    }
    return output;
}

void Embedding::backward(const Tensor& grad_output) {
    if (cached_indices_.empty()) {
        throw std::logic_error("Embedding::backward called before grad-enabled Embedding::forward");
    }
    const std::size_t dim = static_cast<std::size_t>(embedding_dim_);
    const TensorShape expected_out_shape = append_dim(cached_indices_.shape(), dim);
    if (grad_output.shape() != expected_out_shape) {
        throw std::invalid_argument(
            "Embedding::backward grad_output shape does not match forward output");
    }
    validate_weight_invariant(weight_, num_embeddings_, embedding_dim_, "Embedding::backward");

    const Tensor dy_c = grad_output.contiguous();
    const std::int32_t* ids_ptr = cached_indices_.data();
    const std::size_t num_tokens = cached_indices_.numel();
    const Eigen::Index num_rows = static_cast<Eigen::Index>(num_tokens);

    const auto dy_mat = dy_c.as_row_major_matrix(num_rows, embedding_dim_);
    auto dw_mat = weight_.grad.as_row_major_matrix(num_embeddings_, embedding_dim_);

    if (padding_idx_.has_value()) {
        const std::int32_t pad_id = *padding_idx_;
        for (Eigen::Index i = 0; i < num_rows; ++i) {
            const std::int32_t idx = ids_ptr[static_cast<std::size_t>(i)];
            if (idx == pad_id) {
                continue;
            }
            dw_mat.row(static_cast<Eigen::Index>(idx)) += dy_mat.row(i);
        }
        dw_mat.row(static_cast<Eigen::Index>(pad_id)).setZero();
    } else {
        for (Eigen::Index i = 0; i < num_rows; ++i) {
            const std::int32_t idx = ids_ptr[static_cast<std::size_t>(i)];
            dw_mat.row(static_cast<Eigen::Index>(idx)) += dy_mat.row(i);
        }
    }
}

std::vector<Parameter*> Embedding::parameters() {
    return {&weight_};
}

std::vector<NamedParameter> Embedding::named_parameters() {
    return {{"weight", &weight_}};
}

void Embedding::zero_grad() {
    weight_.zero_grad();
}

Eigen::Index Embedding::num_embeddings() const noexcept {
    return num_embeddings_;
}

Eigen::Index Embedding::embedding_dim() const noexcept {
    return embedding_dim_;
}

std::optional<std::int32_t> Embedding::padding_idx() const noexcept {
    return padding_idx_;
}

const Parameter& Embedding::weight() const noexcept {
    return weight_;
}

}  // namespace ai
