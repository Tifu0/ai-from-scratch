#include "ai/kv_cache.hpp"
#include "transformer_common.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ai {
namespace {

std::size_t require_positive(std::size_t value, const char* name) {
    if (value == 0) {
        throw std::invalid_argument(std::string("KVCache ") + name + " must be > 0");
    }
    return value;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* message) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::invalid_argument(message);
    }
    return a * b;
}

}  // namespace

KVCache::KVCache(std::size_t num_layers,
                 std::size_t batch_size,
                 std::size_t n_kv_heads,
                 std::size_t max_seq_len,
                 std::size_t head_dim)
    : num_layers_(require_positive(num_layers, "num_layers")),
      batch_size_(require_positive(batch_size, "batch_size")),
      n_kv_heads_(require_positive(n_kv_heads, "n_kv_heads")),
      max_seq_len_(require_positive(max_seq_len, "max_seq_len")),
      head_dim_(require_positive(head_dim, "head_dim")) {
    const std::size_t elems_bh =
        checked_mul(batch_size_, n_kv_heads_, "KVCache dimensions overflow size_t");
    const std::size_t elems_bht =
        checked_mul(elems_bh, max_seq_len_, "KVCache dimensions overflow size_t");
    const std::size_t elems_per_layer =
        checked_mul(elems_bht, head_dim_, "KVCache dimensions overflow size_t");
    const std::size_t bytes_per_layer =
        checked_mul(elems_per_layer, sizeof(float), "KVCache buffer bytes overflow size_t");
    const std::size_t kv_bytes_per_layer =
        checked_mul(bytes_per_layer, 2, "KVCache total bytes overflow size_t");
    static_cast<void>(
        checked_mul(kv_bytes_per_layer, num_layers_, "KVCache total bytes overflow size_t"));

    const TensorShape layer_shape({batch_size_, n_kv_heads_, max_seq_len_, head_dim_});
    key_storage_.reserve(num_layers_);
    value_storage_.reserve(num_layers_);
    for (std::size_t layer = 0; layer < num_layers_; ++layer) {
        key_storage_.push_back(Tensor::uninitialized(layer_shape));
        value_storage_.push_back(Tensor::uninitialized(layer_shape));
    }
    seq_lens_.assign(num_layers_, 0);
}

KVCache::KVCache(KVCache&& other) noexcept
    : num_layers_(std::exchange(other.num_layers_, 0)),
      batch_size_(std::exchange(other.batch_size_, 0)),
      n_kv_heads_(std::exchange(other.n_kv_heads_, 0)),
      max_seq_len_(std::exchange(other.max_seq_len_, 0)),
      head_dim_(std::exchange(other.head_dim_, 0)),
      key_storage_(std::move(other.key_storage_)),
      value_storage_(std::move(other.value_storage_)),
      seq_lens_(std::move(other.seq_lens_)) {
    other.key_storage_.clear();
    other.value_storage_.clear();
    other.seq_lens_.clear();
}

KVCache& KVCache::operator=(KVCache&& other) noexcept {
    if (this != &other) {
        num_layers_ = std::exchange(other.num_layers_, 0);
        batch_size_ = std::exchange(other.batch_size_, 0);
        n_kv_heads_ = std::exchange(other.n_kv_heads_, 0);
        max_seq_len_ = std::exchange(other.max_seq_len_, 0);
        head_dim_ = std::exchange(other.head_dim_, 0);
        key_storage_ = std::move(other.key_storage_);
        value_storage_ = std::move(other.value_storage_);
        seq_lens_ = std::move(other.seq_lens_);
        other.key_storage_.clear();
        other.value_storage_.clear();
        other.seq_lens_.clear();
    }
    return *this;
}

void KVCache::reset() noexcept {
    std::fill(seq_lens_.begin(), seq_lens_.end(), std::size_t{0});
}

void KVCache::append(std::size_t layer_idx, const Tensor& k, const Tensor& v) {
    check_layer_index(layer_idx, "KVCache::append");
    if (k.empty() || v.empty() || k.rank() != 4 || v.rank() != 4) {
        throw std::invalid_argument("KVCache::append k and v must be non-empty rank-4 tensors");
    }
    if (k.dim(0) != batch_size_ || v.dim(0) != batch_size_) {
        throw std::invalid_argument("KVCache::append batch_size mismatch");
    }
    if (k.dim(1) != n_kv_heads_ || v.dim(1) != n_kv_heads_) {
        throw std::invalid_argument("KVCache::append n_kv_heads mismatch");
    }
    if (k.dim(3) != head_dim_ || v.dim(3) != head_dim_) {
        throw std::invalid_argument("KVCache::append head_dim mismatch");
    }
    const std::size_t t_new = k.dim(2);
    if (v.dim(2) != t_new) {
        throw std::invalid_argument("KVCache::append k and v sequence lengths must match");
    }

    const std::size_t pos = seq_lens_[layer_idx];
    if (pos > max_seq_len_ || t_new > max_seq_len_ - pos) {
        throw std::invalid_argument("KVCache::append exceeds max_seq_len capacity");
    }

    const Tensor k_view = detail::has_contiguous_inner_2d(k) ? k : k.contiguous();
    const Tensor v_view = detail::has_contiguous_inner_2d(v) ? v : v.contiguous();

    const std::size_t k_batch_stride = k_view.strides()[0];
    const std::size_t k_head_stride = k_view.strides()[1];
    const std::size_t v_batch_stride = v_view.strides()[0];
    const std::size_t v_head_stride = v_view.strides()[1];
    const std::size_t dst_head_stride = max_seq_len_ * head_dim_;
    const std::size_t dst_batch_stride = n_kv_heads_ * dst_head_stride;
    const std::size_t dst_pos_offset = pos * head_dim_;
    const std::size_t copy_bytes = t_new * head_dim_ * sizeof(float);

    const float* k_src = k_view.data();
    const float* v_src = v_view.data();
    float* k_dst = key_storage_[layer_idx].data();
    float* v_dst = value_storage_[layer_idx].data();

    for (std::size_t b = 0; b < batch_size_; ++b) {
        const std::size_t dst_b_off = b * dst_batch_stride + dst_pos_offset;
        const std::size_t k_b_off = b * k_batch_stride;
        const std::size_t v_b_off = b * v_batch_stride;
        for (std::size_t kv_h = 0; kv_h < n_kv_heads_; ++kv_h) {
            const std::size_t dst_off = dst_b_off + kv_h * dst_head_stride;
            std::memcpy(k_dst + dst_off, k_src + k_b_off + kv_h * k_head_stride, copy_bytes);
            std::memcpy(v_dst + dst_off, v_src + v_b_off + kv_h * v_head_stride, copy_bytes);
        }
    }

    seq_lens_[layer_idx] = pos + t_new;
}

Tensor KVCache::keys(std::size_t layer_idx) const {
    check_layer_index(layer_idx, "KVCache::keys");
    const std::size_t cur_len = seq_lens_[layer_idx];
    if (cur_len == 0) {
        return Tensor{};
    }
    return key_storage_[layer_idx].slice(2, 0, cur_len);
}

Tensor KVCache::values(std::size_t layer_idx) const {
    check_layer_index(layer_idx, "KVCache::values");
    const std::size_t cur_len = seq_lens_[layer_idx];
    if (cur_len == 0) {
        return Tensor{};
    }
    return value_storage_[layer_idx].slice(2, 0, cur_len);
}

const Tensor& KVCache::key_storage(std::size_t layer_idx) const {
    check_layer_index(layer_idx, "KVCache::key_storage");
    return key_storage_[layer_idx];
}

const Tensor& KVCache::value_storage(std::size_t layer_idx) const {
    check_layer_index(layer_idx, "KVCache::value_storage");
    return value_storage_[layer_idx];
}

std::size_t KVCache::seq_len(std::size_t layer_idx) const {
    check_layer_index(layer_idx, "KVCache::seq_len");
    return seq_lens_[layer_idx];
}

std::size_t KVCache::num_layers() const noexcept {
    return num_layers_;
}

std::size_t KVCache::batch_size() const noexcept {
    return batch_size_;
}

std::size_t KVCache::n_kv_heads() const noexcept {
    return n_kv_heads_;
}

std::size_t KVCache::max_seq_len() const noexcept {
    return max_seq_len_;
}

std::size_t KVCache::head_dim() const noexcept {
    return head_dim_;
}

void KVCache::check_layer_index(std::size_t layer_idx, const char* caller) const {
    if (layer_idx >= num_layers_) {
        throw std::out_of_range(std::string(caller) + " layer_idx out of range");
    }
}

}  // namespace ai
