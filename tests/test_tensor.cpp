#include "ai/tensor.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

static_assert(!std::is_same_v<ai::Tensor, ai::IntTensor>,
              "ai::Tensor and ai::IntTensor must be distinct types");
static_assert(!std::is_convertible_v<ai::IntTensor, ai::Tensor>,
              "ai::IntTensor must not implicitly convert to ai::Tensor");
static_assert(!std::is_convertible_v<ai::Tensor, ai::IntTensor>,
              "ai::Tensor must not implicitly convert to ai::IntTensor");
static_assert(!std::is_constructible_v<ai::Tensor, ai::IntTensor>,
              "ai::Tensor must not be constructible from ai::IntTensor");
static_assert(!std::is_constructible_v<ai::IntTensor, ai::Tensor>,
              "ai::IntTensor must not be constructible from ai::Tensor");
static_assert(std::is_trivially_copyable_v<ai::TensorShape>,
              "ai::TensorShape must be stack-only and trivially copyable");

void test_tensor_shape_and_limits() {
    const ai::TensorShape empty_shape;
    AI_CHECK_MSG(empty_shape.rank() == 0, "default TensorShape rank must be 0");
    AI_CHECK_MSG(empty_shape.numel() == 0, "default TensorShape numel must be 0");
    AI_CHECK_MSG(empty_shape.empty(), "default TensorShape must be empty");

    const ai::TensorShape max_shape({2, 1, 3, 1, 2, 1, 2, 2});
    AI_CHECK_MSG(max_shape.rank() == ai::kMaxTensorRank, "max rank must equal 8");
    AI_CHECK_MSG(max_shape.numel() == 48, "max_shape numel mismatch");
    AI_CHECK_MSG(!max_shape.empty(), "non-zero 8D shape must not be empty");
    AI_CHECK_MSG(max_shape[0] == 2 && max_shape.at(7) == 2, "shape dim access mismatch");

    const std::array<std::size_t, 8> expected_strides = {24, 24, 8, 8, 4, 4, 2, 1};
    AI_CHECK_MSG(max_shape.row_major_strides() == expected_strides,
                 "row_major_strides mismatch for 8D shape");

    const ai::TensorShape zero_dim({0, 4});
    AI_CHECK_MSG(zero_dim.rank() == 2 && zero_dim.numel() == 0 && zero_dim.empty(),
                 "zero-dim shape must report empty with rank 2");

    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(max_shape.at(8)); },
        "TensorShape::at out of range must throw");

    const std::array<std::size_t, 9> too_many_dims = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::TensorShape(too_many_dims)); },
        "TensorShape with rank > 8 must throw");

    const std::size_t big = std::numeric_limits<std::size_t>::max() / 2U + 1U;
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::TensorShape({big, 4U})); },
        "TensorShape product overflow must throw");

    const std::size_t over_index =
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()) / 2U + 2U;
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::TensorShape({over_index, 3U})); },
        "TensorShape product exceeding Eigen::Index max must throw");
}

void test_construction_and_int_tensor() {
    const ai::Tensor empty_t;
    AI_CHECK_MSG(empty_t.empty() && empty_t.rank() == 0 && empty_t.numel() == 0,
                 "default Tensor must be empty");
    AI_CHECK_MSG(empty_t.data() == nullptr, "default Tensor data() must be nullptr");
    AI_CHECK_MSG(empty_t.is_contiguous(), "empty Tensor must report contiguous");

    ai::Tensor zero_dim_t(ai::TensorShape({0, 3}));
    AI_CHECK_MSG(zero_dim_t.empty() && zero_dim_t.rank() == 2 && zero_dim_t.numel() == 0,
                 "zero-dim Tensor must be empty with rank 2");

    ai::Tensor filled(ai::TensorShape({2, 3}), 2.5f);
    AI_CHECK_MSG(filled.numel() == 6 && filled.is_contiguous(), "filled Tensor shape mismatch");
    for (std::size_t i = 0; i < filled.numel(); ++i) {
        AI_CHECK_MSG(filled.data()[i] == 2.5f, "filled Tensor value mismatch");
    }

    ai::IntTensor ids(ai::TensorShape({2, 3}),
                      std::vector<std::int32_t>{10, -1, 42, 7, 8, 9});
    AI_CHECK_MSG(ids.rank() == 2 && ids.dim(0) == 2 && ids.dim(1) == 3,
                 "IntTensor dimensions mismatch");
    AI_CHECK_MSG(ids.at({0, 1}) == -1 && ids.at({1, 2}) == 9,
                 "IntTensor multi-index access mismatch");
    ids.at({1, 0}) = 99;
    AI_CHECK_MSG(ids.data()[3] == 99, "IntTensor row-major offset mismatch");

    ai::test::expect_throws<std::invalid_argument>(
        []() {
            static_cast<void>(ai::Tensor(ai::TensorShape({2, 2}), std::vector<float>{1.0f, 2.0f}));
        },
        "Tensor vector constructor with mismatched size must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ids.at({0})); },
        "at() with wrong rank must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(ids.at({2, 0})); },
        "at() with out-of-range index must throw");
}

void test_zero_copy_views_and_eigen_maps() {
    std::vector<float> values(24);
    std::iota(values.begin(), values.end(), 1.0f);
    ai::Tensor t(ai::TensorShape({2, 3, 4}), values);
    const float* base_ptr = t.data();
    AI_CHECK_MSG(base_ptr != nullptr, "non-empty tensor data() must be non-null");

    ai::Tensor v = t.view(ai::TensorShape({6, 4}));
    AI_CHECK_MSG(v.data() == base_ptr, "view() must be zero-copy and share exact data() pointer");
    AI_CHECK_MSG(v.is_contiguous(), "view() of contiguous tensor must stay contiguous");

    ai::Tensor r = t.reshape(ai::TensorShape({4, 6}));
    AI_CHECK_MSG(r.data() == base_ptr, "reshape() on contiguous tensor must be zero-copy");

    auto mat = t.as_row_major_matrix(4, 6);
    AI_CHECK_MSG(mat.data() == base_ptr, "as_row_major_matrix must share exact data() pointer");
    AI_CHECK_MSG(mat.rows() == 4 && mat.cols() == 6, "as_row_major_matrix dims mismatch");
    AI_CHECK_MSG(mat(1, 2) == 9.0f, "as_row_major_matrix Row-Major indexing mismatch");

    auto flat = t.flatten_last_dim();
    AI_CHECK_MSG(flat.data() == base_ptr, "flatten_last_dim must share exact data() pointer");
    AI_CHECK_MSG(flat.rows() == 6 && flat.cols() == 4, "flatten_last_dim dims mismatch");

    mat(0, 1) = -77.0f;
    AI_CHECK_MSG(t.at({0, 0, 1}) == -77.0f, "mutating Eigen::Map view must update source tensor");
    AI_CHECK_MSG(v.at({0, 1}) == -77.0f, "mutating Eigen::Map view must update shared view");

    ai::Tensor vec(ai::TensorShape({5}), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    auto vec_map = vec.as_vector();
    AI_CHECK_MSG(vec_map.data() == vec.data() && vec_map.size() == 5,
                 "as_vector must share exact data() pointer");

    // Axis-0 slice preserves contiguity and zero-copy offset
    ai::Tensor s0 = t.slice(0, 1, 2);
    AI_CHECK_MSG(s0.is_contiguous(), "axis-0 slice of contiguous tensor must stay contiguous");
    AI_CHECK_MSG(s0.data() == base_ptr + 12, "axis-0 slice data() offset mismatch");
    AI_CHECK_MSG(s0.storage_offset() == 12, "axis-0 slice storage_offset mismatch");
    auto s0_flat = s0.flatten_last_dim();
    AI_CHECK_MSG(s0_flat.data() == base_ptr + 12 && s0_flat.rows() == 3 && s0_flat.cols() == 4,
                 "axis-0 slice flatten_last_dim must stay zero-copy");

    // Clone produces independent buffer
    ai::Tensor cloned = t.clone();
    AI_CHECK_MSG(cloned.data() != base_ptr, "clone() must allocate distinct buffer");
    cloned.at({0, 0, 0}) = 999.0f;
    AI_CHECK_MSG(t.at({0, 0, 0}) == 1.0f, "mutating clone() must not mutate source tensor");
}

void test_permute_slice_and_contiguous() {
    std::vector<float> vals(24);
    std::iota(vals.begin(), vals.end(), 0.0f);
    ai::Tensor t(ai::TensorShape({2, 3, 4}), vals);

    ai::Tensor p = t.permute({0, 2, 1});
    AI_CHECK_MSG(!p.is_contiguous(), "non-trivial permute must not be contiguous");
    AI_CHECK_MSG(p.data() == t.data(), "permute must be zero-copy view");
    AI_CHECK_MSG(p.shape() == ai::TensorShape({2, 4, 3}), "permuted shape mismatch");
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t j = 0; j < 4; ++j) {
            for (std::size_t i = 0; i < 3; ++i) {
                AI_CHECK_MSG(p.at({b, j, i}) == t.at({b, i, j}),
                             "permuted indexing mismatch");
            }
        }
    }

    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(p.view(ai::TensorShape({24}))); },
        "view() on non-contiguous tensor must throw std::logic_error");
    ai::test::expect_throws<std::logic_error>(
        [&]() { static_cast<void>(p.flatten_last_dim()); },
        "flatten_last_dim() on non-contiguous tensor must throw std::logic_error");

    ai::Tensor pc = p.contiguous();
    AI_CHECK_MSG(pc.is_contiguous() && pc.data() != p.data(),
                 "contiguous() on non-contiguous tensor must materialize compact copy");
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t j = 0; j < 4; ++j) {
            for (std::size_t i = 0; i < 3; ++i) {
                AI_CHECK_MSG(pc.at({b, j, i}) == p.at({b, j, i}),
                             "contiguous() materialized element mismatch");
            }
        }
    }

    // reshape on non-contiguous materializes and preserves logical order
    ai::Tensor pr = p.reshape(ai::TensorShape({8, 3}));
    AI_CHECK_MSG(pr.is_contiguous() && pr.shape() == ai::TensorShape({8, 3}),
                 "reshape() on non-contiguous tensor mismatch");
    for (std::size_t idx = 0; idx < 24; ++idx) {
        AI_CHECK_MSG(pr.data()[idx] == pc.data()[idx],
                     "reshape() on non-contiguous tensor must match contiguous().view()");
    }

    // Inner-axis slice with non-zero offset (odd offset tests unaligned UBSan safety)
    ai::Tensor inner = t.slice(2, 1, 3);
    AI_CHECK_MSG(!inner.is_contiguous(), "inner slice must be non-contiguous");
    AI_CHECK_MSG(inner.shape() == ai::TensorShape({2, 3, 2}), "inner slice shape mismatch");
    ai::Tensor inner_c = inner.contiguous();
    AI_CHECK_MSG(inner_c.is_contiguous(), "materialized inner slice must be contiguous");
    auto inner_mat = inner_c.flatten_last_dim();
    AI_CHECK_MSG(inner_mat.rows() == 6 && inner_mat.cols() == 2,
                 "materialized inner slice flatten_last_dim shape mismatch");
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 2; ++c) {
                AI_CHECK_MSG(inner_c.at({b, r, c}) == t.at({b, r, c + 1}),
                             "inner slice materialized value mismatch");
            }
        }
    }

    // Non-contiguous slice with odd offset on axis 0
    ai::Tensor odd_slice = t.slice(0, 1, 2);
    AI_CHECK_MSG(odd_slice.data()[0] == 12.0f, "odd_slice value mismatch");
    // Slice axis 1 inside odd_slice -> non-contiguous with non-zero offset
    ai::Tensor odd_inner = t.slice(2, 1, 2);  // dim 2 == 1
    // Size-1 axes can retain arbitrary strides; dim 1 > 1 with stride 4 while dim 2 == 1
    // cannot be compact unless dim 1 has stride 1.
    AI_CHECK_MSG(!odd_inner.is_contiguous(), "size-1 inner slice across non-unit stride is non-contiguous");
    ai::Tensor odd_inner_c = odd_inner.contiguous();
    AI_CHECK_MSG(odd_inner_c.is_contiguous() && odd_inner_c.at({1, 2, 0}) == t.at({1, 2, 1}),
                 "size-1 inner slice contiguous copy mismatch");
}

void test_shape_stride_property_tests() {
    std::mt19937 rng(12345U);

    // Property 1: reshape -> reshape identity across randomized factorizations
    const std::vector<ai::TensorShape> base_shapes = {
        ai::TensorShape({2, 3, 4}),
        ai::TensorShape({3, 2, 2, 5}),
        ai::TensorShape({2, 2, 3, 2, 2}),
    };
    for (const ai::TensorShape& orig_shape : base_shapes) {
        std::vector<float> vals(orig_shape.numel());
        std::iota(vals.begin(), vals.end(), -5.0f);
        const ai::Tensor t(orig_shape, vals);

        const ai::Tensor r1 = t.reshape(ai::TensorShape({orig_shape.numel()}));
        const ai::Tensor r2 = r1.reshape(orig_shape);
        AI_CHECK_MSG(r2.shape() == orig_shape && r2.is_contiguous(),
                     "reshape roundtrip shape/contiguity failed");
        for (std::size_t i = 0; i < orig_shape.numel(); ++i) {
            AI_CHECK_MSG(r2.data()[i] == t.data()[i], "reshape roundtrip value mismatch");
        }
    }

    // Property 2: permute followed by inverse permutation is exact identity
    const std::vector<ai::TensorShape> perm_shapes = {
        ai::TensorShape({3, 5}),
        ai::TensorShape({2, 3, 4}),
        ai::TensorShape({2, 3, 2, 4}),
        ai::TensorShape({2, 1, 3, 2, 2}),
    };
    for (const ai::TensorShape& shape : perm_shapes) {
        std::vector<float> vals(shape.numel());
        std::iota(vals.begin(), vals.end(), 1.0f);
        const ai::Tensor t(shape, vals);

        std::vector<std::size_t> axes(shape.rank());
        std::iota(axes.begin(), axes.end(), std::size_t{0});

        for (int trial = 0; trial < 12; ++trial) {
            std::shuffle(axes.begin(), axes.end(), rng);
            std::vector<std::size_t> inv_axes(shape.rank());
            for (std::size_t i = 0; i < shape.rank(); ++i) {
                inv_axes[axes[i]] = i;
            }

            const ai::Tensor permuted = t.permute(axes);
            const ai::Tensor restored = permuted.permute(inv_axes);
            AI_CHECK_MSG(restored.shape() == t.shape(), "inverse permute shape mismatch");
            AI_CHECK_MSG(restored.data() == t.data(), "inverse permute zero-copy pointer mismatch");
            AI_CHECK_MSG(restored.is_contiguous(), "inverse permute must restore contiguity");

            const ai::Tensor materialized_roundtrip = permuted.contiguous().permute(inv_axes).contiguous();
            AI_CHECK_MSG(materialized_roundtrip.shape() == t.shape(),
                         "materialized permute roundtrip shape mismatch");
            for (std::size_t i = 0; i < t.numel(); ++i) {
                AI_CHECK_MSG(materialized_roundtrip.data()[i] == t.data()[i],
                             "materialized permute roundtrip value mismatch");
            }
        }
    }

    // Property 3: flatten_last_dim preserves lexicographic Row-Major order
    for (const ai::TensorShape& shape : {
             ai::TensorShape({4, 5}),
             ai::TensorShape({3, 4, 6}),
             ai::TensorShape({2, 3, 2, 5}),
         }) {
        std::vector<float> vals(shape.numel());
        std::iota(vals.begin(), vals.end(), 0.0f);
        const ai::Tensor t(shape, vals);
        const auto flat = t.flatten_last_dim();

        const std::size_t last_dim = shape[shape.rank() - 1];
        const Eigen::Index expected_rows = static_cast<Eigen::Index>(shape.numel() / last_dim);
        AI_CHECK_MSG(flat.rows() == expected_rows &&
                         flat.cols() == static_cast<Eigen::Index>(last_dim),
                     "flatten_last_dim matrix shape mismatch");

        std::array<std::size_t, ai::kMaxTensorRank> idx{};
        for (Eigen::Index r = 0; r < flat.rows(); ++r) {
            for (std::size_t c = 0; c < last_dim; ++c) {
                idx[shape.rank() - 1] = c;
                const float from_at =
                    t.at(std::span<const std::size_t>(idx.data(), shape.rank()));
                AI_CHECK_MSG(flat(r, static_cast<Eigen::Index>(c)) == from_at,
                             "flatten_last_dim lexicographic order mismatch");
            }
            for (std::size_t ax = shape.rank() - 1; ax-- > 0;) {
                idx[ax] += 1;
                if (idx[ax] < shape[ax]) {
                    break;
                }
                idx[ax] = 0;
            }
        }
    }
}

void test_buffer_reuse_and_shared_lifetime() {
    auto is_aligned = [](const auto& tensor) {
        return reinterpret_cast<std::uintptr_t>(tensor.data()) % ai::kTensorAlignment == 0;
    };

    ai::Tensor buf(ai::TensorShape({4, 6}), 1.0f);
    AI_CHECK_MSG(is_aligned(buf), "Tensor storage must be 64-byte aligned");
    const float* original_ptr = buf.data();

    buf.resize_in_place(ai::TensorShape({2, 6}));
    AI_CHECK_MSG(buf.data() == original_ptr,
                 "resize_in_place to smaller size on exclusive owner must reuse buffer");
    AI_CHECK_MSG(is_aligned(buf), "Resized tensor storage must remain 64-byte aligned");

    buf.resize_in_place(ai::TensorShape({3, 8}));
    AI_CHECK_MSG(buf.data() == original_ptr,
                 "resize_in_place within capacity on exclusive owner must reuse buffer");

    // Copy from non-contiguous tensor into exclusive buffer
    const ai::Tensor src(ai::TensorShape({4, 3}),
                         std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    AI_CHECK_MSG(is_aligned(src), "Vector-constructed Tensor storage must be 64-byte aligned");
    const ai::Tensor src_t = src.permute({1, 0});
    const ai::Tensor src_c = src_t.contiguous();
    AI_CHECK_MSG(is_aligned(src_c), "contiguous() materialization must be 64-byte aligned");
    const ai::IntTensor int_t(ai::TensorShape({3, 2}), 7);
    AI_CHECK_MSG(is_aligned(int_t), "IntTensor storage must be 64-byte aligned");
    buf.copy_from(src_t);
    AI_CHECK_MSG(buf.data() == original_ptr,
                 "copy_from within capacity on exclusive owner must reuse buffer");
    AI_CHECK_MSG(buf.shape() == ai::TensorShape({3, 4}), "copy_from shape mismatch");
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            AI_CHECK_MSG(buf.at({r, c}) == src.at({c, r}),
                         "copy_from non-contiguous element mismatch");
        }
    }

    // Shared view protection: resize_in_place must detach when another view exists
    ai::Tensor saved_view;
    {
        ai::Tensor owner(ai::TensorShape({2, 3}), std::vector<float>{1, 2, 3, 4, 5, 6});
        const float* owner_ptr = owner.data();
        saved_view = owner.view(ai::TensorShape({3, 2}));
        owner.resize_in_place(ai::TensorShape({2, 2}));
        AI_CHECK_MSG(owner.data() != owner_ptr,
                     "resize_in_place must allocate new storage when shared view exists");
        owner.fill(0.0f);
    }
    // shared view must outlive owner destruction cleanly under ASan
    AI_CHECK_MSG(saved_view.at({2, 1}) == 6.0f && saved_view.at({0, 0}) == 1.0f,
                 "shared view must retain original data after owner resize and destruction");

    // Explicit write-only factory returns empty for empty shape and 64-byte aligned storage otherwise.
    const ai::Tensor uninit_empty = ai::Tensor::uninitialized(ai::TensorShape({0, 4}));
    AI_CHECK_MSG(uninit_empty.empty() && uninit_empty.data() == nullptr &&
                     uninit_empty.shape() == ai::TensorShape({0, 4}),
                 "uninitialized empty Tensor must have null data() and preserve shape");
    ai::Tensor uninit_buf = ai::Tensor::uninitialized(ai::TensorShape({4, 8}));
    AI_CHECK_MSG(uninit_buf.shape() == ai::TensorShape({4, 8}) && uninit_buf.is_contiguous() &&
                     is_aligned(uninit_buf),
                 "uninitialized Tensor must be contiguous and 64-byte aligned");
    uninit_buf.fill(3.25f);
    for (std::size_t i = 0; i < uninit_buf.numel(); ++i) {
        AI_CHECK_MSG(uninit_buf.data()[i] == 3.25f,
                     "uninitialized Tensor must be fully writable after creation");
    }
    const ai::IntTensor uninit_ids = ai::IntTensor::uninitialized(ai::TensorShape({5}));
    AI_CHECK_MSG(uninit_ids.numel() == 5 && uninit_ids.is_contiguous() && is_aligned(uninit_ids),
                 "uninitialized IntTensor must be contiguous and 64-byte aligned");
}

void test_batched_matmul_and_gradients() {
    // 3D analytical check: (2, 2, 3) x (2, 3, 2) -> (2, 2, 2)
    {
        const ai::Tensor lhs(
            ai::TensorShape({2, 2, 3}),
            std::vector<float>{
                1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
                -1.0f, 0.5f, 2.0f, 1.5f, -2.0f, 0.0f,
            });
        const ai::Tensor rhs(
            ai::TensorShape({2, 3, 2}),
            std::vector<float>{
                1.0f, 0.0f, 0.0f, 1.0f, 1.0f, -1.0f,
                2.0f, -1.0f, 0.0f, 3.0f, 1.0f, 0.5f,
            });
        const ai::Tensor out = ai::batched_matmul(lhs, rhs);
        AI_CHECK_MSG(out.shape() == ai::TensorShape({2, 2, 2}), "3D batched_matmul output shape mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({0, 0, 0}), 4.0f, 1e-4f, 1e-3f), "b0 (0,0) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({0, 0, 1}), -1.0f, 1e-4f, 1e-3f), "b0 (0,1) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({0, 1, 0}), 10.0f, 1e-4f, 1e-3f), "b0 (1,0) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({0, 1, 1}), -1.0f, 1e-4f, 1e-3f), "b0 (1,1) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({1, 0, 0}), 0.0f, 1e-4f, 1e-3f), "b1 (0,0) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({1, 0, 1}), 3.5f, 1e-4f, 1e-3f), "b1 (0,1) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({1, 1, 0}), 3.0f, 1e-4f, 1e-3f), "b1 (1,0) mismatch");
        AI_CHECK_MSG(ai::test::approx_equal(out.at({1, 1, 1}), -7.5f, 1e-4f, 1e-3f), "b1 (1,1) mismatch");
    }

    // 3D finite-difference gradient check (including non-contiguous permuted rhs)
    {
        std::mt19937 rng(77U);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> a_vals(std::size_t{2} * 3U * 4U);
        std::vector<float> b_vals(std::size_t{2} * 5U * 4U);
        std::vector<float> u_vals(std::size_t{2} * 3U * 5U);
        for (float& v : a_vals) v = dist(rng);
        for (float& v : b_vals) v = dist(rng);
        for (float& v : u_vals) v = dist(rng);

        ai::Tensor lhs(ai::TensorShape({2, 3, 4}), a_vals);
        ai::Tensor rhs_raw(ai::TensorShape({2, 5, 4}), b_vals);
        const ai::Tensor rhs = rhs_raw.permute({0, 2, 1});  // non-contiguous (2, 4, 5)
        const ai::Tensor upstream(ai::TensorShape({2, 3, 5}), u_vals);

        const ai::BatchedMatmulGrads grads = ai::batched_matmul_backward(upstream, lhs, rhs);
        AI_CHECK_MSG(grads.d_lhs.shape() == lhs.shape(), "3D d_lhs shape mismatch");
        AI_CHECK_MSG(grads.d_rhs.shape() == rhs.shape(), "3D d_rhs shape mismatch");

        ai::test::check_finite_diff(
            lhs,
            grads.d_lhs,
            [&]() { return ai::test::weighted_loss(ai::batched_matmul(lhs, rhs), upstream); },
            1e-3f,
            1e-3f,
            2e-3f,
            "3D batched_matmul d_lhs finite diff mismatch");

        ai::Tensor rhs_contig = rhs.contiguous();
        ai::test::check_finite_diff(
            rhs_contig,
            grads.d_rhs,
            [&]() {
                return ai::test::weighted_loss(ai::batched_matmul(lhs, rhs_contig), upstream);
            },
            1e-3f,
            1e-3f,
            2e-3f,
            "3D batched_matmul d_rhs finite diff mismatch");
    }

    // 4D finite-difference gradient check: (2, 2, 3, 4) x (2, 2, 4, 3) -> (2, 2, 3, 3)
    {
        std::mt19937 rng(99U);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> a_vals(std::size_t{2} * 2U * 3U * 4U);
        std::vector<float> b_vals(std::size_t{2} * 2U * 4U * 3U);
        std::vector<float> u_vals(std::size_t{2} * 2U * 3U * 3U);
        for (float& v : a_vals) v = dist(rng);
        for (float& v : b_vals) v = dist(rng);
        for (float& v : u_vals) v = dist(rng);

        ai::Tensor lhs(ai::TensorShape({2, 2, 3, 4}), a_vals);
        ai::Tensor rhs(ai::TensorShape({2, 2, 4, 3}), b_vals);
        const ai::Tensor upstream(ai::TensorShape({2, 2, 3, 3}), u_vals);

        const ai::BatchedMatmulGrads grads = ai::batched_matmul_backward(upstream, lhs, rhs);
        AI_CHECK_MSG(grads.d_lhs.shape() == lhs.shape(), "4D d_lhs shape mismatch");
        AI_CHECK_MSG(grads.d_rhs.shape() == rhs.shape(), "4D d_rhs shape mismatch");

        ai::test::check_finite_diff(
            lhs,
            grads.d_lhs,
            [&]() { return ai::test::weighted_loss(ai::batched_matmul(lhs, rhs), upstream); },
            1e-3f,
            1e-3f,
            2e-3f,
            "4D batched_matmul d_lhs finite diff mismatch");
        ai::test::check_finite_diff(
            rhs,
            grads.d_rhs,
            [&]() { return ai::test::weighted_loss(ai::batched_matmul(lhs, rhs), upstream); },
            1e-3f,
            1e-3f,
            2e-3f,
            "4D batched_matmul d_rhs finite diff mismatch");
    }

    // Large 4D directional finite-difference check: (2, 4, 8, 8) x (2, 4, 8, 6)
    {
        std::mt19937 rng(2026U);
        std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
        std::vector<float> a_vals(std::size_t{2} * 4U * 8U * 8U);
        std::vector<float> b_vals(std::size_t{2} * 4U * 8U * 6U);
        std::vector<float> u_vals(std::size_t{2} * 4U * 8U * 6U);
        for (float& v : a_vals) v = dist(rng);
        for (float& v : b_vals) v = dist(rng);
        for (float& v : u_vals) v = dist(rng);

        ai::Tensor lhs(ai::TensorShape({2, 4, 8, 8}), a_vals);
        ai::Tensor rhs(ai::TensorShape({2, 4, 8, 6}), b_vals);
        const ai::Tensor upstream(ai::TensorShape({2, 4, 8, 6}), u_vals);

        const ai::BatchedMatmulGrads grads = ai::batched_matmul_backward(upstream, lhs, rhs);
        ai::test::check_directional_finite_diff(
            lhs,
            grads.d_lhs,
            [&]() { return ai::test::weighted_loss(ai::batched_matmul(lhs, rhs), upstream); },
            101U,
            4,
            1e-3f,
            1e-3f,
            2e-3f,
            "4D large directional d_lhs mismatch");
        ai::test::check_directional_finite_diff(
            rhs,
            grads.d_rhs,
            [&]() { return ai::test::weighted_loss(ai::batched_matmul(lhs, rhs), upstream); },
            202U,
            4,
            1e-3f,
            1e-3f,
            2e-3f,
            "4D large directional d_rhs mismatch");
    }

    // Parallel-batch determinism check across repeated calls (batch_count > num_threads).
    {
        std::mt19937 rng(4242U);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> a_vals(std::size_t{20} * std::size_t{16} * std::size_t{24});
        std::vector<float> b_vals(std::size_t{20} * std::size_t{24} * std::size_t{12});
        std::vector<float> u_vals(std::size_t{20} * std::size_t{16} * std::size_t{12});
        for (float& v : a_vals) {
            v = dist(rng);
        }
        for (float& v : b_vals) {
            v = dist(rng);
        }
        for (float& v : u_vals) {
            v = dist(rng);
        }

        const ai::Tensor lhs(ai::TensorShape({20, 16, 24}), a_vals);
        const ai::Tensor rhs(ai::TensorShape({20, 24, 12}), b_vals);
        const ai::Tensor upstream(ai::TensorShape({20, 16, 12}), u_vals);

        const ai::Tensor out_ref = ai::batched_matmul(lhs, rhs);
        const ai::BatchedMatmulGrads grads_ref = ai::batched_matmul_backward(upstream, lhs, rhs);
        for (int run = 0; run < 3; ++run) {
            const ai::Tensor out_cur = ai::batched_matmul(lhs, rhs);
            const ai::BatchedMatmulGrads grads_cur =
                ai::batched_matmul_backward(upstream, lhs, rhs);
            AI_CHECK_MSG(ai::test::tensors_approx_equal(out_cur, out_ref, 0.0f, 0.0f),
                         "batched_matmul must be bitwise deterministic across repeated calls");
            AI_CHECK_MSG(
                ai::test::tensors_approx_equal(grads_cur.d_lhs, grads_ref.d_lhs, 0.0f, 0.0f),
                "batched_matmul_backward d_lhs must be bitwise deterministic");
            AI_CHECK_MSG(
                ai::test::tensors_approx_equal(grads_cur.d_rhs, grads_ref.d_rhs, 0.0f, 0.0f),
                "batched_matmul_backward d_rhs must be bitwise deterministic");
        }
    }
}

void test_error_paths() {
    const ai::Tensor empty_t;
    const ai::Tensor t2d(ai::TensorShape({2, 3}), 1.0f);
    const ai::Tensor t1d(ai::TensorShape({6}), 1.0f);

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(empty_t.as_row_major_matrix(1, 1)); },
        "as_row_major_matrix on empty tensor must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.as_row_major_matrix(0, 6)); },
        "as_row_major_matrix with 0 rows must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.as_row_major_matrix(2, 2)); },
        "as_row_major_matrix with numel mismatch must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t1d.flatten_last_dim()); },
        "flatten_last_dim on rank-1 tensor must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.as_vector()); },
        "as_vector on rank-2 tensor must throw");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.view(ai::TensorShape({2, 2}))); },
        "view with wrong numel must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.view(ai::TensorShape{})); },
        "view with empty shape on non-empty tensor must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.reshape(ai::TensorShape({5}))); },
        "reshape with wrong numel must throw");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(empty_t.permute({})); },
        "permute on rank-0 tensor must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.permute({0})); },
        "permute with wrong axes count must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.permute({0, 0})); },
        "permute with duplicate axes must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.permute({0, 2})); },
        "permute with out-of-range axis must throw");

    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(t2d.slice(2, 0, 1)); },
        "slice with axis >= rank must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(t2d.slice(0, 1, 1)); },
        "slice with start == end must throw");
    ai::test::expect_throws<std::out_of_range>(
        [&]() { static_cast<void>(t2d.slice(0, 0, 3)); },
        "slice with end > dim must throw");

    // batched_matmul errors
    const ai::Tensor a3(ai::TensorShape({2, 3, 4}), 1.0f);
    const ai::Tensor b3_bad_k(ai::TensorShape({2, 5, 3}), 1.0f);
    const ai::Tensor b3_bad_b(ai::TensorShape({3, 4, 2}), 1.0f);
    const ai::Tensor b4(ai::TensorShape({2, 1, 4, 2}), 1.0f);
    const ai::Tensor a5(ai::TensorShape({1, 2, 1, 3, 4}), 1.0f);
    const ai::Tensor b5(ai::TensorShape({1, 2, 1, 4, 2}), 1.0f);

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::batched_matmul(t2d, t2d)); },
        "batched_matmul on 2D must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::batched_matmul(a5, b5)); },
        "batched_matmul on 5D must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::batched_matmul(a3, b4)); },
        "batched_matmul with mismatched ranks must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::batched_matmul(a3, b3_bad_k)); },
        "batched_matmul with mismatched inner K must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::batched_matmul(a3, b3_bad_b)); },
        "batched_matmul with mismatched batch size must throw");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::batched_matmul_backward(t2d, a3, ai::Tensor(ai::TensorShape({2, 4, 5}), 1.0f))); },
        "batched_matmul_backward with mismatched grad_output shape must throw");
}

}  // namespace

int main() {
    test_tensor_shape_and_limits();
    test_construction_and_int_tensor();
    test_zero_copy_views_and_eigen_maps();
    test_permute_slice_and_contiguous();
    test_shape_stride_property_tests();
    test_buffer_reuse_and_shared_lifetime();
    test_batched_matmul_and_gradients();
    test_error_paths();
    std::cout << "Tensor tests passed.\n";
    return 0;
}
