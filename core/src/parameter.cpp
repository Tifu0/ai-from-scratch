#include "ai/parameter.hpp"

#include <stdexcept>
#include <utility>

namespace ai {

Parameter::Parameter(const TensorShape& param_shape) {
    if (param_shape.empty()) {
        throw std::invalid_argument("Parameter shape must be non-empty");
    }
    data = Tensor(param_shape);
    grad = Tensor(param_shape);
}

Parameter::Parameter(const Tensor& initial_data) {
    if (initial_data.empty()) {
        throw std::invalid_argument("Initial Parameter tensor must be non-empty");
    }
    data = initial_data.clone();
    grad = Tensor(data.shape());
}

const TensorShape& Parameter::shape() const noexcept {
    return data.shape();
}

std::size_t Parameter::rank() const noexcept {
    return data.rank();
}

std::size_t Parameter::numel() const noexcept {
    return data.numel();
}

bool Parameter::empty() const noexcept {
    return data.empty();
}

bool Parameter::shapes_match() const noexcept {
    return data.shape() == grad.shape() && data.is_contiguous() && grad.is_contiguous();
}

void Parameter::zero_grad() {
    if (empty()) {
        grad = Tensor{};
        return;
    }
    if (shapes_match()) {
        grad.fill(0.0f);
        return;
    }
    grad = Tensor(data.shape());
}

void Parameter::accumulate_grad(const Tensor& delta) {
    if (empty()) {
        throw std::invalid_argument("Cannot accumulate gradient into an empty Parameter");
    }
    if (!shapes_match()) {
        throw std::logic_error("Parameter data and grad shapes do not match");
    }
    if (delta.shape() != data.shape()) {
        throw std::invalid_argument("Gradient delta shape does not match Parameter shape");
    }

    const Tensor delta_c = delta.contiguous();
    const Eigen::Index n = static_cast<Eigen::Index>(numel());
    Eigen::Map<Eigen::ArrayXf> grad_arr(grad.data(), n);
    const Eigen::Map<const Eigen::ArrayXf> delta_arr(delta_c.data(), n);
    grad_arr += delta_arr;
}

void Parameter::validate_matrix_grad_accumulation(Eigen::Index delta_rows,
                                                  Eigen::Index delta_cols) const {
    if (empty()) {
        throw std::invalid_argument("Cannot accumulate gradient into an empty Parameter");
    }
    if (!shapes_match()) {
        throw std::logic_error("Parameter data and grad shapes do not match");
    }
    if (delta_rows <= 0 || delta_cols <= 0) {
        throw std::invalid_argument("Gradient delta matrix dimensions must be positive");
    }
    const std::size_t r_u = static_cast<std::size_t>(delta_rows);
    const std::size_t c_u = static_cast<std::size_t>(delta_cols);

    if (rank() == 2) {
        if (r_u != data.dim(0) || c_u != data.dim(1)) {
            throw std::invalid_argument("Gradient delta shape does not match 2D Parameter shape");
        }
        return;
    }
    if (rank() == 1) {
        const std::size_t len = data.dim(0);
        if (!((r_u == 1 && c_u == len) || (r_u == len && c_u == 1))) {
            throw std::invalid_argument("Gradient delta shape does not match 1D Parameter shape");
        }
        return;
    }
    if (r_u > numel() / c_u || r_u * c_u != numel()) {
        throw std::invalid_argument("Gradient delta element count does not match Parameter numel()");
    }
}

}  // namespace ai
