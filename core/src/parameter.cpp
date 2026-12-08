#include "ai/parameter.hpp"
#include "validation.hpp"

#include <stdexcept>
#include <utility>

namespace ai {

Parameter::Parameter(Eigen::Index rows, Eigen::Index cols) {
    detail::validate_positive_dims(rows, cols, "Parameter dimensions must be positive");
    data = Eigen::MatrixXf::Zero(rows, cols);
    grad = Eigen::MatrixXf::Zero(rows, cols);
}

Parameter::Parameter(Eigen::MatrixXf initial_data) {
    detail::validate_positive_dims(initial_data.rows(), initial_data.cols(),
                                   "Initial Parameter matrix must be non-empty");
    data = std::move(initial_data);
    grad = Eigen::MatrixXf::Zero(data.rows(), data.cols());
}

Eigen::Index Parameter::rows() const noexcept {
    return data.rows();
}

Eigen::Index Parameter::cols() const noexcept {
    return data.cols();
}

Eigen::Index Parameter::size() const noexcept {
    return data.size();
}

bool Parameter::empty() const noexcept {
    return data.size() == 0;
}

bool Parameter::shapes_match() const noexcept {
    return data.rows() == grad.rows() && data.cols() == grad.cols();
}

void Parameter::zero_grad() {
    if (shapes_match()) {
        grad.setZero();
        return;
    }
    grad = Eigen::MatrixXf::Zero(data.rows(), data.cols());
}

void Parameter::validate_grad_accumulation(Eigen::Index delta_rows,
                                           Eigen::Index delta_cols) const {
    if (empty()) {
        throw std::invalid_argument("Cannot accumulate gradient into an empty Parameter");
    }
    if (!shapes_match()) {
        throw std::logic_error("Parameter data and grad shapes do not match");
    }
    if (delta_rows != data.rows() || delta_cols != data.cols()) {
        throw std::invalid_argument("Gradient delta shape does not match Parameter shape");
    }
}

}  // namespace ai
