#include "ai/parameter.hpp"

#include <stdexcept>
#include <utility>

namespace ai {

namespace {

void validate_dimensions(Eigen::Index rows, Eigen::Index cols, const char* context) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument(context);
    }
}

}  // namespace

Parameter::Parameter(Eigen::Index rows, Eigen::Index cols) {
    validate_dimensions(rows, cols, "Parameter dimensions must be positive");
    data = Eigen::MatrixXf::Zero(rows, cols);
    grad = Eigen::MatrixXf::Zero(rows, cols);
}

Parameter::Parameter(Eigen::MatrixXf initial_data) {
    validate_dimensions(initial_data.rows(), initial_data.cols(),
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

void Parameter::accumulate_grad(const Eigen::MatrixXf& delta) {
    if (empty()) {
        throw std::invalid_argument("Cannot accumulate gradient into an empty Parameter");
    }
    if (!shapes_match()) {
        throw std::logic_error("Parameter data and grad shapes do not match");
    }
    if (delta.rows() != data.rows() || delta.cols() != data.cols()) {
        throw std::invalid_argument("Gradient delta shape does not match Parameter shape");
    }
    grad += delta;
}

}  // namespace ai
