#include "ai/core.hpp"
#include "test_utils.hpp"

#include <Eigen/Core>
#include <iostream>

int main() {
    AI_CHECK(ai::version() == "0.1.0");
    AI_CHECK(ai::backend_ready());

    Eigen::MatrixXf a(2, 3);
    a << 1.0f, 2.0f, 3.0f,
         4.0f, 5.0f, 6.0f;
    Eigen::MatrixXf b = Eigen::MatrixXf::Ones(3, 2);
    Eigen::MatrixXf c = a * b;

    AI_CHECK(c.rows() == 2 && c.cols() == 2);
    AI_CHECK(c(0, 0) == 6.0f);
    AI_CHECK(c(1, 0) == 15.0f);

    std::cout << "Smoke test passed (ai_core v" << ai::version() << ")\n";
    return 0;
}
