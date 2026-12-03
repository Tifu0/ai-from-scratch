#include "ai/core.hpp"
#include <cassert>
#include <iostream>

int main() {
    assert(ai::version() == "0.1.0");
    assert(ai::backend_ready());

    Eigen::MatrixXf a(2, 3);
    a << 1.0f, 2.0f, 3.0f,
         4.0f, 5.0f, 6.0f;
    Eigen::MatrixXf b = Eigen::MatrixXf::Ones(3, 2);
    Eigen::MatrixXf c = a * b;

    assert(c.rows() == 2 && c.cols() == 2);
    assert(c(0, 0) == 6.0f);
    assert(c(1, 0) == 15.0f);

    std::cout << "Smoke test passed (ai_core v" << ai::version() << ")\n";
    return 0;
}
