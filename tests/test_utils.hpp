/**
 * @file test_utils.hpp
 * @brief Minimal self-contained assertion macros for CTest unit tests.
 */

#pragma once

#include <cstdlib>
#include <iostream>

namespace ai::test {

/**
 * @brief Reports a failed test assertion with file, line, and expression before aborting.
 * @param file Source file path captured via __FILE__.
 * @param line Source line number captured via __LINE__.
 * @param expr Stringified failing expression.
 * @param message Optional diagnostic message (may be nullptr).
 */
[[noreturn]] inline void fail(const char* file,
                              int line,
                              const char* expr,
                              const char* message = nullptr) {
    std::cerr << file << ':' << line << ": Test assertion failed (" << expr << ')';
    if (message != nullptr && message[0] != '\0') {
        std::cerr << ": " << message;
    }
    std::cerr << '\n';
    std::abort();
}

}  // namespace ai::test

#define AI_CHECK(cond)                                              \
    do {                                                            \
        if (!(cond)) {                                              \
            ::ai::test::fail(__FILE__, __LINE__, #cond);            \
        }                                                           \
    } while (false)

#define AI_CHECK_MSG(cond, msg)                                     \
    do {                                                            \
        if (!(cond)) {                                              \
            ::ai::test::fail(__FILE__, __LINE__, #cond, (msg));     \
        }                                                           \
    } while (false)
