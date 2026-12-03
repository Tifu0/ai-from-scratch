add_executable(test_smoke test_smoke.cpp)
target_link_libraries(test_smoke PRIVATE ai::core)

if(MSVC)
    target_compile_options(test_smoke PRIVATE /W4 /permissive-)
else()
    target_compile_options(test_smoke PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME smoke COMMAND test_smoke)
