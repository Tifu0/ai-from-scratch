add_executable(ai_bench main.cpp)

target_link_libraries(ai_bench
    PRIVATE
        ai::core
)

target_compile_features(ai_bench PRIVATE cxx_std_20)

if(AI_ENABLE_NATIVE_ARCH)
    target_compile_definitions(ai_bench PRIVATE AI_BENCH_NATIVE_ARCH=1)
else()
    target_compile_definitions(ai_bench PRIVATE AI_BENCH_NATIVE_ARCH=0)
endif()

if(MSVC)
    target_compile_options(ai_bench PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()
