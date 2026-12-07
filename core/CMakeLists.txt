add_library(ai_core STATIC
    src/activations.cpp
    src/core.cpp
    src/data.cpp
    src/linear.cpp
    src/losses.cpp
    src/metrics.cpp
    src/module.cpp
    src/optimizers.cpp
    src/parameter.cpp
    src/regularization.cpp
    src/sequential.cpp
    src/softmax.cpp
)

add_library(ai::core ALIAS ai_core)

target_include_directories(ai_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(ai_core
    PUBLIC
        Eigen3::Eigen
)

target_compile_features(ai_core PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
