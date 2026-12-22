add_library(ai_mlp_lib STATIC
    mlp_cli.cpp
    mlp_model.cpp
    mlp_trainer.cpp
)

target_include_directories(ai_mlp_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai_mlp_lib
    PUBLIC
        ai::core
    PRIVATE
        ai_models_common
)

target_compile_features(ai_mlp_lib PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_mlp_lib PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_mlp_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ai_mlp main.cpp)

target_link_libraries(ai_mlp
    PRIVATE
        ai_mlp_lib
)

if(MSVC)
    target_compile_options(ai_mlp PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_mlp PRIVATE -Wall -Wextra -Wpedantic)
endif()
