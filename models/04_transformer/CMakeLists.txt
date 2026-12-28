add_library(ai_transformer_lib STATIC
    transformer_cli.cpp
    transformer_model.cpp
    transformer_trainer.cpp
)

target_include_directories(ai_transformer_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai_transformer_lib
    PUBLIC
        ai::core
        ai_models_common
)

target_compile_features(ai_transformer_lib PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_transformer_lib PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_transformer_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ai_transformer main.cpp)

target_link_libraries(ai_transformer
    PRIVATE
        ai_transformer_lib
        ai_models_common
)

if(MSVC)
    target_compile_options(ai_transformer PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_transformer PRIVATE -Wall -Wextra -Wpedantic)
endif()
