add_library(ai_cnn_lib STATIC
    cnn_cli.cpp
    cnn_model.cpp
    cnn_trainer.cpp
)

target_include_directories(ai_cnn_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai_cnn_lib
    PUBLIC
        ai::core
    PRIVATE
        ai_models_common
)

target_compile_features(ai_cnn_lib PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_cnn_lib PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_cnn_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ai_cnn main.cpp)

target_link_libraries(ai_cnn
    PRIVATE
        ai_cnn_lib
        ai_models_common
)

if(MSVC)
    target_compile_options(ai_cnn PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_cnn PRIVATE -Wall -Wextra -Wpedantic)
endif()
