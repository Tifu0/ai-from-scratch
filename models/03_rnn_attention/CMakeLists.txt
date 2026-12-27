add_library(ai_rnn_lib STATIC
    rnn_cli.cpp
    rnn_data.cpp
    rnn_model.cpp
    rnn_trainer.cpp
)

target_include_directories(ai_rnn_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai_rnn_lib
    PUBLIC
        ai::core
    PRIVATE
        ai_models_common
)

target_compile_features(ai_rnn_lib PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_rnn_lib PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_rnn_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ai_rnn main.cpp)

target_link_libraries(ai_rnn
    PRIVATE
        ai_rnn_lib
        ai_models_common
)

if(MSVC)
    target_compile_options(ai_rnn PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_rnn PRIVATE -Wall -Wextra -Wpedantic)
endif()
