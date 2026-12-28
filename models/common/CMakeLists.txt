add_library(ai_models_common STATIC
    checkpoint_utils.cpp
    cli_utils.cpp
    sequence_task_data.cpp
    trainer_utils.cpp
)

target_include_directories(ai_models_common
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai_models_common
    PUBLIC
        ai::core
)

target_compile_features(ai_models_common PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_models_common PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_models_common PRIVATE -Wall -Wextra -Wpedantic)
endif()
