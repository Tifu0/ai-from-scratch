add_library(ai_llm_lib STATIC
    llm_cli.cpp
    llm_generate.cpp
    llm_model.cpp
    llm_trainer.cpp
)

target_include_directories(ai_llm_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai_llm_lib
    PUBLIC
        ai::core
        ai_models_common
)

target_compile_features(ai_llm_lib PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(ai_llm_lib PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_llm_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ai_llm main.cpp)

target_link_libraries(ai_llm
    PRIVATE
        ai_llm_lib
)

if(WIN32)
    target_link_libraries(ai_llm PRIVATE shell32)
endif()

if(MSVC)
    target_compile_options(ai_llm PRIVATE /W4 /permissive-)
else()
    target_compile_options(ai_llm PRIVATE -Wall -Wextra -Wpedantic)
endif()
