function(ai_add_test test_name target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE ai::core)

    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME ${test_name} COMMAND ${target_name})
endfunction()

ai_add_test(smoke test_smoke test_smoke.cpp)
ai_add_test(parameter test_parameter test_parameter.cpp)
ai_add_test(module test_module test_module.cpp)
ai_add_test(linear test_linear test_linear.cpp)
ai_add_test(activations test_activations test_activations.cpp)
ai_add_test(softmax test_softmax test_softmax.cpp)
