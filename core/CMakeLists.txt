add_library(ai_core STATIC
    src/activations.cpp
    src/attention.cpp
    src/blocks.cpp
    src/bpe.cpp
    src/cifar10.cpp
    src/conv2d.cpp
    src/core.cpp
    src/data.cpp
    src/embedding.cpp
    src/factories.cpp
    src/kv_cache.cpp
    src/linear.cpp
    src/losses.cpp
    src/lstm.cpp
    src/metrics.cpp
    src/mha.cpp
    src/module.cpp
    src/normalization.cpp
    src/optimizers.cpp
    src/parameter.cpp
    src/pooling.cpp
    src/positional.cpp
    src/regularization.cpp
    src/rnn.cpp
    src/sampling.cpp
    src/schedulers.cpp
    src/sequence_data.cpp
    src/sequential.cpp
    src/serialization.cpp
    src/softmax.cpp
    src/tensor.cpp
    src/token_dataset.cpp
    src/tokenizer.cpp
    src/trainer.cpp
    src/transformer.cpp
    src/transforms.cpp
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

if(AI_ENABLE_NATIVE_ARCH)
    if(MSVC)
        target_compile_options(ai_core PUBLIC $<$<NOT:$<CONFIG:Debug>>:/arch:AVX2>)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(ai_core PUBLIC $<$<NOT:$<CONFIG:Debug>>:-march=native>)
        if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            # Work around GCC Bug 54412: Win64 ABI guarantees 16-byte stack alignment while
            # MinGW GCC may emit aligned 256-bit vmovdqa spills against %rsp under -march=native.
            include(CheckCXXCompilerFlag)
            check_cxx_compiler_flag("-Wa,-muse-unaligned-vector-move" AI_HAS_UNALIGNED_VECTOR_MOVE)
            if(AI_HAS_UNALIGNED_VECTOR_MOVE)
                target_compile_options(
                    ai_core PUBLIC $<$<NOT:$<CONFIG:Debug>>:-Wa,-muse-unaligned-vector-move>)
            endif()
        endif()
    endif()
endif()

if(AI_ENABLE_OPENMP)
    target_link_libraries(ai_core PUBLIC OpenMP::OpenMP_CXX)
endif()
