cmake_minimum_required(VERSION 3.20)
project(ai_from_scratch VERSION 1.0.0 LANGUAGES CXX)

# Enforce C++20 across the whole project
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AI_BUILD_TESTS "Build unit and gradient-checking tests" ON)
option(AI_BUILD_MODELS "Build model executables" ON)
option(AI_BUILD_BENCHMARKS "Build optional performance benchmarks (ai_bench)" OFF)
option(AI_ENABLE_NATIVE_ARCH "Enable native CPU ISA optimizations (-march=native or /arch:AVX2) in non-Debug builds" OFF)
option(AI_ENABLE_OPENMP "Enable OpenMP parallelization (Eigen GEMMs, batched_matmul, Conv2D, Pooling, BatchNorm2D, LayerNorm/RMSNorm, RoPE, and SDPA/MHA)" OFF)

if(AI_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
endif()

# Locate Eigen3 (local build/install path first, then system, then FetchContent fallback)
if(NOT DEFINED Eigen3_DIR)
    if(EXISTS "C:/Libraries/eigen/build/Eigen3Config.cmake")
        set(Eigen3_DIR "C:/Libraries/eigen/build")
    elseif(EXISTS "C:/Libraries/eigen")
        list(APPEND CMAKE_PREFIX_PATH "C:/Libraries/eigen")
    endif()
endif()

find_package(Eigen3 QUIET NO_MODULE)

if(TARGET Eigen3::Eigen)
    message(STATUS "Using local Eigen3")
else()
    include(FetchContent)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    message(STATUS "Eigen3 not found locally; fetching Eigen 3.4.0...")
    FetchContent_Declare(
        Eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        3.4.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(Eigen)

    # Treat FetchContent Eigen headers as system includes so strict project warnings do not fail on Eigen 3.4.0 internals.
    if(TARGET eigen)
        get_target_property(_eigen_include_dirs eigen INTERFACE_INCLUDE_DIRECTORIES)
        if(_eigen_include_dirs)
            set_target_properties(eigen PROPERTIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_eigen_include_dirs}"
            )
        endif()
    endif()
endif()

add_subdirectory(core)

if(AI_BUILD_MODELS)
    add_subdirectory(models)
endif()

if(AI_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(AI_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
