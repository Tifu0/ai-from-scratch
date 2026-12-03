cmake_minimum_required(VERSION 3.20)
project(ai_from_scratch VERSION 0.1.0 LANGUAGES CXX)

# Enforce C++20 across the whole project
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AI_BUILD_TESTS "Build unit and gradient-checking tests" ON)
option(AI_BUILD_MODELS "Build model executables" ON)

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
endif()

add_subdirectory(core)

if(AI_BUILD_MODELS)
    add_subdirectory(models)
endif()

if(AI_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
