cmake_minimum_required(VERSION 3.28)

project(TreeWrapper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)

message(STATUS "Fetching pybind11...")
FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v2.11.1
)

message(STATUS "Fetching tree-similarity (APTED)...")
FetchContent_Declare(
        tree_similarity
        GIT_REPOSITORY https://github.com/DatabaseGroup/tree-similarity.git
        GIT_TAG        master
)

message(STATUS "Fetching eigen...")
FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        5.0.0
)

message(STATUS "Fetching nlohmann/json...")
FetchContent_Declare(
        json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG        v3.12.0
)

FetchContent_MakeAvailable(pybind11 tree_similarity eigen json)

find_package(Python REQUIRED COMPONENTS Interpreter Development)

execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import numpy; print(numpy.get_include())"
        OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "NumPy include dir found at: ${NUMPY_INCLUDE_DIR}")

pybind11_add_module(tree_wrapper module.cpp VectorCostModel.cpp ComputeFunction.cpp)

set_target_properties(tree_wrapper PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

find_package(OpenMP REQUIRED)

target_include_directories(tree_wrapper PRIVATE
        ${tree_similarity_SOURCE_DIR}/src
        ${NUMPY_INCLUDE_DIR}
)

target_link_libraries(tree_wrapper PRIVATE Eigen3::Eigen nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)


if(MSVC)
    target_compile_options(tree_wrapper PRIVATE /O2 /fp:fast)
else()
    target_compile_options(tree_wrapper PRIVATE -O3 -march=native -ffast-math)
endif()
