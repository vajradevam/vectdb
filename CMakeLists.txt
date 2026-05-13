cmake_minimum_required(VERSION 3.16)
project(vectdb VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VECTDB_BUILD_TESTS "Build vectdb tests" ON)
option(VECTDB_BUILD_EXAMPLES "Build vectdb examples" ON)
option(VECTDB_BUILD_PYTHON "Build vectdb Python bindings" ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(vectdb
    src/collection.cpp
    src/distance.cpp
    src/flat_index.cpp
    src/hnsw_index.cpp
    src/persistence.cpp
    src/vector_database.cpp
)

target_include_directories(vectdb PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(vectdb PUBLIC cxx_std_17)

if(MSVC)
    target_compile_options(vectdb PRIVATE /W4)
else()
    target_compile_options(vectdb PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(VECTDB_BUILD_EXAMPLES)
    add_executable(vectdb_demo examples/demo.cpp)
    target_link_libraries(vectdb_demo PRIVATE vectdb)

    add_executable(vectdb_hard_negative_mining examples/hard_negative_mining.cpp)
    target_link_libraries(vectdb_hard_negative_mining PRIVATE vectdb)

    add_executable(vectdb_deduplication examples/deduplication.cpp)
    target_link_libraries(vectdb_deduplication PRIVATE vectdb)

    add_executable(vectdb_multi_collection examples/multi_collection.cpp)
    target_link_libraries(vectdb_multi_collection PRIVATE vectdb)
endif()

if(VECTDB_BUILD_TESTS)
    enable_testing()
    add_executable(vectdb_tests tests/vector_database_tests.cpp)
    target_link_libraries(vectdb_tests PRIVATE vectdb)
    add_test(NAME vectdb_tests COMMAND vectdb_tests)
endif()

if(VECTDB_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(vectdb_python src/python_bindings.cpp)
    target_link_libraries(vectdb_python PRIVATE vectdb)
    target_include_directories(vectdb_python PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(vectdb_python PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
        OUTPUT_NAME "vectdb"
    )
endif()

