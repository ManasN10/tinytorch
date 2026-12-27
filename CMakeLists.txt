cmake_minimum_required(VERSION 3.28)
project(tinytorch LANGUAGES CXX)

option(TT_PYTHON "Build the Python module" ON)
option(TT_TESTS "Build the C++ tests" OFF)
option(TT_BENCH "Build the micro-benchmarks" OFF)
option(TT_NATIVE "Use every instruction set this processor has" ON)
option(TT_WERROR "Treat warnings as errors" OFF)
set(TT_SANITIZE "" CACHE STRING "Sanitizers, for example address,undefined")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

find_package(Threads REQUIRED)

file(GLOB TT_SOURCES CONFIGURE_DEPENDS src/*.cpp src/matmul/*.cpp)
add_library(tt STATIC ${TT_SOURCES})
target_include_directories(tt PUBLIC include PRIVATE src)
target_link_libraries(tt PUBLIC Threads::Threads)
target_compile_options(tt PRIVATE -Wall -Wextra -Wpedantic)
if(TT_WERROR)
  target_compile_options(tt PRIVATE -Werror)
endif()
if(TT_NATIVE)
  target_compile_options(tt PRIVATE -march=native)
endif()
# The first three matmul stages stay scalar, so that stage 4 shows what SIMD adds.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(TT_SCALAR -fno-vectorize -fno-slp-vectorize)
else()
  set(TT_SCALAR -fno-tree-loop-vectorize -fno-tree-slp-vectorize)
endif()
set_source_files_properties(src/matmul/naive.cpp src/matmul/reordered.cpp src/matmul/blocked.cpp
                            PROPERTIES COMPILE_OPTIONS "${TT_SCALAR}")
if(TT_SANITIZE)
  target_compile_options(tt PUBLIC -fsanitize=${TT_SANITIZE} -fno-sanitize-recover=all
                                   -fno-omit-frame-pointer -g)
  target_link_options(tt PUBLIC -fsanitize=${TT_SANITIZE})
endif()

if(TT_PYTHON)
  find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NOMINSIZE python/bindings.cpp)
  target_link_libraries(_core PRIVATE tt)
  if(NOT TT_SANITIZE)  # writing the type stub means importing the module
    nanobind_add_stub(_core_stub MODULE _core DEPENDS _core INCLUDE_PRIVATE  # keeps add_ and mul_
                      OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/python/tinytorch/_core.pyi
                      PYTHON_PATH $<TARGET_FILE_DIR:_core>)
  endif()
  if(SKBUILD)
    install(TARGETS _core LIBRARY DESTINATION tinytorch)
  elseif(TT_SANITIZE)
    # Beside a copy of the Python files, so the normal build stays usable.
    file(COPY python/tinytorch DESTINATION ${CMAKE_BINARY_DIR}/python FILES_MATCHING PATTERN "*.py")
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                           ${CMAKE_BINARY_DIR}/python/tinytorch)
  else()
    # Next to the Python files, so PYTHONPATH=python is all a checkout needs.
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                           ${CMAKE_CURRENT_SOURCE_DIR}/python/tinytorch)
  endif()
endif()

# Uses the installed library if there is one, and downloads it if not.
include(FetchContent)
if(TT_TESTS)
  FetchContent_Declare(GTest URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
                       FIND_PACKAGE_ARGS)
  set(INSTALL_GTEST OFF)
  FetchContent_MakeAvailable(GTest)
  add_executable(test_core tests/cpp/test_core.cpp)
  target_link_libraries(test_core PRIVATE tt GTest::gtest_main)
endif()

if(TT_BENCH)
  set(BENCHMARK_ENABLE_TESTING OFF)
  set(BENCHMARK_ENABLE_INSTALL OFF)
  FetchContent_Declare(benchmark URL https://github.com/google/benchmark/archive/refs/tags/v1.9.4.tar.gz
                       FIND_PACKAGE_ARGS)
  FetchContent_MakeAvailable(benchmark)
  add_executable(bench_matmul bench/bench_matmul.cpp)
  target_link_libraries(bench_matmul PRIVATE tt benchmark::benchmark)
endif()
