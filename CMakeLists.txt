cmake_minimum_required(VERSION 3.20)
project(s1rt CXX C)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" AND NOT ANDROID_ABI STREQUAL "arm64-v8a")
    message(FATAL_ERROR "s1rt needs a 64-bit ARM CPU with the dot-product instructions (ARMv8.2 or later). Found: ${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp supplies the tokenizer and the baseline backend for .gguf files.
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
if(NOT EXISTS ${LLAMA_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "llama.cpp is missing. Run: git submodule update --init --depth 1")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(part EXAMPLES TOOLS TESTS SERVER COMMON)
    set(LLAMA_BUILD_${part} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
option(GGML_METAL "Build the Metal backend of llama.cpp, for --gpu 1 with a .gguf file" OFF)
option(GGML_OPENMP "Use OpenMP in llama.cpp" OFF)
set(S1_SANITIZE "" CACHE STRING "Build with this sanitizer, for example address,undefined or thread")
if(S1_SANITIZE)
    add_compile_options(-fsanitize=${S1_SANITIZE} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${S1_SANITIZE})
endif()
add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)
set(NLOHMANN_DIR ${LLAMA_DIR}/vendor)

find_package(Threads REQUIRED)

# The runtime. It has no dependencies.
add_library(s1rt STATIC src/rt/model.cpp src/rt/pool.cpp src/rt/kernels.cpp src/rt/kernels_i8mm.cpp)
# Each kernel file gets the instructions it needs. The CPU is checked for i8mm at run time.
set_source_files_properties(src/rt/kernels.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod;-O3")
set_source_files_properties(src/rt/kernels_i8mm.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+i8mm;-O3")
target_link_libraries(s1rt PUBLIC Threads::Threads)

# The engine: text in, probabilities out.
add_library(s1core STATIC src/bench.cpp src/s1core.cpp src/scorer.cpp src/text_cache.cpp)
target_include_directories(s1core PUBLIC include PRIVATE ${NLOHMANN_DIR})
target_link_libraries(s1core PUBLIC s1rt llama)

add_executable(s1cli tools/s1cli.cpp)
target_include_directories(s1cli PRIVATE ${NLOHMANN_DIR})
target_link_libraries(s1cli PRIVATE s1core)

add_executable(typing examples/typing.c)
target_link_libraries(typing PRIVATE s1core)
set_target_properties(typing PROPERTIES LINKER_LANGUAGE CXX)

add_executable(s1_tests tests/test_main.cpp tests/test_text_cache.cpp tests/test_engine.cpp tests/test_incremental.cpp
    tests/test_bench.cpp tests/test_rt_kernels.cpp tests/test_scorer.cpp tests/test_fixed.cpp)
target_include_directories(s1_tests PRIVATE tests ${NLOHMANN_DIR})
target_compile_definitions(s1_tests PRIVATE S1_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
target_link_libraries(s1_tests PRIVATE s1core)
