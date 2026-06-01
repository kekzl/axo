cmake_minimum_required(VERSION 3.28)
project(cllm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# CMake 3.28 does not recognise CUDA standard 23.
# Suppress CMake's CUDA standard flag entirely and inject --std=c++23 via
# add_compile_options (generator expression ensures it only hits CUDA files
# and is appended AFTER any CMake-generated flags).
set(CMAKE_CUDA_STANDARD_REQUIRED OFF)
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--std=c++23>")
set(CMAKE_CUDA_ARCHITECTURES 120)   # Blackwell sm_120 (RTX 5090)

enable_testing()

find_package(CUDAToolkit REQUIRED)

add_library(cllm_core)
target_sources(cllm_core PRIVATE src/main_stub.cu)   # ersetzt in Phase 1
target_include_directories(cllm_core PUBLIC src)

add_executable(cllm src/main.cu)
target_link_libraries(cllm PRIVATE cllm_core)
