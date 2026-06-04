cmake_minimum_required(VERSION 3.28)
project(axo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# CMake 3.28 does not recognise CUDA standard 23; inject the dialect directly.
set(CMAKE_CUDA_STANDARD_REQUIRED OFF)
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--std=c++23>")
set(CMAKE_CUDA_ARCHITECTURES 120)   # Blackwell sm_120 (RTX 5090)

enable_testing()
find_package(CUDAToolkit REQUIRED)

add_library(axo_core)
target_sources(axo_core PRIVATE
    src/neuron.cu
    src/encoder.cu
    src/synapse.cu
    src/network.cu
    src/io.cpp
    src/mnist.cpp
    src/patterns.cpp
    src/selectivity.cpp
    src/track.cpp
)
target_include_directories(axo_core PUBLIC src)
target_link_libraries(axo_core PUBLIC CUDA::curand)

add_executable(axo src/main.cu)
target_link_libraries(axo PRIVATE axo_core)

foreach(t test_neuron test_encoder test_synapse test_network test_patterns test_selectivity test_rstdp test_track test_fa)
    add_executable(${t} tests/${t}.cu)
    target_link_libraries(${t} PRIVATE axo_core)
    target_include_directories(${t} PRIVATE tests src)
    add_test(NAME ${t} COMMAND ${t})
endforeach()
