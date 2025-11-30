add_library(ahcr_kernels STATIC matmul.cpp matmul_avx2.cpp matmul_openmp.cpp)
target_include_directories(ahcr_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
add_executable(ahcr_demo main.cpp)
target_link_libraries(ahcr_demo PRIVATE ahcr_kernels)

add_executable(bench_runtime bench.cpp)
target_link_libraries(bench_runtime PRIVATE ahcr_kernels)
target_compile_options(bench_runtime PRIVATE -march=native)
