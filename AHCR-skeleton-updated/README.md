# Adaptive Heterogeneous Compute Runtime (AHCR) - Skeleton Repo

This repository contains a **starter skeleton** for the AHCR project:
Adaptive Heterogeneous Compute Runtime that dynamically schedules ML kernels across CPU, GPU and FPGA.

This skeleton includes:
- Basic CPU kernel (C++) and CMake build.
- GPU OpenCL kernel placeholder.
- FPGA placeholder (Verilog).
- LLVM pass scaffold.
- Python ML scheduler & runtime controller skeleton.
- React dashboard scaffolding.
- CI workflow (GitHub Actions) for building C++ components.

> This is a starting point. Implementations and optimizations should be added per module.


## CPU Optimized Kernels & Microbenchmarks

### Build (Linux)
```bash
# from repo root
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
# bench_runtime binary will be in build/runtime/bench_runtime
```
### Run microbenchmarks
```
./build/runtime/bench_runtime
# Output: bench_results.csv in repo root
```
### Run demo with specific impl
```
./build/runtime/ahcr_demo avx2
```
Notes: AVX2 implementation assumes an x86 CPU supporting AVX2. OpenMP requires -fopenmp; CMake should pick this up on Linux automatically with gcc/clang.
