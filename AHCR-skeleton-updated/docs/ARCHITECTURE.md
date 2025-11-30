# AHCR - Architecture Overview

Modules:
- runtime/: C++ runtime and kernels
- gpu/: OpenCL/Vulkan kernels
- fpga/: Verilog RTL for accelerators
- compiler/: LLVM pass scaffolds
- ml/: Python scheduler and predictor
- dashboard/: React-based monitoring UI

Next steps:
1. Implement optimized kernels (SIMD, OpenMP).
2. Implement GPU kernels and OpenCL integration.
3. Flesh out FPGA RTL and integration interface (PCIe / AXI stream).
4. Create LLVM pass to auto-detect hot loops and emit annotations.
5. Train ML predictor and connect with runtime telemetry.
