#!/usr/bin/env bash
set -e
mkdir -p build && cd build
cmake ..
cmake --build .
echo "Built C++ runtime demo at build/runtime/ahcr_demo"
