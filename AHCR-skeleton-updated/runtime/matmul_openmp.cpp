#include <vector>
#include <iostream>
#include <omp.h>
#include <cstring>

void matmul_openmp(const float* A, const float* B, float* C, int M, int N, int K) {
    // Simple ijk with OpenMP parallelization on i
    std::memset(C, 0, sizeof(float)*M*N);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float a = A[i*K + k];
            for (int j = 0; j < N; ++j) {
                C[i*N + j] += a * B[k*N + j];
            }
        }
    }
}
