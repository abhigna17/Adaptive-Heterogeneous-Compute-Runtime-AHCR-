#include <vector>
#include <iostream>
#include <cstring>

extern void matmul_avx2(const float* A, const float* B, float* C, int M, int N, int K);
extern void matmul_openmp(const float* A, const float* B, float* C, int M, int N, int K);

void matmul_naive(const std::vector<float>& A, const std::vector<float>& B,
                  std::vector<float>& C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i*K + k] * B[k*N + j];
            }
            C[i*N + j] = sum;
        }
    }
}

void matmul_cstyle_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i*K + k] * B[k*N + j];
            }
            C[i*N + j] = sum;
        }
    }
}
