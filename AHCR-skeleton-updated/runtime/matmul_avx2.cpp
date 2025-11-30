\
#include <immintrin.h>
#include <vector>
#include <cstring>
#include <cassert>
#include <iostream>

// A simple blocked matmul using AVX2 (assuming N is multiple of 8 for simplicity)
// This is educational — for production use tuned libraries like MKL or OpenBLAS.
void matmul_avx2(const float* A, const float* B, float* C, int M, int N, int K) {
    const int block = 64; // blocking
    // zero C
    std::memset(C, 0, sizeof(float)*M*N);
    for (int ii = 0; ii < M; ii += block) {
        for (int kk = 0; kk < K; kk += block) {
            for (int jj = 0; jj < N; jj += block) {
                int i_max = std::min(ii+block, M);
                int k_max = std::min(kk+block, K);
                int j_max = std::min(jj+block, N);
                for (int i = ii; i < i_max; ++i) {
                    for (int k = kk; k < k_max; ++k) {
                        __m256 a_broadcast = _mm256_set1_ps(A[i*K + k]);
                        int j = jj;
                        for (; j + 7 < j_max; j += 8) {
                            __m256 b_vec = _mm256_loadu_ps(&B[k*N + j]);
                            __m256 c_vec = _mm256_loadu_ps(&C[i*N + j]);
                            __m256 prod = _mm256_mul_ps(a_broadcast, b_vec);
                            c_vec = _mm256_add_ps(c_vec, prod);
                            _mm256_storeu_ps(&C[i*N + j], c_vec);
                        }
                        // tail
                        for (; j < j_max; ++j) {
                            C[i*N + j] += A[i*K + k] * B[k*N + j];
                        }
                    }
                }
            }
        }
    }
}
