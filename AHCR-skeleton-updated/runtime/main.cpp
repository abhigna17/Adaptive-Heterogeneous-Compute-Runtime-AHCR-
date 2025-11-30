#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>

extern void matmul_avx2(const float*, const float*, float*, int,int,int);
extern void matmul_openmp(const float*, const float*, float*, int,int,int);
void matmul_naive(const std::vector<float>&, const std::vector<float>&, std::vector<float>&, int,int,int);
void matmul_cstyle_naive(const float*, const float*, float*, int,int,int);

int main(int argc, char** argv) {
    int M=128, K=128, N=128;
    std::string impl = "naive";
    if (argc > 1) {
        impl = argv[1]; // naive | openmp | avx2 | bench
    }
    if (impl == "bench") {
        std::cout << "Please run bench_runtime executable for microbenchmarks." << std::endl;
        return 0;
    }
    std::vector<float> A(M*K, 1.0f), B(K*N, 1.0f), C(M*N, 0.0f);
    if (impl == "naive") {
        matmul_naive(A,B,C,M,N,K);
    } else if (impl == "openmp") {
        matmul_openmp(A.data(), B.data(), C.data(), M,N,K);
    } else if (impl == "avx2") {
        matmul_avx2(A.data(), B.data(), C.data(), M,N,K);
    } else {
        std::cerr << "Unknown impl: " << impl << std::endl;
        return 1;
    }
    std::cout << "C[0] = " << C[0] << std::endl;
    return 0;
}
