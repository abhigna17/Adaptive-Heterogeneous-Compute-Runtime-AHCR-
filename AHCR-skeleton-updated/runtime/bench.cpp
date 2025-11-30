#include <chrono>
#include <vector>
#include <random>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <cstring>

extern void matmul_avx2(const float* A, const float* B, float* C, int M, int N, int K);
extern void matmul_openmp(const float* A, const float* B, float* C, int M, int N, int K);
void matmul_cstyle_naive(const float* A, const float* B, float* C, int M, int N, int K);

using clk = std::chrono::high_resolution_clock;

double run_and_time(void(*fn)(const float*, const float*, float*, int,int,int),
                    const float* A, const float* B, float* C, int M, int N, int K, int repeats=3) {
    // warmup
    fn(A,B,C,M,N,K);
    auto t0 = clk::now();
    for (int r = 0; r < repeats; ++r) fn(A,B,C,M,N,K);
    auto t1 = clk::now();
    std::chrono::duration<double> dt = t1 - t0;
    return dt.count() / repeats * 1000.0; // ms
}

int main(int argc, char** argv) {
    std::vector<std::tuple<int,int,int>> sizes = {
        {64,64,64}, {128,128,128}, {256,256,256}, {512,512,512}
    };
    std::ofstream csv("bench_results.csv");
    csv << "M,K,N,impl,ms
";
    std::mt19937 rng(1234);
    for (auto &t : sizes) {
        int M,K,N;
        std::tie(M,K,N) = t;
        std::vector<float> A(M*K), B(K*N), C(M*N);
        for (auto &x : A) x = std::uniform_real_distribution<float>(-1.0f,1.0f)(rng);
        for (auto &x : B) x = std::uniform_real_distribution<float>(-1.0f,1.0f)(rng);
        // naive
        double ms = run_and_time(matmul_cstyle_naive, A.data(), B.data(), C.data(), M,N,K);
        csv << M << ',' << K << ',' << N << ",naive," << std::setprecision(6) << ms << '\n';
        // openmp
        ms = run_and_time(matmul_openmp, A.data(), B.data(), C.data(), M,N,K);
        csv << M << ',' << K << ',' << N << ",openmp," << std::setprecision(6) << ms << '\n';
        // avx2
        ms = run_and_time(matmul_avx2, A.data(), B.data(), C.data(), M,N,K);
        csv << M << ',' << K << ',' << N << ",avx2," << std::setprecision(6) << ms << '\n';
        std::cout << "Completed size " << M << "x" << K << "x" << N << std::endl;
    }
    csv.close();
    std::cout << "Wrote bench_results.csv" << std::endl;
    return 0;
}
