#pragma once
#include <cuda_runtime.h>

namespace hw_gpu::detail {
template<class T, class Acc>
__global__ void matmul_naive(const T* a, const T* b, Acc* c,
                            std::size_t m, std::size_t k, std::size_t n) {
    const auto col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;
    Acc sum{};
    for (std::size_t inner = 0; inner < k; ++inner)
        sum += static_cast<Acc>(a[row * k + inner]) * static_cast<Acc>(b[inner * n + col]);
    c[row * n + col] = sum;
}

template<class T, class Acc, unsigned Tile>
__global__ void matmul_tiled(const T* a, const T* b, Acc* c,
                            std::size_t m, std::size_t k, std::size_t n) {
    __shared__ T a_tile[Tile][Tile];
    __shared__ T b_tile[Tile][Tile];
    const auto x = threadIdx.x, y = threadIdx.y;
    const auto row = static_cast<std::size_t>(blockIdx.y) * Tile + y;
    const auto col = static_cast<std::size_t>(blockIdx.x) * Tile + x;
    Acc sum{};
    for (std::size_t base = 0; base < k; base += Tile) {
        a_tile[y][x] = row < m && base + x < k ? a[row * k + base + x] : T{};
        b_tile[y][x] = base + y < k && col < n ? b[(base + y) * n + col] : T{};
        __syncthreads();
        for (unsigned inner = 0; inner < Tile; ++inner)
            sum += static_cast<Acc>(a_tile[y][inner]) * static_cast<Acc>(b_tile[inner][x]);
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = sum;
}
}
