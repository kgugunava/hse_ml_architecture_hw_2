#pragma once
#include <cuda_runtime.h>

namespace hw_gpu::detail {
template<class T, class Acc>
__global__ void sum_stage(const T* in, Acc* out, std::size_t n) {
    // Double declaration guarantees 8-byte alignment for all accumulator types.
    extern __shared__ double shared_storage[];
    auto* partial = reinterpret_cast<Acc*>(shared_storage);
    const auto lane = threadIdx.x;
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
    partial[lane] = i < n ? static_cast<Acc>(in[i]) : Acc{};
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (!lane) out[blockIdx.x] = partial[0];
}
template<class Acc, class R>
__global__ void finish_reduction(const Acc* sum, R* out, std::size_t n, bool mean) {
    const R value = n ? static_cast<R>(*sum) : R{};
    *out = mean ? value / static_cast<R>(n) : value;
}
}
