#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace hw_gpu::detail {
struct Add { template<class T> __device__ T operator()(T a, T b) const { return a + b; } };
struct Sub { template<class T> __device__ T operator()(T a, T b) const { return a - b; } };
struct Mul { template<class T> __device__ T operator()(T a, T b) const { return a * b; } };
struct Div { template<class T> __device__ T operator()(T a, T b) const { return a / b; } };

template<class R> __device__ R approximate_exp(R x) {
    const R z = x / R{16};
    R p = static_cast<R>(1.0 / 720);
    p = p * z + static_cast<R>(1.0 / 120);
    p = p * z + static_cast<R>(1.0 / 24);
    p = p * z + static_cast<R>(1.0 / 6);
    p = p * z + R{0.5};
    p = p * z + R{1};
    p = p * z + R{1};
    for (int i = 0; i < 4; ++i) p *= p;
    return p;
}
struct Silu {
    template<class R> __device__ R operator()(R x) const {
        const R e = approximate_exp(-fabs(x));
        return x * (x < R{0} ? e : R{1}) / (R{1} + e);
    }
};
struct Gelu {
    template<class R> __device__ R operator()(R x) const {
        const R z = static_cast<R>(0.7978845608028654) *
            (x + static_cast<R>(0.044715) * x * x * x);
        return R{0.5} * x * (R{1} + tanh(z));
    }
};

template<class T, class Op>
__global__ void binary_kernel(const T* a, const T* b, T* out, std::size_t n, Op op) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = op(a[i], b[i]);
}
template<class T, class R, class Op>
__global__ void unary_kernel(const T* in, R* out, std::size_t n, Op op) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = op(static_cast<R>(in[i]));
}
}
