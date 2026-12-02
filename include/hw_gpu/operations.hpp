#pragma once

#include "hw_gpu/manager.hpp"

namespace hw_gpu {

#define HW2_BINARY_DECL(name) \
template<class T> void name##_into(const DeviceBuffer<T>&, const DeviceBuffer<T>&, DeviceBuffer<T>&, LaunchOptions = {}); \
template<class T> DeviceBuffer<T> name(const DeviceBuffer<T>&, const DeviceBuffer<T>&, LaunchOptions = {});
HW2_BINARY_DECL(gpu_add)
HW2_BINARY_DECL(gpu_sub)
HW2_BINARY_DECL(gpu_mul)
HW2_BINARY_DECL(gpu_div)
#undef HW2_BINARY_DECL

template<class T> void gpu_silu_into(const DeviceBuffer<T>&, DeviceBuffer<Real<T>>&, LaunchOptions = {});
template<class T> void gpu_gelu_into(const DeviceBuffer<T>&, DeviceBuffer<Real<T>>&, LaunchOptions = {});
template<class T> DeviceBuffer<Real<T>> gpu_silu(const DeviceBuffer<T>&, LaunchOptions = {});
template<class T> DeviceBuffer<Real<T>> gpu_gelu(const DeviceBuffer<T>&, LaunchOptions = {});

// Caller-owned, reusable scratch; also keeps asynchronous intermediate results alive.
template<class T>
struct ReductionWorkspace {
    DeviceBuffer<Accumulator<T>> first;
    DeviceBuffer<Accumulator<T>> second;
    std::size_t input_size;
    unsigned block_size;
};
template<class T> ReductionWorkspace<T> make_reduction_workspace(const DeviceBuffer<T>&, LaunchOptions = {});
template<class T> void gpu_sum_into(const DeviceBuffer<T>&, DeviceBuffer<Accumulator<T>>&, ReductionWorkspace<T>&, LaunchOptions = {});
template<class T> void gpu_mean_into(const DeviceBuffer<T>&, DeviceBuffer<Real<T>>&, ReductionWorkspace<T>&, LaunchOptions = {});
template<class T> DeviceBuffer<Accumulator<T>> gpu_sum(const DeviceBuffer<T>&, LaunchOptions = {});
template<class T> DeviceBuffer<Real<T>> gpu_mean(const DeviceBuffer<T>&, LaunchOptions = {});

template<class T> void gpu_matmul_into(const DeviceBuffer<T>&, const DeviceBuffer<T>&, DeviceBuffer<Accumulator<T>>&, MatrixShape, LaunchOptions = {});
template<class T> DeviceBuffer<Accumulator<T>> gpu_matmul(const DeviceBuffer<T>&, const DeviceBuffer<T>&, MatrixShape, LaunchOptions = {});
}
