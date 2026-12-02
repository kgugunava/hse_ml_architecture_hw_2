#pragma once

#include "hw_gpu/manager.hpp"
#include <cuda_runtime.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace hw_gpu::detail {
inline void check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
}

struct State {
    explicit State(int index);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    void activate() const { check(cudaSetDevice(device), "cudaSetDevice"); }
    int device;
    cudaDeviceProp properties{};
    cudaStream_t stream{};
    std::unordered_map<const void*, cudaFuncAttributes> kernel_attributes;
};

struct Allocation {
    Allocation(std::shared_ptr<State>, std::size_t bytes);
    ~Allocation();
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    std::shared_ptr<State> state;
    void* pointer = nullptr;
    std::size_t bytes;
    std::vector<std::shared_ptr<Allocation>> keep_alive;
};

struct BufferAccess {
    template<class T> static const std::shared_ptr<Allocation>& allocation(const DeviceBuffer<T>& b) {
        if (!b.storage_) throw std::invalid_argument("use of moved-from buffer");
        return b.storage_;
    }
    template<class T> static T* data(const DeviceBuffer<T>& b) {
        return static_cast<T*>(allocation(b)->pointer);
    }
    template<class T> static std::shared_ptr<State> state(const DeviceBuffer<T>& b) {
        return allocation(b)->state;
    }
    template<class R, class T> static DeviceBuffer<R> like(const DeviceBuffer<T>& b, std::size_t n) {
        return DeviceBuffer<R>(state(b), n);
    }
};

template<class A, class B>
void same_state(const DeviceBuffer<A>& a, const DeviceBuffer<B>& b) {
    if (BufferAccess::state(a) != BufferAccess::state(b))
        throw std::invalid_argument("buffers belong to different GPU managers");
}
template<class A, class B>
void separate_output(const DeviceBuffer<A>& a, const DeviceBuffer<B>& out) {
    if (BufferAccess::allocation(a) == BufferAccess::allocation(out))
        throw std::invalid_argument("output must not alias an input");
}
}
