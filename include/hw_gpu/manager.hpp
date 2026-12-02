#pragma once

#include "hw_gpu/buffer.hpp"
#include <string>

namespace hw_gpu {
struct DeviceInfo {
    std::string name;
    int index, compute_major, compute_minor;
    int driver_version, runtime_version;
    std::size_t global_bytes, shared_bytes_per_block;
    int max_threads_per_block;
};

class GPUManager {
public:
    explicit GPUManager(int device = 0);
    DeviceInfo info() const;
    void sync() const;
    template<class T> DeviceBuffer<T> allocate(std::size_t n) const {
        return DeviceBuffer<T>(state_, n);
    }
    template<class T> DeviceBuffer<T> load_1d(std::span<const T> data) const {
        auto result = allocate<T>(data.size());
        result.load(data);
        return result;
    }
private:
    friend class GPUTimer;
    std::shared_ptr<detail::State> state_;
};
}
