#pragma once
#include "hw_gpu/manager.hpp"
#include <memory>

namespace hw_gpu {
// The only timing adapter: Google Benchmark still owns iterations/statistics.
class GPUTimer {
public:
    explicit GPUTimer(const GPUManager&);
    ~GPUTimer();
    GPUTimer(const GPUTimer&) = delete;
    GPUTimer& operator=(const GPUTimer&) = delete;
    void start();
    double stop_seconds();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
