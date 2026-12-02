#pragma once
#include "detail/runtime.hpp"
#include <limits>

namespace hw_gpu::detail {
class KernelLauncher {
public:
    explicit KernelLauncher(std::shared_ptr<State> state) : state_(std::move(state)) {
        state_->activate();
    }
    template<class Kernel, class... Args>
    void launch(Kernel kernel, dim3 grid, dim3 block, std::size_t shared, Args... args) {
        const auto address = reinterpret_cast<const void*>(kernel);
        auto found = state_->kernel_attributes.find(address);
        if (found == state_->kernel_attributes.end()) {
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes, kernel), "cudaFuncGetAttributes");
            found = state_->kernel_attributes.emplace(address, attributes).first;
        }
        const auto& p = state_->properties;
        const auto threads = checked_product(checked_product(block.x, block.y), block.z);
        if (!threads || threads > static_cast<std::size_t>(found->second.maxThreadsPerBlock) ||
            block.x > static_cast<unsigned>(p.maxThreadsDim[0]) ||
            block.y > static_cast<unsigned>(p.maxThreadsDim[1]) ||
            block.z > static_cast<unsigned>(p.maxThreadsDim[2]))
            throw std::invalid_argument("block exceeds CUDA kernel/device limits");
        if (!grid.x || !grid.y || !grid.z ||
            grid.x > static_cast<unsigned>(p.maxGridSize[0]) ||
            grid.y > static_cast<unsigned>(p.maxGridSize[1]) ||
            grid.z > static_cast<unsigned>(p.maxGridSize[2]))
            throw std::invalid_argument("grid exceeds CUDA device limits");
        if (shared > p.sharedMemPerBlock || found->second.sharedSizeBytes > p.sharedMemPerBlock - shared)
            throw std::invalid_argument("kernel exceeds shared memory limit");
        void* arguments[] = {static_cast<void*>(&args)...};
        check(cudaLaunchKernel(address, grid, block, arguments, shared, state_->stream), "cudaLaunchKernel");
        check(cudaGetLastError(), "CUDA kernel launch");
    }
    template<class Kernel, class... Args>
    void linear(Kernel kernel, std::size_t n, unsigned block, Args... args) {
        if (!block || block > static_cast<unsigned>(state_->properties.maxThreadsPerBlock))
            throw std::invalid_argument("invalid block size");
        if (!n) return;
        const auto count = ceil_div(n, block);
        if (count > static_cast<std::size_t>(state_->properties.maxGridSize[0]))
            throw std::invalid_argument("linear grid too large");
        launch(kernel, dim3(static_cast<unsigned>(count)), dim3(block), 0, args...);
    }
private:
    std::shared_ptr<State> state_;
};
}
