#include "detail/runtime.hpp"

namespace hw_gpu::detail {
State::State(int index) : device(index) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "CUDA GPU discovery (NVIDIA GPU and compatible driver required)");
    if (index < 0 || index >= count) throw std::invalid_argument("CUDA device index out of range");
    activate();
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
}
State::~State() {
    if (stream) {
        cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
}
}

namespace hw_gpu {
GPUManager::GPUManager(int device) : state_(std::make_shared<detail::State>(device)) {}
void GPUManager::sync() const {
    state_->activate();
    detail::check(cudaStreamSynchronize(state_->stream), "GPUManager::sync");
}
DeviceInfo GPUManager::info() const {
    state_->activate();
    int driver = 0, runtime = 0;
    detail::check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    detail::check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    const auto& p = state_->properties;
    return {p.name, state_->device, p.major, p.minor, driver, runtime,
            p.totalGlobalMem, p.sharedMemPerBlock, p.maxThreadsPerBlock};
}
}
