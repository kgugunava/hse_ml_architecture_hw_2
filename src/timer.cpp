#include "hw_gpu/timer.hpp"
#include "detail/runtime.hpp"

namespace hw_gpu {
struct GPUTimer::Impl {
    std::shared_ptr<detail::State> state;
    cudaEvent_t begin{}, end{};
    bool running = false;
    explicit Impl(std::shared_ptr<detail::State> s) : state(std::move(s)) {
        state->activate();
        detail::check(cudaEventCreate(&begin), "cudaEventCreate(start)");
        try { detail::check(cudaEventCreate(&end), "cudaEventCreate(stop)"); }
        catch (...) { cudaEventDestroy(begin); throw; }
    }
    ~Impl() {
        cudaSetDevice(state->device);
        cudaEventDestroy(end);
        cudaEventDestroy(begin);
    }
};
GPUTimer::GPUTimer(const GPUManager& m) : impl_(std::make_unique<Impl>(m.state_)) {}
GPUTimer::~GPUTimer() = default;
void GPUTimer::start() {
    if (impl_->running) throw std::logic_error("GPU timer already running");
    impl_->state->activate();
    detail::check(cudaEventRecord(impl_->begin, impl_->state->stream), "cudaEventRecord(start)");
    impl_->running = true;
}
double GPUTimer::stop_seconds() {
    if (!impl_->running) throw std::logic_error("GPU timer not started");
    impl_->state->activate();
    detail::check(cudaEventRecord(impl_->end, impl_->state->stream), "cudaEventRecord(stop)");
    detail::check(cudaEventSynchronize(impl_->end), "cudaEventSynchronize");
    float ms = 0;
    detail::check(cudaEventElapsedTime(&ms, impl_->begin, impl_->end), "cudaEventElapsedTime");
    impl_->running = false;
    return static_cast<double>(ms) * 0.001;
}
}
