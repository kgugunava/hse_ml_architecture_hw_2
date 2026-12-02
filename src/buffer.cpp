#include "detail/runtime.hpp"

namespace hw_gpu::detail {
Allocation::Allocation(std::shared_ptr<State> s, std::size_t n) : state(std::move(s)), bytes(n) {
    state->activate();
    if (n) check(cudaMalloc(&pointer, n), "cudaMalloc");
}
Allocation::~Allocation() {
    if (pointer) {
        cudaSetDevice(state->device);
        // cudaFree also waits, but the explicit stream wait documents lifetime
        // and covers a buffer used by a pending operation in our nondefault stream.
        cudaStreamSynchronize(state->stream);
        cudaFree(pointer);
    }
}
std::shared_ptr<Allocation> allocate(const std::shared_ptr<State>& state, std::size_t bytes) {
    if (!state) throw std::invalid_argument("missing GPU state");
    return std::make_shared<Allocation>(state, bytes);
}
static void copy(const std::shared_ptr<Allocation>& a, void* host, std::size_t bytes, bool to_gpu) {
    if (!a) throw std::invalid_argument("use of moved-from buffer");
    if (a->bytes != bytes) throw std::invalid_argument("copy size mismatch");
    a->state->activate();
    if (bytes) check(cudaMemcpyAsync(to_gpu ? a->pointer : host, to_gpu ? host : a->pointer,
        bytes, to_gpu ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, a->state->stream), "cudaMemcpyAsync");
    // Even an empty store observes earlier errors in the same stream.
    check(cudaStreamSynchronize(a->state->stream), "buffer transfer synchronization");
}
void upload(const std::shared_ptr<Allocation>& a, const void* p, std::size_t n) {
    copy(a, const_cast<void*>(p), n, true);
}
void download(const std::shared_ptr<Allocation>& a, void* p, std::size_t n) { copy(a, p, n, false); }
}
