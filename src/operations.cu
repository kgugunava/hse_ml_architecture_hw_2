#include "hw_gpu/operations.hpp"
#include "detail/kernel_launcher.cuh"
#include "kernels/elementwise.cuh"
#include "kernels/reduction.cuh"
#include "kernels/matmul.cuh"
#include <algorithm>

namespace hw_gpu {
namespace {
using detail::BufferAccess;
using detail::KernelLauncher;

template<class T, class R>
void validate_unary(const DeviceBuffer<T>& in, const DeviceBuffer<R>& out, std::size_t size) {
    static_assert(input_type<T>);
    detail::same_state(in, out);
    detail::separate_output(in, out);
    if (out.size() != size) throw std::invalid_argument("output size mismatch");
}
template<class T, class Op>
void launch_binary(const DeviceBuffer<T>& a, const DeviceBuffer<T>& b,
                   DeviceBuffer<T>& out, LaunchOptions options, Op op) {
    validate_unary(a, out, a.size());
    detail::same_state(a, b);
    detail::separate_output(b, out);
    if (a.size() != b.size()) throw std::invalid_argument("input size mismatch");
    KernelLauncher(BufferAccess::state(a)).linear(detail::binary_kernel<T, Op>, a.size(), options.block_size,
        BufferAccess::data(a), BufferAccess::data(b), BufferAccess::data(out), a.size(), op);
}
template<class T, class Op>
void launch_unary(const DeviceBuffer<T>& in, DeviceBuffer<Real<T>>& out, LaunchOptions options, Op op) {
    validate_unary(in, out, in.size());
    KernelLauncher(BufferAccess::state(in)).linear(detail::unary_kernel<T, Real<T>, Op>, in.size(), options.block_size,
        BufferAccess::data(in), BufferAccess::data(out), in.size(), op);
}
template<class T>
void validate_reduction_block(const DeviceBuffer<T>& in, unsigned block) {
    const auto state = BufferAccess::state(in);
    if (block < 2 || (block & (block - 1)) || block > static_cast<unsigned>(state->properties.maxThreadsPerBlock))
        throw std::invalid_argument("reduction block must be a supported power of two >= 2");
}
template<class T, class R>
void reduce_into(const DeviceBuffer<T>& in, DeviceBuffer<R>& out,
                 ReductionWorkspace<T>& work, LaunchOptions options, bool mean) {
    using Acc = Accumulator<T>;
    validate_unary(in, out, 1);
    validate_reduction_block(in, options.block_size);
    if (mean && !in.size()) throw std::invalid_argument("mean of empty array");
    if (work.input_size != in.size() || work.block_size != options.block_size)
        throw std::invalid_argument("workspace input size/block mismatch");
    const auto capacity = std::max(std::size_t{1}, ceil_div(in.size(), options.block_size));
    detail::same_state(in, work.first);
    detail::same_state(in, work.second);
    detail::separate_output(in, work.first);
    detail::separate_output(in, work.second);
    detail::separate_output(work.first, work.second);
    detail::separate_output(work.first, out);
    detail::separate_output(work.second, out);
    if (work.first.size() < capacity || work.second.size() < capacity)
        throw std::invalid_argument("reduction scratch too small");
    KernelLauncher launcher(BufferAccess::state(in));
    const auto block = options.block_size;
    auto* first = BufferAccess::data(work.first);
    auto* second = BufferAccess::data(work.second);
    const Acc* result = nullptr;
    if (in.size()) {
        auto count = ceil_div(in.size(), block);
        if (count > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
            throw std::invalid_argument("reduction grid too large");
        launcher.launch(detail::sum_stage<T, Acc>, dim3(static_cast<unsigned>(count)), dim3(block),
            checked_product(block, sizeof(Acc)), BufferAccess::data(in), first, in.size());
        result = first;
        while (count > 1) {
            const auto next = ceil_div(count, block);
            launcher.launch(detail::sum_stage<Acc, Acc>, dim3(static_cast<unsigned>(next)), dim3(block),
                checked_product(block, sizeof(Acc)), static_cast<const Acc*>(first), second, count);
            std::swap(first, second);
            result = first;
            count = next;
        }
    }
    launcher.launch(detail::finish_reduction<Acc, R>, dim3(1), dim3(1), 0,
        result, BufferAccess::data(out), in.size(), mean);
}
template<class T, class R>
void retain_scratch(DeviceBuffer<R>& result, ReductionWorkspace<T>& work) {
    auto& owner = BufferAccess::allocation(result)->keep_alive;
    owner.push_back(BufferAccess::allocation(work.first));
    owner.push_back(BufferAccess::allocation(work.second));
}
}

#define HW2_BINARY_IMPL(name, Op) \
template<class T> void name##_into(const DeviceBuffer<T>& a, const DeviceBuffer<T>& b, DeviceBuffer<T>& out, LaunchOptions options) { \
    launch_binary(a, b, out, options, detail::Op{}); \
} \
template<class T> DeviceBuffer<T> name(const DeviceBuffer<T>& a, const DeviceBuffer<T>& b, LaunchOptions options) { \
    auto out = BufferAccess::like<T>(a, a.size()); name##_into(a, b, out, options); return out; \
}
HW2_BINARY_IMPL(gpu_add, Add)
HW2_BINARY_IMPL(gpu_sub, Sub)
HW2_BINARY_IMPL(gpu_mul, Mul)
HW2_BINARY_IMPL(gpu_div, Div)
#undef HW2_BINARY_IMPL

#define HW2_ACTIVATION_IMPL(name, Op) \
template<class T> void name##_into(const DeviceBuffer<T>& in, DeviceBuffer<Real<T>>& out, LaunchOptions options) { \
    launch_unary(in, out, options, detail::Op{}); \
} \
template<class T> DeviceBuffer<Real<T>> name(const DeviceBuffer<T>& in, LaunchOptions options) { \
    auto out = BufferAccess::like<Real<T>>(in, in.size()); name##_into(in, out, options); return out; \
}
HW2_ACTIVATION_IMPL(gpu_silu, Silu)
HW2_ACTIVATION_IMPL(gpu_gelu, Gelu)
#undef HW2_ACTIVATION_IMPL

template<class T>
ReductionWorkspace<T> make_reduction_workspace(const DeviceBuffer<T>& in, LaunchOptions options) {
    static_assert(input_type<T>);
    validate_reduction_block(in, options.block_size);
    const auto n = std::max(std::size_t{1}, ceil_div(in.size(), options.block_size));
    return {BufferAccess::like<Accumulator<T>>(in, n), BufferAccess::like<Accumulator<T>>(in, n),
            in.size(), options.block_size};
}
template<class T> void gpu_sum_into(const DeviceBuffer<T>& in, DeviceBuffer<Accumulator<T>>& out,
                                    ReductionWorkspace<T>& work, LaunchOptions options) {
    reduce_into(in, out, work, options, false);
}
template<class T> void gpu_mean_into(const DeviceBuffer<T>& in, DeviceBuffer<Real<T>>& out,
                                     ReductionWorkspace<T>& work, LaunchOptions options) {
    reduce_into(in, out, work, options, true);
}
template<class T> DeviceBuffer<Accumulator<T>> gpu_sum(const DeviceBuffer<T>& in, LaunchOptions options) {
    auto work = make_reduction_workspace(in, options);
    auto out = BufferAccess::like<Accumulator<T>>(in, 1);
    retain_scratch(out, work);
    gpu_sum_into(in, out, work, options);
    return out;
}
template<class T> DeviceBuffer<Real<T>> gpu_mean(const DeviceBuffer<T>& in, LaunchOptions options) {
    if (!in.size()) throw std::invalid_argument("mean of empty array");
    auto work = make_reduction_workspace(in, options);
    auto out = BufferAccess::like<Real<T>>(in, 1);
    retain_scratch(out, work);
    gpu_mean_into(in, out, work, options);
    return out;
}

template<class T>
void gpu_matmul_into(const DeviceBuffer<T>& a, const DeviceBuffer<T>& b, DeviceBuffer<Accumulator<T>>& out,
                     MatrixShape shape, LaunchOptions options) {
    static_assert(input_type<T>);
    if (!shape.rows || !shape.inner || !shape.cols) throw std::invalid_argument("matrix dimensions must be positive");
    validate_unary(a, out, checked_product(shape.rows, shape.cols));
    detail::same_state(a, b);
    detail::separate_output(b, out);
    if (a.size() != checked_product(shape.rows, shape.inner) || b.size() != checked_product(shape.inner, shape.cols))
        throw std::invalid_argument("matrix input size mismatch");
    const auto tile = options.tile_size;
    if (tile != 8 && tile != 16 && tile != 32) throw std::invalid_argument("tile must be 8, 16 or 32");
    const auto x = ceil_div(shape.cols, tile), y = ceil_div(shape.rows, tile);
    if (x > std::numeric_limits<unsigned>::max() || y > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("matrix grid too large");
    KernelLauncher launcher(BufferAccess::state(a));
    const dim3 grid(static_cast<unsigned>(x), static_cast<unsigned>(y)), block(tile, tile);
    const auto launch = [&](auto kernel) {
        launcher.launch(kernel, grid, block, 0, BufferAccess::data(a), BufferAccess::data(b),
                        BufferAccess::data(out), shape.rows, shape.inner, shape.cols);
    };
    if (options.naive_matmul) launch(detail::matmul_naive<T, Accumulator<T>>);
    else switch (tile) {
        case 8: launch(detail::matmul_tiled<T, Accumulator<T>, 8>); break;
        case 16: launch(detail::matmul_tiled<T, Accumulator<T>, 16>); break;
        case 32: launch(detail::matmul_tiled<T, Accumulator<T>, 32>); break;
    }
}
template<class T> DeviceBuffer<Accumulator<T>> gpu_matmul(const DeviceBuffer<T>& a, const DeviceBuffer<T>& b,
                                                         MatrixShape shape, LaunchOptions options) {
    auto out = BufferAccess::like<Accumulator<T>>(a, checked_product(shape.rows, shape.cols));
    gpu_matmul_into(a, b, out, shape, options);
    return out;
}

#define HW2_INSTANTIATE_BINARY(name, T) \
template void name##_into<T>(const DeviceBuffer<T>&, const DeviceBuffer<T>&, DeviceBuffer<T>&, LaunchOptions); \
template DeviceBuffer<T> name<T>(const DeviceBuffer<T>&, const DeviceBuffer<T>&, LaunchOptions);
#define HW2_INSTANTIATE_ACT(name, T) \
template void name##_into<T>(const DeviceBuffer<T>&, DeviceBuffer<Real<T>>&, LaunchOptions); \
template DeviceBuffer<Real<T>> name<T>(const DeviceBuffer<T>&, LaunchOptions);
#define HW2_INSTANTIATE(T) \
HW2_INSTANTIATE_BINARY(gpu_add, T) HW2_INSTANTIATE_BINARY(gpu_sub, T) \
HW2_INSTANTIATE_BINARY(gpu_mul, T) HW2_INSTANTIATE_BINARY(gpu_div, T) \
HW2_INSTANTIATE_ACT(gpu_silu, T) HW2_INSTANTIATE_ACT(gpu_gelu, T) \
template ReductionWorkspace<T> make_reduction_workspace<T>(const DeviceBuffer<T>&, LaunchOptions); \
template void gpu_sum_into<T>(const DeviceBuffer<T>&, DeviceBuffer<Accumulator<T>>&, ReductionWorkspace<T>&, LaunchOptions); \
template void gpu_mean_into<T>(const DeviceBuffer<T>&, DeviceBuffer<Real<T>>&, ReductionWorkspace<T>&, LaunchOptions); \
template DeviceBuffer<Accumulator<T>> gpu_sum<T>(const DeviceBuffer<T>&, LaunchOptions); \
template DeviceBuffer<Real<T>> gpu_mean<T>(const DeviceBuffer<T>&, LaunchOptions); \
template void gpu_matmul_into<T>(const DeviceBuffer<T>&, const DeviceBuffer<T>&, DeviceBuffer<Accumulator<T>>&, MatrixShape, LaunchOptions); \
template DeviceBuffer<Accumulator<T>> gpu_matmul<T>(const DeviceBuffer<T>&, const DeviceBuffer<T>&, MatrixShape, LaunchOptions);
HW2_INSTANTIATE(std::int32_t)
HW2_INSTANTIATE(float)
HW2_INSTANTIATE(double)
#undef HW2_INSTANTIATE
#undef HW2_INSTANTIATE_ACT
#undef HW2_INSTANTIATE_BINARY
}
