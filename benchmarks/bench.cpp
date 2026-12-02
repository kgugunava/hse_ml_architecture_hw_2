#include "hw_gpu/operations.hpp"
#include "hw_gpu/timer.hpp"
#include "reference.hpp"
#include <benchmark/benchmark.h>
#include <array>
#include <iostream>
#include <optional>
#include <string>

using namespace hw_gpu;
namespace {
enum class Operation { add, sub, mul, div, sum, mean, silu, gelu };
constexpr std::array names{"add", "sub", "mul", "div", "sum", "mean", "silu", "gelu"};
bool failed = false;
template<class T> constexpr const char* type_name = std::is_same_v<T, float> ? "f32" :
    (std::is_same_v<T, double> ? "f64" : "i32");

template<class T> void verify_value(T actual, long double expected, std::size_t terms = 1,
                                    long double approximation_error = 0) {
    if constexpr (std::is_integral_v<T>) {
        if (actual != static_cast<T>(expected)) throw std::runtime_error("benchmark integer verification failed");
    } else {
        if (!std::isfinite(actual) || std::abs(static_cast<long double>(actual) - expected) >
            reference::tolerance<T>(expected, terms) + approximation_error)
            throw std::runtime_error("benchmark floating-point verification failed");
    }
}

template<class T, Operation Op>
struct ArrayCase {
    static constexpr bool binary = Op <= Operation::div;
    static constexpr bool reduction = Op == Operation::sum || Op == Operation::mean;
    using Out = std::conditional_t<Op == Operation::sum, Accumulator<T>,
        std::conditional_t<binary, T, Real<T>>>;
    std::vector<T> a, b;
    DeviceBuffer<T> x, y;
    DeviceBuffer<Out> out;
    std::optional<ReductionWorkspace<T>> work;
    std::vector<Out> host_result;
    LaunchOptions options;

    ArrayCase(GPUManager& manager, std::size_t n, unsigned block)
        : a(reference::data<T>(n)), b(reference::data<T>(binary ? n : 0, 43, true)),
          x(manager.load_1d<T>(a)), y(manager.load_1d<T>(b)),
          out(manager.allocate<Out>(reduction ? 1 : n)), host_result(out.size()), options{.block_size = block} {
        if constexpr (reduction) work.emplace(make_reduction_workspace(x, options));
    }
    void run() {
        if constexpr (Op == Operation::add) gpu_add_into(x, y, out, options);
        if constexpr (Op == Operation::sub) gpu_sub_into(x, y, out, options);
        if constexpr (Op == Operation::mul) gpu_mul_into(x, y, out, options);
        if constexpr (Op == Operation::div) gpu_div_into(x, y, out, options);
        if constexpr (Op == Operation::sum) gpu_sum_into(x, out, *work, options);
        if constexpr (Op == Operation::mean) gpu_mean_into(x, out, *work, options);
        if constexpr (Op == Operation::silu) gpu_silu_into(x, out, options);
        if constexpr (Op == Operation::gelu) gpu_gelu_into(x, out, options);
    }
    void full_cycle() {
        x.load(a);
        if constexpr (binary) y.load(b);
        run();
        out.store(host_result);
        benchmark::DoNotOptimize(host_result.data());
        benchmark::ClobberMemory();
    }
    void verify() {
        run();
        out.store(host_result);
        if constexpr (reduction) {
            long double expected = reference::sum<T>(a);
            if constexpr (Op == Operation::mean) expected /= a.size();
            verify_value(host_result[0], expected, 32);
        } else {
            // Validate every element, outside the measured loop.
            for (std::size_t i = 0; i < a.size(); ++i) {
                long double expected = 0, approximation_error = 0;
                if constexpr (Op == Operation::add) expected = a[i] + b[i];
                if constexpr (Op == Operation::sub) expected = a[i] - b[i];
                if constexpr (Op == Operation::mul) expected = a[i] * b[i];
                if constexpr (Op == Operation::div) expected = a[i] / b[i];
                if constexpr (Op == Operation::silu) {
                    expected = reference::silu(a[i]);
                    approximation_error = std::is_same_v<T, float> ? 1e-5L : 1e-6L;
                }
                if constexpr (Op == Operation::gelu) { expected = reference::gelu(a[i]); approximation_error = 1e-3L; }
                verify_value(host_result[i], expected, 1, approximation_error);
            }
        }
    }
    std::size_t bytes() const {
        return checked_product(a.size(), sizeof(T)) + checked_product(b.size(), sizeof(T)) +
               checked_product(out.size(), sizeof(Out));
    }
};

template<class T, Operation Op>
void bench_array(benchmark::State& state, bool full) {
    try {
        GPUManager manager;
        const auto n = static_cast<std::size_t>(state.range(0));
        ArrayCase<T, Op> c(manager, n, static_cast<unsigned>(state.range(1)));
        c.verify(); // Also initializes modules/kernel metadata before measurements.
        GPUTimer timer(manager);
        for (auto _ : state) {
            if (full) c.full_cycle();
            else {
                timer.start();
                c.run();
                state.SetIterationTime(timer.stop_seconds());
            }
        }
        manager.sync();
        state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(c.bytes()));
        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(n));
    } catch (const std::exception& e) { failed = true; state.SkipWithError(e.what()); }
}

template<class T>
void bench_matrix(benchmark::State& state, bool full) {
    try {
        GPUManager manager;
        const MatrixShape shape{static_cast<std::size_t>(state.range(0)), static_cast<std::size_t>(state.range(1)),
                                static_cast<std::size_t>(state.range(2))};
        const LaunchOptions options{.tile_size = static_cast<unsigned>(state.range(3)), .naive_matmul = state.range(4) != 0};
        const auto a = reference::data<T>(shape.rows * shape.inner), b = reference::data<T>(shape.inner * shape.cols, 43);
        auto x = manager.load_1d<T>(a), y = manager.load_1d<T>(b);
        auto out = manager.allocate<Accumulator<T>>(shape.rows * shape.cols);
        std::vector<Accumulator<T>> host_result(out.size());
        const auto run = [&] { gpu_matmul_into(x, y, out, shape, options); };
        run();
        out.store(host_result);
        // Full matrix equality is exercised by correctness tests. For large
        // benchmark matrices, independently check 64 evenly spaced outputs.
        const auto samples = std::min(std::size_t{64}, host_result.size());
        for (std::size_t s = 0; s < samples; ++s) {
            const auto index = samples == 1 ? 0 : s * (host_result.size() - 1) / (samples - 1);
            const auto row = index / shape.cols, col = index % shape.cols;
            reference::Wide<T> expected{};
            for (std::size_t k = 0; k < shape.inner; ++k)
                expected += static_cast<reference::Wide<T>>(a[row * shape.inner + k]) * b[k * shape.cols + col];
            verify_value(host_result[index], static_cast<long double>(expected), shape.inner);
        }
        GPUTimer timer(manager);
        for (auto _ : state) {
            if (full) {
                x.load(a); y.load(b); run(); out.store(host_result);
                benchmark::DoNotOptimize(host_result.data());
                benchmark::ClobberMemory();
            } else {
                timer.start(); run(); state.SetIterationTime(timer.stop_seconds());
            }
        }
        manager.sync();
        if constexpr (std::is_floating_point_v<T>)
            state.counters["FLOP/s"] = benchmark::Counter(2.0 * shape.rows * shape.inner * shape.cols,
                benchmark::Counter::kIsIterationInvariantRate);
        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * static_cast<std::int64_t>(out.size()));
    } catch (const std::exception& e) { failed = true; state.SkipWithError(e.what()); }
}

template<class T, Operation Op>
void register_array() {
    for (const bool full : {false, true}) {
        const auto name = std::string(names[static_cast<std::size_t>(Op)]) + '/' + type_name<T> + (full ? "/full" : "/kernel");
        auto* b = benchmark::RegisterBenchmark(name.c_str(), [full](benchmark::State& s) { bench_array<T, Op>(s, full); });
        b->ArgNames({"N", "B"});
        for (const auto n : {64, 4096, 262145, 1048576})
            for (const auto block : {64, 128, 256}) b->Args({n, block});
        if (full) b->UseRealTime(); else b->UseManualTime();
    }
}
template<class T>
void register_type() {
    register_array<T, Operation::add>(); register_array<T, Operation::sub>();
    register_array<T, Operation::mul>(); register_array<T, Operation::div>();
    register_array<T, Operation::sum>(); register_array<T, Operation::mean>();
    register_array<T, Operation::silu>(); register_array<T, Operation::gelu>();
    for (const bool full : {false, true}) {
        const auto name = std::string("matmul/") + type_name<T> + (full ? "/full" : "/kernel");
        auto* b = benchmark::RegisterBenchmark(name.c_str(), [full](benchmark::State& s) { bench_matrix<T>(s, full); });
        b->ArgNames({"M", "K", "N", "tile", "naive"});
        std::vector<MatrixShape> shapes{{32,32,32}, {128,128,128}, {256,256,256}, {512,512,512}, {1024,1024,1024},
                                      {127,65,257}, {257,129,65}};
        for (const auto shape : shapes)
            for (const auto tile : {8, 16, 32})
                for (const auto naive : {0, 1})
                    b->Args({static_cast<std::int64_t>(shape.rows), static_cast<std::int64_t>(shape.inner),
                             static_cast<std::int64_t>(shape.cols), tile, naive});
        if (full) b->UseRealTime(); else b->UseManualTime();
    }
}
}

int main(int argc, char** argv) {
    try {
        GPUManager manager;
        const auto info = manager.info();
        benchmark::Initialize(&argc, argv);
        if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
        benchmark::AddCustomContext("gpu", info.name);
        benchmark::AddCustomContext("cuda_runtime", std::to_string(info.runtime_version));
        benchmark::AddCustomContext("driver", std::to_string(info.driver_version));
        benchmark::AddCustomContext("allocation_policy", "GPU and host output buffers preallocated in both modes");
        benchmark::AddCustomContext("seed", "42");
        register_type<std::int32_t>(); register_type<float>(); register_type<double>();
        if (!benchmark::RunSpecifiedBenchmarks()) { std::cerr << "No benchmarks matched\n"; return 1; }
        benchmark::Shutdown();
        return failed ? 1 : 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
