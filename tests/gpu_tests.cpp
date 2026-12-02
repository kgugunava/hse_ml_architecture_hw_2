#include "hw_gpu/operations.hpp"
#include "hw_gpu/timer.hpp"
#include "reference.hpp"
#include <gtest/gtest.h>
#include <array>
#include <limits>
#include <optional>
#include <iomanip>
#include <sstream>

using namespace hw_gpu;

template<class T> class GPU : public ::testing::Test {
protected:
    GPUManager manager;
};
using InputTypes = ::testing::Types<std::int32_t, float, double>;
TYPED_TEST_SUITE(GPU, InputTypes);

template<class T, class R>
void expect_result(const std::vector<T>& actual, const std::vector<R>& expected, std::size_t terms = 1) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        SCOPED_TRACE(i);
        if constexpr (std::is_integral_v<T>) EXPECT_EQ(actual[i], expected[i]);
        else EXPECT_NEAR(static_cast<long double>(actual[i]), static_cast<long double>(expected[i]),
                         reference::tolerance<T>(static_cast<long double>(expected[i]), terms));
    }
}

TEST(Core, DeviceAndTimer) {
    GPUManager manager;
    EXPECT_FALSE(manager.info().name.empty());
    EXPECT_GE(manager.info().max_threads_per_block, 128);
    GPUTimer timer(manager);
    EXPECT_THROW(timer.stop_seconds(), std::logic_error);
    timer.start();
    EXPECT_GE(timer.stop_seconds(), 0);
}

TYPED_TEST(GPU, BufferRoundTripAndMove) {
    using T = TypeParam;
    const auto values = reference::data<T>(257);
    auto buffer = this->manager.template load_1d<T>(values);
    EXPECT_EQ(buffer.store(), values);
    auto moved = std::move(buffer);
    EXPECT_EQ(buffer.size(), 0U);
    EXPECT_THROW(buffer.store(), std::invalid_argument);
    EXPECT_EQ(moved.store(), values);
    auto empty = this->manager.template allocate<T>(0);
    EXPECT_TRUE(empty.store().empty());
    EXPECT_THROW(moved.load(std::span<const T>{}), std::invalid_argument);
}

TYPED_TEST(GPU, ArithmeticAtBlockBoundaries) {
    using T = TypeParam;
    using Op = void(*)(const DeviceBuffer<T>&, const DeviceBuffer<T>&, DeviceBuffer<T>&, LaunchOptions);
    const std::array<Op, 4> operations{gpu_add_into<T>, gpu_sub_into<T>, gpu_mul_into<T>, gpu_div_into<T>};
    for (const unsigned block : {64U, 128U, 256U}) {
        for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t(block - 1), std::size_t(block),
                                   std::size_t(block + 1), std::size_t(2 * block + 1)}) {
            SCOPED_TRACE(::testing::Message() << "block=" << block << " n=" << n);
            const auto a = reference::data<T>(n), b = reference::data<T>(n, 43, true);
            auto x = this->manager.template load_1d<T>(a), y = this->manager.template load_1d<T>(b);
            auto z = this->manager.template allocate<T>(n);
            for (std::size_t op = 0; op < operations.size(); ++op) {
                std::vector<T> expected(n);
                for (std::size_t i = 0; i < n; ++i) {
                    switch (op) {
                        case 0: expected[i] = a[i] + b[i]; break;
                        case 1: expected[i] = a[i] - b[i]; break;
                        case 2: expected[i] = a[i] * b[i]; break;
                        case 3: expected[i] = a[i] / b[i]; break;
                    }
                }
                operations[op](x, y, z, {.block_size = block});
                expect_result(z.store(), expected);
            }
        }
    }
}

TEST(Arithmetic, IntegerDivisionNearBoundaries) {
    GPUManager manager;
    using I = std::int32_t;
    const auto lo = std::numeric_limits<I>::min(), hi = std::numeric_limits<I>::max();
    std::vector<I> a{hi, -hi, lo, lo, -7, 7, 0}, b{1073741824, 1073741824, 1, lo, 3, -3, -2};
    std::mt19937 random(42);
    std::uniform_int_distribution<I> distribution(lo, hi);
    for (int i = 0; i < 1025; ++i) {
        a.push_back(distribution(random));
        auto divisor = distribution(random);
        if (!divisor || (a.back() == lo && divisor == -1)) divisor = 1;
        b.push_back(divisor);
    }
    auto x = manager.load_1d<I>(a), y = manager.load_1d<I>(b);
    const auto result = gpu_div(x, y).store();
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(result[i], a[i] / b[i]);
}

TYPED_TEST(GPU, ReductionsIncludingMultipleStages) {
    using T = TypeParam;
    using Acc = Accumulator<T>;
    using R = Real<T>;
    for (const unsigned block : {64U, 128U, 256U}) {
        for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t(block - 1), std::size_t(block),
                                   std::size_t(block + 1), std::size_t(block) * block + 3}) {
            SCOPED_TRACE(::testing::Message() << "block=" << block << " n=" << n);
            const auto values = reference::data<T>(n);
            auto x = this->manager.template load_1d<T>(values);
            auto work = make_reduction_workspace(x, {.block_size = block});
            auto total = this->manager.template allocate<Acc>(1);
            gpu_sum_into(x, total, work, {.block_size = block});
            const auto expected = reference::sum<T>(values);
            expect_result(total.store(), std::vector<reference::Wide<T>>{expected}, 32);
            if (!n) EXPECT_THROW(gpu_mean(x), std::invalid_argument);
            else {
                auto mean = this->manager.template allocate<R>(1);
                gpu_mean_into(x, mean, work, {.block_size = block});
                expect_result(mean.store(), std::vector<long double>{static_cast<long double>(expected) / n}, 32);
                // Reuse workspace and output without reallocating between operations.
                gpu_sum_into(x, total, work, {.block_size = block});
                expect_result(total.store(), std::vector<reference::Wide<T>>{expected}, 32);
            }
        }
    }
    const std::vector<T> pair{T{1}, T{2}};
    auto x = this->manager.template load_1d<T>(pair);
    EXPECT_EQ(gpu_mean(x).store()[0], R{1.5});
}

TEST(Reduction, WideningAndInvalidWorkspace) {
    GPUManager manager;
    const std::vector<std::int32_t> values(257, std::numeric_limits<std::int32_t>::max());
    auto x = manager.load_1d<std::int32_t>(values);
    EXPECT_EQ(gpu_sum(x).store()[0], 257LL * std::numeric_limits<std::int32_t>::max());
    auto out = manager.allocate<std::int64_t>(1);
    auto work = make_reduction_workspace(x);
    EXPECT_THROW(gpu_sum_into(x, out, work, {.block_size = 64}), std::invalid_argument);
    EXPECT_THROW(make_reduction_workspace(x, {.block_size = 3}), std::invalid_argument);
}

TYPED_TEST(GPU, ActivationApproximation) {
    using T = TypeParam;
    constexpr int steps = std::is_integral_v<T> ? 1 : 100;
    std::vector<T> values;
    for (int i = -10 * steps; i <= 10 * steps; ++i) values.push_back(static_cast<T>(i) / T(steps));
    auto x = this->manager.template load_1d<T>(values);
    for (const unsigned block : {64U, 128U, 256U}) {
        const auto silu = gpu_silu(x, {.block_size = block}).store();
        const auto gelu = gpu_gelu(x, {.block_size = block}).store();
        long double max_silu = 0, max_gelu = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            EXPECT_TRUE(std::isfinite(silu[i]));
            EXPECT_TRUE(std::isfinite(gelu[i]));
            max_silu = std::max(max_silu, std::abs(static_cast<long double>(silu[i]) - reference::silu(values[i])));
            max_gelu = std::max(max_gelu, std::abs(static_cast<long double>(gelu[i]) - reference::gelu(values[i])));
        }
        constexpr long double silu_tolerance = std::is_same_v<T, float> ? 1e-5L : 1e-6L;
        EXPECT_LT(max_silu, silu_tolerance);
        EXPECT_LT(max_gelu, 1e-3L);
        EXPECT_EQ(silu[values.size() / 2], 0);
        EXPECT_EQ(gelu[values.size() / 2], 0);
        const auto scientific = [](long double error) {
            std::ostringstream text;
            text << std::scientific << std::setprecision(9) << error;
            return text.str();
        };
        ::testing::Test::RecordProperty("silu_max_abs_error_B" + std::to_string(block), scientific(max_silu));
        ::testing::Test::RecordProperty("gelu_max_abs_error_B" + std::to_string(block), scientific(max_gelu));
    }
    auto empty = this->manager.template allocate<T>(0);
    EXPECT_TRUE(gpu_silu(empty).store().empty());
    EXPECT_TRUE(gpu_gelu(empty).store().empty());
}

TYPED_TEST(GPU, RectangularMatricesAndTileBoundaries) {
    using T = TypeParam;
    for (const unsigned tile : {8U, 16U, 32U}) {
        const std::array<MatrixShape, 5> shapes{{{1, 1, 1}, {2, 3, 2}, {tile - 1, tile + 1, tile + 3},
                                               {tile, tile, tile}, {tile + 1, tile - 1, 2 * tile + 1}}};
        for (const auto shape : shapes) {
            SCOPED_TRACE(::testing::Message() << "tile=" << tile << " shape=" << shape.rows << ',' << shape.inner << ',' << shape.cols);
            const auto a = reference::data<T>(shape.rows * shape.inner), b = reference::data<T>(shape.inner * shape.cols, 43);
            const auto expected = reference::matmul<T>(a, b, shape);
            auto x = this->manager.template load_1d<T>(a), y = this->manager.template load_1d<T>(b);
            expect_result(gpu_matmul(x, y, shape, {.tile_size = tile}).store(), expected, shape.inner);
            expect_result(gpu_matmul(x, y, shape, {.tile_size = tile, .naive_matmul = true}).store(), expected, shape.inner);
        }
    }
}

TEST(Matmul, KnownProductAndWideIntegerMultiplication) {
    GPUManager manager;
    const std::vector<std::int32_t> a{1, 2, 3, 4, 5, 6}, b{7, 8, 9, 10, 11, 12};
    auto x = manager.load_1d<std::int32_t>(a), y = manager.load_1d<std::int32_t>(b);
    EXPECT_EQ(gpu_matmul(x, y, {2, 3, 2}).store(), (std::vector<std::int64_t>{58, 64, 139, 154}));
    const std::vector<std::int32_t> large{std::numeric_limits<std::int32_t>::max()}, negative{-3};
    auto p = manager.load_1d<std::int32_t>(large), q = manager.load_1d<std::int32_t>(negative);
    EXPECT_EQ(gpu_matmul(p, q, {1, 1, 1}).store()[0], -3LL * large[0]);
}

TYPED_TEST(GPU, IdentityAndZeroMatrices) {
    using T = TypeParam;
    constexpr std::size_t n = 17;
    const auto a = reference::data<T>(n * n);
    std::vector<T> identity(n * n), zeros(n * n);
    for (std::size_t i = 0; i < n; ++i) identity[i * n + i] = T{1};
    auto x = this->manager.template load_1d<T>(a);
    auto unit = this->manager.template load_1d<T>(identity);
    auto zero = this->manager.template load_1d<T>(zeros);
    std::vector<Accumulator<T>> expected(a.begin(), a.end());
    expect_result(gpu_matmul(x, unit, {n, n, n}).store(), expected);
    expect_result(gpu_matmul(x, zero, {n, n, n}).store(), std::vector<Accumulator<T>>(n * n));
}

TEST(Buffer, ValidationAndManagerLifetime) {
    GPUManager a, b;
    auto x = a.allocate<float>(3), y = a.allocate<float>(2), z = b.allocate<float>(3);
    EXPECT_THROW(gpu_add(x, y), std::invalid_argument);
    EXPECT_THROW(gpu_add(x, z), std::invalid_argument);
    EXPECT_THROW(gpu_add_into(x, x, x), std::invalid_argument);
    EXPECT_THROW(gpu_add(x, x, {.block_size = 0}), std::invalid_argument);
    EXPECT_THROW(gpu_add(x, x, {.block_size = 65535}), std::invalid_argument);
    EXPECT_THROW(gpu_matmul(x, y, {0, 1, 2}), std::invalid_argument);
    EXPECT_THROW(a.allocate<double>(std::numeric_limits<std::size_t>::max()), std::overflow_error);
    std::optional<DeviceBuffer<float>> surviving;
    {
        GPUManager local;
        surviving.emplace(local.load_1d<float>(std::vector<float>{1, 2, 3}));
    }
    EXPECT_EQ(surviving->store(), (std::vector<float>{1, 2, 3}));
}

TYPED_TEST(GPU, SynchronizationAndScratchLifetime) {
    using T = TypeParam;
    auto data = reference::data<T>(513);
    for (auto& value : data) value /= T{2}; // add(x, x) stays inside activation range [-10, 10].
    auto x = this->manager.template load_1d<T>(data);
    auto y = gpu_add(x, x);
    auto z = gpu_silu(y);
    auto result = gpu_sum(z); // Convenience reduction must retain scratch after returning.
    const auto actual = result.store()[0]; // No explicit sync between dependent operations.
    long double expected = 0;
    for (const auto value : data) expected += reference::silu(2 * static_cast<long double>(value));
    constexpr long double chain_tolerance = std::is_same_v<T, float> ? 0.01L : 0.001L;
    EXPECT_NEAR(static_cast<long double>(actual), expected, chain_tolerance);
    auto next = reference::data<T>(513, 44);
    x.load(next);
    EXPECT_EQ(x.store(), next);
}
