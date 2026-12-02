#include "reference.hpp"
#include <gtest/gtest.h>
#include <limits>

TEST(Contracts, AccumulatorTypes) {
    static_assert(std::is_same_v<hw_gpu::Accumulator<std::int32_t>, std::int64_t>);
    static_assert(std::is_same_v<hw_gpu::Real<std::int32_t>, double>);
    static_assert(std::is_same_v<hw_gpu::Accumulator<float>, float>);
    EXPECT_EQ(hw_gpu::checked_product(17, 19), 323U);
    EXPECT_THROW(hw_gpu::checked_product(std::numeric_limits<std::size_t>::max(), 2), std::overflow_error);
    EXPECT_EQ(hw_gpu::ceil_div(129, 128), 2U);
    EXPECT_EQ(hw_gpu::ceil_div(0, 128), 0U);
    EXPECT_THROW(hw_gpu::ceil_div(1, 0), std::invalid_argument);
}
TEST(Reference, KnownRectangularProduct) {
    const std::vector<std::int32_t> a{1, 2, 3, 4, 5, 6}, b{7, 8, 9, 10, 11, 12};
    const std::vector<std::int64_t> expected{58, 64, 139, 154};
    EXPECT_EQ(reference::matmul<std::int32_t>(a, b, {2, 3, 2}), expected);
}
TEST(Reference, WidenedSumAndExactActivations) {
    const std::vector<std::int32_t> x(3, std::numeric_limits<std::int32_t>::max());
    EXPECT_EQ(reference::sum<std::int32_t>(x), 3LL * std::numeric_limits<std::int32_t>::max());
    EXPECT_EQ(reference::silu(0), 0);
    EXPECT_EQ(reference::gelu(0), 0);
    EXPECT_EQ(reference::sum<double>({}), 0);
}
