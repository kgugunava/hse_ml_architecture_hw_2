#pragma once

#include "hw_gpu/types.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <span>
#include <vector>

namespace reference {
template<class T> std::vector<T> data(std::size_t n, unsigned seed = 42, bool nonzero = false) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> distribution(-10, 10);
    std::vector<T> out(n);
    for (auto& x : out) {
        int value = distribution(rng);
        if (nonzero && value == 0) value = 1;
        x = static_cast<T>(value);
        if constexpr (std::is_floating_point_v<T>) x /= static_cast<T>(4);
    }
    return out;
}
template<class T> using Wide = std::conditional_t<std::is_integral_v<T>, std::int64_t, long double>;
template<class T> Wide<T> sum(std::span<const T> input) {
    Wide<T> value{};
    for (const auto x : input) value += static_cast<Wide<T>>(x);
    return value;
}
template<class T> std::vector<Wide<T>> matmul(std::span<const T> a, std::span<const T> b, hw_gpu::MatrixShape s) {
    std::vector<Wide<T>> out(hw_gpu::checked_product(s.rows, s.cols));
    for (std::size_t i = 0; i < s.rows; ++i)
        for (std::size_t k = 0; k < s.inner; ++k)
            for (std::size_t j = 0; j < s.cols; ++j)
                out[i * s.cols + j] += static_cast<Wide<T>>(a[i * s.inner + k]) * static_cast<Wide<T>>(b[k * s.cols + j]);
    return out;
}
inline long double silu(long double x) { return x / (1 + std::exp(-x)); }
inline long double gelu(long double x) { return 0.5L * x * std::erfc(-x / std::sqrt(2.0L)); }

// Elementwise arithmetic/accumulation error, separate from activation approximation.
template<class T> long double tolerance(long double expected, std::size_t terms = 1) {
    const long double epsilon = std::is_same_v<T, float> ? 1e-6L : 2e-14L;
    return epsilon * static_cast<long double>(std::max(std::size_t{1}, terms)) * (1 + std::abs(expected));
}
}
