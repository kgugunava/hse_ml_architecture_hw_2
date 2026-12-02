#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace hw_gpu {

template<class T>
inline constexpr bool input_type = std::is_same_v<T, std::int32_t> ||
    std::is_same_v<T, float> || std::is_same_v<T, double>;
template<class T>
inline constexpr bool buffer_type = input_type<T> || std::is_same_v<T, std::int64_t>;
template<class T>
using Accumulator = std::conditional_t<std::is_same_v<T, std::int32_t>, std::int64_t, T>;
template<class T>
using Real = std::conditional_t<std::is_same_v<T, std::int32_t>, double, T>;

struct MatrixShape { std::size_t rows, inner, cols; };
struct LaunchOptions {
    unsigned block_size = 128;
    unsigned tile_size = 16;
    bool naive_matmul = false;
};

inline std::size_t checked_product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("buffer/shape size overflows size_t");
    return a * b;
}
inline std::size_t ceil_div(std::size_t n, std::size_t d) {
    if (!d) throw std::invalid_argument("zero divisor in launch geometry");
    return n / d + (n % d != 0);
}

} // namespace hw_gpu
