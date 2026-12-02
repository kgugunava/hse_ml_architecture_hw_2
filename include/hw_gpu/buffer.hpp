#pragma once

#include "hw_gpu/types.hpp"
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace hw_gpu {
namespace detail {
struct State;
struct Allocation;
struct BufferAccess;
std::shared_ptr<Allocation> allocate(const std::shared_ptr<State>&, std::size_t bytes);
void upload(const std::shared_ptr<Allocation>&, const void*, std::size_t);
void download(const std::shared_ptr<Allocation>&, void*, std::size_t);
}

class GPUManager;

template<class T>
class DeviceBuffer {
    static_assert(buffer_type<T>);
public:
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : storage_(std::move(other.storage_)), size_(std::exchange(other.size_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            storage_ = std::move(other.storage_);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }
    std::size_t size() const noexcept { return size_; }
    void load(std::span<const T> data) {
        if (data.size() != size_) throw std::invalid_argument("upload size mismatch");
        detail::upload(storage_, data.data(), checked_product(size_, sizeof(T)));
    }
    std::vector<T> store() const {
        std::vector<T> result(size_);
        store(result);
        return result;
    }
    void store(std::span<T> destination) const {
        if (destination.size() != size_) throw std::invalid_argument("download size mismatch");
        detail::download(storage_, destination.data(), checked_product(size_, sizeof(T)));
    }
private:
    friend class GPUManager;
    friend struct detail::BufferAccess;
    explicit DeviceBuffer(const std::shared_ptr<detail::State>& state, std::size_t n)
        : storage_(detail::allocate(state, checked_product(n, sizeof(T)))), size_(n) {}
    std::shared_ptr<detail::Allocation> storage_;
    std::size_t size_;
};
}
