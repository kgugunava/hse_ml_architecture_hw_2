#include "hw_gpu/manager.hpp"
#include <iostream>

int main() {
    try {
        hw_gpu::GPUManager manager;
        const auto p = manager.info();
        std::cout << "device=" << p.index << "\nname=" << p.name
            << "\ncompute_capability=" << p.compute_major << '.' << p.compute_minor
            << "\ndriver_version=" << p.driver_version << "\nruntime_version=" << p.runtime_version
            << "\nglobal_memory_bytes=" << p.global_bytes << "\nshared_memory_per_block_bytes=" << p.shared_bytes_per_block
            << "\nmax_threads_per_block=" << p.max_threads_per_block << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
