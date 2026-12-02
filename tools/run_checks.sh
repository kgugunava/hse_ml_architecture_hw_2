#!/usr/bin/env bash
# Orchestrate CMake, CTest and Google Benchmark; no custom test/benchmark framework.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    cat <<'HELP'
Usage: bash tools/run_checks.sh
Build the CUDA project, run all CTest tests, then all benchmark cases.
Requires NVIDIA GPU, CUDA 12+, CMake 3.24+, a compatible C++20 compiler,
GoogleTest 1.14+ and Google Benchmark 1.8.3+.

Dependencies are NOT downloaded by default. Only with explicit permission:
  HW2_ALLOW_DOWNLOADS=ON bash tools/run_checks.sh

Optional environment variables:
  HW2_BUILD_DIR, HW2_RESULTS_DIR, HW2_CUDA_ARCHITECTURES (default: native)
HELP
    exit 0
fi
if [[ $# -ne 0 ]]; then
    printf 'Unknown argument. Use --help.\n' >&2
    exit 2
fi

hw2_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
hw2_build_dir="${HW2_BUILD_DIR:-${hw2_project_dir}/build}"
hw2_result_dir="${HW2_RESULTS_DIR:-${hw2_project_dir}/results/full}"
mkdir -p -- "${hw2_result_dir}"

{
    date -u '+timestamp_utc=%Y-%m-%dT%H:%M:%SZ'
    uname -a
    nvidia-smi
    nvcc --version
    cmake --version
    c++ --version
} > "${hw2_result_dir}/environment.txt" 2>&1

cmake -S "${hw2_project_dir}" -B "${hw2_build_dir}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${HW2_CUDA_ARCHITECTURES:-native}" \
    -DHW2_ALLOW_DOWNLOADS="${HW2_ALLOW_DOWNLOADS:-OFF}" \
    -DHW2_ENABLE_CUDA=ON -DBUILD_TESTING=ON -DHW2_BUILD_BENCHMARKS=ON \
    -DHW2_TEST_XML_DIR="${hw2_result_dir}/gtest" \
    2>&1 | tee "${hw2_result_dir}/configure.log"
cmake --build "${hw2_build_dir}" --parallel 2 \
    2>&1 | tee "${hw2_result_dir}/build.log"
"${hw2_build_dir}/hw_gpu_info" | tee "${hw2_result_dir}/gpu-info.log"
ctest --test-dir "${hw2_build_dir}" --output-on-failure --no-tests=error \
    --output-junit "${hw2_result_dir}/ctest.xml" \
    2>&1 | tee "${hw2_result_dir}/ctest.log"
"${hw2_build_dir}/hw_gpu_bench" \
    --benchmark_min_time=0.01s --benchmark_min_warmup_time=0.01 \
    --benchmark_repetitions=7 --benchmark_out_format=json \
    --benchmark_out="${hw2_result_dir}/benchmark.json" \
    2>&1 | tee "${hw2_result_dir}/benchmark.log"
printf '\nResults: %s\n' "${hw2_result_dir}"
