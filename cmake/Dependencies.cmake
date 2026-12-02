# Downloads are opt-in. Installed packages and user-provided source directories
# are usable offline (FETCHCONTENT_SOURCE_DIR_GOOGLETEST / ..._GOOGLEBENCHMARK).
include(FetchContent)

function(hw2_require_gtest)
    find_package(GTest 1.14 CONFIG QUIET)
    if(TARGET GTest::gtest_main)
        message(STATUS "Using installed GoogleTest ${GTest_VERSION}")
        return()
    endif()
    if(NOT HW2_ALLOW_DOWNLOADS AND NOT FETCHCONTENT_SOURCE_DIR_GOOGLETEST)
        message(FATAL_ERROR "GoogleTest missing. Install it yourself or supply FETCHCONTENT_SOURCE_DIR_GOOGLETEST. Downloading requires your explicit permission: -DHW2_ALLOW_DOWNLOADS=ON.")
    endif()
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(googletest)
    message(STATUS "Using GoogleTest source (default pinned tag: v1.17.0)")
endfunction()

function(hw2_require_benchmark)
    # Ubuntu 24.04 supplies 1.8.3; all APIs used here are available there.
    find_package(benchmark 1.8.3 CONFIG QUIET)
    if(TARGET benchmark::benchmark)
        message(STATUS "Using installed Google Benchmark ${benchmark_VERSION}")
        return()
    endif()
    if(NOT HW2_ALLOW_DOWNLOADS AND NOT FETCHCONTENT_SOURCE_DIR_GOOGLEBENCHMARK)
        message(FATAL_ERROR "Google Benchmark missing. Install it yourself or supply FETCHCONTENT_SOURCE_DIR_GOOGLEBENCHMARK. Downloading requires your explicit permission: -DHW2_ALLOW_DOWNLOADS=ON.")
    endif()
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.4.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(googlebenchmark)
    message(STATUS "Using Google Benchmark source (default pinned tag: v1.9.4)")
endfunction()
