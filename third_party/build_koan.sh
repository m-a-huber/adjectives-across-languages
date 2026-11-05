#!/usr/bin/env bash
# Builds the vendored kōan (corrected-CBOW word2vec) into third_party/koan/build
# and runs its tests. Needs g++ with C++17; no network access.
#
# Usage: bash third_party/build_koan.sh
#
# Build on every machine that trains: the binary is compiled with
# -march=native (as upstream) and is not portable between CPUs.
set -euo pipefail

KOAN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/koan"
BUILD_DIR="${KOAN_DIR}/build"
mkdir -p "${BUILD_DIR}"
cd "${KOAN_DIR}"

# Compiler flags of upstream's Makefile, without gzip support
CXXFLAGS=(-std=c++17 -Wall -Wextra -pthread -I./eigen/ -I./)

echo "Building koan..."
g++ koan.cpp "${CXXFLAGS[@]}" -Ofast -march=native -mtune=native \
    -o "${BUILD_DIR}/koan"

echo "Building and running tests..."
# The vendored Catch2 predates glibc 2.34, where MINSIGSTKSZ is no longer a
# compile-time constant; its POSIX signal handling is not needed here
for test in test_utils test_gradcheck; do
    g++ "tests/${test}.cpp" "${CXXFLAGS[@]}" -I./extern/ -g -O0 \
        -DCATCH_CONFIG_NO_POSIX_SIGNALS \
        -o "${BUILD_DIR}/${test}"
    (cd "${BUILD_DIR}" && "./${test}")
done

echo "Built ${BUILD_DIR}/koan"
