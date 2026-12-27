#!/bin/sh
# Builds with sanitizers and runs the tests. Any finding stops the script with an error.
#   address,undefined: C++ tests with leak checks, then every Python test except the
#                      comparisons with PyTorch and the memory test
#   thread:            C++ tests
set -eu
cd "$(dirname "$0")/.."
bin="$PWD/.venv/bin"
cases="${TT_CASES:-50}"
configure() {
  "$bin/cmake" --no-warn-unused-cli -S . -B "$1" -G Ninja -DCMAKE_MAKE_PROGRAM="$bin/ninja" -DTT_TESTS=ON \
    -DPython_EXECUTABLE="$bin/python" -DTT_SANITIZE="$2" -DTT_PYTHON="$3" > /dev/null
  "$bin/cmake" --build "$1" > "$1/build.log" 2>&1 || { cat "$1/build.log"; exit 1; }
}

mkdir -p build-asan build-tsan
configure build-tsan thread OFF
build-tsan/test_core --gtest_brief=1

# The module lands in its own copy of the package, so the normal build stays as it is.
configure build-asan address,undefined ON
build-asan/test_core --gtest_brief=1

# Python itself is not built with the sanitizer, so its runtime must be loaded first.
# Leak checks are off here: Python keeps memory until it exits. The C++ tests cover leaks.
runtime="$(${CXX:-c++} -print-file-name=libasan.so)"
cxx="$(${CXX:-c++} -print-file-name=libstdc++.so)"
LD_PRELOAD="$runtime $cxx" ASAN_OPTIONS=detect_leaks=0 TT_CASES="$cases" \
  PYTHONPATH="$PWD/build-asan/python" PYTHONMALLOC=malloc \
  "$bin/python" -m pytest -q -n "${JOBS:-4}" -p no:cacheprovider \
  tests/py/test_values.py tests/py/test_views.py tests/py/test_graph.py \
  tests/py/test_grads.py -k "not pytorch"
echo "sanitizers: no findings"
