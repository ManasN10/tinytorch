#!/bin/sh
# Counts data-cache misses of the scalar matmul stages with Valgrind's cache simulator.
# Unlike timings, these counts are the same on every run. Needs valgrind (Linux).
# The simulated caches are 48 KiB L1 and 1.25 MiB L2, like the machine in docs/RESULTS.md.
set -eu
cd "$(dirname "$0")/.."
bin="$PWD/.venv/bin"
size="${1:-512}"
"$bin/cmake" -Wno-unused-cli -S . -B build-cache -G Ninja -DCMAKE_MAKE_PROGRAM="$bin/ninja" \
  -DTT_PYTHON=OFF -DTT_BENCH=ON -DTT_NATIVE=OFF > /dev/null
"$bin/cmake" --build build-cache > /dev/null

count() {
  valgrind --tool=cachegrind --cache-sim=yes --D1=49152,12,64 --LL=1310720,20,64 \
    --cachegrind-out-file=/dev/null build-cache/bench_matmul \
    --benchmark_filter="^$1/$size/" --benchmark_min_time=1x 2>&1 |
    awk -v stage="$1" -F: '
      { gsub(/,/, "", $2); split($2, n, " ") }
      /D1  misses/ { l1 = n[1] }
      /LLd misses/ { l2 = n[1] }
      END { printf "    \"%s\": {\"l1_misses\": %d, \"l2_misses\": %d}", stage, l1, l2 }'
}
work="$(mktemp -d)"
for stage in naive reordered blocked; do count "$stage" > "$work/$stage" & done
wait
{
  printf '{\n  "n": %s,\n  "stages": {\n' "$size"
  cat "$work/naive"; printf ',\n'; cat "$work/reordered"; printf ',\n'; cat "$work/blocked"
  printf '\n  }\n}\n'
} | tee results/cache_misses.json
