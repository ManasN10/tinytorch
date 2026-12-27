# Performance

Written by `scripts/performance_report.py` from the files in `results/`. Do not edit by hand.
`make bench` measures everything again.

**Measured on:** Intel(R) Xeon(R) Processor @ 2.80GHz, Linux x86_64, a shared cloud machine.
c++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0, flags `-O3 -DNDEBUG -std=c++20 -march=native`. All matrices are float32.

## Each stage of matrix multiply

![Speed of each stage by matrix size, next to the stage before it](img/matmul_stages.png)

Two 1024 x 1024 matrices, median of 10 runs. GFLOP/s is billions of operations per second:

| Stage | Threads | Median ms | Range ms | GFLOP/s | Gain over stage before | Gain over naive |
|---|---|---|---|---|---|---|
| naive | 1 | 3,443.2 | 3,239.4 to 3,585.2 | 0.6 | baseline | 1x |
| reordered | 1 | 682.6 | 679.1 to 686.9 | 3.1 | 5.0x | 5x |
| blocked | 1 | 175.4 | 174.6 to 184.1 | 12.2 | 3.9x | 20x |
| simd | 1 | 20.6 | 20.4 to 26.3 | 104.1 | 8.5x | 167x |
| threaded | 4 | 6.4 | 6.3 to 7.6 | 333.7 | 3.2x | 535x |

Median milliseconds at every size:

| Stage | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| naive | 1.83 | 17.8 | 159 | 3,443 |
| reordered | 0.969 | 8.62 | 73.7 | 683 |
| blocked | 0.369 | 2.8 | 22 | 175 |
| simd | 0.0582 | 0.325 | 3.07 | 20.6 |
| threaded | 0.0582 | 0.235 | 1.11 | 6.43 |

## Why each stage helps

1. **Naive** computes one output at a time and walks down a column of B. In memory, neighbors in
   a column are a whole row apart, so almost every step loads a new cache line. At 512 x 512 a
   cache simulator counts 1.00 L1 misses per multiplication.
2. **Reordered** swaps the two inner loops. The same multiplications now walk along rows, and one
   64-byte cache line serves 16 of them. L1 misses drop
   16-fold, to 0.063 per multiplication.
3. **Blocked** copies blocks of A and B into the order they are read, and keeps a 6-row tile of
   the result in registers for up to 256 steps. L1 misses fall another
   1.8-fold, and the result is no longer loaded and stored for
   every multiplication.
4. **SIMD** is the same code with a full vector register per operation instead of one number.
   Stages 1 to 3 are compiled with auto-vectorization off, so this gain is not hidden in them.
5. **Threaded** shares out blocks of rows. Products under 4 million multiplications stay on one
   thread, because waking the others costs more than it saves.

Cache misses come from Valgrind's simulator (`scripts/cache_misses.sh`), not from hardware
counters.

## Against PyTorch

PyTorch 2.16.0+cu132, which uses a tuned math library. Both sides use the same number
of threads. Median of 20 runs, with the range in brackets:

| Size | Threads | Tiny Torch ms | PyTorch ms | Tiny Torch takes |
|---|---|---|---|---|
| 128 | 1 | 0.060 (0.060 to 0.062) | 0.041 (0.040 to 0.042) | 1.5x |
| 256 | 1 | 0.402 (0.396 to 0.405) | 0.259 (0.253 to 0.264) | 1.6x |
| 512 | 1 | 3.117 (3.069 to 3.174) | 1.909 (1.866 to 1.957) | 1.6x |
| 1024 | 1 | 23.895 (23.593 to 24.338) | 14.609 (14.455 to 14.870) | 1.6x |
| 128 | 4 | 0.060 (0.059 to 0.060) | 0.017 (0.016 to 0.017) | 3.6x |
| 256 | 4 | 0.250 (0.243 to 0.265) | 0.076 (0.075 to 0.086) | 3.3x |
| 512 | 4 | 0.973 (0.946 to 1.013) | 0.521 (0.513 to 0.530) | 1.9x |
| 1024 | 4 | 7.192 (7.026 to 8.748) | 3.771 (3.679 to 4.163) | 1.9x |
