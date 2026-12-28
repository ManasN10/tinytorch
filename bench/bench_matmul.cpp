// Times each matmul stage on square float32 matrices. `make bench` runs it.
#include <benchmark/benchmark.h>

#include "tt/matmul.h"
#include "tt/ops.h"
#include "tt/rng.h"

namespace {

void run(benchmark::State& state, tt::Matmul stage) {
  const int64_t n = state.range(0);
  const tt::Tensor a = tt::randn({n, n}, tt::DType::f32), b = tt::randn({n, n}, tt::DType::f32);
  tt::set_matmul_stage(stage);
  for (auto _ : state) {
    const tt::Tensor c = tt::matmul(a, b);
    benchmark::DoNotOptimize(c.data<float>());
  }
  state.counters["threads"] = stage == tt::Matmul::threaded ? tt::num_threads() : 1;
  // One multiplication and one addition per inner step.
  state.counters["flops"] = benchmark::Counter(2.0 * static_cast<double>(n * n * n),
                                               benchmark::Counter::kIsIterationInvariantRate);
}

}  // namespace

int main(int argc, char** argv) {
  for (auto stage : {tt::Matmul::naive, tt::Matmul::reordered, tt::Matmul::blocked,
                     tt::Matmul::simd, tt::Matmul::threaded}) {
    benchmark::RegisterBenchmark(tt::name_of(stage), run, stage)
        ->Arg(128)
        ->Arg(256)
        ->Arg(512)
        ->Arg(1024)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
  }
  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
}
