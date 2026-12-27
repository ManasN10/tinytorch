// Stage 5: stage 4 with blocks of A spread over a thread pool. Threads never write
// to the same row of C, so they need no locks.
#include "../threads.h"
#include "blocked.h"
#include "tt/matmul.h"

namespace tt {

template <class T>
void matmul_threaded(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c) {
  // Below this many multiplications, waking the threads costs more than it saves.
  if (m * k * n < 4'000'000 || num_threads() == 1) return matmul_simd(m, k, n, a, b, c);
  blocked<T, kLanes<T>>(m, k, n, a, b, c, num_threads(),
                        [](int64_t count, auto&& body) { parallel_for(count, body); });
}
TT_INSTANTIATE_MATMUL(matmul_threaded)

}  // namespace tt
