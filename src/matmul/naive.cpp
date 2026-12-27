// Stage 1: the definition. For each output element, walk down a whole column of B.
// In row-major memory that touches a new cache line at every step.
// Compiled without auto-vectorization, so that stage 4 is measured on its own.
#include "stages.h"

namespace tt {

template <class T>
void matmul_naive(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c) {
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      T sum = 0;
      for (int64_t p = 0; p < k; ++p) sum += a(i, p) * b(p, j);
      c[i * n + j] += sum;
    }
  }
}
TT_INSTANTIATE_MATMUL(matmul_naive)

}  // namespace tt
