// Stage 2: the same arithmetic with the two inner loops swapped. The inner loop now
// walks along a row of B and a row of C, so every element of a loaded cache line is used.
// Compiled without auto-vectorization, like stage 1.
#include "stages.h"

namespace tt {

template <class T>
void matmul_reordered(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c) {
  for (int64_t i = 0; i < m; ++i) {
    T* c_row = c + i * n;
    for (int64_t p = 0; p < k; ++p) {
      const T scale = a(i, p);
      for (int64_t j = 0; j < n; ++j) c_row[j] += scale * b(p, j);
    }
  }
}
TT_INSTANTIATE_MATMUL(matmul_reordered)

}  // namespace tt
