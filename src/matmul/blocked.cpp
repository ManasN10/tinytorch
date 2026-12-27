// Stage 3: cache blocking and packing, one number at a time.
// Compiled without auto-vectorization, like stages 1 and 2.
#include "blocked.h"

namespace tt {

template <class T>
void matmul_blocked(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c) {
  blocked<T, 1>(m, k, n, a, b, c, 1, in_order);
}
TT_INSTANTIATE_MATMUL(matmul_blocked)

}  // namespace tt
