// Stage 4: stage 3 with a full vector register per operation.
#include "blocked.h"

namespace tt {

template <class T>
void matmul_simd(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c) {
  blocked<T, kLanes<T>>(m, k, n, a, b, c, 1, in_order);
}
TT_INSTANTIATE_MATMUL(matmul_simd)

}  // namespace tt
