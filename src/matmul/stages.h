// The five versions of C += A * B. Every one takes the same arguments and gives the
// same answer up to rounding, so they can be swapped and compared.
#pragma once
#include <cstdint>

namespace tt {

// A matrix in memory: element (i, j) is at data[i * row + j * col]. Transposed
// inputs only swap the two strides, so no version needs a special case for them.
template <class T>
struct Matrix {
  const T* data;
  int64_t row, col;
  const T& operator()(int64_t i, int64_t j) const { return data[i * row + j * col]; }
};

// A is m x k, B is k x n, and C is m x n, row by row without gaps.
template <class T>
using MatmulFn = void (*)(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c);

template <class T>
void matmul_naive(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c);
template <class T>
void matmul_reordered(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c);
template <class T>
void matmul_blocked(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c);
template <class T>
void matmul_simd(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c);
template <class T>
void matmul_threaded(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c);

}  // namespace tt

// Compiles one version for both data types.
#define TT_INSTANTIATE_MATMUL(name)                                                           \
  template void name<float>(int64_t, int64_t, int64_t, Matrix<float>, Matrix<float>, float*); \
  template void name<double>(int64_t, int64_t, int64_t, Matrix<double>, Matrix<double>, double*);
