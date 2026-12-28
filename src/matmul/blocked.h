// Cache blocking with packing, shared by stages 3, 4 and 5.
//
// The matrices are cut into blocks, and each block is copied ("packed") into the
// exact order the innermost kernel reads it. The kernel then computes a small tile
// of C, kRows x (2 * Lanes), and keeps that whole tile in registers:
//
//   for each block of columns of B       (kc x nc, packed once, shared by all threads)
//     for each block of rows of A        (mc x kc, packed to fit in the L2 cache)
//       for each strip of B, strip of A  (kernel: one tile of C)
//
// Lanes is how many numbers one operation handles: 1 gives plain scalar code, more
// uses the compiler's vector types. Nothing else differs between stages 3 and 4.
//
// The unnamed namespace matters: each stage is compiled with its own flags, and must
// not end up sharing the copy that another stage compiled.
#pragma once
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#include "stages.h"

namespace tt {
namespace {

constexpr int64_t kRows = 6;          // rows in a tile
constexpr int64_t kDepth = 256;       // kc: one strip of B stays in the L1 cache
constexpr int64_t kBlockRows = 120;   // mc: one block of A stays in the L2 cache
constexpr int64_t kBlockCols = 4096;  // nc: bounds the memory used to pack B

#if defined(__AVX512F__)
constexpr int kRegisterBytes = 64;
#elif defined(__AVX__)
constexpr int kRegisterBytes = 32;
#else
constexpr int kRegisterBytes = 16;  // SSE and ARM NEON
#endif
template <class T>
constexpr int kLanes = kRegisterBytes / static_cast<int>(sizeof(T));

template <class T, int Lanes>
struct VectorOf {
  typedef T type __attribute__((vector_size(Lanes * sizeof(T))));
};
template <class T>
struct VectorOf<T, 1> {
  using type = T;
};

// Copies a block of A so that each strip holds kRows rows, column after column.
// Short strips are padded with zeros, so the kernel only knows full tiles.
template <class T>
void pack_a(Matrix<T> a, int64_t m, int64_t k, T* out) {
  for (int64_t i = 0; i < m; i += kRows) {
    const int64_t rows = std::min(kRows, m - i);
    for (int64_t p = 0; p < k; ++p) {
      for (int64_t r = 0; r < rows; ++r) *out++ = a(i + r, p);
      for (int64_t r = rows; r < kRows; ++r) *out++ = 0;
    }
  }
}

// Copies one strip of B, `width` columns, row after row.
template <class T>
void pack_b_strip(Matrix<T> b, int64_t k, int64_t cols, int64_t width, T* out) {
  for (int64_t p = 0; p < k; ++p) {
    for (int64_t j = 0; j < cols; ++j) *out++ = b(p, j);
    for (int64_t j = cols; j < width; ++j) *out++ = 0;
  }
}

// One tile: C[rows x cols] += A strip * B strip.
template <class T, int Lanes>
void kernel(int64_t k, const T* a, const T* b, T* c, int64_t n, int64_t rows, int64_t cols) {
  using Vec = typename VectorOf<T, Lanes>::type;
  Vec tile[kRows][2] = {};
  for (int64_t p = 0; p < k; ++p) {
    Vec b0, b1;
    std::memcpy(&b0, b, sizeof(Vec));
    std::memcpy(&b1, b + Lanes, sizeof(Vec));
#pragma GCC unroll 6
    for (int64_t r = 0; r < kRows; ++r) {
      tile[r][0] += a[r] * b0;
      tile[r][1] += a[r] * b1;
    }
    a += kRows;
    b += 2 * Lanes;
  }
  T flat[kRows][2 * Lanes];
  std::memcpy(flat, tile, sizeof(tile));
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t j = 0; j < cols; ++j) c[r * n + j] += flat[r][j];
  }
}

// `run(count, body)` calls body(0 .. count - 1), in order or on several threads.
// `threads` only decides how evenly the rows of A are cut.
template <class T, int Lanes, class Run>
void blocked(int64_t m, int64_t k, int64_t n, Matrix<T> a, Matrix<T> b, T* c, int64_t threads,
             Run&& run) {
  constexpr int64_t kCols = 2 * Lanes;
  const int64_t blocks = threads * ((m + threads * kBlockRows - 1) / (threads * kBlockRows));
  const int64_t block_rows = ((m + blocks - 1) / blocks + kRows - 1) / kRows * kRows;
  std::vector<T> packed_b;

  for (int64_t jc = 0; jc < n; jc += kBlockCols) {
    const int64_t nc = std::min(kBlockCols, n - jc);
    const int64_t strips = (nc + kCols - 1) / kCols;
    for (int64_t pc = 0; pc < k; pc += kDepth) {
      const int64_t kc = std::min(kDepth, k - pc);
      packed_b.resize(static_cast<size_t>(strips * kCols * kc));
      run(strips, [&](int64_t s) {
        const int64_t j = s * kCols;
        pack_b_strip(Matrix<T>{&b(pc, jc + j), b.row, b.col}, kc, std::min(kCols, nc - j), kCols,
                     packed_b.data() + j * kc);
      });
      run((m + block_rows - 1) / block_rows, [&](int64_t block) {
        thread_local std::vector<T> packed_a;
        const int64_t ic = block * block_rows;
        const int64_t mc = std::min(block_rows, m - ic);
        packed_a.resize(static_cast<size_t>((mc + kRows - 1) / kRows * kRows * kc));
        pack_a(Matrix<T>{&a(ic, pc), a.row, a.col}, mc, kc, packed_a.data());
        for (int64_t j = 0; j < nc; j += kCols) {
          for (int64_t i = 0; i < mc; i += kRows) {
            kernel<T, Lanes>(kc, packed_a.data() + i * kc, packed_b.data() + j * kc,
                             c + (ic + i) * n + jc + j, n, std::min(kRows, mc - i),
                             std::min(kCols, nc - j));
          }
        }
      });
    }
  }
}

inline constexpr auto in_order = [](int64_t count, auto&& body) {
  for (int64_t i = 0; i < count; ++i) body(i);
};

}  // namespace
}  // namespace tt
