// Shapes, strides and the one loop that every element-wise kernel runs on.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tt {

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>;  // counted in elements, not bytes

int64_t numel(const Shape& shape);
Strides contiguous_strides(const Shape& shape);
std::string to_string(const Shape& shape);

// Turns -1 into the last dimension, and so on. Throws if out of range.
int64_t normalize_dim(int64_t dim, int64_t ndim, const char* op);

// NumPy broadcasting: line shapes up from the right; each pair must match or be 1.
Shape broadcast_shapes(const Shape& a, const Shape& b, const char* op);

// Strides that make `shape` readable as if it were `target`. A repeated
// dimension gets stride 0, so every step along it lands on the same element.
Strides broadcast_strides(const Shape& shape, const Strides& strides, const Shape& target);

// Strides for a reshape that shares memory, or nothing if the data must be copied.
std::optional<Strides> view_strides(const Shape& shape, const Strides& strides,
                                    const Shape& target);

// Walks `shape` once for N operands at the same time. `row(n, offsets, steps)` is
// called for each innermost run of n elements: operand k is at offsets[k] and moves
// by steps[k]. Neighboring dimensions that are contiguous for all operands are
// merged first, so plain tensors become a single long run.
template <size_t N, class Row>
void for_each_row(const Shape& shape, const std::array<Strides, N>& strides, Row&& row) {
  Shape dims;
  std::array<Strides, N> steps;
  for (size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] == 0) return;
    if (shape[d] == 1) continue;
    bool merge = !dims.empty();
    for (size_t k = 0; k < N && merge; ++k) merge = steps[k].back() == strides[k][d] * shape[d];
    if (merge) {
      dims.back() *= shape[d];
      for (size_t k = 0; k < N; ++k) steps[k].back() = strides[k][d];
    } else {
      dims.push_back(shape[d]);
      for (size_t k = 0; k < N; ++k) steps[k].push_back(strides[k][d]);
    }
  }

  std::array<int64_t, N> offsets{};
  std::array<int64_t, N> inner{};
  if (dims.empty()) {
    row(int64_t{1}, offsets, inner);
    return;
  }
  for (size_t k = 0; k < N; ++k) inner[k] = steps[k].back();

  const size_t outer = dims.size() - 1;
  std::vector<int64_t> index(outer, 0);
  while (true) {
    row(dims.back(), offsets, inner);
    size_t d = outer;
    while (d > 0) {  // advance like an odometer
      --d;
      for (size_t k = 0; k < N; ++k) offsets[k] += steps[k][d];
      if (++index[d] < dims[d]) break;
      for (size_t k = 0; k < N; ++k) offsets[k] -= steps[k][d] * dims[d];
      index[d] = 0;
      if (d == 0) return;
    }
    if (outer == 0) return;
  }
}

}  // namespace tt
