// Loops shared by the operations. Internal: not part of the public headers.
#pragma once
#include "tt/tensor.h"

namespace tt {

// out[i] = fn(a[i])
template <class Fn>
Tensor map(const Tensor& a, Fn&& fn) {
  Tensor out = Tensor::empty(a.shape(), a.dtype());
  dispatch(a.dtype(), [&]<class T>(T) {
    T* dst = out.data<T>();
    const T* src = a.data<T>();
    for_each_row<2>(a.shape(), {out.strides(), a.strides()}, [&](int64_t n, auto at, auto step) {
      T* o = dst + at[0];
      const T* x = src + at[1];
      if (step[1] == 1) {
        for (int64_t i = 0; i < n; ++i) o[i] = fn(x[i]);
      } else {
        for (int64_t i = 0; i < n; ++i) o[i] = fn(x[i * step[1]]);
      }
    });
  });
  return out;
}

// out[i] = fn(a[i], b[i]) after broadcasting
template <class Fn>
Tensor map2(const Tensor& a, const Tensor& b, const char* op, Fn&& fn) {
  if (a.dtype() != b.dtype()) {
    throw std::invalid_argument(std::string(op) + ": data types " + name_of(a.dtype()) + " and " +
                                name_of(b.dtype()) + " differ");
  }
  const Shape shape = broadcast_shapes(a.shape(), b.shape(), op);
  Tensor out = Tensor::empty(shape, a.dtype());
  dispatch(a.dtype(), [&]<class T>(T) {
    T* dst = out.data<T>();
    const T* pa = a.data<T>();
    const T* pb = b.data<T>();
    for_each_row<3>(shape,
                    {out.strides(), broadcast_strides(a.shape(), a.strides(), shape),
                     broadcast_strides(b.shape(), b.strides(), shape)},
                    [&](int64_t n, auto at, auto step) {
                      T* o = dst + at[0];
                      const T* x = pa + at[1];
                      const T* y = pb + at[2];
                      const int64_t sx = step[1], sy = step[2];
                      // The compiler can vectorize the three common cases.
                      if (sx == 1 && sy == 1) {
                        for (int64_t i = 0; i < n; ++i) o[i] = fn(x[i], y[i]);
                      } else if (sx == 1 && sy == 0) {
                        const T c = *y;
                        for (int64_t i = 0; i < n; ++i) o[i] = fn(x[i], c);
                      } else if (sx == 0 && sy == 1) {
                        const T c = *x;
                        for (int64_t i = 0; i < n; ++i) o[i] = fn(c, y[i]);
                      } else {
                        for (int64_t i = 0; i < n; ++i) o[i] = fn(x[i * sx], y[i * sy]);
                      }
                    });
  });
  return out;
}

// Undoes broadcasting: adds up `grad` over every dimension that was added or
// stretched to get from `shape` to grad's shape. Returns grad itself if none was.
Tensor unbroadcast(const Tensor& grad, const Shape& shape);

}  // namespace tt
