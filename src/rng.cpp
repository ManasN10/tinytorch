#include "tt/rng.h"

namespace tt {

namespace {
Rng generator(0);

template <class Draw>
Tensor filled(const Shape& shape, DType dtype, Draw&& draw) {
  Tensor out = Tensor::empty(shape, dtype);
  dispatch(dtype, [&]<class T>(T) {
    T* p = out.data<T>();
    for (int64_t i = 0; i < out.size(); ++i) p[i] = static_cast<T>(draw());
  });
  return out;
}
}  // namespace

void manual_seed(uint64_t seed) { generator = Rng(seed); }

Tensor rand(const Shape& shape, DType dtype) {
  // Drawn with 24 bits, so rounding to float32 can never give exactly 1.
  return filled(shape, dtype,
                [] { return static_cast<double>(generator.next() >> 40) * 0x1.0p-24; });
}
Tensor randn(const Shape& shape, DType dtype) {
  return filled(shape, dtype, [] { return generator.normal(); });
}

}  // namespace tt
