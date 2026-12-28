#include "tt/tensor.h"

#include <cmath>
#include <cstring>
#include <sstream>

#include "tt/node.h"

namespace tt {

// ---- shapes -----------------------------------------------------------------

int64_t numel(const Shape& shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

Strides contiguous_strides(const Shape& shape) {
  Strides strides(shape.size());
  int64_t step = 1;
  for (size_t d = shape.size(); d-- > 0;) {
    strides[d] = step;
    step *= shape[d];
  }
  return strides;
}

std::string to_string(const Shape& shape) {
  std::ostringstream out;
  out << "(";
  for (size_t d = 0; d < shape.size(); ++d) out << (d ? ", " : "") << shape[d];
  out << ")";
  return out.str();
}

int64_t normalize_dim(int64_t dim, int64_t ndim, const char* op) {
  if (dim < -ndim || dim >= ndim) {
    throw std::invalid_argument(std::string(op) + ": dimension " + std::to_string(dim) +
                                " is out of range for a tensor with " + std::to_string(ndim) +
                                " dimensions");
  }
  return dim < 0 ? dim + ndim : dim;
}

Shape broadcast_shapes(const Shape& a, const Shape& b, const char* op) {
  Shape out(std::max(a.size(), b.size()));
  for (size_t i = 1; i <= out.size(); ++i) {
    const int64_t da = i <= a.size() ? a[a.size() - i] : 1;
    const int64_t db = i <= b.size() ? b[b.size() - i] : 1;
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument(std::string(op) + ": shapes " + to_string(a) + " and " +
                                  to_string(b) + " do not broadcast");
    }
    out[out.size() - i] = da == 1 ? db : da;
  }
  return out;
}

Strides broadcast_strides(const Shape& shape, const Strides& strides, const Shape& target) {
  Strides out(target.size(), 0);
  const size_t lead = target.size() - shape.size();
  for (size_t d = 0; d < shape.size(); ++d) {
    out[lead + d] = shape[d] == target[lead + d] ? strides[d] : 0;
  }
  return out;
}

std::optional<Strides> view_strides(const Shape& shape, const Strides& strides,
                                    const Shape& target) {
  if (numel(shape) == 0) return contiguous_strides(target);
  // Squeeze the source into blocks: runs of dimensions that are contiguous in memory.
  struct Block {
    int64_t size, stride;
  };
  std::vector<Block> blocks;
  for (size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] == 1) continue;
    if (!blocks.empty() && blocks.back().stride == strides[d] * shape[d]) {
      blocks.back() = {blocks.back().size * shape[d], strides[d]};
    } else {
      blocks.push_back({shape[d], strides[d]});
    }
  }
  // Cut the target dimensions out of those blocks, from the right. A target
  // dimension that would span two blocks cannot be described by one stride.
  Strides out(target.size());
  int64_t step = blocks.empty() ? 1 : blocks.back().stride;
  int64_t left = blocks.empty() ? 1 : blocks.back().size;
  for (size_t d = target.size(); d-- > 0;) {
    if (target[d] > 1 && left == 1 && blocks.size() > 1) {
      blocks.pop_back();
      step = blocks.back().stride;
      left = blocks.back().size;
    }
    if (left % target[d] != 0) return std::nullopt;
    out[d] = step;
    step *= target[d];
    left /= target[d];
  }
  return out;
}

// ---- tensors ----------------------------------------------------------------

size_t size_of(DType dtype) { return dtype == DType::f32 ? 4 : 8; }
const char* name_of(DType dtype) { return dtype == DType::f32 ? "float32" : "float64"; }

Tensor Tensor::empty(const Shape& shape, DType dtype) {
  for (int64_t d : shape) {
    if (d < 0) throw std::invalid_argument("negative size in shape " + to_string(shape));
  }
  auto impl = std::make_shared<TensorImpl>();
  impl->storage = std::make_shared<Storage>(static_cast<size_t>(numel(shape)) * size_of(dtype));
  impl->shape = shape;
  impl->strides = contiguous_strides(shape);
  impl->dtype = dtype;
  return Tensor(std::move(impl));
}

Tensor Tensor::full(const Shape& shape, double value, DType dtype) {
  Tensor out = empty(shape, dtype);
  dispatch(dtype,
           [&]<class T>(T) { std::fill_n(out.data<T>(), out.size(), static_cast<T>(value)); });
  return out;
}

const Shape& Tensor::shape() const { return impl->shape; }
const Strides& Tensor::strides() const { return impl->strides; }
DType Tensor::dtype() const { return impl->dtype; }
uint32_t Tensor::version() const { return impl->storage->version; }

bool Tensor::is_contiguous() const {
  int64_t step = 1;
  for (size_t d = shape().size(); d-- > 0;) {
    if (shape()[d] == 0) return true;
    if (shape()[d] == 1) continue;
    if (strides()[d] != step) return false;
    step *= shape()[d];
  }
  return true;
}

double Tensor::item() const {
  if (size() != 1) {
    throw std::invalid_argument("item: needs exactly one element, got shape " + to_string(shape()));
  }
  return dispatch(dtype(), [&]<class T>(T) { return static_cast<double>(*data<T>()); });
}

Tensor make_view(const Tensor& base, Shape shape, Strides strides, int64_t extra_offset) {
  auto impl = std::make_shared<TensorImpl>();
  impl->storage = base.impl->storage;
  impl->shape = std::move(shape);
  impl->strides = std::move(strides);
  impl->offset = base.impl->offset + extra_offset;
  impl->dtype = base.dtype();
  return Tensor(std::move(impl));
}

Tensor Tensor::detach() const { return make_view(*this, shape(), strides()); }

Tensor Tensor::clone() const {
  Tensor out = empty(shape(), dtype());
  dispatch(dtype(), [&]<class T>(T) {
    const T* src = data<T>();
    T* dst = out.data<T>();
    if (is_contiguous()) {
      if (size() > 0) std::memcpy(dst, src, static_cast<size_t>(size()) * sizeof(T));
      return;
    }
    for_each_row<2>(shape(), {out.strides(), strides()}, [&](int64_t n, auto at, auto step) {
      for (int64_t i = 0; i < n; ++i) dst[at[0] + i * step[0]] = src[at[1] + i * step[1]];
    });
  });
  return out;
}

Tensor Tensor::contiguous() const { return is_contiguous() ? detach() : clone(); }

// ---- in-place changes -------------------------------------------------------

namespace {

template <class Fn>
void inplace(const Tensor& dst, const Tensor& src_in, const char* op, Fn&& fn) {
  if (grad_enabled() && (dst.requires_grad() || src_in.requires_grad())) {
    throw std::runtime_error(std::string(op) +
                             ": in-place changes are not recorded. Use no_grad(), or the "
                             "version of this operation that returns a new tensor");
  }
  if (dst.dtype() != src_in.dtype()) {
    throw std::invalid_argument(std::string(op) + ": data types " + name_of(dst.dtype()) + " and " +
                                name_of(src_in.dtype()) + " differ");
  }
  if (broadcast_shapes(dst.shape(), src_in.shape(), op) != dst.shape()) {
    throw std::invalid_argument(std::string(op) + ": shape " + to_string(src_in.shape()) +
                                " does not fit into " + to_string(dst.shape()));
  }
  for (size_t d = 0; d < dst.shape().size(); ++d) {
    if (dst.size() > 0 && dst.shape()[d] > 1 && dst.strides()[d] == 0) {
      throw std::invalid_argument(std::string(op) +
                                  ": the target is an expanded view, so several of its elements "
                                  "are the same memory. clone() it first");
    }
  }
  // Reading and writing the same memory in different orders would mix old and new values.
  const Tensor src = src_in.impl->storage == dst.impl->storage ? src_in.clone() : src_in;
  dispatch(dst.dtype(), [&]<class T>(T) {
    T* out = dst.data<T>();
    const T* in = src.data<T>();
    for_each_row<2>(dst.shape(),
                    {dst.strides(), broadcast_strides(src.shape(), src.strides(), dst.shape())},
                    [&](int64_t n, auto at, auto step) {
                      T* o = out + at[0];
                      const T* s = in + at[1];
                      if (step[0] == 1 && step[1] == 1) {
                        for (int64_t i = 0; i < n; ++i) o[i] = fn(o[i], s[i]);
                      } else {
                        for (int64_t i = 0; i < n; ++i) {
                          o[i * step[0]] = fn(o[i * step[0]], s[i * step[1]]);
                        }
                      }
                    });
  });
  ++dst.impl->storage->version;
}

}  // namespace

void Tensor::add_(const Tensor& other, double scale) const {
  inplace(*this, other, "add_",
          [scale]<class T>(T a, T b) { return a + static_cast<T>(scale) * b; });
}
void Tensor::mul_(const Tensor& other) const {
  inplace(*this, other, "mul_", []<class T>(T a, T b) { return a * b; });
}
void Tensor::copy_(const Tensor& other) const {
  inplace(*this, other, "copy_", []<class T>(T, T b) { return b; });
}

}  // namespace tt
