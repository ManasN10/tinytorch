// Operations that move or pick elements without changing their values.
#include <algorithm>
#include <cstring>

#include "kernels.h"
#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

namespace {

struct TransposeNode : Node {
  TransposeNode() : Node("transpose") {}
  std::vector<Tensor> backward(const Tensor& g) override { return {transpose(g, dim0, dim1)}; }
  int64_t dim0 = 0, dim1 = 0;
};

struct ExpandNode : Node {
  ExpandNode() : Node("expand") {}
  std::vector<Tensor> backward(const Tensor& g) override { return {unbroadcast(g, in_shape)}; }
  Shape in_shape;
};

struct SliceNode : Node {
  SliceNode() : Node("slice") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    const Tensor full = Tensor::full(in_shape, 0, g.dtype());
    slice(full, dim, start, stop, step).copy_(g);
    return {full};
  }
  Shape in_shape;
  int64_t dim = 0, start = 0, stop = 0, step = 1;
};

struct ReshapeNode : Node {
  ReshapeNode() : Node("reshape") {}
  std::vector<Tensor> backward(const Tensor& g) override { return {reshape(g, in_shape)}; }
  Shape in_shape;
};

struct EmbeddingNode : Node {
  EmbeddingNode() : Node("embedding") {}
  std::vector<Tensor> backward(const Tensor& g_in) override {
    const Tensor g = g_in.contiguous();
    const Tensor out = Tensor::full(weight_shape, 0, g.dtype());
    const int64_t width = weight_shape[1];
    dispatch(g.dtype(), [&]<class T>(T) {
      const T* src = g.data<T>();
      for (int64_t row : rows) {  // a row picked twice collects both gradients
        T* dst = out.data<T>() + row * width;
        for (int64_t j = 0; j < width; ++j) dst[j] += src[j];
        src += width;
      }
    });
    return {out};
  }
  Shape weight_shape;
  std::vector<int64_t> rows;
};

}  // namespace

Tensor transpose(const Tensor& a, int64_t dim0, int64_t dim1) {
  auto node = std::make_shared<TransposeNode>();
  dim0 = normalize_dim(dim0, a.dim(), node->name);
  dim1 = normalize_dim(dim1, a.dim(), node->name);
  Shape shape = a.shape();
  Strides strides = a.strides();
  std::swap(shape[static_cast<size_t>(dim0)], shape[static_cast<size_t>(dim1)]);
  std::swap(strides[static_cast<size_t>(dim0)], strides[static_cast<size_t>(dim1)]);
  return record(make_view(a, shape, strides), {&a}, node, [&](TransposeNode& n) {
    n.dim0 = dim0;
    n.dim1 = dim1;
  });
}

Tensor expand(const Tensor& a, const Shape& shape) {
  auto node = std::make_shared<ExpandNode>();
  bool fits = a.shape().size() <= shape.size();
  for (size_t i = 1; fits && i <= a.shape().size(); ++i) {
    const int64_t from = a.shape()[a.shape().size() - i];
    fits = from == 1 || from == shape[shape.size() - i];
  }
  if (!fits) {
    throw std::invalid_argument("expand: shape " + to_string(a.shape()) + " does not expand to " +
                                to_string(shape));
  }
  return record(make_view(a, shape, broadcast_strides(a.shape(), a.strides(), shape)), {&a}, node,
                [&](ExpandNode& n) { n.in_shape = a.shape(); });
}

Tensor slice(const Tensor& a, int64_t dim, int64_t start, int64_t stop, int64_t step) {
  auto node = std::make_shared<SliceNode>();
  dim = normalize_dim(dim, a.dim(), node->name);
  if (step < 1) throw std::invalid_argument("slice: the step must be at least 1");
  // Python rules: negative positions count from the end, and out of range is clipped.
  const int64_t n = a.shape()[static_cast<size_t>(dim)];
  start = std::clamp<int64_t>(start < 0 ? start + n : start, 0, n);
  stop = std::clamp<int64_t>(stop < 0 ? stop + n : stop, start, n);
  Shape shape = a.shape();
  Strides strides = a.strides();
  const int64_t offset = start < stop ? start * strides[static_cast<size_t>(dim)] : 0;
  shape[static_cast<size_t>(dim)] = (stop - start + step - 1) / step;
  strides[static_cast<size_t>(dim)] *= step;
  return record(make_view(a, shape, strides, offset), {&a}, node, [&](SliceNode& s) {
    s.in_shape = a.shape();
    s.dim = dim;
    s.start = start;
    s.stop = stop;
    s.step = step;
  });
}

Tensor reshape(const Tensor& a, const Shape& shape_in) {
  auto node = std::make_shared<ReshapeNode>();
  // One dimension may be -1, meaning "whatever is left".
  Shape shape = shape_in;
  int64_t known = 1, unknown = -1;
  for (size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] != -1) {
      known *= shape[d];
    } else if (unknown == -1) {
      unknown = static_cast<int64_t>(d);
    } else {
      throw std::invalid_argument("reshape: only one dimension can be -1");
    }
  }
  if (unknown >= 0 && known > 0) shape[static_cast<size_t>(unknown)] = a.size() / known;
  if ((unknown >= 0 && known <= 0) || numel(shape) != a.size()) {
    throw std::invalid_argument("reshape: shape " + to_string(a.shape()) + " does not fit into " +
                                to_string(shape_in));
  }
  const auto strides = view_strides(a.shape(), a.strides(), shape);
  Tensor out = strides ? make_view(a, shape, *strides)
                       : make_view(a.clone(), shape, contiguous_strides(shape));
  return record(out, {&a}, node, [&](ReshapeNode& n) { n.in_shape = a.shape(); });
}

Tensor embedding(const Tensor& weight_in, const Index& rows) {
  auto node = std::make_shared<EmbeddingNode>();
  if (weight_in.dim() != 2) {
    throw std::invalid_argument("embedding: needs a weight with 2 dimensions, got " +
                                to_string(weight_in.shape()));
  }
  const int64_t count = weight_in.shape()[0], width = weight_in.shape()[1];
  for (int64_t row : rows.values) {
    if (row < 0 || row >= count) {
      throw std::invalid_argument("embedding: row " + std::to_string(row) +
                                  " is out of range for a weight of shape " +
                                  to_string(weight_in.shape()));
    }
  }
  const Tensor weight = weight_in.contiguous();
  Shape shape = rows.shape;
  shape.push_back(width);
  Tensor out = Tensor::empty(shape, weight.dtype());
  dispatch(weight.dtype(), [&]<class T>(T) {
    T* dst = out.data<T>();
    for (int64_t row : rows.values) dst = std::copy_n(weight.data<T>() + row * width, width, dst);
  });
  return record(out, {&weight_in}, node, [&](EmbeddingNode& n) {
    n.weight_shape = weight.shape();
    n.rows = rows.values;
  });
}

}  // namespace tt
