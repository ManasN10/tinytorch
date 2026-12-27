// Reductions: many elements in, one out.
#include <algorithm>
#include <cmath>
#include <limits>

#include "kernels.h"
#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

namespace {

// The input's shape with every reduced dimension set to 1.
Shape kept_shape(const Shape& shape, const Dims& dims, const char* op) {
  if (dims.empty()) return Shape(shape.size(), 1);
  Shape kept = shape;
  std::vector<bool> seen(shape.size(), false);
  for (int64_t dim : dims) {
    const auto d = static_cast<size_t>(normalize_dim(dim, static_cast<int64_t>(shape.size()), op));
    if (seen[d]) throw std::invalid_argument(std::string(op) + ": a dimension is listed twice");
    seen[d] = true;
    kept[d] = 1;
  }
  return kept;
}

// The same without those dimensions.
Shape dropped_shape(const Shape& shape, const Dims& dims) {
  if (dims.empty()) return {};
  std::vector<bool> drop(shape.size(), false);
  const auto ndim = static_cast<int64_t>(shape.size());
  for (int64_t dim : dims) drop[static_cast<size_t>(dim < 0 ? dim + ndim : dim)] = true;
  Shape out;
  for (size_t d = 0; d < shape.size(); ++d) {
    if (!drop[d]) out.push_back(shape[d]);
  }
  return out;
}

Tensor with_shape(const Tensor& t, const Shape& shape) {  // t is contiguous
  return make_view(t, shape, contiguous_strides(shape));
}

Tensor repeat_to(const Tensor& t, const Shape& shape) {
  return make_view(t, shape, broadcast_strides(t.shape(), t.strides(), shape));
}

struct SumNode : Node {
  SumNode() : Node("sum") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {repeat_to(with_shape(g.contiguous(), kept), in_shape)};
  }
  Shape in_shape, kept;
};

struct MeanNode : Node {
  MeanNode() : Node("mean") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    const Tensor share = map(g, [n = count]<class T>(T x) { return x / static_cast<T>(n); });
    return {repeat_to(with_shape(share, kept), in_shape)};
  }
  Shape in_shape, kept;
  int64_t count = 1;
};

// Saves the input and the output. Elements tied for the maximum share the gradient equally.
struct AmaxNode : Node {
  AmaxNode() : Node("amax") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    const Tensor best = with_shape(get(1), kept);
    const Tensor hit = map2(get(0), best, name, []<class T>(T x, T m) { return T(x == m); });
    const Tensor ties = unbroadcast(hit, kept);
    const Tensor share =
        map2(with_shape(g.contiguous(), kept), ties, name, [](auto x, auto n) { return x / n; });
    return {map2(hit, share, name, [](auto h, auto s) { return h * s; })};
  }
  Shape kept;
};

}  // namespace

Tensor sum(const Tensor& a, const Dims& dims, bool keepdim) {
  auto node = std::make_shared<SumNode>();
  const Shape kept = kept_shape(a.shape(), dims, node->name);
  Tensor out = unbroadcast(a, kept).contiguous();
  if (out.impl->storage == a.impl->storage) out = out.clone();  // nothing was reduced
  if (!keepdim) out = with_shape(out, dropped_shape(a.shape(), dims));
  return record(out, {&a}, node, [&](SumNode& n) {
    n.in_shape = a.shape();
    n.kept = kept;
  });
}

Tensor mean(const Tensor& a, const Dims& dims, bool keepdim) {
  auto node = std::make_shared<MeanNode>();
  const Shape kept = kept_shape(a.shape(), dims, node->name);
  int64_t count = 1;
  for (size_t d = 0; d < kept.size(); ++d) count *= kept[d] == 1 ? a.shape()[d] : 1;
  Tensor out =
      map(unbroadcast(a, kept), [count]<class T>(T x) { return x / static_cast<T>(count); });
  if (!keepdim) out = with_shape(out, dropped_shape(a.shape(), dims));
  return record(out, {&a}, node, [&](MeanNode& n) {
    n.in_shape = a.shape();
    n.kept = kept;
    n.count = count;
  });
}

Tensor amax(const Tensor& a, const Dims& dims, bool keepdim) {
  auto node = std::make_shared<AmaxNode>();
  const Shape kept = kept_shape(a.shape(), dims, node->name);
  if (a.size() == 0 && numel(kept) != 0) {
    throw std::invalid_argument("amax: no maximum of an empty tensor, shape " +
                                to_string(a.shape()));
  }
  Tensor out = Tensor::full(kept, -std::numeric_limits<double>::infinity(), a.dtype());
  dispatch(a.dtype(), [&]<class T>(T) {
    T* dst = out.data<T>();
    const T* src = a.data<T>();
    for_each_row<2>(a.shape(), {broadcast_strides(kept, out.strides(), a.shape()), a.strides()},
                    [&](int64_t n, auto at, auto step) {
                      for (int64_t i = 0; i < n; ++i) {
                        T& best = dst[at[0] + i * step[0]];
                        const T x = src[at[1] + i * step[1]];
                        if (x > best || std::isnan(x)) best = x;  // a NaN wins and stays
                      }
                    });
  });
  if (!keepdim) out = with_shape(out, dropped_shape(a.shape(), dims));
  return record(out, {&a}, node, [&](AmaxNode& n) {
    n.kept = kept;
    n.save(a);
    n.save(out);
  });
}

}  // namespace tt
