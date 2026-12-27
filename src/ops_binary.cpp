// Element-wise operations on two tensors, with NumPy broadcasting.
#include "kernels.h"
#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

Tensor unbroadcast(const Tensor& grad, const Shape& shape) {
  if (grad.shape() == shape) return grad;
  Tensor out = Tensor::full(shape, 0, grad.dtype());
  // Walk grad while the output stands still (stride 0) along broadcast dimensions.
  const Strides to = broadcast_strides(shape, out.strides(), grad.shape());
  dispatch(grad.dtype(), [&]<class T>(T) {
    T* dst = out.data<T>();
    const T* src = grad.data<T>();
    for_each_row<2>(grad.shape(), {to, grad.strides()}, [&](int64_t n, auto at, auto step) {
      T* o = dst + at[0];
      const T* g = src + at[1];
      if (step[0] == 0) {
        T sum = 0;
        for (int64_t i = 0; i < n; ++i) sum += g[i * step[1]];
        *o += sum;
      } else {
        for (int64_t i = 0; i < n; ++i) o[i * step[0]] += g[i * step[1]];
      }
    });
  });
  return out;
}

namespace {
// What all four share: the input shapes that gradients must be brought back to.
struct BinaryNode : Node {
  using Node::Node;
  Shape a_shape, b_shape;
};

struct AddNode : BinaryNode {
  AddNode() : BinaryNode("add") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {needs(0) ? unbroadcast(g, a_shape) : Tensor(),
            needs(1) ? unbroadcast(g, b_shape) : Tensor()};
  }
};

struct SubNode : BinaryNode {
  SubNode() : BinaryNode("sub") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {needs(0) ? unbroadcast(g, a_shape) : Tensor(),
            needs(1) ? map(unbroadcast(g, b_shape), [](auto x) { return -x; }) : Tensor()};
  }
};

struct MulNode : BinaryNode {
  MulNode() : BinaryNode("mul") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    auto times = [](auto x, auto y) { return x * y; };
    return {needs(0) ? unbroadcast(map2(g, get(1), name, times), a_shape) : Tensor(),
            needs(1) ? unbroadcast(map2(g, get(0), name, times), b_shape) : Tensor()};
  }
};

struct DivNode : BinaryNode {
  DivNode() : BinaryNode("div") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    const Tensor ga = map2(g, get(1), name, [](auto x, auto y) { return x / y; });
    if (!needs(1)) return {unbroadcast(ga, a_shape)};
    // d(a/b)/db = -(a/b)/b, and ga already holds one of the divisions by b.
    const Tensor ratio = map2(get(0), get(1), name, [](auto x, auto y) { return x / y; });
    const Tensor gb = map2(ga, ratio, name, [](auto x, auto y) { return -x * y; });
    return {needs(0) ? unbroadcast(ga, a_shape) : Tensor(), unbroadcast(gb, b_shape)};
  }
};

template <class N, class Fn>
Tensor binary(const Tensor& a, const Tensor& b, bool save_inputs, Fn&& fn) {
  auto node = std::make_shared<N>();
  Tensor out = map2(a, b, node->name, fn);
  return record(std::move(out), {&a, &b}, node, [&](N& n) {
    n.a_shape = a.shape();
    n.b_shape = b.shape();
    if (save_inputs) {
      n.save(a);
      n.save(b);
    }
  });
}
}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
  return binary<AddNode>(a, b, false, [](auto x, auto y) { return x + y; });
}
Tensor sub(const Tensor& a, const Tensor& b) {
  return binary<SubNode>(a, b, false, [](auto x, auto y) { return x - y; });
}
Tensor mul(const Tensor& a, const Tensor& b) {
  return binary<MulNode>(a, b, true, [](auto x, auto y) { return x * y; });
}
Tensor div(const Tensor& a, const Tensor& b) {
  return binary<DivNode>(a, b, true, [](auto x, auto y) { return x / y; });
}

}  // namespace tt
