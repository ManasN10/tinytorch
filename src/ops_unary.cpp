// Element-wise operations on one tensor.
#include <cmath>

#include "kernels.h"
#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

namespace {

// Each node saves either its input or its output, whichever its derivative reads.
struct NegNode : Node {
  NegNode() : Node("neg") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map(g, [](auto x) { return -x; })};
  }
};

struct ExpNode : Node {  // saves the output
  ExpNode() : Node("exp") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map2(g, get(0), name, [](auto x, auto y) { return x * y; })};
  }
};

struct LogNode : Node {  // saves the input
  LogNode() : Node("log") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map2(g, get(0), name, [](auto x, auto a) { return x / a; })};
  }
};

struct SqrtNode : Node {  // saves the output
  SqrtNode() : Node("sqrt") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map2(g, get(0), name, [](auto x, auto y) { return x / (2 * y); })};
  }
};

struct TanhNode : Node {  // saves the output
  TanhNode() : Node("tanh") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map2(g, get(0), name, [](auto x, auto y) { return x * (1 - y * y); })};
  }
};

struct SigmoidNode : Node {  // saves the output
  SigmoidNode() : Node("sigmoid") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map2(g, get(0), name, [](auto x, auto y) { return x * y * (1 - y); })};
  }
};

struct ReluNode : Node {  // saves the output: it is positive exactly where the input is
  ReluNode() : Node("relu") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {map2(g, get(0), name, [](auto x, auto y) { return y > 0 ? x : decltype(x){0}; })};
  }
};

struct PowNode : Node {  // saves the input
  explicit PowNode(double p) : Node("pow"), exponent(p) {}
  std::vector<Tensor> backward(const Tensor& g) override {
    if (exponent == 0) return {Tensor::full(g.shape(), 0, g.dtype())};
    return {map2(g, get(0), name, [p = exponent]<class T>(T x, T a) {
      return x * static_cast<T>(p) * std::pow(a, static_cast<T>(p - 1));
    })};
  }
  double exponent;
};

enum class Save { nothing, input, output };

template <class Fn>
Tensor unary(const Tensor& a, std::shared_ptr<Node> node, Save what, Fn&& fn) {
  Tensor out = map(a, fn);
  return record(out, {&a}, std::move(node), [&](Node& n) {
    if (what != Save::nothing) n.save(what == Save::input ? a : out);
  });
}

}  // namespace

Tensor neg(const Tensor& a) {
  return unary(a, std::make_shared<NegNode>(), Save::nothing, [](auto x) { return -x; });
}
Tensor exp(const Tensor& a) {
  return unary(a, std::make_shared<ExpNode>(), Save::output, [](auto x) { return std::exp(x); });
}
Tensor log(const Tensor& a) {
  return unary(a, std::make_shared<LogNode>(), Save::input, [](auto x) { return std::log(x); });
}
Tensor sqrt(const Tensor& a) {
  return unary(a, std::make_shared<SqrtNode>(), Save::output, [](auto x) { return std::sqrt(x); });
}
Tensor tanh(const Tensor& a) {
  return unary(a, std::make_shared<TanhNode>(), Save::output, [](auto x) { return std::tanh(x); });
}
Tensor sigmoid(const Tensor& a) {
  return unary(a, std::make_shared<SigmoidNode>(), Save::output,
               []<class T>(T x) { return T{1} / (T{1} + std::exp(-x)); });
}
Tensor relu(const Tensor& a) {
  // Written so that a NaN stays a NaN instead of turning into 0.
  return unary(a, std::make_shared<ReluNode>(), Save::output,
               []<class T>(T x) { return x <= 0 ? T{0} : x; });
}
Tensor pow(const Tensor& a, double exponent) {
  return unary(a, std::make_shared<PowNode>(exponent), Save::input,
               [exponent]<class T>(T x) { return std::pow(x, static_cast<T>(exponent)); });
}

}  // namespace tt
