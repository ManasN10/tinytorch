// Softmax and cross-entropy, computed so that large logits do not overflow.
#include <algorithm>
#include <cmath>

#include "kernels.h"
#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

namespace {

// Writes log(softmax(x)) for one row. Subtracting the largest value first keeps
// exp() in range, which is the log-sum-exp trick.
template <class T>
void log_softmax_row(const T* x, T* out, int64_t n) {
  if (n == 0) return;
  const T top = *std::max_element(x, x + n);
  T total = 0;
  for (int64_t j = 0; j < n; ++j) total += std::exp(x[j] - top);
  const T log_total = std::log(total);
  for (int64_t j = 0; j < n; ++j) out[j] = (x[j] - top) - log_total;
}

// Calls fn(row index, ...) for each row of the last dimension. All inputs contiguous.
template <class Fn>
void each_row(const Tensor& t, Fn&& fn) {
  const int64_t width = t.shape().back();
  if (t.size() == 0) return;
  for (int64_t start = 0; start < t.size(); start += width) fn(start, width);
}

struct SoftmaxNode : Node {  // saves the output p: dL/dx_j = p_j * (g_j - sum_k g_k p_k)
  SoftmaxNode() : Node("softmax") {}
  std::vector<Tensor> backward(const Tensor& g_in) override {
    const Tensor g = g_in.contiguous();
    const Tensor out = Tensor::empty(g.shape(), g.dtype());
    dispatch(g.dtype(), [&]<class T>(T) {
      each_row(g, [&](int64_t at, int64_t n) {
        const T* grad = g.data<T>() + at;
        const T* p = get(0).template data<T>() + at;
        T* dst = out.data<T>() + at;
        T dot = 0;
        for (int64_t j = 0; j < n; ++j) dot += grad[j] * p[j];
        for (int64_t j = 0; j < n; ++j) dst[j] = p[j] * (grad[j] - dot);
      });
    });
    return {out};
  }
};

struct LogSoftmaxNode : Node {  // saves the output: dL/dx_j = g_j - p_j * sum_k g_k
  LogSoftmaxNode() : Node("log_softmax") {}
  std::vector<Tensor> backward(const Tensor& g_in) override {
    const Tensor g = g_in.contiguous();
    const Tensor out = Tensor::empty(g.shape(), g.dtype());
    dispatch(g.dtype(), [&]<class T>(T) {
      each_row(g, [&](int64_t at, int64_t n) {
        const T* grad = g.data<T>() + at;
        const T* log_p = get(0).template data<T>() + at;
        T* dst = out.data<T>() + at;
        T total = 0;
        for (int64_t j = 0; j < n; ++j) total += grad[j];
        for (int64_t j = 0; j < n; ++j) dst[j] = grad[j] - std::exp(log_p[j]) * total;
      });
    });
    return {out};
  }
};

struct CrossEntropyNode : Node {  // saves log(p): dL/dx = (p - one_hot(target)) / batch
  CrossEntropyNode() : Node("cross_entropy") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    const Tensor& log_p = get(0);
    const Tensor out = Tensor::empty(log_p.shape(), log_p.dtype());
    dispatch(g.dtype(), [&]<class T>(T) {
      const T scale = static_cast<T>(g.item()) / static_cast<T>(targets.size());
      each_row(log_p, [&](int64_t at, int64_t n) {
        const T* src = log_p.data<T>() + at;
        T* dst = out.data<T>() + at;
        for (int64_t j = 0; j < n; ++j) dst[j] = std::exp(src[j]) * scale;
        dst[targets[static_cast<size_t>(at / n)]] -= scale;
      });
    });
    return {out};
  }
  std::vector<int64_t> targets;
};

template <class N>
Tensor softmax_last(const Tensor& a_in, bool take_exp) {
  const Tensor a = a_in.contiguous();
  Tensor out = Tensor::empty(a.shape(), a.dtype());
  dispatch(a.dtype(), [&]<class T>(T) {
    each_row(a, [&](int64_t at, int64_t n) {
      T* dst = out.data<T>() + at;
      log_softmax_row(a.data<T>() + at, dst, n);
      if (take_exp) {
        for (int64_t j = 0; j < n; ++j) dst[j] = std::exp(dst[j]);
      }
    });
  });
  return record(out, {&a_in}, std::make_shared<N>(), [&](N& n) { n.save(out); });
}

// The kernels work on the last dimension, so any other is swapped there and back.
template <class N>
Tensor softmax_any(const Tensor& a, int64_t dim, const char* op, bool take_exp) {
  dim = normalize_dim(dim, a.dim(), op);
  if (dim == a.dim() - 1) return softmax_last<N>(a, take_exp);
  return transpose(softmax_last<N>(transpose(a, dim, -1), take_exp), dim, -1);
}

}  // namespace

Tensor softmax(const Tensor& a, int64_t dim) {
  return softmax_any<SoftmaxNode>(a, dim, "softmax", true);
}
Tensor log_softmax(const Tensor& a, int64_t dim) {
  return softmax_any<LogSoftmaxNode>(a, dim, "log_softmax", false);
}

Tensor cross_entropy(const Tensor& logits, const Index& targets) {
  auto node = std::make_shared<CrossEntropyNode>();
  if (logits.dim() != 2 || targets.shape != Shape{logits.shape()[0]} || targets.values.empty()) {
    throw std::invalid_argument(
        "cross_entropy: needs logits of shape (batch, classes) and one target per row, got " +
        to_string(logits.shape()) + " and " + to_string(targets.shape));
  }
  const int64_t classes = logits.shape()[1];
  for (int64_t t : targets.values) {
    if (t < 0 || t >= classes) {
      throw std::invalid_argument("cross_entropy: target " + std::to_string(t) +
                                  " is out of range for " + std::to_string(classes) + " classes");
    }
  }
  const Tensor x = logits.contiguous();
  const Tensor log_p = Tensor::empty(x.shape(), x.dtype());
  Tensor out = Tensor::empty({}, x.dtype());
  dispatch(x.dtype(), [&]<class T>(T) {
    T total = 0;
    each_row(x, [&](int64_t at, int64_t n) {
      log_softmax_row(x.data<T>() + at, log_p.data<T>() + at, n);
      total -= log_p.data<T>()[at + targets.values[static_cast<size_t>(at / n)]];
    });
    *out.data<T>() = total / static_cast<T>(targets.values.size());
  });
  return record(out, {&logits}, node, [&](CrossEntropyNode& n) {
    n.targets = targets.values;
    n.save(log_p);
  });
}

}  // namespace tt
