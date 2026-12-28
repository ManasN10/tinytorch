// The matrix product: checks, batching and gradient. The loops are in src/matmul/.
#include <cstdlib>

#include "kernels.h"
#include "matmul/stages.h"
#include "threads.h"
#include "tt/matmul.h"
#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

namespace {
constexpr const char* kStageNames[] = {"naive", "reordered", "blocked", "simd", "threaded"};

Matmul& current_stage() {
  static Matmul stage = [] {
    const char* text = std::getenv("TT_MATMUL");
    return text && *text ? parse_matmul_stage(text) : Matmul::threaded;
  }();
  return stage;
}

template <class T>
MatmulFn<T> function_for(Matmul stage) {
  switch (stage) {
    case Matmul::naive: return matmul_naive<T>;
    case Matmul::reordered: return matmul_reordered<T>;
    case Matmul::blocked: return matmul_blocked<T>;
    case Matmul::simd: return matmul_simd<T>;
    case Matmul::threaded: return matmul_threaded<T>;
  }
  throw std::logic_error("unknown matmul stage");
}

struct MatmulNode : Node {  // saves both inputs
  MatmulNode() : Node("matmul") {}
  std::vector<Tensor> backward(const Tensor& g) override {
    return {needs(0) ? unbroadcast(matmul(g, transpose(get(1), -1, -2)), a_shape) : Tensor(),
            needs(1) ? unbroadcast(matmul(transpose(get(0), -1, -2), g), b_shape) : Tensor()};
  }
  Shape a_shape, b_shape;
};
}  // namespace

Matmul matmul_stage() { return current_stage(); }
void set_matmul_stage(Matmul stage) { current_stage() = stage; }
const char* name_of(Matmul stage) { return kStageNames[static_cast<int>(stage)]; }
Matmul parse_matmul_stage(const std::string& name) {
  for (int i = 0; i < 5; ++i) {
    if (name == kStageNames[i]) return static_cast<Matmul>(i);
  }
  throw std::invalid_argument("unknown matmul stage '" + name +
                              "', expected naive, reordered, blocked, simd or threaded");
}

Tensor matmul(const Tensor& a, const Tensor& b) {
  auto node = std::make_shared<MatmulNode>();
  if (a.dim() < 2 || b.dim() < 2 || a.shape().back() != b.shape()[b.shape().size() - 2]) {
    throw std::invalid_argument("matmul: shapes " + to_string(a.shape()) + " and " +
                                to_string(b.shape()) + " do not fit");
  }
  if (a.dtype() != b.dtype()) {
    throw std::invalid_argument(std::string("matmul: data types ") + name_of(a.dtype()) + " and " +
                                name_of(b.dtype()) + " differ");
  }
  const int64_t m = a.shape()[a.shape().size() - 2], k = a.shape().back(), n = b.shape().back();
  Shape batch = broadcast_shapes(Shape(a.shape().begin(), a.shape().end() - 2),
                                 Shape(b.shape().begin(), b.shape().end() - 2), node->name);

  // A stack of matrices times one matrix is a single product with taller A. This also
  // keeps backward from building one gradient of B per matrix in the stack.
  if (a.dim() > 2 && b.dim() == 2) {
    Shape shape = a.shape();
    shape.back() = n;
    return reshape(matmul(reshape(a, {numel(batch) * m, k}), b), shape);
  }

  Shape shape = batch;
  shape.insert(shape.end(), {m, n});
  Tensor out = Tensor::full(shape, 0, a.dtype());

  // Where each matrix of the stack starts, after broadcasting the batch dimensions.
  auto batch_strides = [&](const Tensor& t) {
    return broadcast_strides(Shape(t.shape().begin(), t.shape().end() - 2),
                             Strides(t.strides().begin(), t.strides().end() - 2), batch);
  };
  std::vector<std::array<int64_t, 2>> starts;
  for_each_row<2>(batch, {batch_strides(a), batch_strides(b)},
                  [&](int64_t count, auto at, auto step) {
                    for (int64_t i = 0; i < count; ++i) {
                      starts.push_back({at[0] + i * step[0], at[1] + i * step[1]});
                    }
                  });

  dispatch(a.dtype(), [&]<class T>(T) {
    auto strides_of = [](const Tensor& t) {
      return std::pair{t.strides()[t.strides().size() - 2], t.strides().back()};
    };
    const auto [a_row, a_col] = strides_of(a);
    const auto [b_row, b_col] = strides_of(b);
    const MatmulFn<T> multiply = function_for<T>(matmul_stage());
    const auto one = [&, a_row = a_row, a_col = a_col, b_row = b_row, b_col = b_col](int64_t i) {
      const auto [a_at, b_at] = starts[static_cast<size_t>(i)];
      multiply(m, k, n, {a.data<T>() + a_at, a_row, a_col}, {b.data<T>() + b_at, b_row, b_col},
               out.data<T>() + i * m * n);
    };
    if (m * k * n == 0) return;
    const auto count = static_cast<int64_t>(starts.size());
    // Small matrices in a stack are shared out whole; large ones are split inside.
    if (matmul_stage() == Matmul::threaded && count >= num_threads() &&
        count * m * k * n >= 1'000'000) {
      parallel_for(count, one);
    } else {
      for (int64_t i = 0; i < count; ++i) one(i);
    }
  });
  return record(out, {&a, &b}, node, [&](MatmulNode& node) {
    node.a_shape = a.shape();
    node.b_shape = b.shape();
    node.save(a);
    node.save(b);
  });
}

}  // namespace tt
