// Tests of the C++ core without Python. The sanitizer builds run these with leak checks on.
#include <gtest/gtest.h>

#include <atomic>
#include <cmath>

#include "../../src/threads.h"
#include "tt/matmul.h"
#include "tt/node.h"
#include "tt/ops.h"
#include "tt/rng.h"

using namespace tt;

namespace {
Tensor count_up(const Shape& shape) {
  Tensor t = Tensor::empty(shape, DType::f64);
  for (int64_t i = 0; i < t.size(); ++i) t.data<double>()[i] = static_cast<double>(i);
  return t;
}
std::vector<double> values(const Tensor& t) {
  const Tensor flat = t.contiguous();
  return {flat.data<double>(), flat.data<double>() + flat.size()};
}
}  // namespace

TEST(Shape, BroadcastFromTheRight) {
  EXPECT_EQ(broadcast_shapes({5, 1, 3}, {4, 1}, "op"), (Shape{5, 4, 3}));
  EXPECT_EQ(broadcast_shapes({}, {0, 2}, "op"), (Shape{0, 2}));
  EXPECT_THROW(broadcast_shapes({2}, {3}, "op"), std::invalid_argument);
}

TEST(Shape, ViewStrides) {
  // 2 x 3 x 4, contiguous: anything goes.
  EXPECT_EQ(view_strides({2, 3, 4}, {12, 4, 1}, {4, 6}), (Strides{6, 1}));
  // First two dimensions swapped: they cannot be merged, but each can be split.
  EXPECT_FALSE(view_strides({3, 2, 4}, {4, 12, 1}, {6, 4}));
  EXPECT_EQ(view_strides({3, 2, 4}, {4, 12, 1}, {3, 2, 2, 2}), (Strides{4, 12, 2, 1}));
}

TEST(Shape, ForEachRowMergesDimensions) {
  int rows = 0;
  int64_t length = 0;
  for_each_row<1>({2, 3, 4}, {Strides{12, 4, 1}}, [&](int64_t n, auto, auto) {
    ++rows;
    length = n;
  });
  EXPECT_EQ(rows, 1);
  EXPECT_EQ(length, 24);

  std::vector<int64_t> seen;
  for_each_row<1>({2, 3}, {Strides{1, 2}}, [&](int64_t n, auto at, auto step) {
    for (int64_t i = 0; i < n; ++i) seen.push_back(at[0] + i * step[0]);
  });
  EXPECT_EQ(seen, (std::vector<int64_t>{0, 2, 4, 1, 3, 5}));
}

TEST(Tensor, ViewsAndCopies) {
  const Tensor t = count_up({2, 3});
  EXPECT_EQ(values(transpose(t, 0, 1)), (std::vector<double>{0, 3, 1, 4, 2, 5}));
  EXPECT_EQ(values(slice(t, 1, 0, 3, 2)), (std::vector<double>{0, 2, 3, 5}));
  EXPECT_EQ(t.clone().impl->storage.use_count(), 1);
}

TEST(Autograd, ProductRule) {
  Tensor x = Tensor::full({}, 3, DType::f64);
  x.set_requires_grad(true);
  add(mul(x, x), x).backward();
  EXPECT_EQ(x.grad().item(), 7);
}

TEST(Autograd, GraphThatNeverRunsIsFreed) {
  std::weak_ptr<Storage> middle;
  std::weak_ptr<Node> node;
  {
    Tensor x = Tensor::full({4}, 1, DType::f64);
    x.set_requires_grad(true);
    const Tensor y = exp(mul(x, x));  // exp saves its own output: the easiest cycle to make
    middle = y.impl->storage;
    node = y.impl->grad_fn;
  }
  EXPECT_TRUE(middle.expired());
  EXPECT_TRUE(node.expired());
}

TEST(Autograd, GraphIsFreedAfterBackward) {
  Tensor x = Tensor::full({4}, 1, DType::f64);
  x.set_requires_grad(true);
  std::weak_ptr<Storage> middle;
  Tensor loss;
  {
    const Tensor y = exp(x);
    middle = y.impl->storage;
    loss = sum(mul(y, y));
  }
  EXPECT_FALSE(middle.expired());
  loss.backward();
  EXPECT_TRUE(middle.expired());
}

TEST(Autograd, LeafMayDieBeforeBackward) {
  Tensor loss;
  {
    Tensor x = Tensor::full({4}, 1, DType::f64);
    x.set_requires_grad(true);
    loss = sum(x);
  }
  loss.backward();
}

TEST(Matmul, StagesAgreeOnOddSizes) {
  const Tensor a = randn({253, 131}, DType::f32), b = randn({131, 77}, DType::f32);
  const Matmul before = matmul_stage();
  set_matmul_stage(Matmul::naive);
  const Tensor expected = matmul(a, b);
  for (Matmul stage : {Matmul::reordered, Matmul::blocked, Matmul::simd, Matmul::threaded}) {
    set_matmul_stage(stage);
    const Tensor got = matmul(a, b);
    for (int64_t i = 0; i < got.size(); ++i) {
      ASSERT_NEAR(got.data<float>()[i], expected.data<float>()[i], 1e-3) << name_of(stage);
    }
  }
  set_matmul_stage(before);
}

TEST(Threads, EveryIndexRunsOnce) {
  const int before = num_threads();
  for (int threads : {1, 2, 5}) {
    set_num_threads(threads);
    for (int round = 0; round < 200; ++round) {
      std::vector<std::atomic<int>> hits(37);
      parallel_for(37, [&](int64_t i) {
        parallel_for(2, [&](int64_t) { ++hits[static_cast<size_t>(i)]; });  // nested runs inline
      });
      for (const auto& h : hits) ASSERT_EQ(h, 2);
    }
  }
  set_num_threads(before);
}

TEST(Rng, KnownFirstValue) {
  EXPECT_EQ(Rng(0).next(), 0xE220A8397B1DCDAFull);  // published SplitMix64 output for seed 0
}
