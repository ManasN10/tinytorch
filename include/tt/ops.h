// Every operation. Each returns a new tensor (or a view, where noted) and records
// itself in the graph when an input needs a gradient.
#pragma once
#include <vector>

#include "tt/tensor.h"

namespace tt {

using Dims = std::vector<int64_t>;

// Integers that pick rows or classes. They never need gradients, so they are not Tensors.
struct Index {
  std::vector<int64_t> values;
  Shape shape;
};

// Element-wise, two tensors, with broadcasting (ops_binary.cpp)
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);

// Element-wise, one tensor (ops_unary.cpp)
Tensor neg(const Tensor& a);
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
Tensor sqrt(const Tensor& a);
Tensor tanh(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor relu(const Tensor& a);
Tensor pow(const Tensor& a, double exponent);

// Reductions over `dims`, or over everything if `dims` is empty (ops_reduce.cpp)
Tensor sum(const Tensor& a, const Dims& dims = {}, bool keepdim = false);
Tensor mean(const Tensor& a, const Dims& dims = {}, bool keepdim = false);
Tensor amax(const Tensor& a, const Dims& dims = {}, bool keepdim = false);

// Shape changes and lookups (ops_index.cpp). The first four return views;
// reshape copies when no strides can describe the result.
Tensor transpose(const Tensor& a, int64_t dim0, int64_t dim1);
Tensor expand(const Tensor& a, const Shape& shape);
Tensor slice(const Tensor& a, int64_t dim, int64_t start, int64_t stop, int64_t step);
Tensor reshape(const Tensor& a, const Shape& shape);
Tensor embedding(const Tensor& weight, const Index& rows);

// Matrix product of the last two dimensions; the others broadcast (ops_matmul.cpp)
Tensor matmul(const Tensor& a, const Tensor& b);

// Losses (ops_loss.cpp)
Tensor softmax(const Tensor& a, int64_t dim);
Tensor log_softmax(const Tensor& a, int64_t dim);
Tensor cross_entropy(const Tensor& logits, const Index& targets);  // mean over the batch

}  // namespace tt
