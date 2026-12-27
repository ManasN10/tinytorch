// Every operation. Each returns a new tensor (or a view, where noted) and records
// itself in the graph when an input needs a gradient.
#pragma once
#include <vector>

#include "tt/tensor.h"

namespace tt {

// Element-wise, with broadcasting (ops_binary.cpp)
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);

}  // namespace tt
