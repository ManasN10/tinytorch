// Tensor: a cheap handle on a view of some Storage, plus its place in the graph.
#pragma once
#include <memory>
#include <stdexcept>
#include <vector>

#include "tt/shape.h"
#include "tt/storage.h"

namespace tt {

enum class DType { f32, f64 };
size_t size_of(DType dtype);
const char* name_of(DType dtype);

struct Node;
struct TensorImpl;

class Tensor {
 public:
  Tensor() = default;
  explicit Tensor(std::shared_ptr<TensorImpl> p) : impl(std::move(p)) {}

  static Tensor empty(const Shape& shape, DType dtype);  // memory is not initialized
  static Tensor full(const Shape& shape, double value, DType dtype);

  bool defined() const { return impl != nullptr; }
  const Shape& shape() const;
  const Strides& strides() const;
  int64_t dim() const { return static_cast<int64_t>(shape().size()); }
  int64_t size() const { return numel(shape()); }
  DType dtype() const;
  bool is_contiguous() const;
  uint32_t version() const;
  double item() const;  // the only value of a one-element tensor

  template <class T>
  T* data() const;  // first element of this view

  bool requires_grad() const;  // true for leaves that ask for it and for anything built on them
  bool is_leaf() const;
  Tensor& set_requires_grad(bool on);
  Tensor grad() const;
  void set_grad(const Tensor& grad);
  void backward(const Tensor& grad = {}, bool retain_graph = false) const;

  Tensor detach() const;      // same memory, no graph
  Tensor clone() const;       // new contiguous memory, no graph
  Tensor contiguous() const;  // detach() if already contiguous, else clone()

  // In place. These bump the storage version and are never recorded, so they are
  // refused while gradients are being tracked for either side.
  void add_(const Tensor& other, double scale = 1.0) const;
  void mul_(const Tensor& other) const;
  void copy_(const Tensor& other) const;

  std::shared_ptr<TensorImpl> impl;
};

struct TensorImpl {
  std::shared_ptr<Storage> storage;
  Shape shape;
  Strides strides;
  int64_t offset = 0;  // in elements
  DType dtype = DType::f32;

  bool requires_grad = false;           // set by the user, on leaves only
  Tensor grad;                          // leaves only
  std::shared_ptr<Node> grad_fn;        // the operation that made this tensor
  std::shared_ptr<Node> accumulate;     // leaves only: the node that writes `grad`
};

// A view of the same storage with another shape. No graph link.
Tensor make_view(const Tensor& base, Shape shape, Strides strides, int64_t extra_offset = 0);

template <class T>
T* Tensor::data() const {
  return reinterpret_cast<T*>(impl->storage->data.get()) + impl->offset;
}

// Calls fn with a float or a double, to turn a run-time dtype into a C++ type.
template <class Fn>
decltype(auto) dispatch(DType dtype, Fn&& fn) {
  if (dtype == DType::f32) return fn(float{});
  return fn(double{});
}

}  // namespace tt
