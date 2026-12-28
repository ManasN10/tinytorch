// The graph. Every recorded operation is a Node that knows how to turn the
// gradient of its output into gradients of its inputs.
#pragma once
#include <memory>
#include <vector>

#include "tt/tensor.h"

namespace tt {

// A tensor kept for backward. It remembers the storage version it saw, so a later
// in-place change is an error instead of a silently wrong gradient. It never links
// to the graph, so a node that saves its own output does not keep itself alive.
class SavedTensor {
 public:
  explicit SavedTensor(const Tensor& t) : tensor_(t.detach()), version_(t.version()) {}
  const Tensor& get(const char* op) const;

 private:
  Tensor tensor_;
  uint32_t version_;
};

struct Node {
  explicit Node(const char* op) : name(op) {}
  virtual ~Node();
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;

  // One gradient per parent. An undefined tensor means "nothing for this one".
  virtual std::vector<Tensor> backward(const Tensor& grad_out) = 0;

  void save(const Tensor& t) { saved.emplace_back(t); }
  const Tensor& get(size_t i) const { return saved[i].get(name); }
  bool needs(size_t i) const { return parents[i] != nullptr; }
  void release();  // drop saved tensors and parents once backward has run

  const char* name;
  std::vector<std::shared_ptr<Node>> parents;  // null where no gradient is needed
  std::vector<SavedTensor> saved;
  bool released = false;
};

bool grad_enabled();
void set_grad_enabled(bool on);
struct NoGrad {  // turns recording off until the end of the scope
  NoGrad() : previous(grad_enabled()) { set_grad_enabled(false); }
  ~NoGrad() { set_grad_enabled(previous); }
  NoGrad(const NoGrad&) = delete;
  NoGrad& operator=(const NoGrad&) = delete;
  bool previous;
};

// Anomaly mode: the first operation to produce a NaN throws and says its name.
void set_anomaly_mode(bool on);
bool anomaly_mode();

// The node that gradients for `t` flow into, or null if it needs none.
std::shared_ptr<Node> grad_edge(const Tensor& t);

bool should_record(std::initializer_list<const Tensor*> inputs);

void check_nan(const Tensor& t, const char* op, const char* phase);

// Every operation ends here. If any input needs a gradient, `out` is linked to a
// new node, and `setup` lets the operation save what its backward will read.
template <class N, class Setup>
Tensor record(Tensor out, std::initializer_list<const Tensor*> inputs, std::shared_ptr<N> node,
              Setup&& setup) {
  if (anomaly_mode()) check_nan(out, node->name, "forward");
  if (!should_record(inputs)) return out;
  for (const Tensor* t : inputs) node->parents.push_back(grad_edge(*t));
  setup(*node);
  out.impl->grad_fn = std::move(node);
  return out;
}

void run_backward(const Tensor& root, const Tensor& grad, bool retain_graph);

}  // namespace tt
