#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "tt/node.h"
#include "tt/ops.h"

namespace tt {

namespace {
thread_local bool grad_on = true;
bool anomaly_on = false;

// Writes into a leaf's `grad`. The pointer back to the leaf is weak: the leaf owns
// this node, so a strong one would be a cycle and neither would ever be freed.
struct AccumulateGrad : Node {
  explicit AccumulateGrad(const std::shared_ptr<TensorImpl>& leaf)
      : Node("AccumulateGrad"), leaf(leaf) {}

  std::vector<Tensor> backward(const Tensor& grad) override {
    if (auto target = leaf.lock()) {
      if (target->grad.defined()) {
        target->grad.add_(grad);
      } else {
        target->grad = grad.clone();  // the same gradient may also be on its way elsewhere
      }
    }
    return {};
  }

  std::weak_ptr<TensorImpl> leaf;
};
}  // namespace

bool grad_enabled() { return grad_on; }
GradMode::GradMode(bool on) : previous(grad_on) { grad_on = on; }
GradMode::~GradMode() { grad_on = previous; }

void set_anomaly_mode(bool on) { anomaly_on = on; }
bool anomaly_mode() { return anomaly_on; }

void check_nan(const Tensor& t, const char* op, const char* phase) {
  const bool found = dispatch(t.dtype(), [&]<class T>(T) {
    const Tensor flat = t.contiguous();
    const T* p = flat.data<T>();
    for (int64_t i = 0; i < flat.size(); ++i) {
      if (std::isnan(p[i])) return true;
    }
    return false;
  });
  if (found) throw std::runtime_error(std::string(op) + ": first NaN, in the " + phase + " pass");
}

const Tensor& SavedTensor::get(const char* op) const {
  if (tensor_.version() != version_) {
    throw std::runtime_error(std::string(op) +
                             ": a tensor needed for backward was changed in place (version " +
                             std::to_string(tensor_.version()) + ", expected " +
                             std::to_string(version_) + ")");
  }
  return tensor_;
}

void Node::release() {
  saved.clear();
  parents.clear();
  released = true;
}

// Letting shared_ptr free a long chain would recurse once per operation and
// overflow the stack, so the chain is taken apart with a list instead.
Node::~Node() {
  std::vector<std::shared_ptr<Node>> pending = std::move(parents);
  while (!pending.empty()) {
    std::shared_ptr<Node> node = std::move(pending.back());
    pending.pop_back();
    if (node && node.use_count() == 1) {
      for (auto& parent : node->parents) pending.push_back(std::move(parent));
      node->parents.clear();
    }
  }
}

bool should_record(std::initializer_list<const Tensor*> inputs) {
  if (!grad_on) return false;
  for (const Tensor* t : inputs) {
    if (t->requires_grad()) return true;
  }
  return false;
}

std::shared_ptr<Node> grad_edge(const Tensor& t) {
  if (t.impl->grad_fn) return t.impl->grad_fn;
  if (!t.impl->requires_grad) return nullptr;
  if (!t.impl->accumulate) t.impl->accumulate = std::make_shared<AccumulateGrad>(t.impl);
  return t.impl->accumulate;
}

void run_backward(const Tensor& root, const Tensor& seed, bool retain_graph) {
  std::shared_ptr<Node> start = grad_edge(root);
  if (!start) throw std::runtime_error("backward: this tensor does not require a gradient");
  if (!seed.defined() && root.size() != 1) {
    throw std::invalid_argument("backward: only a one-element tensor has a default gradient, got " +
                                to_string(root.shape()));
  }
  if (seed.defined() && (seed.shape() != root.shape() || seed.dtype() != root.dtype())) {
    throw std::invalid_argument("backward: gradient of shape " + to_string(seed.shape()) + " and " +
                                name_of(seed.dtype()) + " does not match a tensor of shape " +
                                to_string(root.shape()) + " and " + name_of(root.dtype()));
  }
  NoGrad no_grad;

  // Count how many gradients each node will receive.
  std::unordered_map<Node*, int> waiting;
  std::vector<Node*> stack{start.get()};
  waiting[start.get()] = 0;
  while (!stack.empty()) {
    Node* node = stack.back();
    stack.pop_back();
    if (node->released) {
      throw std::runtime_error(std::string(node->name) +
                               ": the graph was already freed. Pass retain_graph=True to the "
                               "first backward call to run a second one");
    }
    for (const auto& parent : node->parents) {
      if (parent && waiting[parent.get()]++ == 0) stack.push_back(parent.get());
    }
  }

  // Run each node once, and only after all of its gradients have been summed.
  std::unordered_map<Node*, Tensor> grads;
  grads[start.get()] = seed.defined() ? seed.detach() : Tensor::full(root.shape(), 1, root.dtype());
  std::vector<std::shared_ptr<Node>> ready{start};
  while (!ready.empty()) {
    std::shared_ptr<Node> node = std::move(ready.back());
    ready.pop_back();
    const Tensor grad = std::move(grads[node.get()]);
    grads.erase(node.get());

    const std::vector<Tensor> parts = grad.defined() ? node->backward(grad) : std::vector<Tensor>{};
    for (size_t i = 0; i < node->parents.size(); ++i) {
      const std::shared_ptr<Node>& parent = node->parents[i];
      if (!parent) continue;
      if (i < parts.size() && parts[i].defined()) {
        if (anomaly_on) check_nan(parts[i], node->name, "backward");
        Tensor& sum = grads[parent.get()];
        sum = sum.defined() ? add(sum, parts[i]) : parts[i];
      }
      if (--waiting[parent.get()] == 0) ready.push_back(parent);
    }
    // AccumulateGrad belongs to its leaf and is used again in the next graph.
    if (!retain_graph && !node->parents.empty()) node->release();
  }
}

// ---- the part of Tensor that touches the graph ------------------------------

bool Tensor::requires_grad() const { return impl->requires_grad || impl->grad_fn != nullptr; }
bool Tensor::is_leaf() const { return impl->grad_fn == nullptr; }

Tensor& Tensor::set_requires_grad(bool on) {
  if (!is_leaf()) {
    throw std::runtime_error("requires_grad can only be changed on a leaf. Use detach() first");
  }
  impl->requires_grad = on;
  return *this;
}

Tensor Tensor::grad() const { return impl->grad; }
void Tensor::set_grad(const Tensor& grad) {
  if (grad.defined() && (grad.shape() != shape() || grad.dtype() != dtype())) {
    throw std::invalid_argument("grad: shape " + to_string(grad.shape()) +
                                " does not match the tensor's " + to_string(shape()));
  }
  impl->grad = grad;
}

void Tensor::backward(const Tensor& grad, bool retain_graph) const {
  run_backward(*this, grad, retain_graph);
}

}  // namespace tt
