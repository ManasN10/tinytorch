// Python bindings. Thin on purpose: conversions here, behavior in the C++ core.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstring>
#include <optional>

#include "tt/matmul.h"
#include "tt/node.h"
#include "tt/ops.h"
#include "tt/rng.h"

namespace nb = nanobind;
using namespace nb::literals;
using tt::DType;
using tt::Tensor;

namespace {

Tensor from_numpy(const nb::ndarray<nb::numpy, nb::ro, nb::c_contig, nb::device::cpu>& array,
                  bool requires_grad) {
  DType dtype;
  if (array.dtype() == nb::dtype<float>()) {
    dtype = DType::f32;
  } else if (array.dtype() == nb::dtype<double>()) {
    dtype = DType::f64;
  } else {
    throw nb::type_error("only float32 and float64 arrays can become a Tensor");
  }
  tt::Shape shape;
  for (size_t d = 0; d < array.ndim(); ++d) shape.push_back(static_cast<int64_t>(array.shape(d)));
  Tensor out = Tensor::empty(shape, dtype);
  if (array.nbytes() > 0) std::memcpy(out.impl->storage->data.get(), array.data(), array.nbytes());
  out.set_requires_grad(requires_grad);
  return out;
}

// Always a copy: a shared array could be changed from Python without the
// version counter noticing.
nb::object to_numpy(const Tensor& t) {
  const Tensor flat = t.clone();
  std::vector<size_t> shape(flat.shape().begin(), flat.shape().end());
  return tt::dispatch(flat.dtype(), [&]<class T>(T) {
    auto* keep = new Tensor(flat);
    nb::capsule owner(keep, [](void* p) noexcept { delete static_cast<Tensor*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, T>(flat.data<T>(), shape.size(), shape.data(), owner));
  });
}

// A plain number takes the data type of the tensor it meets.
Tensor scalar_like(double value, const Tensor& t) { return Tensor::full({}, value, t.dtype()); }

using IndexArray = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
tt::Index to_index(const IndexArray& array) {
  tt::Index index;
  for (size_t d = 0; d < array.ndim(); ++d) {
    index.shape.push_back(static_cast<int64_t>(array.shape(d)));
  }
  index.values.assign(array.data(), array.data() + array.size());
  return index;
}

// t[key] for integers, slices, `...` and tuples of them. Always a view.
Tensor get_item(Tensor t, const nb::object& key) {
  const nb::tuple keys =
      nb::isinstance<nb::tuple>(key) ? nb::cast<nb::tuple>(key) : nb::make_tuple(key);
  const auto given = static_cast<int64_t>(keys.size());
  int64_t dim = 0;
  for (int64_t i = 0; i < given; ++i) {
    const nb::object k = keys[static_cast<size_t>(i)];
    if (k.is(nb::ellipsis())) {
      dim = t.dim() - (given - i - 1);
      continue;
    }
    if (dim < 0 || dim >= t.dim()) throw nb::index_error("too many positions for this tensor");
    const int64_t n = t.shape()[static_cast<size_t>(dim)];
    if (nb::isinstance<nb::slice>(k)) {
      const auto [start, stop, step, length] =
          nb::cast<nb::slice>(k).compute(static_cast<size_t>(n));
      t = tt::slice(t, dim++, start, std::max(start, stop), step);
      continue;
    }
    int64_t at = 0;
    if (!nb::try_cast<int64_t>(k, at)) {
      throw nb::type_error("a Tensor can be indexed with integers, slices and ...");
    }
    if (at < -n || at >= n) throw nb::index_error("position out of range");
    at = at < 0 ? at + n : at;
    t = tt::slice(t, dim, at, at + 1, 1);
    tt::Shape shape = t.shape();
    shape.erase(shape.begin() + dim);
    t = tt::reshape(t, shape);
  }
  return t;
}

// Accepts one dimension, several, or None for all of them.
tt::Dims to_dims(const nb::object& dim) {
  if (dim.is_none()) return {};
  if (int64_t one = 0; nb::try_cast<int64_t>(dim, one)) return {one};
  return nb::cast<tt::Dims>(dim);
}

using Reduction = Tensor (*)(const Tensor&, const tt::Dims&, bool);
template <Reduction fn>
Tensor reduce(const Tensor& t, const nb::object& dim, bool keepdim) {
  // An empty tuple would mean "all" in C++; NumPy reads it as "none".
  if (nb::isinstance<nb::tuple>(dim) && nb::len(dim) == 0) {
    throw nb::value_error("dim: an empty tuple is not supported, use None for all dimensions");
  }
  return fn(t, to_dims(dim), keepdim);
}

template <Tensor (*fn)(const Tensor&, const Tensor&)>
void def_binary(nb::class_<Tensor>& cls, const char* name, const char* reflected) {
  cls.def(name, [](const Tensor& a, const Tensor& b) { return fn(a, b); }, nb::is_operator());
  cls.def(
      name, [](const Tensor& a, double b) { return fn(a, scalar_like(b, a)); }, nb::is_operator());
  cls.def(
      reflected, [](const Tensor& a, double b) { return fn(scalar_like(b, a), a); },
      nb::is_operator());
}

}  // namespace

NB_MODULE(_core, m) {
  nb::enum_<DType>(m, "DType").value("float32", DType::f32).value("float64", DType::f64);

  nb::class_<Tensor> cls(m, "Tensor");
  cls.attr("__array_ufunc__") = nb::none();  // makes NumPy leave `array * tensor` to us
  cls.def_prop_ro("shape", [](const Tensor& t) { return nb::tuple(nb::cast(t.shape())); })
      .def_prop_ro("dtype", &Tensor::dtype)
      .def_prop_ro("is_leaf", &Tensor::is_leaf)
      .def_prop_rw("requires_grad", &Tensor::requires_grad,
                   [](Tensor& t, bool on) { t.set_requires_grad(on); })
      .def_prop_rw(
          "grad",
          [](const Tensor& t) -> std::optional<Tensor> {
            if (!t.grad().defined()) return std::nullopt;
            return t.grad();
          },
          [](Tensor& t, const Tensor* g) { t.set_grad(g ? *g : Tensor()); }, nb::arg().none())
      .def(
          "backward",
          [](const Tensor& t, const Tensor* gradient, bool retain_graph) {
            t.backward(gradient ? *gradient : Tensor(), retain_graph);
          },
          "gradient"_a = nb::none(), "retain_graph"_a = false)
      .def("item", &Tensor::item)
      .def("numpy", &to_numpy, nb::sig("def numpy(self) -> numpy.ndarray"))
      .def("detach", &Tensor::detach)
      .def("is_contiguous", &Tensor::is_contiguous)
      .def("shares_memory_with",
           [](const Tensor& a, const Tensor& b) { return a.impl->storage == b.impl->storage; })

      .def("exp", &tt::exp)
      .def("log", &tt::log)
      .def("sqrt", &tt::sqrt)
      .def("tanh", &tt::tanh)
      .def("sigmoid", &tt::sigmoid)
      .def("relu", &tt::relu)
      .def("softmax", &tt::softmax, "dim"_a)
      .def("log_softmax", &tt::log_softmax, "dim"_a)
      .def("__neg__", &tt::neg)
      .def("__pow__", &tt::pow)
      .def("__matmul__", &tt::matmul, nb::is_operator())

      .def("sum", &reduce<&tt::sum>, "dim"_a = nb::none(), "keepdim"_a = false)
      .def("mean", &reduce<&tt::mean>, "dim"_a = nb::none(), "keepdim"_a = false)
      .def("amax", &reduce<&tt::amax>, "dim"_a = nb::none(), "keepdim"_a = false)

      .def("transpose", &tt::transpose, "dim0"_a, "dim1"_a)
      .def(
          "reshape",
          [](const Tensor& t, const nb::args& sizes) {
            return tt::reshape(t, nb::cast<tt::Shape>(sizes));
          },
          nb::sig("def reshape(self, *sizes: int) -> Tensor"))
      .def(
          "expand",
          [](const Tensor& t, const nb::args& sizes) {
            return tt::expand(t, nb::cast<tt::Shape>(sizes));
          },
          nb::sig("def expand(self, *sizes: int) -> Tensor"))
      .def("__getitem__", &get_item)

      .def("add_", &Tensor::add_, "other"_a, "scale"_a = 1.0)
      .def("mul_", &Tensor::mul_, "other"_a)
      .def(
          "mul_", [](const Tensor& t, double value) { t.mul_(scalar_like(value, t)); }, "value"_a)
      .def("copy_", &Tensor::copy_, "other"_a)
      .def("zero_", [](const Tensor& t) { t.copy_(scalar_like(0, t)); });

  def_binary<&tt::add>(cls, "__add__", "__radd__");
  def_binary<&tt::sub>(cls, "__sub__", "__rsub__");
  def_binary<&tt::mul>(cls, "__mul__", "__rmul__");
  def_binary<&tt::div>(cls, "__truediv__", "__rtruediv__");

  m.def("from_numpy", &from_numpy, "array"_a, "requires_grad"_a = false);
  m.def(
      "full",
      [](const tt::Shape& shape, double value, DType dtype) {
        return Tensor::full(shape, value, dtype);
      },
      "shape"_a, "value"_a, "dtype"_a = DType::f32);
  m.def("rand", &tt::rand, "shape"_a, "dtype"_a = DType::f32);
  m.def("randn", &tt::randn, "shape"_a, "dtype"_a = DType::f32);
  m.def("manual_seed", &tt::manual_seed, "seed"_a);
  m.def("embedding", [](const Tensor& weight, const IndexArray& rows) {
    return tt::embedding(weight, to_index(rows));
  });
  m.def("cross_entropy", [](const Tensor& logits, const IndexArray& targets) {
    return tt::cross_entropy(logits, to_index(targets));
  });

  m.def("grad_enabled", &tt::grad_enabled);
  m.def("set_grad_enabled", &tt::set_grad_enabled, "on"_a);
  m.def("set_anomaly_mode", &tt::set_anomaly_mode, "on"_a);

  m.def(
      "set_matmul",
      [](const std::string& name) { tt::set_matmul_stage(tt::parse_matmul_stage(name)); },
      "stage"_a);
  m.def("get_matmul", [] { return tt::name_of(tt::matmul_stage()); });
  m.def("set_num_threads", &tt::set_num_threads, "count"_a);
  m.def("get_num_threads", &tt::num_threads);
}
