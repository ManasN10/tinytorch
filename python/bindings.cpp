// Python bindings. Thin on purpose: conversions here, behavior in the C++ core.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstring>

#include "tt/node.h"
#include "tt/ops.h"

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

}  // namespace

NB_MODULE(_core, m) {
  nb::enum_<DType>(m, "DType").value("float32", DType::f32).value("float64", DType::f64);

  nb::class_<Tensor>(m, "Tensor")
      .def_prop_ro("shape", [](const Tensor& t) { return nb::tuple(nb::cast(t.shape())); })
      .def_prop_ro("dtype", &Tensor::dtype)
      .def_prop_ro("is_leaf", &Tensor::is_leaf)
      .def_prop_rw("requires_grad", &Tensor::requires_grad,
                   [](Tensor& t, bool on) { t.set_requires_grad(on); })
      .def_prop_rw(
          "grad",
          [](const Tensor& t) -> nb::object {
            return t.grad().defined() ? nb::cast(t.grad()) : nb::none();
          },
          [](Tensor& t, const Tensor* g) { t.set_grad(g ? *g : Tensor()); }, nb::arg().none())
      .def("backward",
           [](const Tensor& t, const Tensor* gradient, bool retain_graph) {
             t.backward(gradient ? *gradient : Tensor(), retain_graph);
           },
           "gradient"_a = nb::none(), "retain_graph"_a = false)
      .def("item", &Tensor::item)
      .def("numpy", &to_numpy)
      .def("detach", &Tensor::detach);

  m.def("from_numpy", &from_numpy, "array"_a, "requires_grad"_a = false);
  m.def("add", &tt::add);
  m.def("mul", &tt::mul);
}
