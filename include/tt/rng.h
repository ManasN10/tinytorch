// Random numbers for initial weights. Written out so that one seed gives the same
// weights with every compiler; the standard library does not promise that.
#pragma once
#include <cmath>
#include <cstdint>
#include <numbers>

#include "tt/tensor.h"

namespace tt {

class Rng {  // SplitMix64
 public:
  explicit Rng(uint64_t seed) : state_(seed) {}

  uint64_t next() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }  // in [0, 1)
  double normal() {  // Box-Muller; 1 - u is never 0, so the log is safe
    const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
    return radius * std::cos(2.0 * std::numbers::pi * uniform());
  }

 private:
  uint64_t state_;
};

void manual_seed(uint64_t seed);
Tensor rand(const Shape& shape, DType dtype);   // uniform on [0, 1)
Tensor randn(const Shape& shape, DType dtype);  // mean 0, variance 1

}  // namespace tt
