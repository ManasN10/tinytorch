// Storage: one block of memory, shared by a tensor and every view of it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace tt {

struct Storage {
  explicit Storage(size_t n) : data(new std::byte[n]), bytes(n) {}

  std::unique_ptr<std::byte[]> data;  // uninitialized until something writes to it
  size_t bytes;
  uint32_t version = 0;  // goes up on every in-place change, see SavedTensor
};

}  // namespace tt
