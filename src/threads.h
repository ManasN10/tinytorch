// A small thread pool.
#pragma once
#include <cstdint>
#include <functional>

namespace tt {

// Runs body(0) ... body(count - 1) on up to num_threads() threads, the caller
// included, and returns when all are done. Threads take the next index as they
// become free. A call from inside a body runs on that body's thread alone.
void parallel_for(int64_t count, const std::function<void(int64_t)>& body);

}  // namespace tt
