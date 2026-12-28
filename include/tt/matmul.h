// Which matrix-multiply loop runs, and on how many threads.
#pragma once
#include <string>

namespace tt {

// Each stage adds one idea to the stage before it.
enum class Matmul { naive, reordered, blocked, simd, threaded };

Matmul matmul_stage();  // starts as TT_MATMUL, or threaded
void set_matmul_stage(Matmul stage);
Matmul parse_matmul_stage(const std::string& name);
const char* name_of(Matmul stage);

int num_threads();  // starts as TT_NUM_THREADS, or the number of physical cores
void set_num_threads(int count);

}  // namespace tt
