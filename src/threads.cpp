#include "threads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tt/matmul.h"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <fstream>
#include <set>
#include <string>
#endif

namespace tt {

namespace {

int physical_cores() {
#if defined(__APPLE__)
  // Performance cores only: blocks are the same size, so slow cores would hold up fast ones.
  for (const char* key : {"hw.perflevel0.physicalcpu", "hw.physicalcpu"}) {
    int count = 0;
    size_t size = sizeof(count);
    if (sysctlbyname(key, &count, &size, nullptr, 0) == 0 && count > 0) return count;
  }
#elif defined(__linux__)
  std::set<std::string> cores;  // hyper-threads of one core share this list
  for (int cpu = 0;; ++cpu) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                       "/topology/thread_siblings_list");
    std::string siblings;
    if (!std::getline(file, siblings)) break;
    cores.insert(siblings);
  }
  if (!cores.empty()) return static_cast<int>(cores.size());
#endif
  return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

int initial_threads() {
  if (const char* text = std::getenv("TT_NUM_THREADS"); text && *text) {
    const int count = std::atoi(text);
    if (count < 1) throw std::invalid_argument("TT_NUM_THREADS must be a whole number above 0");
    return count;
  }
  return physical_cores();
}

thread_local bool inside_body = false;

class Pool {
 public:
  explicit Pool(int workers) {
    for (int i = 0; i < workers; ++i) threads_.emplace_back([this] { work(); });
  }
  ~Pool() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
  }

  void run(int64_t count, const std::function<void(int64_t)>& body) {
    {
      std::lock_guard lock(mutex_);
      body_ = &body;
      count_ = count;
      next_ = 0;
      busy_ = threads_.size();
      ++round_;
    }
    wake_.notify_all();
    take(body, count);
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return busy_ == 0; });
  }

 private:
  void take(const std::function<void(int64_t)>& body, int64_t count) {
    inside_body = true;
    for (int64_t i = next_++; i < count; i = next_++) body(i);
    inside_body = false;
  }

  void work() {
    uint64_t seen = 0;
    std::unique_lock lock(mutex_);
    while (true) {
      wake_.wait(lock, [&] { return stopping_ || round_ != seen; });
      if (stopping_) return;
      seen = round_;
      const auto* body = body_;
      const int64_t count = count_;
      lock.unlock();
      take(*body, count);
      lock.lock();
      if (--busy_ == 0) done_.notify_one();
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void(int64_t)>* body_ = nullptr;
  int64_t count_ = 0;
  std::atomic<int64_t> next_ = 0;
  size_t busy_ = 0;
  uint64_t round_ = 0;
  bool stopping_ = false;
  std::vector<std::thread> threads_;
};

int& thread_count() {
  static int count = initial_threads();
  return count;
}
std::unique_ptr<Pool> pool;
std::mutex pool_mutex;  // one parallel region at a time

}  // namespace

int num_threads() { return thread_count(); }

void set_num_threads(int count) {
  if (count < 1) throw std::invalid_argument("the number of threads must be at least 1");
  std::lock_guard lock(pool_mutex);
  if (count != thread_count()) pool.reset();
  thread_count() = count;
}

void parallel_for(int64_t count, const std::function<void(int64_t)>& body) {
  if (count <= 1 || num_threads() == 1 || inside_body) {
    for (int64_t i = 0; i < count; ++i) body(i);
    return;
  }
  std::lock_guard lock(pool_mutex);
  if (!pool) pool = std::make_unique<Pool>(thread_count() - 1);
  pool->run(count, body);
}

}  // namespace tt
