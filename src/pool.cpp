#include "pool.hpp"

#include <utility>

Pool::Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { wait_for_work(); });
}

Pool::~Pool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    new_work_.notify_all();
    for (auto& worker : workers_) worker.join();
}

void Pool::run(int count, const std::function<void(int)>& job) {
    std::unique_lock<std::mutex> lock(mutex_);
    job_ = &job;
    count_ = count;
    next_ = 0;
    new_work_.notify_all();
    take_jobs(lock);
    all_done_.wait(lock, [this] { return running_ == 0; });
    job_ = nullptr;
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

void Pool::wait_for_work() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        new_work_.wait(lock, [this] { return stop_ || (job_ && next_ < count_); });
        if (stop_) return;
        take_jobs(lock);
    }
}

// The lock is only open while a job runs. A job takes a few milliseconds, so nobody waits for long.
void Pool::take_jobs(std::unique_lock<std::mutex>& lock) {
    while (next_ < count_) {
        const int mine = next_++;
        ++running_;
        lock.unlock();
        std::exception_ptr error;
        try {
            (*job_)(mine);
        } catch (...) {
            error = std::current_exception();
        }
        lock.lock();
        if (error && !error_) error_ = error;
        if (--running_ == 0 && next_ >= count_) all_done_.notify_all();
    }
}
