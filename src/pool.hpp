// A few threads that wait for work.
#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class Pool {
public:
    explicit Pool(int threads);  // counts the calling thread, which works too
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int threads() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls job(0), job(1), ... job(count - 1), spread over the threads, and waits for all of them.
    // The first exception of a job is thrown again here. Call it from one thread at a time.
    void run(int count, const std::function<void(int)>& job);

private:
    void wait_for_work();
    void take_jobs(std::unique_lock<std::mutex>& lock);

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable new_work_, all_done_;
    const std::function<void(int)>* job_ = nullptr;
    int count_ = 0, next_ = 0, running_ = 0;
    std::exception_ptr error_;
    bool stop_ = false;
};
