// Checks the thread pool. Prints what is wrong and returns 1, or returns 0.
#include <atomic>
#include <cstdio>
#include <vector>

#include "pool.hpp"

#define CHECK(what)                                            \
    if (!(what)) {                                             \
        std::printf("%s:%d: %s\n", __FILE__, __LINE__, #what); \
        return 1;                                              \
    }

int main() {
    for (int threads : {1, 2, 5}) {
        Pool pool(threads);
        CHECK(pool.threads() == threads);
        for (int jobs : {0, 1, 3, 100}) {
            for (int round = 0; round < 200; ++round) {  // finished work must never run twice
                std::vector<std::atomic<int>> done(jobs);
                pool.run(jobs, [&](int i) { ++done[i]; });
                for (auto& d : done) CHECK(d == 1);
            }
        }
        bool caught = false;
        try {
            pool.run(8, [](int i) {
                if (i == 3) throw 42;
            });
        } catch (int e) {
            caught = e == 42;
        }
        CHECK(caught);
        std::atomic<int> after{0};
        pool.run(4, [&](int) { ++after; });  // and it still works after that
        CHECK(after == 4);
    }
    return 0;
}
