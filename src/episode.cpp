#include "episode.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

Clock::duration to_clock(double seconds) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
}

// Everything the planner has to know about the world.
struct Moment {
    double time = 0;
    std::vector<double> qpos, qvel;
    Action last_action{};

    explicit Moment(const Simulation& world) { look(world); }
    void look(const Simulation& world) {
        const mjData& d = world.data();
        time = d.time;
        qpos.assign(d.qpos, d.qpos + world.model()->nq);
        qvel.assign(d.qvel, d.qvel + world.model()->nv);
        last_action = world.last_action();
    }
};

// Does what the plan says until the job is done, and calls before_step(s) before every step.
template <typename BeforeStep>
Episode follow_the_plan(Simulation& world, const Task& task, const Planner& planner,
                        const EpisodeSettings& settings, BeforeStep before_step) {
    const double step = world.model()->opt.timestep, began = world.data().time;
    const long steps = std::lround(settings.limit / step);
    const long steps_per_record = std::lround(kDecisionTime / step);

    Episode episode;
    episode.state_size = world.model()->nq;
    std::vector<double> numbers(planner.width());
    auto record = [&] {
        const double* q = world.data().qpos;
        if (settings.record) episode.states.insert(episode.states.end(), q, q + episode.state_size);
    };

    record();
    for (long s = 0; s < steps && !episode.done && !episode.fell; ++s) {
        before_step(s);
        planner.command(world.data().time, numbers.data());
        world.step(Command::from(numbers.data(), planner.width()));
        episode.done = task.done(world.data());
        episode.fell = world.fell();
        if ((s + 1) % steps_per_record == 0) record();
    }
    episode.time = world.data().time - began;
    return episode;
}

}  // namespace

Episode run(Simulation& world, const Task& task, Planner& planner, const EpisodeSettings& settings) {
    const long steps_per_plan = std::lround(settings.plan_every / world.model()->opt.timestep);
    const bool has_object = task.scene() != "door";
    std::vector<double> planning;
    std::vector<Situation> situations;
    auto look = [&] {
        if (has_object) situations.push_back(look_at(world.data()));
    };

    Episode episode = follow_the_plan(world, task, planner, settings, [&](long s) {
        if (s % steps_per_plan) return;
        look();
        const auto start = Clock::now();
        const mjData& now = world.data();
        planner.plan(now.time, now.qpos, now.qvel, world.last_action());
        planning.push_back(since(start));
    });
    look();
    episode.planning = std::move(planning);
    episode.situations = std::move(situations);
    return episode;
}

Episode run_live(Simulation& world, const Task& task, Planner& planner,
                 const EpisodeSettings& settings) {
    const double step = world.model()->opt.timestep;
    std::mutex mutex;  // for `seen`
    Moment seen(world);
    std::atomic<bool> over{false};
    std::vector<double> planning;

    std::thread thinking([&] {
        Moment now = seen;
        while (!over) {
            const auto start = Clock::now();
            planner.plan(now.time, now.qpos.data(), now.qvel.data(), now.last_action);
            planning.push_back(since(start));
            std::this_thread::sleep_until(start + to_clock(settings.plan_every));
            std::lock_guard<std::mutex> lock(mutex);
            now = seen;
        }
    });

    double behind = 0;
    const auto began = Clock::now();
    Episode episode = follow_the_plan(world, task, planner, settings, [&](long s) {
        std::this_thread::sleep_until(began + to_clock(s * step));
        behind = std::max(behind, since(began) - s * step);
        std::lock_guard<std::mutex> lock(mutex);
        seen.look(world);
    });
    std::this_thread::sleep_until(began + to_clock(episode.time));
    over = true;
    thinking.join();
    episode.behind = behind;
    episode.planning = std::move(planning);
    return episode;
}
