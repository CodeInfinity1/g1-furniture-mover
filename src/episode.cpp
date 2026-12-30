#include "episode.hpp"

#include <chrono>
#include <cmath>

Episode run(Simulation& world, const Task& task, Planner& planner, const EpisodeSettings& settings) {
    using Clock = std::chrono::steady_clock;
    const double step = world.model()->opt.timestep, began = world.data().time;
    const long steps = std::lround(settings.limit / step);
    const long steps_per_plan = std::lround(settings.plan_every / step);
    const long steps_per_record = std::lround(kDecisionTime / step);

    Episode episode;
    episode.state_size = world.model()->nq;
    std::vector<double> numbers(planner.width());
    auto record = [&] {
        const double* q = world.data().qpos;
        if (settings.record) episode.states.insert(episode.states.end(), q, q + episode.state_size);
    };

    const bool has_object = task.scene() != "door";
    auto look = [&] {
        if (has_object) episode.situations.push_back(look_at(world.data()));
    };

    record();
    for (long s = 0; s < steps && !episode.done && !episode.fell; ++s) {
        const mjData& now = world.data();
        if (s % steps_per_plan == 0) {
            look();
            const auto start = Clock::now();
            planner.plan(now.time, now.qpos, now.qvel, world.last_action());
            episode.planning.push_back(std::chrono::duration<double>(Clock::now() - start).count());
        }
        planner.command(now.time, numbers.data());
        world.step(Command::from(numbers.data(), planner.width()));
        episode.done = task.done(now);
        episode.fell = world.fell();
        if ((s + 1) % steps_per_record == 0) record();
    }
    look();
    episode.time = world.data().time - began;
    return episode;
}
