// One try at a job: plan, walk for a moment, plan again, until it is done.
#pragma once

#include <vector>

#include "planner.hpp"
#include "simulation.hpp"
#include "task.hpp"
#include "value.hpp"

struct EpisodeSettings {
    double limit = 30;         // seconds
    double plan_every = 0.05;  // 20 plans a second, like the paper
    bool record = false;       // keep the robot's position every 20 ms
};

struct Episode {
    bool done = false, fell = false;
    double time = 0;                    // when it ended
    std::vector<double> planning;       // how long every plan took, in seconds
    std::vector<Situation> situations;  // at every plan and at the end, for the value network
    std::vector<double> states;         // qpos after qpos, `state_size` numbers each
    int state_size = 0;
    double behind = 0;  // in real time: how late the world was at worst, in seconds
};

// The world stands still while the planner thinks.
Episode run(Simulation& world, const Task& task, Planner& planner, const EpisodeSettings& settings);

// In real time, like on a robot. The world goes on by the clock, and another thread plans from what it
// saw last. So every plan comes a little late.
Episode run_live(Simulation& world, const Task& task, Planner& planner, const EpisodeSettings& settings);
