// Robots that walk around and bump into the object without any plan. The value network learns from
// this first: it is very cheap, and whatever happens to the object could have been somebody's goal.
#pragma once

#include <vector>

#include "scene.hpp"
#include "value.hpp"
#include "walker.hpp"

struct PlaySettings {
    double seconds = 30;
    double look_every = 0.1;  // how often the situation is written down
    int seed = 0;
};

// starts: qpos of every robot. Returns what happened to each of them, until the time is up or it falls.
std::vector<std::vector<Situation>> play(const Scene& scene, const Walker& walker,
                                         const std::vector<std::vector<double>>& starts,
                                         const PlaySettings& settings);
