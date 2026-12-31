// Robots that walk around and bump into the object without any plan. The value network learns from
// this: it is cheap, and wherever the object ends up, somebody could have wanted it there.
//
// A game goes in rounds. Eight robots start from the same moment, and each does something else for a
// while. Then all eight go on from where one of them ended up. So for many moments, we know eight
// different futures, and the best of them tells what the moment is worth.
#pragma once

#include <vector>

#include "network.hpp"
#include "scene.hpp"
#include "value.hpp"
#include "walker.hpp"

struct PlaySettings {
    int rounds = 20;
    double ahead = 1.5;       // seconds that a round lasts
    double look_every = 0.1;  // how often the situation is written down
    int threads = 0;          // 0: one for every processor core
    int seed = 0;
    int looks() const;  // in one round, with the first and the last moment
};

// starts: the state at the beginning of every game, see Simulation::state. Returns the situations: game
// after game, in it round after round, in it robot after robot, in it moment after moment. A robot that
// falls stays there.
std::vector<Situation> play(const Scene& scene, const Walker& walker,
                            const std::vector<std::vector<double>>& starts,
                            const PlaySettings& settings);
