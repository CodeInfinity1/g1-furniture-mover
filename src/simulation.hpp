// One robot in one scene, doing as it is told.
#pragma once

#include <vector>

#include "scene.hpp"
#include "walker.hpp"

// How the object differs from what the planner thinks it is like. 2: twice as much.
struct Surprise {
    double weight = 1, grip = 1;
};

class Simulation {
public:
    // planning: use the scene's cheaper copy. The scene and the walker have to outlive this.
    Simulation(const Scene& scene, const Walker& walker, bool planning = false, Surprise surprise = {});

    void reset();
    void set_state(const double* qpos, const double* qvel, const Action& last_action);

    // Goes on from where another simulation of the same scene is.
    void follow(const Simulation& other);

    // One step of the simulator. Every 20 ms the walking policy decides again.
    void step(const Command& command);

    const mjModel* model() const { return model_; }
    const mjData& data() const { return *data_; }
    const Action& last_action() const { return last_; }
    std::vector<double> state() const;  // qpos, qvel and the last action, one after the other
    bool fell() const { return data_->qpos[2] < 0.6; }
    bool touching() const;  // the object or the door

private:
    Model different_;  // its own version of the scene, after a surprise
    const mjModel* model_;
    const Walker& walker_;
    Data data_;
    Action last_{};
    int steps_ = 0;  // since the last decision
};
