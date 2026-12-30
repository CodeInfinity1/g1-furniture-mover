#include "simulation.hpp"

#include <cmath>
#include <vector>

Simulation::Simulation(const Scene& scene, const Walker& walker, bool planning)
    : model_(planning ? scene.planning() : scene.world()), walker_(walker), data_(mj_makeData(model_)) {
    reset();
}

void Simulation::reset() {
    mj_resetDataKeyframe(model_, data_.get(), 0);
    mj_forward(model_, data_.get());
    last_ = {};
    steps_ = 0;
}

void Simulation::set_state(const double* qpos, const double* qvel, const Action& last_action) {
    mju_copy(data_->qpos, qpos, model_->nq);
    mju_copy(data_->qvel, qvel, model_->nv);
    mju_zero(data_->qacc_warmstart, model_->nv);
    mj_forward(model_, data_.get());
    last_ = last_action;
    steps_ = 0;
}

void Simulation::step(const Command& command) {
    if (steps_ == 0) {
        std::vector<Lanes> seen(walker_.inputs());
        Lanes action[kJoints];
        walker_.look(*data_, command, last_, seen.data(), 0);
        walker_.decide(seen.data(), action);
        walker_.move(action, 0, command, *data_, last_);
        steps_ = static_cast<int>(std::lround(kDecisionTime / model_->opt.timestep));
    }
    mj_step(model_, data_.get());
    --steps_;
}
