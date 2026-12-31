#include "simulation.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

Model change(const mjModel* usual, const Surprise& surprise) {
    if (surprise.weight == 1 && surprise.grip == 1) return nullptr;
    if (surprise.weight <= 0 || surprise.grip <= 0)
        throw std::invalid_argument("weight and grip have to be more than nothing");
    const int object = mj_name2id(usual, mjOBJ_BODY, "object");
    if (object < 0) throw std::invalid_argument("there is no object in this scene");
    Model model(mj_copyModel(nullptr, usual));
    model->body_mass[object] *= surprise.weight;
    mju_scl3(model->body_inertia + 3 * object, model->body_inertia + 3 * object, surprise.weight);
    for (int g = 0; g < model->ngeom; ++g)
        if (model->geom_bodyid[g] == object) model->geom_friction[3 * g] *= surprise.grip;
    mj_setConst(model.get(), Data(mj_makeData(model.get())).get());
    return model;
}

}  // namespace

Simulation::Simulation(const Scene& scene, const Walker& walker, bool planning, Surprise surprise)
    : different_(change(planning ? scene.planning() : scene.world(), surprise)),
      model_(different_ ? different_.get()
             : planning ? scene.planning()
                        : scene.world()),
      walker_(walker),
      data_(mj_makeData(model_)) {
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

std::vector<double> Simulation::state() const {
    std::vector<double> all(data_->qpos, data_->qpos + model_->nq);
    all.insert(all.end(), data_->qvel, data_->qvel + model_->nv);
    all.insert(all.end(), last_.begin(), last_.end());
    return all;
}

void Simulation::follow(const Simulation& other) {
    if (other.model_->nq != model_->nq || other.model_->nv != model_->nv)
        throw std::invalid_argument("these are two different scenes");
    set_state(other.data_->qpos, other.data_->qvel, other.last_);
    data_->time = other.data_->time;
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

bool Simulation::touching() const {
    // Everything the robot consists of comes before the object, and the floor belongs to neither.
    const int object = mj_name2id(model_, mjOBJ_BODY, "object"),
              door = mj_name2id(model_, mjOBJ_BODY, "door");
    const int thing = object >= 0 ? object : door;
    for (int c = 0; c < data_->ncon; ++c) {
        const int a = model_->geom_bodyid[data_->contact[c].geom[0]];
        const int b = model_->geom_bodyid[data_->contact[c].geom[1]];
        const int other = a == thing ? b : b == thing ? a : 0;
        if (other > 0 && model_->body_rootid[other] == 1) return true;
    }
    return false;
}
