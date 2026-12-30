#include "task.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace {

// The object's position and speed come right after the robot's.
constexpr int kObject = 36, kObjectSpeed = 35;
constexpr double kTolerance = 0.3, kSlow = 0.1;
constexpr int kLeftArm = 15, kRightArm = 22;  // first motor of each arm

double distance(const double* a, const double* b) {
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

}  // namespace

Task::Task(const Scene& scene, const Walker& walker)
    : scene_(scene.name()),
      left_palm_(scene.left_palm()),
      right_palm_(scene.right_palm()),
      handle_(scene.handle()) {
    // The paper adds "upright" up over the 500 steps that it looks ahead, but takes the mean of
    // everything else. Here everything is a mean, so its 15 becomes 7500.
    static const std::map<std::string, Prices> prices = {
        {"box", {50, 7500, 50, 10, 0.1, 0, 3}},
        {"chair", {30, 7500, 0, 10, 0.1, 10, 3}},
        {"table", {30, 7500, 0, 10, 0.1, 0, 3}},
        {"door", {30, 0, 50, 5, 0, 0, 3}},
    };
    price_ = prices.at(scene_);
    if (scene_ == "door") goal_[0] = 2;

    knobs_.assign(3, Knob{});
    rest_.assign(3, 0.0);
    set_speed_limits(-0.4, 0.8, 0.5, 1.0);
    auto add_arm = [&](int first) {
        for (int j = first; j < first + kArmJoints; ++j) {
            const double* range = scene.world()->actuator_ctrlrange + 2 * j;
            knobs_.push_back({range[0], range[1], 0.1, 1.0});
            rest_.push_back(walker.home()[j]);
        }
    };
    if (scene_ == "table") add_arm(kLeftArm);
    if (scene_ == "table" || scene_ == "door") add_arm(kRightArm);
}

void Task::set_speed_limits(double backward, double forward, double sideways, double turning) {
    knobs_[0] = {backward, forward, 0.1, 1.0};
    knobs_[1] = {-sideways, sideways, 0.1, 1.0};
    knobs_[2] = {-turning, turning, 0.1, 1.0};
}

bool Task::done(const mjData& d) const {
    if (handle_ >= 0) return std::hypot(d.qpos[0] - goal_[0], d.qpos[1] - goal_[1]) < kTolerance;
    const double off =
        std::max(std::fabs(d.qpos[kObject] - goal_[0]), std::fabs(d.qpos[kObject + 1] - goal_[1]));
    return off < kTolerance && mju_norm3(d.qvel + kObjectSpeed) < kSlow;
}

double Task::effort(const double* command) const {
    double arms = 0;
    for (std::size_t i = 3; i < rest_.size(); ++i) arms += mju_pow(command[i] - rest_[i], 2);
    return std::hypot(command[0], command[1], command[2]) + std::sqrt(arms);
}

double Task::cost(const mjData& d, const double* command) const {
    const double *robot = d.qpos, *turn = d.qpos + 3;
    const double *left = d.site_xpos + 3 * left_palm_, *right = d.site_xpos + 3 * right_palm_;
    // where the robot faces, along the ground
    const double ahead[2] = {1 - 2 * (turn[2] * turn[2] + turn[3] * turn[3]),
                             2 * (turn[1] * turn[2] + turn[0] * turn[3])};
    double cost = price_.effort * effort(command);

    if (handle_ >= 0) {
        cost += price_.goal * std::hypot(robot[0] - goal_[0], robot[1] - goal_[1]);
        cost += price_.hand * distance(right, d.site_xpos + 3 * handle_);
        cost -= price_.facing * ahead[0];
        return cost;
    }

    const double *object = d.qpos + kObject, *tilt = d.qpos + kObject + 3;
    const double to_goal[2] = {goal_[0] - object[0], goal_[1] - object[1]};
    const double left_to_go = std::hypot(to_goal[0], to_goal[1]);
    cost += price_.goal * left_to_go;
    cost += price_.upright * 2 * (tilt[1] * tilt[1] + tilt[2] * tilt[2]);  // 1 - cos(tilt)
    cost += price_.hand * std::min(distance(left, object), distance(right, object));
    cost -= price_.pelvis * distance(robot, object);
    cost += price_.speed * mju_pow(mju_norm3(d.qvel + kObjectSpeed), 2);
    // The paper only pushes along +x and asks the robot to face there. Here it is the way to the goal.
    if (left_to_go > 1e-6)
        cost -= price_.facing * (ahead[0] * to_goal[0] + ahead[1] * to_goal[1]) / left_to_go;
    return cost;
}
