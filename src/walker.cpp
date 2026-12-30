#include "walker.hpp"

#include <algorithm>
#include <stdexcept>

namespace {

constexpr int kLeftArm = 15, kRightArm = 22;  // first joint of each arm

}  // namespace

Command Command::from(const double* numbers, int count) {
    if (count != 3 && count != 7 && count != 11)
        throw std::invalid_argument("a command has 3, 7 or 11 numbers");
    Command c;
    c.forward = numbers[0], c.left = numbers[1], c.turn = numbers[2];
    if (count == 11) c.left_arm = numbers + 3;
    if (count >= 7) c.right_arm = numbers + count - kArmJoints;
    return c;
}

Walker::Walker(const std::string& file) : weights_(load_weights(file)), network_(weights_, "actor") {
    const auto& home = weights_.at("default_joint_pos").data;
    const auto& scale = weights_.at("action_scale").data;
    std::copy_n(home.begin(), kJoints, home_.begin());
    std::copy_n(scale.begin(), kJoints, scale_.begin());
}

void Walker::look(const mjData& d, const Command& command, const Action& last, Lanes* seen,
                  int lane) const {
    int next = 0;
    auto add = [&](double value) { seen[next++][lane] = static_cast<float>(value); };
    auto add3 = [&](const double* v) { add(v[0]), add(v[1]), add(v[2]); };

    double back[4], velocity[3], down[3];
    const double world_down[3] = {0, 0, -1};
    mju_negQuat(back, d.qpos + 3);
    mju_rotVecQuat(velocity, d.qvel, back);
    mju_rotVecQuat(down, world_down, back);

    add3(velocity);
    // MuJoCo gives the speed of a free body in the world's frame, but its turning speed already in the
    // body's own frame. Turning it again, like Sumo's code does, makes the robot fall when it faces
    // backwards.
    add3(d.qvel + 3);
    add3(down);
    for (int j = 0; j < kJoints; ++j) add(d.qpos[7 + j] - home_[j]);
    for (int j = 0; j < kJoints; ++j) add(d.qvel[6 + j]);
    for (float a : last) add(a);
    add(command.forward), add(command.left), add(command.turn);
}

void Walker::move(const Lanes* action, int lane, const Command& command, mjData& d, Action& last) const {
    for (int j = 0; j < kJoints; ++j) {
        last[j] = action[j][lane];
        d.ctrl[j] = home_[j] + scale_[j] * last[j];
    }
    if (command.left_arm) std::copy_n(command.left_arm, kArmJoints, d.ctrl + kLeftArm);
    if (command.right_arm) std::copy_n(command.right_arm, kArmJoints, d.ctrl + kRightArm);
}
