// The policy that keeps the robot on its feet and walks at the speed it is told. It comes from mjlab,
// was trained with reinforcement learning, and never changes here.
#pragma once

#include <mujoco/mujoco.h>

#include <array>
#include <string>

#include "network.hpp"

inline constexpr int kJoints = 29;
inline constexpr double kDecisionTime = 0.02;  // it was trained to decide 50 times a second
inline constexpr int kArmJoints = 4;           // shoulder (3) and elbow

// What the robot is told: how to walk, and optionally where to hold its arms.
struct Command {
    double forward = 0, left = 0, turn = 0;  // m/s, m/s, rad/s, seen from the robot
    const double* left_arm = nullptr;        // four joint angles, or nothing: the policy moves the arm
    const double* right_arm = nullptr;

    // 3 numbers: only walk. 7: and the right arm. 11: and both arms, left one first.
    static Command from(const double* numbers, int count);
};

using Action = std::array<float, kJoints>;

class Walker {
public:
    explicit Walker(const std::string& file);

    int inputs() const { return network_.inputs(); }
    const std::array<double, kJoints>& home() const { return home_; }

    // What the policy sees of one robot goes into one of the eight lanes.
    void look(const mjData& d, const Command& command, const Action& last, Lanes* seen, int lane) const;

    void decide(const Lanes* seen, Lanes* action) const { network_.run(seen, action); }

    // Sends the decision in one lane to the motors, and remembers it for the next look.
    void move(const Lanes* action, int lane, const Command& command, mjData& d, Action& last) const;

private:
    Weights weights_;
    Network network_;
    std::array<double, kJoints> home_, scale_;
};
