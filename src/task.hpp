// A job for the robot: an object that has to go somewhere, or a door to walk through.
#pragma once

#include <mujoco/mujoco.h>

#include <string>
#include <vector>

#include "scene.hpp"
#include "walker.hpp"

// One number of a command that the planner may choose.
struct Knob {
    double low, high;
    double least_spread, most_spread;  // how widely it is varied, see planner.hpp
};

class Task {
public:
    // The job that belongs to the scene, with the paper's goal.
    Task(const Scene& scene, const Walker& walker);

    const std::string& scene() const { return scene_; }

    void set_goal(double x, double y) { goal_[0] = x, goal_[1] = y; }
    const double* goal() const { return goal_; }

    // How often the object looks the same while it turns once, and the direction (in its own frame) of
    // the line along which it can be mirrored. The value network uses both.
    int symmetry() const { return scene_ == "box" ? 4 : scene_ == "table" ? 2 : 1; }
    double axis() const { return scene_ == "chair" ? mjPI / 2 : 0; }

    // m/s and rad/s. Sideways and turning are the same to both sides.
    void set_speed_limits(double backward, double forward, double sideways, double turning);

    // Leave the arms to the walking policy. They will swing.
    void only_walk() { knobs_.resize(3), rest_.resize(3); }

    // For Command::from: the walking speed, and the arms if this task uses them.
    const std::vector<Knob>& knobs() const { return knobs_; }
    const std::vector<double>& rest() const { return rest_; }  // stand still, arms down

    // At the goal, and slower than 10 cm/s. For the door: the robot has walked through.
    bool done(const mjData& d) const;

    // What one moment costs, with the terms and weights of the paper. Lower is better.
    double cost(const mjData& d, const double* command) const;

private:
    struct Prices {
        double goal, upright, facing, hand, pelvis, speed, effort;
    };

    double effort(const double* command) const;

    std::string scene_;
    int left_palm_, right_palm_, handle_;
    double goal_[2] = {0, 0};
    Prices price_;
    std::vector<Knob> knobs_;
    std::vector<double> rest_;
};
