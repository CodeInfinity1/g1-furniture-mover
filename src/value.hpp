// The value network: how long will it take until the object is at its goal, from here on?
// The planner only looks ahead for a moment. This tells it which moments lead somewhere.
#pragma once

#include <mujoco/mujoco.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "network.hpp"

// Seconds count less the further away they are: waiting 5 s costs 4.4, waiting 20 s costs 12.6, and
// never getting there costs 20. The network answers in this currency.
inline constexpr double kPatience = 20;
inline double waiting(double seconds) {
    return kPatience * (1 - std::exp(-seconds / kPatience));
}
inline double in_seconds(double cost) {
    if (cost >= kPatience) return std::numeric_limits<double>::infinity();
    return -kPatience * std::log(1 - cost / kPatience);
}

// Everything the network can know about a moment, in the world's frame.
struct Situation {
    double x, y, heading, height;      // the robot's pelvis
    double speed_x, speed_y, turning;  //
    double lean_forward, lean_left;    // sine of the angle
    double object_x, object_y, object_heading;
    double object_speed_x, object_speed_y, object_turning;

    static constexpr int kSize = 15;
    const double* data() const { return &x; }
};

Situation look_at(const mjData& d);

inline constexpr int kFeatures = 16;

// The situation seen from the object, with the goal straight ahead. Same as mover/features.py.
void add_features(const Situation& s, const double* goal, int symmetry, double axis, Lanes* out,
                  int lane);

class Value {
public:
    // Reads a file written by mover/learn.py.
    explicit Value(const std::string& file);

    void look(const Situation& s, const double* goal, Lanes* seen, int lane) const {
        add_features(s, goal, symmetry_, axis_, seen, lane);
    }
    Lanes judge(const Lanes* seen) const {
        Lanes answer[1];
        network_.run(seen, answer);
        return answer[0];
    }

    // For one robot.
    double cost(const Situation& s, const double* goal) const;

private:
    Weights weights_;
    Network network_;
    int symmetry_;
    double axis_;
};
