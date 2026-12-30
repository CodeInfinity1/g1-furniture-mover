#include "value.hpp"

#include <stdexcept>

namespace {

constexpr int kObject = 36, kObjectSpeed = 35;

double heading(const double* q) {
    return std::atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]));
}

}  // namespace

Situation look_at(const mjData& d) {
    static_assert(sizeof(Situation) == Situation::kSize * sizeof(double));
    const double *robot = d.qpos, *object = d.qpos + kObject;
    const double facing = heading(robot + 3), c = std::cos(facing), s = std::sin(facing);

    double up[3], turning[3], object_turning[3];
    const double vertical[3] = {0, 0, 1};
    mju_rotVecQuat(up, vertical, robot + 3);  // where the robot's head points
    mju_rotVecQuat(turning, d.qvel + 3, robot + 3);
    mju_rotVecQuat(object_turning, d.qvel + kObjectSpeed + 3, object + 3);

    Situation now;
    now.x = robot[0], now.y = robot[1], now.heading = facing, now.height = robot[2];
    now.speed_x = d.qvel[0], now.speed_y = d.qvel[1], now.turning = turning[2];
    now.lean_forward = c * up[0] + s * up[1], now.lean_left = -s * up[0] + c * up[1];
    now.object_x = object[0], now.object_y = object[1], now.object_heading = heading(object + 3);
    now.object_speed_x = d.qvel[kObjectSpeed], now.object_speed_y = d.qvel[kObjectSpeed + 1];
    now.object_turning = object_turning[2];
    return now;
}

void add_features(const Situation& s, const double* goal, int symmetry, double axis, Lanes* out,
                  int lane) {
    const double gx = goal[0] - s.object_x, gy = goal[1] - s.object_y;
    const double ahead = std::atan2(gy, gx), c = std::cos(ahead), d = std::sin(ahead);
    const double facing = s.heading - ahead;
    const double object_facing = symmetry * (s.object_heading + axis - ahead);
    const double rx = s.x - s.object_x, ry = s.y - s.object_y;
    const double features[kFeatures] = {
        (c * rx + d * ry) / 2,
        (-d * rx + c * ry) / 2,
        std::cos(facing),
        std::sin(facing),
        std::hypot(gx, gy) / 2,
        std::cos(object_facing),
        std::sin(object_facing),
        c * s.speed_x + d * s.speed_y,
        -d * s.speed_x + c * s.speed_y,
        s.turning,
        c * s.object_speed_x + d * s.object_speed_y,
        -d * s.object_speed_x + c * s.object_speed_y,
        s.object_turning,
        5 * s.lean_forward,
        5 * s.lean_left,
        10 * (s.height - 0.75),
    };
    for (int i = 0; i < kFeatures; ++i) out[i][lane] = static_cast<float>(features[i]);
}

Value::Value(const std::string& file) : weights_(load_weights(file)), network_(weights_, "net") {
    if (network_.inputs() != kFeatures || network_.outputs() != 1)
        throw std::runtime_error(file + " is not a value network");
    symmetry_ = static_cast<int>(weights_.at("symmetry").data[0]);
    axis_ = weights_.at("axis").data[0];
}

double Value::seconds_left(const Situation& s, const double* goal) const {
    Lanes seen[kFeatures] = {};
    look(s, goal, seen, 0);
    return judge(seen)[0];
}
