# G1 furniture mover

A Unitree G1 humanoid that walks around a big object and pushes it where you want it, in the MuJoCo
simulator. It plans while it walks: many short futures are simulated on the CPU, and the best one is
followed.

The starting point is [Sumo](https://arxiv.org/abs/2604.08508) (Zhang et al., 2026), rebuilt from
scratch in C++.
