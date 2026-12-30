// Small trained networks, run for eight robots at once and without PyTorch.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "lanes.hpp"

struct Matrix {
    int rows = 0, cols = 0;
    std::vector<float> data;  // row by row
};

using Weights = std::unordered_map<std::string, Matrix>;

// Reads a file written by mover/weights.py.
Weights load_weights(const std::string& path);

// Linear layers with ELU between them.
class Network {
public:
    Network(const Weights& weights, const std::string& name);

    int inputs() const { return layers_.front().in; }
    int outputs() const { return layers_.back().out; }

    // in[i] is input i of all eight robots, out[o] their output o. Safe to call from many threads.
    void run(const Lanes* in, Lanes* out) const;

private:
    struct Layer {
        int in, out;
        std::vector<float> weight, bias;
    };
    std::vector<Layer> layers_;
};
