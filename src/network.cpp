#include "network.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {

constexpr int kWidest = 512;  // no layer has more outputs than this

std::uint32_t read_int(std::istream& in) {
    std::uint32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof value);
    return value;
}

// y = weight * x + bias. Four rows at a time, so that the processor always has something to add.
void multiply(const float* weight, const float* bias, int rows, int cols, const Lanes* x, Lanes* y) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float *w0 = weight + r * cols, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        Lanes a = Lanes{} + bias[r], b = Lanes{} + bias[r + 1];
        Lanes c = Lanes{} + bias[r + 2], d = Lanes{} + bias[r + 3];
        for (int i = 0; i < cols; ++i) {
            a += w0[i] * x[i];
            b += w1[i] * x[i];
            c += w2[i] * x[i];
            d += w3[i] * x[i];
        }
        y[r] = a, y[r + 1] = b, y[r + 2] = c, y[r + 3] = d;
    }
    for (; r < rows; ++r) {
        Lanes sum = Lanes{} + bias[r];
        for (int i = 0; i < cols; ++i) sum += weight[r * cols + i] * x[i];
        y[r] = sum;
    }
}

}  // namespace

Weights load_weights(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    Weights weights;
    for (std::uint32_t left = read_int(in); left > 0; --left) {
        std::string name(read_int(in), '\0');
        in.read(name.data(), static_cast<std::streamsize>(name.size()));
        Matrix m;
        m.rows = static_cast<int>(read_int(in));
        m.cols = static_cast<int>(read_int(in));
        m.data.resize(static_cast<std::size_t>(m.rows) * m.cols);
        in.read(reinterpret_cast<char*>(m.data.data()),
                static_cast<std::streamsize>(m.data.size() * sizeof(float)));
        if (!in) throw std::runtime_error(path + " is cut off");
        weights.emplace(std::move(name), std::move(m));
    }
    return weights;
}

Network::Network(const Weights& weights, const std::string& name) {
    // PyTorch numbers the activations too, so the linear layers are 0, 2, 4, ...
    for (int i = 0; weights.count(name + "." + std::to_string(i) + ".weight"); i += 2) {
        const std::string layer = name + "." + std::to_string(i);
        const Matrix& w = weights.at(layer + ".weight");
        if (std::max(w.rows, w.cols) > kWidest) throw std::runtime_error(layer + " is too wide");
        layers_.push_back({w.cols, w.rows, w.data, weights.at(layer + ".bias").data});
    }
    if (layers_.empty()) throw std::runtime_error("no layers called " + name);
}

void Network::run(const Lanes* in, Lanes* out) const {
    Lanes hidden[2][kWidest];
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        const bool last = i + 1 == layers_.size();
        Lanes* y = last ? out : hidden[i % 2];
        multiply(layer.weight.data(), layer.bias.data(), layer.out, layer.in, in, y);
        if (!last)
            for (int o = 0; o < layer.out; ++o) y[o] = elu(y[o]);
        in = y;
    }
}
