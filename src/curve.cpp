#include "curve.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

Curve::Curve(std::vector<double> values, int width, double seconds, Shape shape)
    : values_(std::move(values)), width_(width), seconds_(seconds), shape_(shape) {
    if (values_.empty() || values_.size() % width != 0)
        throw std::invalid_argument("every knot needs the same number of values");
    if (shape == Shape::cubic && knots() != 4) throw std::invalid_argument("a cubic needs four knots");
}

void Curve::at(double time, double* out) const {
    const int last = knots() - 1;
    const double s = std::clamp(time / seconds_, 0.0, 1.0) * last;  // in knots
    if (shape_ == Shape::linear) {
        const int k = std::min(static_cast<int>(s), std::max(last - 1, 0));
        const double part = s - k;
        for (int i = 0; i < width_; ++i)
            out[i] = last == 0 ? knot(0, i) : (1 - part) * knot(k, i) + part * knot(k + 1, i);
        return;
    }
    double weight[4];
    for (int k = 0; k < 4; ++k) {
        weight[k] = 1;
        for (int j = 0; j < 4; ++j)
            if (j != k) weight[k] *= (s - j) / (k - j);
    }
    for (int i = 0; i < width_; ++i) {
        out[i] = 0;
        for (int k = 0; k < 4; ++k) out[i] += weight[k] * knot(k, i);
    }
}

Curve Curve::later(double time) const {
    Curve curve = *this;
    const int last = knots() - 1;
    for (int k = 0; k <= last; ++k)
        at(time + (last ? seconds_ * k / last : 0), curve.values_.data() + k * width_);
    return curve;
}
