// A command that changes over time, given by a few knots at equal distances.
#pragma once

#include <vector>

enum class Shape { linear, cubic };

class Curve {
public:
    Curve() = default;

    // values: knot after knot, `width` numbers each. The last knot is reached after `seconds`.
    // A cubic is the one polynomial through four knots.
    Curve(std::vector<double> values, int width, double seconds, Shape shape);

    int knots() const { return static_cast<int>(values_.size()) / width_; }
    int width() const { return width_; }
    double seconds() const { return seconds_; }
    double& knot(int k, int i) { return values_[k * width_ + i]; }
    double knot(int k, int i) const { return values_[k * width_ + i]; }

    // Writes `width` numbers. Before the start and after the end, the curve stands still.
    void at(double time, double* out) const;

    // The same curve, seen from a moment later.
    Curve later(double time) const;

private:
    std::vector<double> values_;
    int width_ = 1;
    double seconds_ = 1;
    Shape shape_ = Shape::linear;
};
