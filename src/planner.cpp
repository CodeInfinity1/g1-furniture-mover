#include "planner.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace {

constexpr double kFell = 2500;                 // the paper's price for a fall
constexpr double kFellTime = 1.5 * kPatience;  // in seconds: worse than never getting there
constexpr double kHurry = 0.05;      // seconds that a robot would wait to save a walking speed of 1 m/s
constexpr double kFallHeight = 0.6;  // of the pelvis
constexpr double kPathStep = 0.1;    // seconds between two points of a path
constexpr int kObject = 36;          // where the object is in qpos

int cores() {
    return std::max(1u, std::thread::hardware_concurrency());
}

// The simulator gave up on this one. It would start again from the beginning.
bool blew_up(const mjData& d) {
    return d.warning[mjWARN_BADQPOS].number || d.warning[mjWARN_BADQVEL].number ||
           d.warning[mjWARN_BADQACC].number;
}

}  // namespace

PlannerSettings PlannerSettings::small() {
    PlannerSettings settings;
    settings.samples = 16;
    settings.horizon = 0.6;
    settings.knots = 2;
    settings.shape = Shape::linear;
    settings.elites = 4;
    settings.least_spread = 0.2;
    settings.most_spread = 0.8;
    return settings;
}

Planner::Planner(const Scene& scene, const Walker& walker, const Task& task, PlannerSettings settings)
    : model_(scene.planning()),
      walker_(walker),
      task_(task),
      settings_(settings),
      pool_(settings.threads > 0 ? settings.threads : cores()),
      random_(settings.seed) {
    if (settings_.samples < 1 || settings_.elites < 1 || settings_.horizon <= 0)
        throw std::invalid_argument("a plan needs at least one future and some time");
    settings_.elites = std::min(settings_.elites, settings_.samples);
    for (int i = 0; i < settings_.samples; ++i) robots_.emplace_back(mj_makeData(model_));
    scores_.assign(settings_.samples, 0.0);
    if (settings_.keep_paths) paths_.assign(settings_.samples * moments() * 4, 0.0);
    reset();
}

int Planner::moments() const {
    return static_cast<int>(std::lround(settings_.horizon / kPathStep));
}

void Planner::reset() {
    std::vector<double> rest;
    spread_.clear();
    for (int k = 0; k < settings_.knots; ++k) {
        rest.insert(rest.end(), task_.rest().begin(), task_.rest().end());
        for (const Knob& knob : task_.knobs())
            spread_.push_back((spread_limit(knob, false) + spread_limit(knob, true)) / 2);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    plan_ = Curve(rest, width(), settings_.horizon, settings_.shape);
    plan_start_ = 0;
}

double Planner::spread_limit(const Knob& knob, bool most) const {
    const double part = most ? settings_.most_spread : settings_.least_spread;
    if (part > 0) return part * (knob.high - knob.low) / 2;
    return most ? knob.most_spread : knob.least_spread;
}

void Planner::command(double time, double* numbers) const {
    std::lock_guard<std::mutex> lock(mutex_);
    plan_.at(time - plan_start_, numbers);
    for (int i = 0; i < width(); ++i)  // between two knots, a cubic can go a little too far
        numbers[i] = std::clamp(numbers[i], task_.knobs()[i].low, task_.knobs()[i].high);
}

void Planner::plan(double time, const double* qpos, const double* qvel, const Action& last_action) {
    // Only this thread changes the plan, so it may read it without the lock.
    futures_.assign(settings_.samples, plan_.later(time - plan_start_));
    draw_futures();

    // Up to eight futures at a time, but never so many that a thread has nothing to do.
    const int group = std::clamp(settings_.samples / pool_.threads(), 1, kLanes);
    const Start start{qpos, qvel, &last_action};
    pool_.run((settings_.samples + group - 1) / group, [&](int i) {
        simulate(start, i * group, std::min(group, settings_.samples - i * group));
    });
    learn_from_the_best();

    std::lock_guard<std::mutex> lock(mutex_);
    plan_ = futures_[0];
    plan_start_ = time;
}

// The first future is the plan as it is. The others vary it.
void Planner::draw_futures() {
    std::normal_distribution<double> normal;
    for (int f = 1; f < settings_.samples; ++f)
        for (int k = 0; k < settings_.knots; ++k)
            for (int i = 0; i < width(); ++i) {
                const Knob& knob = task_.knobs()[i];
                double& value = futures_[f].knot(k, i);
                value =
                    std::clamp(value + spread_[k * width() + i] * normal(random_), knob.low, knob.high);
            }
}

// Simulates a few futures side by side, so that the walking policy can decide for all of them at once.
void Planner::simulate(const Start& start, int first, int count) {
    const double step = model_->opt.timestep;
    const int steps = static_cast<int>(std::lround(settings_.horizon / step));
    const int steps_per_decision = static_cast<int>(std::lround(kDecisionTime / step));
    const int steps_per_point = static_cast<int>(std::lround(kPathStep / step));

    std::vector<double> numbers(count * width());
    std::vector<double> cost(count, 0.0), hurry(count, 0.0);
    std::vector<Action> last(count, *start.last_action);
    std::vector<char> over(count, false);
    std::vector<Lanes> seen(walker_.inputs());
    Lanes action[kJoints];

    for (int r = 0; r < count; ++r) {
        mjData& d = *robots_[first + r];
        mju_copy(d.qpos, start.qpos, model_->nq);
        mju_copy(d.qvel, start.qvel, model_->nv);
        mju_zero(d.qacc_warmstart, model_->nv);
        for (auto& warning : d.warning) warning.number = 0;
    }

    for (int s = 0; s < steps; ++s) {
        if (s % steps_per_decision == 0) {
            for (int r = 0; r < count; ++r) {
                double* mine = &numbers[r * width()];
                futures_[first + r].at(s * step, mine);
                walker_.look(*robots_[first + r], Command::from(mine, width()), last[r], seen.data(), r);
            }
            walker_.decide(seen.data(), action);
            for (int r = 0; r < count; ++r)
                walker_.move(action, r, Command::from(&numbers[r * width()], width()),
                             *robots_[first + r], last[r]);
        }
        for (int r = 0; r < count; ++r) {
            mjData& d = *robots_[first + r];
            if (!over[r]) {
                const double* mine = &numbers[r * width()];
                mj_step(model_, &d);
                const bool fell = d.qpos[2] < kFallHeight || blew_up(d);
                if (value_) {
                    hurry[r] += std::hypot(mine[0], mine[1]) / steps;
                    const bool done = !fell && task_.done(d);
                    if (fell) cost[r] = kFellTime;
                    if (done) cost[r] = waiting((s + 1) * step);
                    over[r] = fell || done;
                } else {
                    cost[r] += task_.cost(d, mine) / steps;
                    if (fell) cost[r] += kFell;
                    over[r] = fell;
                }
            }
            if (settings_.keep_paths && (s + 1) % steps_per_point == 0) {
                double* point = &paths_[((first + r) * moments() + s / steps_per_point) * 4];
                mju_copy(point, d.qpos, 2);
                if (model_->nq > kObject + 1) mju_copy(point + 2, d.qpos + kObject, 2);
            }
        }
    }
    if (value_) {
        Lanes view[kFeatures] = {};
        for (int r = 0; r < count; ++r)
            value_->look(look_at(*robots_[first + r]), task_.goal(), view, r);
        const Lanes rest = value_->judge(view);
        const double later = std::exp(-settings_.horizon / kPatience);
        for (int r = 0; r < count; ++r) {
            if (!over[r]) cost[r] = waiting(settings_.horizon) + later * rest[r];
            cost[r] += kHurry * hurry[r];
        }
    }
    for (int r = 0; r < count; ++r) scores_[first + r] = cost[r];
}

// The mean of the best futures becomes the plan, and their spread the one for next time.
void Planner::learn_from_the_best() {
    std::vector<int> order(settings_.samples);
    std::iota(order.begin(), order.end(), 0);
    const auto elites = order.begin() + settings_.elites;
    std::partial_sort(order.begin(), elites, order.end(),
                      [&](int a, int b) { return scores_[a] < scores_[b]; });
    Curve mean = futures_[0];
    for (int k = 0; k < settings_.knots; ++k)
        for (int i = 0; i < width(); ++i) {
            double sum = 0, squares = 0;
            for (auto f = order.begin(); f != elites; ++f) sum += futures_[*f].knot(k, i);
            sum /= settings_.elites;
            for (auto f = order.begin(); f != elites; ++f)
                squares += mju_pow(futures_[*f].knot(k, i) - sum, 2);
            mean.knot(k, i) = sum;
            const Knob& knob = task_.knobs()[i];
            spread_[k * width() + i] = std::clamp(std::sqrt(squares / settings_.elites),
                                                  spread_limit(knob, false), spread_limit(knob, true));
        }
    futures_[0] = mean;
}
