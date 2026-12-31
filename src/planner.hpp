// Looks for the command that works out best: it simulates many short futures and keeps the good ones.
// This is the cross-entropy method, the way the paper uses it.
//
// What is a good future? Without a value network, it is one that costs little, with the terms and the
// weights of the paper. With one, it is one after which the job will be done soon.
#pragma once

#include <cstdint>
#include <mutex>
#include <random>
#include <vector>

#include "curve.hpp"
#include "pool.hpp"
#include "scene.hpp"
#include "task.hpp"
#include "value.hpp"
#include "walker.hpp"

struct PlannerSettings {
    int samples = 32;      // futures in every plan
    double horizon = 2.5;  // seconds that each of them lasts
    int knots = 4;         // a future's command changes along a curve through these
    Shape shape = Shape::cubic;
    int elites = 3;  // the best futures, whose mean becomes the plan
    // How widely the numbers of a command are varied, compared to half their range. 0: like the paper.
    double least_spread = 0, most_spread = 0;
    int threads = 0;  // 0: one for every processor core
    int seed = 0;
    bool keep_paths = false;  // remember where every future went, to draw it

    // What is enough with a value network. The settings above are those of the paper.
    static PlannerSettings small();
};

class Planner {
public:
    // The scene, the walker and the task have to outlive the planner. The task's goal may change.
    Planner(const Scene& scene, const Walker& walker, const Task& task, PlannerSettings settings);

    // Has to outlive the planner too. Nothing: count costs like the paper.
    void use(const Value* value) { value_ = value; }

    // Forgets the plan: stand still.
    void reset();

    // Improves the plan, for a robot that is in this state at this time.
    void plan(double time, const double* qpos, const double* qvel, const Action& last_action);

    // What the plan says for a moment. Safe to call while another thread is planning.
    void command(double time, double* numbers) const;

    int width() const { return static_cast<int>(task_.knobs().size()); }
    const PlannerSettings& settings() const { return settings_; }
    const std::vector<double>& scores() const { return scores_; }  // of the last futures; low is good

    // x, y of the robot and x, y of the object every 0.1 s, future after future.
    const std::vector<double>& paths() const { return paths_; }
    int moments() const;

private:
    struct Start {
        const double *qpos, *qvel;
        const Action* last_action;
    };

    double spread_limit(const Knob& knob, bool most) const;
    void draw_futures();
    void simulate(const Start& start, int first, int count);
    void learn_from_the_best();

    const mjModel* model_;
    const Walker& walker_;
    const Task& task_;
    const Value* value_ = nullptr;
    PlannerSettings settings_;
    Pool pool_;
    std::mt19937_64 random_;

    std::vector<Data> robots_;  // one simulator state for every future
    std::vector<Curve> futures_;
    std::vector<double> scores_, paths_;
    std::vector<double> spread_;  // of every number of every knot

    mutable std::mutex mutex_;  // for the plan
    Curve plan_;
    double plan_start_ = 0;
};
